#!/usr/bin/env python3
"""Patch vLLM Neuron MRv1 sampled-token logprobs.

The 0.32.0.1.3.0 MRv1 ODS path:
- skips logprobs when max_num_logprobs == 0,
- runs the vLLM Sampler on CPU logits with sampling metadata still on Neuron, and
- resamples on CPU, so random requests can miss the actual on-device token.

Gather logprobs directly from the gathered logits using the actual sampled
token IDs and accept logprobs=0 / specific token IDs.
"""

from __future__ import annotations

import glob
import pathlib
import sys


MARKER = "# Compute logprobs from gathered logits using the actual sampled token IDs"

OLD = """            else:
                output_token_ids = [[x] for x in model_output_tensor.tolist()]
                # Use gathered logits to compute logprobs via vLLM Sampler
                logprobs = None
                if (
                    self._on_device_logits is not None
                    and (sampling_metadata.max_num_logprobs or 0) > 0
                ):
                    logits_cpu = self._on_device_logits.to("cpu")
                    logprobs_output = self.sampler(
                        logits=logits_cpu,
                        sampling_metadata=sampling_metadata,
                    )
                    logprobs = logprobs_output.logprobs_tensors
                sampler_output = SamplerOutput(output_token_ids, logprobs)
"""

NEW = """            else:
                output_token_ids = [[x] for x in model_output_tensor.tolist()]
                # Compute logprobs from gathered logits using the actual sampled token IDs
                logprobs = None
                if self._on_device_logits is not None and (
                    sampling_metadata.max_num_logprobs is not None
                    or sampling_metadata.logprob_token_ids
                ):
                    from vllm.v1.outputs import LogprobsTensors

                    logits_cpu = self._on_device_logits.to("cpu")
                    logprobs_mode = getattr(
                        self.sampler, "logprobs_mode", "raw_logprobs"
                    )
                    if logprobs_mode == "raw_logits":
                        raw_logprobs = logits_cpu.to(torch.float32)
                    else:
                        raw_logprobs = self.sampler.compute_logprobs(logits_cpu)
                    sampled = model_output_tensor.to(
                        device="cpu", dtype=torch.int64
                    ).reshape(-1)
                    num_logprobs = sampling_metadata.max_num_logprobs
                    logprob_token_ids_tensors = None
                    if sampling_metadata.logprob_token_ids:
                        logprob_token_ids_tensors = (
                            self.sampler.gather_specific_token_logprobs(
                                raw_logprobs,
                                sampling_metadata.logprob_token_ids,
                                sampled,
                            )
                        )
                    if num_logprobs is None:
                        logprobs = logprob_token_ids_tensors
                    elif num_logprobs == -1:
                        logprobs = LogprobsTensors(
                            torch.empty(0), raw_logprobs, torch.empty(0)
                        )
                    else:
                        logprobs = self.sampler.gather_logprobs(
                            raw_logprobs, num_logprobs, token_ids=sampled
                        )
                    if (
                        logprob_token_ids_tensors is not None
                        and num_logprobs is not None
                    ):
                        logprobs = logprob_token_ids_tensors
                sampler_output = SamplerOutput(output_token_ids, logprobs)
"""


def main() -> int:
    if len(sys.argv) > 1:
        paths = [pathlib.Path(sys.argv[1])]
    else:
        paths = [
            pathlib.Path(path)
            for path in glob.glob(
                "/opt/conda/lib/python*/site-packages/"
                "vllm_neuron/vllm/worker/neuron_model_runner.py"
            )
        ]
    if not paths:
        raise SystemExit("vllm_neuron neuron_model_runner.py not found")

    for path in paths:
        source = path.read_text()
        if MARKER in source:
            print(f"already patched: {path}")
            continue
        if OLD not in source:
            raise SystemExit(f"patch anchor not found in {path}")
        path.write_text(source.replace(OLD, NEW, 1))
        print(f"patched: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
