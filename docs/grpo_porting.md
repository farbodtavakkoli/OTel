# Porting: running the same stacks on ROCm, CUDA and Neuron

The launchers, the reward and the data contract are identical across platforms. What differs is
how a device is selected and how the environment is built.

## The platform switch

One environment variable, `GRPO_PLATFORM=rocm|cuda|neuron`, defaulting to `rocm`. It selects the
device and, on Neuron, the serving flags vLLM Neuron needs; no training logic, hyperparameters or
reward behaviour depends on it.

| | ROCm | CUDA |
|---|---|---|
| Process mask | `ROCR_VISIBLE_DEVICES` (`HIP_VISIBLE_DEVICES` nests inside an already-narrowed set) | `CUDA_VISIBLE_DEVICES` |
| Container grant | `--device /dev/kfd --device /dev/dri/renderD<n> --group-add video` | `--gpus "device=<n>"` |

Three consequences worth knowing before the first run:

- `/dev/kfd` and the `/dev/dri` render nodes do not exist on CUDA; `--gpus` is meaningless to the
  ROCm runtime. Anything passing either through is platform-specific.
- Render-node arguments become plain GPU indices on CUDA. ScalarLM keeps one `--render-nodes` flag
  whose entries are device paths on ROCm and indices on CUDA; the meaning is unchanged.
- TorchTitan RL's provisioner overwrites `CUDA_VISIBLE_DEVICES` with an absolute range starting at 0,
  so no parent-level mask keeps its workers off GPU 0. Keep the judge outside that range.

## Neuron (Trainium2) launcher support

`GRPO_PLATFORM=neuron` is accepted by the ScalarLM outer launcher. Pass `--render-nodes` as
neuron indices or device names (`0`, `neuron0`, `/dev/neuron0`); the launcher binds them with
`--device=/dev/neuronN`, skips GPU-only environment variables and the GPU-pinned entrypoint
mount, sets `NEURON_SKIP_EFA_AFFINITY=1`, `NEURON_LOGICAL_NC_CONFIG=2` and
`VLLM_USE_V2_MODEL_RUNNER=0` for the serving container, and forwards `--tensor-parallel-size <n>`
as `SCALARLM_TENSOR_PARALLEL_SIZE=<n>`. It omits the per-request `seed` when `temperature > 0`
because vLLM Neuron's on-device sampler rejects it, appends `--no-async-scheduling` to
`SCALARLM_VLLM_ARGS` (MRv1 async scheduling returns no sampled-token logprobs), and requests
`logprobs=1` plus `return_token_ids` on Neuron `/v1/completions`. The matching Trainium2 image
in `farbodtavakkoli/OTel#14` applies `repo/scripts/patch_vllm_neuron_mrv1_logprobs.py`, which
gathers logprobs from gathered logits using the actual on-device sampled token IDs instead of
resampling on CPU. The PEFT verification check is still skipped on neuron until it is ported.

On a vLLM Neuron build with multi-LoRA support, the launcher also sets
`SCALARLM_ENABLE_LORA=true` and the server keeps `--enable-lora`, so adapter reloads use vLLM's
standard `/v1/load_lora_adapter` flow. After a training job completes, the launcher exports the
job checkpoint (`checkpoint_*.pt`) to PEFT files in the job directory
(`adapter_config.json` + `adapter_model.safetensors`) before calling `/v1/generate` to sync the
adapter; vLLM resolves `lora_path` to that directory and does not read the checkpoint. The
export runs CPU-only inside the image with `/opt/venv/bin/python` and
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`.

Native Muse-Glimmer adapter serving was hardware-validated on Trainium2 (`trn2.48xlarge`, TP=4
BF16, vLLM 0.32.0 + vllm-neuron 0.32.0.1.3.0, `covex-neuron#35`): startup with `--enable-lora`,
runtime `/v1/load_lora_adapter` and unload, `load_inplace` reload, and concurrent mixed base +
adapter requests. The separate container PR (`farbodtavakkoli/OTel#14`) validates the Trainium2
container build, base-serving runtime, a Qwen3-0.6B LoRA training smoke (standalone,
Slurm-only, via the ScalarLM API and concurrent with vLLM), checkpoint resume and
adapter/merged export; merged weights were also served through the container's vLLM.

End-to-end GRPO on Trainium2 was smoke-tested on a `trn2.48xlarge` Spot instance with
TinyLlama-1.1B-Chat-v1.0 LoRA, a deterministic local stub judge implementing the
`grpo_judge_local` contract, and the launcher above (`--steps 2 --warmup-steps 0`,
`--prompt-batch-size 2 --group-size 4 --max-tokens 64`; vLLM Neuron args
`--max-num-batched-tokens=128 --no-enable-prefix-caching --max-loras=2 --max-lora-rank=16
--max-cpu-loras=4 --lora-dtype=bfloat16`). Both cycles completed (`GRPO_RC=0`) with 0 rollout
errors, 0 judge failures, 8/8 train rows, training jobs `21a7a108…` and `5a877da5…` `COMPLETED`
(loss 1.49e-07 / 3.13e-07, `mean_ratio=1.0`) and live vLLM adapter loads for each job. Cycle 2
rolled out the cycle-1 adapter and trained from it (`init_adapter_from` loaded 308/308 tensors
and optimizer state 308; continuation check `b_is_continuation_of_a=true`). That initial
2026-12-21 smoke ran on-policy (`old_logprobs_available=false`) because MRv1 logprobs were
unavailable.

With the patched image (`#14`, `7eab995`) and launcher (`9008f11`) a 2026-12-22 hardware
validation run on `trn2.48xlarge` Spot completed 2 cycles with real old logprobs:
`old_logprobs_available=true`, 8/8 completions carrying `old_logprobs` in both cycles, 0 rollout
errors, 0 judge failures, 8/8 train rows, and `trainer_on_policy_warning=false`. Cycle 2
training reported `mean_ratio=1.3920`, `clip_frac=0.1882` (loss 0.2550, 255 tokens, 4
sequences; rollout 306/332 tok/s, cycle 80.2 s/38.0 s). Direct `/v1/completions` probes returned
matching `token_ids`/`token_logprobs` for `logprobs=0` and `logprobs=1` at temperature 0 and 1.0
(the temperature-1.0 run returned distinct random sampled-token logprobs), and
`logprob_token_ids=[100,200]` succeeded. `logprobs=-1` is rejected by vLLM's default
`max_logprobs=20` (full vocab 32000) before the engine.

On 2026-12-24, a complete single-cycle Muse-Glimmer-30B GRPO run on `trn2.48xlarge` Spot
finished end-to-end (`GRPO_RC=0`): vLLM Neuron TP=4 BF16 with native multi-LoRA, an 8-rank
SimpleFSDP LoRA trainer (`--distribution-strategy fsdp --block-size 1024`), and a real
Qwen3-4B CPU judge (`GRPO_JUDGE_RUBRIC=v2-expected`). Rollout took 189.9 s for 7,452 tokens
(39.2 tok/s) with 0 errors and 8/8 completions carrying old logprobs; the judge took 41.8 s
(reward mean 0.7797, std 0.0864, 0 failures); all 8 train rows were used and the training job
`COMPLETED` (step 14.049 s, GRPO loss 0.48796, `mean_ratio=1.0006`, `clip_frac=0`). PEFT export
produced 832 tensors / 416 LoRA modules / 104,792,064 parameters in 6.8 s, and the adapter was
live-loaded through vLLM `/v1/load_lora_adapter` in 1.5 s (total cycle wall time 286.3 s).
The adapter-delivery readiness fix in `farbodtavakkoli/OTel#19` prunes removed/stale registered
jobs and waits for `adapter_config.json` + `adapter_model.safetensors` before delivering an
adapter; without it the first run failed sync with a 404 after an export race and stale-registry
lookup. This was a single 1-step smoke cycle, not a throughput benchmark.

Limitations of this validation:

- The TinyLlama-1.1B validation above uses a deterministic stub judge; the Muse-Glimmer-30B run
  uses a real Qwen3-4B CPU judge but is a single 1-step smoke cycle (no multi-cycle continuation
  or held-out evaluation yet).
- Qwen3-0.6B cannot be the GRPO policy on this vLLM Neuron build: stock `Qwen3ForCausalLM`
  does not declare `SupportsLoRA`, and after adding the LoRA wiring in a local derived image
  the NKI QKV prefill kernel fails with `qkv_cte LoRA does not support qk_norm`.
  SmolLM2-360M-Instruct fails the QKV kernel's `hidden_size % 128 == 0` requirement.
  TinyLlama-1.1B was used because it passes both the NKI QKV and TKG (with
  `--max-num-batched-tokens=128`) LoRA kernels.
- Muse-Glimmer-30B GRPO is validated for one full cycle (rollout with old logprobs → judge →
  8-rank SimpleFSDP LoRA training → PEFT export → live vLLM adapter load); multi-cycle
  continuation, held-out evaluation and throughput benchmarks remain to be run. Its serving
  path requires the covex-neuron Muse-Glimmer plugin on the vLLM Neuron image.

## Selected Trainium workstreams (2026-12-18, updated 2026-12-24)

The current Trainium-only scope under review with the OTel roadmap leads is:

1. **GRPO rollout support on Trainium** (Stanford collaboration) — serving-side native Muse-Glimmer
   multi-LoRA, a 2-cycle TinyLlama GRPO loop with real old logprobs, and a full single-cycle
   Muse-Glimmer-30B GRPO run with a real Qwen3-4B judge are hardware-validated
   (see [Neuron launcher support](#neuron-trainium2-launcher-support)); multi-cycle continuation,
   held-out evaluation and throughput benchmarks remain.
2. **TorchTitan support for Trainium** (DDP/FSDP, Meta collaboration) — port/document
   `aws-neuron/torchtitan-neuron` for Trainium (`torch-neuronx` native device; FSDP2/SimpleFSDP/TP/DDP;
   TorchTitan's Neuron config registry) and validate a finite-loss smoke run.
3. **ScalarLM Trainium2 Docker container** — build, validate and document
   `farbodatdocker/scalarlm:trainium2-v1.0` from pinned Neuron serving/training base images;
   build, environment, base-serving runtime, LoRA training (standalone/Slurm-only/API and
   concurrent with vLLM), checkpoint resume, adapter/merged export, the MRv1 old-logprobs GRPO
   smoke and the Muse-Glimmer-30B GRPO run with a real judge are validated in #14 and recorded
   in [DOCKER_IMAGE_TRAINIUM2.md](../training/llm/scalarlm/docs/DOCKER_IMAGE_TRAINIUM2.md);
   publishing the image remains pending.

These items are Trainium-only; AMD/NVIDIA, world-model/JEPA, OCR, data/harness and workshop items
are out of scope. Details and blockers are tracked in the Trainium porting plan.

## vLLM version, the most common blocker

Almost no porting problem is the GPU. It is which vLLM the stack's framework can import, and both
failure modes below happen at import time, before any training starts.

| Stack | vLLM | Why |
|---|---|---|
| verl, Red Hat training-hub | **0.28.0** | 0.29 renamed `WeightsMapper.get_unstacked_mapper`, breaking LoRA hot-load |
| TRL + DeepSpeed, Axolotl, RapidFire AI, Unsloth | **≤ 0.27.1** | TRL 1.12 imports `NCCLTrainerSendWeightsArgs`, removed in 0.28 |
| OpenRLHF, TorchTitan RL | 0.29.0 | no constraint of their own |

Two rules follow. **Install vLLM first, then the framework `--no-deps`**, because vLLM pins torch and
the accelerator runtime consistently, and installing torch first makes vLLM replace it and drag in a
second runtime. **Check the architectures before anything else**: `check_archs` in
`../training/llm/grpo_common/setup_common.sh` fails the setup immediately if the installed vLLM cannot serve the policy
and the judge.

Note that the verl and TRL pins sit below the shared default that registers the large multimodal
policy's architecture. On released wheels those two constraints cannot both hold, so for a
multimodal policy expect to need a source build or a newer framework commit that drops the renamed
symbol. `check_archs` is what tells you, before a run rather than during one.

## Why ROCm uses an image and CUDA a venv

No released ROCm vLLM wheel registers the policy architecture, so on ROCm vLLM is compiled from
source into one shared base image (`../training/llm/grpo_common/build_base_image.sh`) and each stack is a thin
`--no-deps` layer on top. On CUDA the same versions install from PyPI, so each stack builds a
virtualenv instead. Both routes live in the same stack folder and neither is a fallback for the
other.

## Attention backends

- **TorchTitan RL on CUDA SM 9.0 needs `TITAN_ATTN_BACKEND=flex`.** The default path requires
  FlashAttention-3, which has no installable release and must be built from source.
- **OpenRLHF imports `flash_attn` at module scope**, so it is required even for an `sdpa` run. On
  CUDA no wheel matches the torch build and it compiles from source, which takes hours. On ROCm it is
  already in the base image.
- The ROCm patches for TorchTitan RL are ROCm-only, but one of them emits a peak-memory metric that
  is not platform-specific, so that metric is simply missing on CUDA.

## Venv-route notes

- `$GRPO_ENV_DIR` must be on a local, non-`noexec` disk: torch and vLLM cannot load compiled
  extensions from a `noexec` mount.
- `ninja` is a run-time dependency, not just a build one, because vLLM's FlashInfer backend JIT-compiles
  kernels on first use.
- Ray sizes its object store from `/dev/shm` and gets OOM-killed on a small one; set
  `GRPO_RAY_OBJECT_STORE_GB`. Console scripts must resolve next to the venv interpreter, so pass
  `PATH` explicitly to child processes and Ray actors.

## What a port has to prove

The gate is a short smoke run: two steps at a small batch and token budget with `--verify`. It passes
when the stack exits 0, the judge is called the expected number of times with zero failures, and the
exported adapter reloads with no unmatched tensors and generates coherent text. For a full-parameter
stack, the equivalent is a checkpoint round trip that reloads with the weights changed.

That establishes the stack runs on the platform. It establishes nothing about throughput: smoke
timers use a fraction of the tokens and steps of a real measurement, so they are never comparable
with a benchmark number.

## A note for anyone tidying the platform helpers

Four stacks (`axolotl`, `rapidfire`, `trl_deepspeed`, `scalarlm`) each carry their own copy of the
`GRPO_PLATFORM` / `_is_cuda` / `_visible_devices_var` block in their `utils.py` instead of importing a
shared one. That is deliberate. Every import of `grpo_common/` inside a stack's `utils.py` is deferred
into a function body, because those modules must also import standalone: verl's is loaded by hydra as
`data.custom_cls.path`, and Axolotl's is loaded as a plugin, in contexts where `grpo_common/` is not on
`sys.path`. `PLATFORM` is read at module scope, so hoisting it would need a module-level import and
would break exactly those paths. Keep the copies in step by hand.
