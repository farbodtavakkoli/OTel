# ScalarLM server image: AWS Trainium2

Status: **build, environment, base-serving runtime, LoRA training (including concurrent
serving + training), checkpoint resume/export, serving an exported adapter through vLLM,
a 2-cycle TinyLlama-1.1B GRPO smoke with a local stub judge and a one-cycle Muse-Glimmer-30B
GRPO smoke with a real Qwen3-4B CPU judge validated on 2026-12-18/21/22/24** from public
SDK 2.34 Neuron DLC images (see [Build validation](#build-validation-2026-12-18),
[Training smoke](#training-smoke-2026-12-18),
[Runtime validation](#runtime-validation-2026-12-18) and
[GRPO validation (2026-12-24)](#grpo-validation-2026-12-24)). Qwen3-0.6B LoRA is blocked by
the vLLM Neuron qk_norm kernel; the TinyLlama smoke uses the local stub judge. The earlier
README's Gemma4 test claim is not acceptance evidence.
Client setup and GPU workflows remain in [the client README](../readme_scalarlm.md).
See the [canonical hardware image table](../readme_scalarlm.md#server-image).

## Recipe

| Component | Source contract |
|---|---|
| Serving base | `NEURON_BASE`: `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (validated build + serving runtime; manifest digest `sha256:5e6ce20def3edaef4001a3c682e7d3544aa3c533dd9ed60a9ccd35d51c0f8170`) |
| Training base | `NEURON_TRAIN_BASE`: `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` (validated build; Python 3.14 + torch 2.14 + torch-neuronx; manifest digest `sha256:b348b5ff5df62eba946f671e7ffd298fd0fd5ae34862529208854aeb4b5a12a8`) |
| Build | `../repo/Dockerfile.trainium`, selected by `TARGET=trainium` |
| Output target | `farbodatdocker/scalarlm:trainium2-v1.0`, not a verified release |
| Server | API, SDK, Slurm and canonical `ml/` copied into `/app/cray`; serving Python remains `/opt/conda/bin/python` |
| Training | Train-base `/usr/local` (Python + torch-neuronx + `/workspace` source checkouts) copied to the runtime image, exposed as `/opt/venv -> /usr/local`; generated `train_job_entrypoint_neuron.sh` sources `neuron_train_env.sh` |
| Defaults | `VLLM_TARGET_DEVICE=neuron`, `SCALARLM_DTYPE=bfloat16`, `NEURON_RT_VIRTUAL_CORE_SIZE=2` |
| Startup | Recipe clears `ENTRYPOINT`; build wrapper adds `CMD ["/app/cray/scripts/start_one_server.sh"]` |

The public SDK 2.34 serving base provides Neuron runtime libraries, Ubuntu 26.04 packages
including `libarchive13t64`, `slurm-wlm`, `libslurm-dev`; it does **not** provide
`/opt/venv`, `/opt/neuron-beta` or `libpython3.12t64`. The training base provides Python
3.14 with torch/torch-neuronx under `/usr/local` and source checkouts under `/workspace`
(`torch_neuronx`, `torchao_neuron`, `torchtitan_neuron`); it does not provide `/opt/venv`
or `/opt/neuron-beta` either. `Dockerfile.trainium` installs `transformers==5.17.0` and
`huggingface_hub<2.0` in the training stage (the training base pins huggingface_hub 2.x,
which conflicts with transformers 5.17), copies `/usr/local` and the `/workspace` checkouts
into the runtime image, and runs `ldconfig`; `neuron_train_env.sh` prepends `/usr/local/lib`
to `LD_LIBRARY_PATH` before `/opt/aws/neuron/lib`.
Ubuntu 26.04 ships Slurm 25.11: `infra/slurm_src/cgroup_docker.c` provides the extra
25.11 cgroup-plugin symbols needed by `libslurmfull`, and the image removes
`/usr/lib/x86_64-linux-gnu/slurm-wlm/gpu_nrt.so`, whose unresolved
`gpu_common_underscorify_tolower` symbol prevents `slurmd` from starting. ScalarLM maps
Neuron devices into Slurm GRES explicitly via `gres.conf` core links, so the auto-detect
plugin is not needed.

## Build candidate

Run from `training/llm/scalarlm`. Substitute immutable base image references supplied by
the Trainium agent. The helper synchronizes `ml/` into `repo/ml/` before building.

```bash
cd docs
TARGET=trainium IMAGE_TAG=trainium2-v1.0 \
  NEURON_BASE='public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04' \
  NEURON_TRAIN_BASE='public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04' \
  ./build_image.sh

docker image inspect farbodatdocker/scalarlm:trainium2-v1.0 \
  --format '{{.Id}} {{.Size}} {{json .Config.Labels}} {{json .Config.Cmd}}'
```

The image has no `Entrypoint` key (the recipe clears it); inspecting `.Config.Entrypoint`
fails with `map has no entry for key "Entrypoint"`.

Release labels must identify the real committed code hash and
`Farbod Tavakkoli <farbodtavakoli@gmail.com>` as both maintainer and author.
The current helper can append a dirty suffix to the revision, including when `REVISION`
is supplied. Such output fails the release provenance gate; resolve that before release.
The helper's final generic GPU acceptance message is not Trainium validation.

## Candidate launch

This preserves the earlier eight device example, not a proven allocation. Replace model,
cache and plugin arguments only after confirming them on the target host.

```bash
docker run -d --name scalarlm \
  --device=/dev/neuron0 --device=/dev/neuron1 --device=/dev/neuron2 --device=/dev/neuron3 \
  --device=/dev/neuron4 --device=/dev/neuron5 --device=/dev/neuron6 --device=/dev/neuron7 \
  --shm-size=64g --ulimit memlock=-1 -p 8000:8000 -p 8001:8001 \
  -e SCALARLM_MODEL=/root/models/<serving-model> \
  -e SCALARLM_TENSOR_PARALLEL_SIZE=16 -e SCALARLM_MAX_GPUS_PER_NODE=16 \
  -e SCALARLM_VLLM_ARGS='<vLLM Neuron flags matching the compiled graphs>' \
  -v /path/to/models:/root/models:ro -v /path/to/hf-cache:/root/.cache/huggingface \
  farbodatdocker/scalarlm:trainium2-v1.0

docker logs scalarlm
curl http://localhost:8000/v1/health
```

Device discovery counts four logical cores per visible device. The training environment
selects the last `SLURM_NTASKS_PER_NODE` cores, based on original device numbers.
Preserve host device names. This does not establish that serving uses the first devices
or that concurrent training jobs are isolated; verify both before allowing overlap.

Neuron serving removes GPU-specific options such as memory utilization, max model length,
dtype and tool-parser flags; native multi-LoRA wiring preserves `--enable-lora` separately.
Use `--optimization-level=2` with `=` if required by the selected plugin. Compilation
duration, cache paths and cache reuse must be measured, not assumed.

## Candidate client workflow

Run from `training/llm/scalarlm` after client setup. This preserves the earlier Gemma4
example; it does not certify model support or memory fit. Use the small step count for
initial validation before increasing it.

```bash
export SCALARLM_API_URL=http://<trainium-host>:8000
python train.py --training_mode language_model --model_type gemma4 \
  --data_path data/llm_training_sample.json --adapter_type lora --r 32 --lora_alpha 32 \
  --target_modules all-linear --distribution_strategy pytorch_fsdp --reshard_after_forward \
  --llm_name google/gemma-4-31B-it --gpus 16 --nodes 1 --max_steps 2
python inference.py --test_data_path data/llm_training_sample.json \
  --model_name /root/models/<serving-model> --model_type gemma4 --inference_mode language_model
```

`--llm_name` selects the training checkpoint when serving uses a different model.
The inference example addresses the served base, not the training job's adapter.
The earlier `hsdp_shard_size: 16`, sequence 1024 and batch 1 settings are candidates,
not verified requirements. Confirm decoder targets, FSDP behavior and memory use on hardware.

The base Neuron branch does not enable live adapter serving by itself; native multi-LoRA
(`--enable-lora` plus `/v1/load_lora_adapter`) is wired separately. Do not claim job hash
inference or GRPO support. The proposed offline merge workflow remains to be validated:

```bash
cd ml
python -m adapters.merge_lora_and_push --job-dir <job> --repo-id <id> \
  --dry-run --output-dir <dir>
```

After validating export, relaunch a container with `SCALARLM_MODEL` pointing at the merged
model. Confirm any required weight conversion separately. Ask before stopping a container
that this workflow did not start.

## Build validation (2026-12-18)

Built on a `trn2.48xlarge` Spot host (Ubuntu 26.04, SDK 2.34.0) from the exact public bases
above with the adapted `Dockerfile.trainium` (commit `523e955bbfad1a023009a7740b49746595f22dd3`):

- `docker build` completed (`local/scalarlm:trainium2-test`, **19.4 GB** / 19,375,449,305
  bytes / image ID `sha256:ac2fb7686406a6894cce01d2fd34b4c8966f432cfea60e64e97dfd4631b96b3c`);
  final image copies train `/usr/local` and
  `/workspace/{torch_neuronx,torchao_neuron,torchtitan_neuron}`, links
  `/opt/venv -> /usr/local`, and runs `ldconfig`. Labels carry
  `org.opencontainers.image.revision=523e955bbfad1a023009a7740b49746595f22dd3`, author
  `Farbod Tavakkoli <farbodtavakoli@gmail.com>`, and
  `Config.Cmd=["/app/cray/scripts/start_one_server.sh"]`.
- Slurm 25.11 fixes validated on hardware: `slurmd` starts with the Docker cgroup plugin
  loaded, and a submitted training job transitions to `RUNNING` and `COMPLETED`.
- On the 45 GB root AMI, Docker 29's containerd snapshotter stores image layers under
  `/var/lib/containerd` (about 27 GB), not under the Docker data-root; move or symlink that
  directory onto the NVMe alongside the data-root or image export fails with
  `no space left on device`.
- Serving Python (`/opt/conda/bin/python`, 3.14.6): `vllm 0.32.0`, `vllm-neuron
  0.32.0.1.3.0`, `transformers 5.17.0`, `fastapi 0.136.3`, `torch 2.13.0+cpu`; `import vllm`
  succeeds.
- Training Python (`/opt/venv/bin/python`, 3.14.6, checked with `--device=/dev/neuron0` and
  after `source neuron_train_env.sh`): `torch 2.14.0+cpu`, `torch-neuronx
  2.14.3.1.4+c2c6277`, `transformers 5.17.0`, `peft 0.22.0`, `accelerate 1.16.0`,
  `huggingface-hub 1.33.0`, `tokenizers 0.23.3`, `datasets 5.2.0`; imports of `torch`,
  `torch_neuronx`, `transformers`, `peft`, `accelerate` and `cray_infra` succeed.
  `cray_megatron.megatron.grpo_loss` imports with `/app/cray/ml` on `PYTHONPATH` (training
  jobs copy `ml/` into the job directory and the entrypoint prepends it). Importing
  `torch_neuronx` requires a visible Neuron device; without one, torch backend autoload
  fails at import time.
- Generated `/app/cray/scripts/train_job_entrypoint_neuron.sh` (sources
  `neuron_train_env.sh`) and `/app/cray/ml` are present.

Container launch, API/vLLM health, generation and the LoRA training smoke (standalone,
Slurm-only, end-to-end through the ScalarLM API, and concurrent with vLLM serving) are
validated below, along with checkpoint resume, adapter/merged export, serving an exported
adapter through vLLM and a 2-cycle TinyLlama-1.1B GRPO smoke via the #10 launcher (see
[Training smoke](#training-smoke-2026-12-18)); the Muse-Glimmer-30B GRPO run with a real
Qwen3-4B judge is recorded in [GRPO validation (2026-12-24)](#grpo-validation-2026-12-24).

## Training smoke (2026-12-18)

Small 2-step `Qwen/Qwen3-0.6B` LoRA smoke on `trn2.48xlarge` Spot using the container
training Python (`/opt/venv/bin/python`), OTel `data/llm_training_sample.json` (5 rows),
LoRA `r=8` / `alpha=16` on `q_proj,k_proj,v_proj,o_proj`, AdamW, `bfloat16` storage/compute,
batch 1, sequence block 1024. Job config and dataset were produced by ScalarLM `train.py`
(job `1190d6ee…`).

- **Standalone `torchrun` (no API/vLLM server):** PASS. Losses step 0 **2.98937**, step 1
  **5.49091**; `checkpoint_1.pt` loads with `torch.load(..., map_location="cpu")`:
  `step=1`, 224 LoRA tensors, 0 non-finite, max |weight| 0.03125; optimizer state has 224
  entries, all finite.
- **Slurm-only container (`start_slurm.sh` + `sbatch`, no API/vLLM server):** PASS. Same
  job reached `RUNNING` and `COMPLETED` with losses **2.98937** / **5.53086**.
- **Root cause of earlier placeholder loss:** when the job is submitted through the ScalarLM
  API server, Slurm exports the submitter environment. Importing vLLM Neuron sets
  `TORCH_NEURONX_COMPILE_ONLY=1` in that server process, so the training job ran
  `torch-neuronx` in compile-only mode: losses were placeholder negatives (`-1.79e-19` in
  the first run, `-8.48e6` in a second run), `torch-neuronx` logged `Neuron compile-only:
  device-to-host read returns placeholder data...` at `torch.embedding`, and checkpoint
  weights were non-finite. `scripts/neuron_train_env.sh` now unsets
  `TORCH_NEURONX_COMPILE_ONLY` when the training job starts. Verified directly:
  `torch.ones(4, device="neuron")` with that variable set returns placeholder
  `8.4e-08` and logs the warning, while the same container without it returns `8.0`.
- **End-to-end via ScalarLM `train.py` → API server → Slurm (`start_one_server.sh` and one
  `/dev/neuron0`, rebuilt image `sha256:ac2fb768…`):** PASS with the committed unset. Job
  reached `COMPLETED` with losses **2.98937** / **5.46628**; `checkpoint_1.pt` has 224 LoRA
  tensors, 0 non-finite, max |weight| 0.03125, optimizer state 224 entries, 0 non-finite.
  This run used the container's default `ml/` (no changes to `training_loop.py`).
- **Concurrent vLLM serving + training (2026-12-21, image built at commit `b3cdc4d` /
  `sha256:e9e0bb20…`, `SCALARLM_SERVER_LIST=all`, one `/dev/neuron0`):** PASS. vLLM became
  ready after **326 s** (`api/vllm/megatron/all: up`); `train.py` was then submitted while
  vLLM served the same device and the job reached `COMPLETED` with losses **2.98937** /
  **5.48762**; `checkpoint_1.pt` has 224 LoRA tensors, 0 non-finite, max |weight| 0.03125,
  optimizer state 224 entries, 0 non-finite.
- **Checkpoint resume:** PASS. Copying the job directory, keeping `checkpoint_1.pt` and
  raising `max_steps` to 4 resumed at step 2 (history retained steps 0–1) and completed steps
  2–3 with losses **3.79864** / **3.10077**, writing `checkpoint_2.pt` and `checkpoint_3.pt`;
  all three checkpoints load with 224 tensors, 0 non-finite, max |weight| 0.03125.
- **LoRA export:** `merge_lora_and_push --mode merged --dry-run` matched 224/224 LoRA tensors
  and wrote a 1.19 GB merged `model.safetensors` plus tokenizer/config; the merged model
  loads with Transformers on CPU and generates (`What is 2+2? Answer: 4`). `--mode adapter
  --dry-run` initially hit `TypeError: Object of type set is not JSON serializable` in
  `adapter_config.json`; fixed in PR #16 (both `ml/` and `repo/ml/` copies), after which it
  wrote `adapter_model.safetensors` (224 tensors, 4.6 MB) and `adapter_config.json`
  (`task_type: CAUSAL_LM`, `target_modules: ["k_proj","o_proj","q_proj","v_proj"]`).
  Offline mode logs a skipped missing-weight backfill warning during merged export; the
  merged model still loads all weights and generates.
- **Serving the merged model through ScalarLM vLLM (2026-12-21, `SCALARLM_MODEL=/models/merged`,
  `SCALARLM_SERVER_LIST=all`, one `/dev/neuron0`):** PASS. vLLM became ready after **328 s**;
  `/v1/models` listed `/models/merged`; `/v1/completions` returned `4` for the test prompt and
  `/v1/chat/completions` returned 200.

## Runtime validation (2026-12-18)

Base-serving smoke on `trn2.48xlarge` Spot with one visible device (`--device=/dev/neuron0`)
and model `Qwen/Qwen3-0.6B` (1.5 GB, local cached path):

```bash
NEURON_DEVICES=0 \
SCALARLM_MODEL_CACHE=/path/to/model-cache \
SCALARLM_VLLM_ARGS="--max-model-len=2048 --max-num-seqs=8 --max-num-batched-tokens=2048 --no-enable-prefix-caching" \
  test/live/run_live_server_tests.sh \
  --tag local/scalarlm:trainium2-test \
  --model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<snapshot> \
  --target neuron --timeout 1800
```

Result:
- server ready after **328 s**; `/v1/health` reported `api: up`, `vllm: up` (megatron down
  without a training worker; `all: mixed`)
- all 5 live smoke tests passed: health, model listing, synchronous completion, queued SDK
  generation and streaming completion
- re-run on 2026-12-21 against the rebuilt image at commit `523e955` (harness `ce375f7`):
  server ready after **338 s**; `/v1/health` reported `api`, `vllm`, `megatron` and `all`
  `up`; all 5 live smoke tests passed
- practical notes: pass `SCALARLM_MODEL` as a local path (or set a valid `HF_TOKEN`) because
  the baked default encrypted HF token can return `401 Unauthorized`; vLLM Neuron rejects
  automatic prefix caching when `max_num_batched_tokens >= max_model_len` unless
  `--no-enable-prefix-caching` is set (or chunked prefill is configured)
- **Exported-adapter serving and GRPO smoke (2026-12-21):** the PR #10 launcher exported a
  TinyLlama-1.1B LoRA checkpoint to PEFT files (`adapter_config.json` +
  `adapter_model.safetensors`) and vLLM loaded it live through
  `/v1/load_lora_adapter`; two GRPO cycles completed with a deterministic local stub judge
  (`GRPO_RC=0`, 0 rollout/judge failures, train jobs `21a7a108…`/`5a877da5…` `COMPLETED`,
  loss 1.49e-07/3.13e-07, cycle 2 initialized from cycle 1 with 308/308 tensors and optimizer
  state). That initial smoke ran on-policy (`old_logprobs_available=false`) because MRv1
  logprobs were unavailable; Qwen3-0.6B could not be used as the GRPO policy on vLLM Neuron
  0.32 because `Qwen3ForCausalLM` lacks `SupportsLoRA` and the NKI `qkv_cte` kernel does not
  support `qk_norm`.
- **MRv1 sampled-token logprobs + GRPO validation (2026-12-22):** the Dockerfile runs
  `repo/scripts/patch_vllm_neuron_mrv1_logprobs.py`, which gathers logprobs from gathered
  logits using the actual on-device sampled token IDs. On `trn2.48xlarge` Spot (image revision
  `7eab995…`, build log `patched: .../vllm_neuron/vllm/worker/neuron_model_runner.py`, host
  tests 10 passed) a 2-cycle TinyLlama-1.1B GRPO run with `old_logprobs` enabled reported
  `old_logprobs_available=true`, 8/8 completions with old logprobs in both cycles, 0 rollout/
  judge errors, `trainer_on_policy_warning=false`, cycle-2 `mean_ratio=1.3920`,
  `clip_frac=0.1882` (loss 0.2550; rollout 306/332 tok/s; cycles 80.2 s/38.0 s). Direct
  `/v1/completions` probes returned matching `token_ids`/`token_logprobs` for `logprobs=0` and
  `1` at temperature 0 and 1.0 (temperature 1.0 returned distinct random sampled-token
  logprobs); `logprob_token_ids=[100,200]` succeeded; `logprobs=-1` is rejected by vLLM's
  default `max_logprobs=20` (full vocab 32000). The Muse-Glimmer-30B GRPO run with a real
  Qwen3-4B judge is recorded in [GRPO validation (2026-12-24)](#grpo-validation-2026-12-24).

## GRPO validation (2026-12-24)

A complete single-cycle Muse-Glimmer-30B GRPO smoke ran on `trn2.48xlarge` Spot using the
Trainium2 image built from this branch at `4fd3bad` (including `7eab995`), the PR #10 launcher,
the covex-neuron Muse-Glimmer vLLM Neuron plugin (`Covex-Code/covex-neuron#31/#32/#35/#40`),
vLLM Neuron 0.32.0 / vllm-neuron 0.32.0.1.3.0 at TP=4 BF16 with native multi-LoRA, an 8-rank
SimpleFSDP trainer (`--distribution-strategy fsdp --block-size 1024`), and a real Qwen3-4B CPU
judge (`GRPO_JUDGE_RUBRIC=v2-expected`). The run completed with `GRPO_RC=0` (`total_wall_s`
286.3 s):

| Phase | Measurement |
|---|---|
| Rollout | 189.9 s, 7,452 tokens, 39.2 tok/s; 0 errors; 8/8 completions with old logprobs |
| Judge | 41.8 s; reward mean 0.7797 (std 0.0864); 0 failures; 8/8 train rows |
| Training job | `COMPLETED`; step 14.049 s (micro-batch 7.95 s); GRPO loss 0.48796; `mean_ratio` 1.0006; `clip_frac` 0; 405 tokens / 1 sequence |
| PEFT export | 6.8 s; 832 tensors; 416 LoRA modules; 104,792,064 parameters |
| Live adapter sync | 1.5 s; vLLM `/v1/load_lora_adapter` loaded the adapter and `/v1/models` listed it |

The first attempt completed rollout, judge, training and export but failed adapter sync with a
404 because ScalarLM delivered an adapter before `adapter_config.json` /
`adapter_model.safetensors` existed and retained a stale registered job. The adapter-delivery
readiness fix (`farbodtavakkoli/OTel#19`) prunes removed jobs and waits for both exported files;
after applying it, the rerun above completed end to end. This was a one-step smoke cycle, not a
multi-cycle or throughput benchmark. See the [ScalarLM client README](../readme_scalarlm.md#grpo)
for the GRPO workflow.

## Acceptance gates

| Gate | Evidence required from Trainium agent |
|---|---|
| Build and provenance | Exact base digests, successful build log, output digest and committed revision labels |
| Environment | Serving plugin imports, training Python imports and Neuron driver compatibility |
| Allocation | Actual core visibility, Slurm rank mapping and serving versus training isolation |
| API and serving | Startup logs, health response and a completed generation |
| Training | Small LoRA job with finite loss, intended ranks and a readable checkpoint |
| Resume and export | Checkpoint continuation, merged weights and generation from the merged model |
| Model and compilation | Model revision, dtype, sequence and batch settings, peak memory and cache reuse |

Build, environment, base-serving, training (including concurrent serving + training),
resume/export, exported-adapter serving, a TinyLlama-1.1B GRPO smoke (local stub judge,
including MRv1 old-logprobs validation on 2026-12-22) and a one-cycle Muse-Glimmer-30B GRPO
smoke with a real Qwen3-4B judge (2026-12-24) are validated (2026-12-18/21/22/24). This is
single-cycle smoke validation, not a throughput benchmark; publishing the image remains pending.
