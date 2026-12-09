# `training/llm/primus` — AMD Primus post-training (SFT + LoRA on ROCm)

Post-training (SFT and LoRA) on AMD Instinct GPUs with
[Primus](https://github.com/AMD-AGI/Primus) (Primus-LM), AMD's training framework for
large-scale foundation models on ROCm. Primus unifies several backends —
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM),
[TorchTitan](https://github.com/pytorch/torchtitan), JAX MaxText, and Megatron-Bridge — under
one YAML configuration system; post-training here runs through **Megatron-Bridge** via the
`train posttrain` subcommand. `train_llm_primus.py` picks the config matching your GPU arch,
prepares the OTel chat dataset, applies common overrides, checks the ROCm environment, and
execs `primus-cli`.

**Hardware:** AMD Instinct only, by design — MI300X / MI325X (gfx942) and MI350X / MI355X
(gfx950), ROCm 7.2.4. There is no CUDA image and no CUDA install path; on NVIDIA use
`../nemo/`, `../megatron/`, `../deepspeed/`, or `../openrlhf/` instead.

## Files

- `train_llm_primus.py` — launcher; resolves the config for your GPU arch, splits the data, checks ROCm, execs `primus-cli`.
- `otel_recipes/chat_sft.py` — Megatron-Bridge recipe that wraps a stock fine-tuning recipe and trains on chat JSONL instead of SQuAD.
- `tests/` — CPU tests of the data split and the chat rendering: `pip install pytest && python -m pytest tests`.
- `data/OTel_LLM_sample_10.jsonl` — 10-row chat-`messages` sample.
- `configs/MI300X/qwen3_32b_sft_posttrain.yaml` — full fine-tune, gfx942 (MI300X / MI325X).
- `configs/MI300X/qwen3_32b_lora_posttrain.yaml` — LoRA, gfx942.
- `configs/MI355X/qwen3_32b_sft_posttrain.yaml` — full fine-tune, gfx950 (MI350X / MI355X).
- `configs/MI355X/qwen3_32b_lora_posttrain.yaml` — LoRA, gfx950.
- `requirements_primus.txt` — install paths (container / wheel / bare metal).
- `pip_constraints_primus_v26.5.txt`, `pip_constraints_primus.txt` — package pins per image release, applied by the launcher inside the training environment (see Setup).

## Setup

**Prerequisites:** ROCm drivers >= 7.0, Docker >= 24.0 with ROCm support, and an Instinct GPU.
Check with `rocm-smi && docker --version`.

Use the container. Image `rocm/primus:v26.10`, digest
`sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf` — a **17 GB
compressed pull** and several times that on disk, so check free space before pulling.
`rocm/primus:v26.5` (digest `sha256:3040bf42974d791dd42de2e36b3c919a00869a5754cfc57a06b96d004c55eed1`, 54.8 GB
on disk) still works for SFT; pass it with `--image`. The whole stack ships pre-built at
`/workspace/Primus`; the clone below is only for reading sources on the host.

```bash
export OUTPUT_DIR=/path/to/outputs     # training artifacts, mounted at /work
export HF_HOME=/path/to/hf_cache       # Hugging Face model cache

docker pull rocm/primus:v26.10

git clone --recurse-submodules https://github.com/AMD-AGI/Primus.git
cd Primus
git checkout release/v26.10
git submodule update --init --recursive
```

**Scope GPUs with `--device`, never with `-e HIP_VISIBLE_DEVICES`.** `primus-cli`
unconditionally overwrites `HIP_VISIBLE_DEVICES` with `seq -s, 0 $((GPUS_PER_NODE - 1))` in
`runner/helpers/envs/base_env.sh`, so an env-var scope is silently ignored and you train on
physical GPUs 0,1. Map the GPUs you want to their DRM nodes first:

```bash
for d in /sys/class/drm/renderD*; do echo "$d -> $(basename $(readlink -f $d/device))"; done
# e.g. physical GPU2 = 0000:a5:00.0 -> renderD144 + card17
#      physical GPU3 = 0000:dc:00.0 -> renderD152 + card25

docker run -d --name primus_mi355x \
  --device /dev/kfd \
  --device /dev/dri/renderD144 --device /dev/dri/card17 \
  --device /dev/dri/renderD152 --device /dev/dri/card25 \
  --group-add video --group-add render \
  --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --shm-size 64G \
  -e HF_HOME=/root/.cache/huggingface \
  -v $HF_HOME:/root/.cache/huggingface \
  -v $OUTPUT_DIR:/work \
  -v $OUTPUT_DIR/data_root:/data \
  rocm/primus:v26.10 sleep infinity

```

**Package pins.** Primus's install hook (`00_install_requirements.sh`) runs `pip install -U`
on `datasets` and `nvidia_resiliency_ext` at every launch, with no upper bound (`v26.10`
bounds `datasets`, but not `nvidia_resiliency_ext`). On `v26.5`
the current releases break `train posttrain`: `datasets` 5.x needs a `huggingface_hub` that
`transformers==4.57.6` forbids (`cannot import name 'BucketNotFoundError'`), and
`nvidia-resiliency-ext` 0.7.x dropped the module Megatron-Bridge imports
(`No module named 'nvidia_resiliency_ext.inprocess'`). A manual `pip install` of an older
version is undone by the next launch. `train_llm_primus.py` therefore passes a pins file
through `PIP_CONSTRAINT`, which the hook's own `pip` calls obey. The file follows the
`--image` tag in every mode, so pass `--image` for the image you are in even with
`--mode direct`:

| Image | Pins file | Pinned |
|---|---|---|
| `rocm/primus:v26.5` | `pip_constraints_primus_v26.5.txt` | `datasets`, `huggingface_hub`, `nvidia-resiliency-ext` |
| later releases (checked on `v26.10`) | `pip_constraints_primus.txt` | `nvidia-resiliency-ext` only; the hook bounds `datasets` itself, and the `v26.5` pins would break `transformers` 5 |

For a raw `primus-cli` run, export it yourself:

```bash
export PIP_CONSTRAINT=$PWD/pip_constraints_primus.txt        # v26.5: pip_constraints_primus_v26.5.txt
```

If a launch without the pins has already upgraded the packages, restore them once with
`pip install -c "$PIP_CONSTRAINT" datasets nvidia-resiliency-ext`, and delete any
half-written `megatron_checkpoints/<model>*` before retrying, since the conversion hook
treats an existing folder as done.

For all GPUs, pass the whole `/dev/dri` (`--device /dev/kfd --device /dev/dri`) and let
`GPUS_PER_NODE` line up with the rewrite. Confirm `torch.cuda.device_count()` inside the
container before launching.

`/data` must be a mounted, writable volume: the conversion hook writes the Megatron checkpoint
to `/data/megatron_checkpoints/<model>`.

**Pip wheel (launcher only; still trains inside the container):**

```bash
python -m venv primus-env && source primus-env/bin/activate
pip install "primus==26.5.0" --no-deps \
  --extra-index-url https://amd-agi.github.io/Primus/simple/

primus-cli deps sync --dir ~/.cache/Primus/third_party   # fetch pinned backend sources
```

`requirements_primus.txt` has all three paths, including bare metal.

MI325X uses the MI300X configs (both gfx942); MI350X uses the MI355X configs (both gfx950).
`--arch` maps this for you. Running the MI355X config on MI300X OOMs — the two differ in TP and
micro-batch size.

### Secrets

```bash
ln -sf ../../../dev.env dev.env        # HF_TOKEN; loaded by train_llm_primus.py
```

The launcher forwards it into the container as `--env HF_TOKEN=...`, which matters here because
the container does not inherit your host environment. In `--mode container` the launcher logs
the full command at INFO, token included — redact it in shared logs. Never commit a token.

You may also need `PRIMUS_WORKSPACE` set if your team's config templates reference it.

## Data

`data/OTel_LLM_sample_10.jsonl` — 10 rows of this repo's canonical chat JSONL:

```json
{"messages": [{"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

The stock `qwen.qwen3` recipe hard-codes `default_squad_config(...)` and takes no dataset
argument, so on its own Primus always fine-tunes on SQuAD. The configs in this folder select
`otel_recipes.chat_sft` instead. It calls the stock recipe named by `otel_base_recipe` /
`otel_base_flavor` for the model, optimizer, PEFT and checkpoint settings, then replaces the
dataset:

1. `train_llm_primus.py` shuffles `--data-path` and writes `training.jsonl` and
   `validation.jsonl` (`--val-fraction`, default 0.1) to `<--work-dir>/otel_dataset`. Every
   row needs at least one turn before a final assistant turn; a bad row stops the launcher
   with its line number.
2. Inside the training process the recipe renders each row with the model's chat template
   into a prompt (everything up to the generation prompt) and an answer (the last assistant
   turn), under `otel_dataset/rendered/<tokenizer>-seq<seq_length>/`. The loss covers the
   answer and the closing `<|im_end|>` only.
3. Rows longer than `seq_length` are dropped and counted in the log, not truncated.

Things to know:

- **Each split needs at least `global_batch_size` rows.** The batch sampler drops incomplete
  global batches. The recipe stops with an error when the training split is smaller, and
  turns validation off with a warning when the validation split is. The 10-row sample trains
  with the SFT configs (`global_batch_size: 8`); for LoRA pass `--global-batch-size 8`.
- **The Qwen3 answer starts with an empty `<think>` block,** because that is how its chat
  template renders an assistant turn. The tuned model therefore answers without reasoning.
  The training tokens are the same in both inference modes: with the default prompt the
  model writes the empty block itself, and with `enable_thinking=False` (what the GRPO judge
  and the torchtitan recipe in this repo use) the template puts it in the prompt. Neither
  mode has been tried on a tuned checkpoint yet. The recipe refuses a tokenizer whose
  template it cannot split into prompt + answer + EOS.
- **Evaluation wraps around.** With the `batch` dataloader Megatron-Bridge cycles the
  validation split, so `eval_iters` (32 in the stock recipe) larger than the split repeats
  rows instead of failing. This is from reading the code; confirm on the first GPU run.
- **`otel_recipes` must be importable in the training process.** The launcher bind-mounts
  this folder into the container at the same path and sets `PYTHONPATH`. For a raw
  `primus-cli` run, pass `--volume <this folder>:<this folder>` (a bare path makes Docker
  create an empty volume) and add it to `PYTHONPATH`.
- **`--mode slurm` is unverified, and multi-node needs a shared filesystem** for this folder
  and `--work-dir`. Ranks coordinate the rendering with `flock`, which is unreliable on NFS;
  render once with a single-node run first, and later runs reuse the files.
- **Rendering is single-threaded** and the other ranks wait for it. It runs once per
  tokenizer and `seq_length`, but budget for it on a large corpus.
- **`--work-dir` grows and its files are root-owned.** It holds the converted base checkpoint
  as well as the data, and the container writes as root. The default `primus_work/` is
  git-ignored.
- **Status:** run end to end on 8 MI325X (gfx942) with `rocm/primus:v26.5` and the 10-row
  sample, `--mode direct`, 20 iterations at global batch 8, both finishing with exit code 0
  and an iteration-20 checkpoint:

  | Model | Config | `--seq-length` | `lm loss`, iteration 1 to 20 | Peak allocation, rank 0 |
  |---|---|---|---|---|
  | Qwen3-32B | `configs/MI355X/qwen3_32b_sft_posttrain.yaml` | 4096 | 1.32 to 0.85 | 262 GB as logged |
  | Qwen3-0.6B | the same config with a 0.6B model preset | 4096 | 1.70 to 1.19 | 11 GB as logged |

  The same 8 rows are seen every step, so the loss shows that the loop learns, not model
  quality. The 32B run sits close to an MI325X's 256 GB; the config's own `seq_length: 8192`
  was not tried there. For 32B, download and conversion took about six minutes and `/data`
  held 125 GB afterwards. The data path was also checked on CPU for token-for-token agreement
  with the chat template.

  Repeated on the same hardware with `rocm/primus:v26.10`, the default image, and only the
  `nvidia-resiliency-ext` pin:

  | Run | Result |
  |---|---|
  | Qwen3-0.6B SFT, 20 iterations, `--seq-length 4096` | exit code 0, `lm loss` 1.70 to 1.19, as on `v26.5` |
  | Qwen3-32B SFT, MI355X config as shipped (`seq_length: 8192`) | the image converted the base checkpoint itself (62 GB) and trained 150 iterations at 2.3 s each with 96-97% of VRAM allocated; the run was then stopped by a full disk (see Output), so no exit code |
  | Qwen3-32B LoRA, MI355X config, 10 iterations, global batch 8, micro batch 1 | exit code 0, `lm loss` 1.32 to 1.13; fails on `v26.5` (see Notes) |

  The LoRA configs set `global_batch_size: 32`, more than the sample's 9 training rows, so
  with the sample pass `--global-batch-size 8 --micro-batch-size 1`. Not yet run: MI355X
  hardware, `--mode container`, the MI300X configs (tensor parallelism 2), a check of the
  LoRA trainable-parameter count, and a validation split large enough to be used.

Primus's `auto_filter_and_call()` silently drops keys the stock recipe does not accept
(`Retry 20: Removing invalid parameter '...'`) instead of failing. It drops
`recompute_granularity` / `recompute_method` / `recompute_num_layers` and nested keys such as
`checkpoint.finetune`. **Grep the log for `Removing invalid parameter '<your key>'` before
trusting any override.**

## Run

Print the assembled `primus-cli` command without launching anything:

```bash
python3 train_llm_primus.py --method sft --arch MI300X --dry-run
```

Run `primus-cli` inside the already-started container. Copy the model preset into the Primus
tree first — `modules.post_trainer.model:` is a **preset name** resolved against
`primus/configs/models/<framework>/`, not a path relative to your experiment YAML, so a fresh
container otherwise fails in about two seconds with
`FileNotFoundError: [Primus] Preset '<name>.yaml' not found for framework 'megatron_bridge'`:

```bash
docker exec primus_mi355x \
  cp /work/<your>/qwen3_600m.yaml /workspace/Primus/primus/configs/models/megatron_bridge/

docker exec -w /workspace/Primus \
  -e GPUS_PER_NODE=2 -e NNODES=1 -e NODE_RANK=0 \
  -e MASTER_ADDR=localhost -e MASTER_PORT=29740 \
  -e HF_HOME=/root/.cache/huggingface \
  primus_mi355x bash -lc \
  './runner/primus-cli direct --config /work/smoke/qwen3_600m_sft_smoke.yaml \
     -- train posttrain --config /work/smoke/qwen3_600m_sft_smoke.yaml'
```

**Set `GPUS_PER_NODE`** — it defaults to 8, and it also determines the `HIP_VISIBLE_DEVICES`
rewrite. Each rank logs `[Primus:Env] rank=N, world_size=<GPUS_PER_NODE>, ...`, the quickest
confirmation that the scoping took. Scaling 2 to 8 GPUs needs nothing else.

Through the launcher:

```bash
nohup python3 train_llm_primus.py \
  --method lora --arch MI355X \
  --mode container --image rocm/primus:v26.10 \
  --data-path /path/to/train.jsonl \
  --train-iters 500 --global-batch-size 32 --micro-batch-size 4 \
  --seq-length 8192 --finetune-lr 1e-4 \
  > train_llm_primus.log 2>&1 &

tail -f train_llm_primus.log
```

Equivalent raw CLI:

```bash
./runner/primus-cli direct -- train posttrain \
  --config ./examples/megatron_bridge/configs/MI355X/qwen3_32b_lora_posttrain.yaml
```

Per-iteration lines land in the **last rank's** `debug.log`, not on stdout (see Output):

```
iteration        1/     600 | consumed samples:    8 | lm loss: 9.745878E+00 | grad norm: 458.126 | number of nan iterations:   0 |
iteration      600/     600 | consumed samples: 4800 | lm loss: 8.565324E-01 | grad norm: 123.243 | number of nan iterations:   0 |
validation loss at iteration 600 on validation set | lm loss value: 3.841884E-01 | lm loss PPL: 1.468422E+00 |
```

A LoRA run must report a far smaller trainable-parameter count than SFT; the full count means
`peft: lora` did not take effect.

## Arguments

| Arg | Default | Meaning |
|---|---|---|
| `--config` | `None` | Explicit Primus YAML path; overrides `--method`/`--arch` selection |
| `--method` | `sft` | `sft` (full fine-tune) or `lora` (adapters only) |
| `--arch` | `MI300X` | `MI300X` / `MI325X` / `MI350X` / `MI355X` — selects the tuned reference config |
| `--mode` | `container` | `container`, `direct` (bare metal or already inside a container), or `slurm` |
| `--image` | `rocm/primus:v26.10` | ROCm training image for container mode; in every mode its tag selects the package pins |
| `--cli` | `./primus-cli` | Path to `primus-cli`; a repo clone usually exposes `./runner/primus-cli` |
| `--data-path` | `data/OTel_LLM_sample_10.jsonl` | Chat JSONL to train on (see Data) |
| `--work-dir` | `primus_work` | Host folder for the prepared dataset; mounted at `/data` in container mode, so the converted base checkpoint lands here too |
| `--val-fraction` | `0.1` | Share of rows held out for validation, from `0` (no validation) to below `1` |
| `--split-seed` | `5678` | Seed of the train/validation shuffle |
| `--train-iters` | `None` | Override `train_iters` in the YAML |
| `--global-batch-size` | `None` | Override `global_batch_size` |
| `--micro-batch-size` | `None` | Override `micro_batch_size` |
| `--seq-length` | `None` | Override `seq_length` |
| `--finetune-lr` | `None` | Override `finetune_lr` |
| `--log-file` | `None` | Write the training log here; required in container mode (see Output) |
| `--extra` | `[]` | Everything after this is forwarded verbatim to `primus-cli` |
| `--dry-run` | off | Print the command and exit |

Key config fields (in the YAML, under `modules.post_trainer.overrides`):

| Field | Meaning |
|---|---|
| `peft` | `"none"` for SFT, `lora` for LoRA |
| `finetune_lr`, `min_lr`, `lr_warmup_iters`, `lr_decay_iters` | LR schedule |
| `precision_config` | Typically `bf16_mixed` |
| `tensor_model_parallel_size`, `pipeline_model_parallel_size`, `context_parallel_size`, `sequence_parallel` | Parallelism |
| `recompute_granularity`, `recompute_method`, `recompute_num_layers` | Activation recompute |
| `train_iters`, `global_batch_size`, `micro_batch_size`, `seq_length` | Batching and sequence length |

LoRA wants a much higher LR than SFT (`1e-4`-`5e-4` versus `5e-6`-`1e-5`). The reference
configs already encode this — do not copy an SFT LR into a LoRA run.

## Output

Checkpoints and logs go to the `workspace` configured in the trainer YAML. The reference
configs use `${PRIMUS_WORKSPACE:./output}`, which is relative to the folder you launch from.
**Set `PRIMUS_WORKSPACE` to a volume with room.** The recipe saves every 50 iterations and
keeps every checkpoint (`checkpoint.save_interval: 50`, `most_recent_k: -1`), and a full
fine-tune checkpoint carries optimizer state: the 500-iteration Qwen3-32B SFT config wrote
about 1.8 TiB before it finished. Launched from a folder on the container's own filesystem,
that fills the host disk; on Kubernetes the pod is evicted.

In container
mode pass `--log-file` so the log lands on a mounted volume; otherwise it is written inside the
container (`site-packages/primus/logs` by default) and lost when the container exits.

Per-iteration loss lines are **not** on stdout and **not** in `rank-0/info.log`. Primus routes
Megatron's `training_log` through `print_rank_last`, so they land in the last rank's
`debug.log`:

```bash
tail -f output/local/local/<exp_name>/logs/post_trainer/rank-1/debug.log
# full form: <workspace>/<work_group>/<user_name>/<exp_name>/logs/post_trainer/rank-<N-1>/debug.log
```

Mount data and output directories explicitly:

```bash
primus-cli container --image rocm/primus:v26.10 \
  --env HF_TOKEN="hf_xxx" \
  --volume /path/to/your/data:/data \
  -- --log_file /data/run.log \
  -- train posttrain --config /data/your/config.yaml
```

Monitoring integrates with MLflow and TraceLens if configured in the experiment YAML.

## Notes

- **LoRA needs `rocm/primus:v26.10`.** On `v26.5` it builds the adapters and then fails to
  load the base checkpoint (`KeyError: "...adapter.linear_in.weight from model not in state
  dict"`); `v26.10` patches the load to tolerate the missing adapter keys. On `v26.5` use
  `--method sft`.
- **Keep TP and PP at 1** (so DP = `GPUS_PER_NODE`). This was seen on `v26.5` and has not been
  retried on `v26.10`. `01_convert_checkpoints.sh` passes no
  parallelism arguments, so the base checkpoint is always TP1/PP1 and any other layout dies at
  checkpoint load. To use TP/PP, produce the base checkpoint yourself at the target
  parallelism, or save it with `checkpoint_config.fully_parallel_save=True`.
- **Never set `CUDA_VISIBLE_DEVICES` alongside `HIP_VISIBLE_DEVICES`** in this container — it
  is an immediate abort (`Conflicting visibility of agent-N ... core dumped`), not a warning.
- When writing a new config, `workspace` is a **required** top-level key
  (`workspace: ${PRIMUS_WORKSPACE:./output}`), and `sequence_parallel: true` with
  `tensor_model_parallel_size: 1` is fatal (`Cannot use sequence parallelism without tensor
  parallelism`). Upstream reference configs set `sequence_parallel: false` even where TP > 1.
- **OOM playbook:** `micro_batch_size` then `seq_length` are the only working knobs on this
  image — raising TP/PP and the `recompute_*` keys are both unavailable for the reasons above.
- `rocm-smi --showpids`' `GPU(s)` column is not the physical index; use
  `rocm-smi --showmeminfo vram` per index to attribute usage.
- **Pre-seed the Hub cache from the host.** Blob downloads can hang mid-transfer inside the
  container, leaving `.incomplete` files. Download on the host and mount the cache. The
  container runs as root, so watch for root-owned files that block host-side writes afterwards.
- **The launcher pip-installs at runtime.** `00_install_requirements.sh` installs
  Megatron-Bridge deps on every run, so the container needs network egress.
