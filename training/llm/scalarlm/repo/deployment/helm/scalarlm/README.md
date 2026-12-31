# ScalarLM Helm chart

One parameterized chart for every ScalarLM deployment. Per-model overrides
live under [`values/`](./values/), per-accelerator overrides under
[`values/hardware/`](./values/hardware/).

## Quick start

```bash
helm install gemma4 ./deployment/helm/scalarlm \
  -n scalarlm --create-namespace \
  -f ./deployment/helm/scalarlm/values/gemma4-31b.yaml \
  --set cloudflared.tunnelToken=$CF_TOKEN
```

After the rollout, verify health:

```bash
helm test gemma4 -n scalarlm
```

The test hook curls `/v1/health` and fails the install unless
`{"all":"up"}` comes back.

## GPU vendor

The templates carry no vendor-specific names. Pick the hardware file for the
cluster and pass it **after** the model file, so its image wins over the model
file's tag:

| Accelerator | Hardware file | Device plugin resource |
|---|---|---|
| AMD Instinct MI355X (ROCm) | [`values/hardware/amd-mi355x.yaml`](./values/hardware/amd-mi355x.yaml) | `amd.com/gpu` |
| NVIDIA (CUDA) | [`values/hardware/nvidia.yaml`](./values/hardware/nvidia.yaml) | `nvidia.com/gpu` |

```bash
# AMD Instinct MI355X
helm install qwen3 ./deployment/helm/scalarlm -n scalarlm --create-namespace \
  -f ./deployment/helm/scalarlm/values/qwen3-32b.yaml \
  -f ./deployment/helm/scalarlm/values/hardware/amd-mi355x.yaml \
  --set megatron.gpus=8 \
  --set cloudflared.tunnelToken=$CF_TOKEN

# NVIDIA
helm install qwen3 ./deployment/helm/scalarlm -n scalarlm --create-namespace \
  -f ./deployment/helm/scalarlm/values/qwen3-32b.yaml \
  -f ./deployment/helm/scalarlm/values/hardware/nvidia.yaml \
  --set megatron.gpus=8 \
  --set cloudflared.tunnelToken=$CF_TOKEN
```

The model files enable the Cloudflare tunnel, so the install fails without a
token; pass `--set cloudflared.enabled=false` to go without the tunnel.

GPU counts are `api.gpus`, `vllm.gpus` and `megatron.gpus`, requested as
`gpu.resourceName`. Without a hardware file the chart requests
`nvidia.com/gpu`, as before, and `values/hardware/nvidia.yaml` only restates
those defaults. A `nvidia.com/gpu` or `amd.com/gpu` key under
`resources.limits` that differs from `gpu.resourceName` fails the render.

`megatron.gpus` above 1 is also written to the cray config as
`max_gpus_per_node`, whose default of 1 caps each training job to a single
GPU. `extraConfig.max_gpus_per_node` overrides it.

The model files were written for specific NVIDIA clusters and a hardware file
does not undo that. Check these before using one elsewhere:

- `megatron.extraResources` requests `rdma/hca: 1` in `qwen3-14b.yaml` and
  `qwen3-32b.yaml`. Pods stay pending on a cluster without that resource;
  drop it with `--set megatron.extraResources.rdma/hca=null`.
- `storage.*.storageClass` is `longhorn`.
- `vllm.extraArgs` have not been checked on ROCm.
- `api.extraEnv.NVIDIA_VISIBLE_DEVICES` is ignored on AMD.

## What you configure

| Knob                            | Values                                 |
|---------------------------------|----------------------------------------|
| `model`                         | HF model ID                            |
| `gpu.resourceName`              | `nvidia.com/gpu` \| `amd.com/gpu`      |
| `gpu.seccompProfile`            | seccomp profile of the vllm and megatron pods (`Unconfined` for ROCm) |
| `gpu.capabilities`              | capabilities added to the vllm and megatron containers |
| `api.gpus` / `vllm.gpus` / `megatron.gpus` | GPUs per pod              |
| `replicaCounts.inference`       | vLLM replicas (set 0 to disable)       |
| `replicaCounts.training`        | Megatron StatefulSet replicas          |
| `storage.cache.kind`            | `pvc` \| `hostPath` \| `emptyDir`      |
| `storage.jobs.size` / `storageClass` | training job outputs            |
| `vllm.extraArgs`                | passthrough to `SCALARLM_VLLM_ARGS`    |
| `vllm.extraEnv` / `megatron.extraEnv` / `api.extraEnv` | extra env    |
| `megatron.hostIPC`              | required by some NCCL / RDMA setups    |
| `megatron.dshm.kind` / `vllm.dshm.kind` | `disabled` \| `emptyDir` \| `hostPath` |
| `megatron.extraResources`       | e.g. `rdma/hca: 1`                     |
| `megatron.extraCapabilities`    | add to `securityContext.capabilities`  |
| `api.hostPort`                  | expose api + ui on node hostPort       |
| `cloudflared.enabled` + `tunnelToken` | optional tunnel (token in Secret) |
| `*.nodeAffinityHostnames`       | preferred node hostnames               |
| `extraConfig`                   | merged into every cray-config.yaml     |

See [`values.yaml`](./values.yaml) for the annotated defaults.

## Health and deployment checks

Every workload ships with:

- **startupProbe** — generous failure threshold so first-time model pulls
  don't kill the pod. Tune via `*.probes.startup.periodSeconds` and
  `failureThreshold`.
- **readinessProbe** — gates the Service; removed from the endpoints
  during model reloads.
- **livenessProbe** — restarts a hung pod.

| Service  | Probe                             |
|----------|-----------------------------------|
| api      | HTTP `GET /v1/health` on 8000     |
| vllm     | HTTP `GET /health` on 8001        |
| megatron | TCP on slurmd port 6818           |

Plus a [`helm test`](./templates/tests/health.yaml) hook that asserts
`/v1/health` reports `"all":"up"`.

## Secrets

The Cloudflare tunnel token is written to a Kubernetes Secret and read by
`cloudflared` via a `valueFrom.secretKeyRef`. It's **not** passed as a
CLI arg (where it would show up in `ps` and `kubectl describe`) and
**not** baked into the chart.

For GitOps workflows, pre-create a Secret with key `tunnelToken` and set
`cloudflared.existingSecret: <name>`.

## Adding a new model

Copy one of the existing files in `values/`, edit, and `helm install`:

```bash
cp values/qwen3-14b.yaml values/my-model.yaml
# edit model:, image.tag, resource knobs
helm install my-model . -f values/my-model.yaml \
  -f values/hardware/<accelerator>.yaml \
  --set cloudflared.tunnelToken=$CF_TOKEN
```
