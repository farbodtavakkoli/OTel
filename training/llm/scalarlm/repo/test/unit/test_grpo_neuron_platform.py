"""Unit tests for GRPO_PLATFORM=neuron launcher support."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parents[3]
if not (HERE / "utils.py").is_file():
    pytest.skip("outer GRPO launcher is not shipped in the server image", allow_module_level=True)


@pytest.fixture
def modules(monkeypatch):
    def load(name, filename):
        spec = importlib.util.spec_from_file_location(name, HERE / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    utils = load("scalarlm_outer_utils_neuron_test", "utils.py")
    monkeypatch.setitem(sys.modules, "utils", utils)
    driver = load("scalarlm_outer_grpo_neuron_test", "train_llm_grpo_scalarlm.py")
    return utils, driver


def _server_command(utils, nodes=("0", "1"), **overrides):
    kwargs = dict(
        name="scalarlm-grpo",
        image="farbodatdocker/scalarlm:trainium2-v1.0",
        model_name="Muse-Glimmer-30B",
        model_dir="/tmp/models/Muse-Glimmer-30B",
        mount="/models/Muse-Glimmer-30B",
        hf_cache="/tmp/hf-cache",
        jobs_dir="/tmp/jobs",
        render_nodes=list(nodes),
        max_gpus=16,
        train_rocr=None,
        gpu_mem_util=0.85,
        vllm_args="--max-model-len=2048",
        tensor_parallel_size=16,
    )
    kwargs.update(overrides)
    return utils.server_command(**kwargs)


def test_neuron_server_command_uses_neuron_devices_and_image_entrypoint(modules):
    utils, _ = modules
    utils.PLATFORM = "neuron"
    cmd = _server_command(utils, nodes=("0", "neuron1", "/dev/neuron2"))
    assert "--device=/dev/neuron0" in cmd
    assert "--device=/dev/neuron1" in cmd
    assert "--device=/dev/neuron2" in cmd
    assert "--gpus" not in cmd
    assert "--device=/dev/kfd" not in cmd
    assert "--group-add" not in cmd
    assert "SCALARLM_TENSOR_PARALLEL_SIZE=16" in cmd
    assert "GRPO_PLATFORM=neuron" in cmd
    assert "SCALARLM_ENABLE_LORA=true" in cmd
    assert "NEURON_SKIP_EFA_AFFINITY=1" in cmd
    assert "NEURON_LOGICAL_NC_CONFIG=2" in cmd
    assert "VLLM_USE_V2_MODEL_RUNNER=0" in cmd
    assert "SCALARLM_VLLM_ARGS=--max-model-len=2048 --no-async-scheduling" in cmd
    assert "SCALARLM_LOOP_TRAIN_ROCR_DEVICES=None" not in cmd
    assert all("train_job_entrypoint_gpu_pinned.sh" not in arg for arg in cmd)
    assert cmd[-1] == "farbodatdocker/scalarlm:trainium2-v1.0"


def test_neuron_completion_request_omits_per_request_seed_for_sampling(modules, monkeypatch):
    utils, _ = modules
    utils.PLATFORM = "neuron"
    bodies = []

    def fake_http_json(url, payload=None, **kwargs):
        bodies.append(payload)
        return {
            "choices": [{
                "text": "x", "finish_reason": "stop",
                "prompt_token_ids": [1], "token_ids": [2],
                "logprobs": {"token_logprobs": [-0.1]},
            }],
            "usage": {"completion_tokens": 1},
        }

    monkeypatch.setattr(utils, "http_json", fake_http_json)
    utils.completion_request("http://x", "m", "p", 4, 7, False, temperature=1.0)
    utils.completion_request("http://x", "m", "p", 4, 7, False, temperature=0.0)
    utils.completion_request("http://x", "m", "p", 4, 7, True, temperature=1.0)
    utils.PLATFORM = "cuda"
    utils.completion_request("http://x", "m", "p", 4, 7, False, temperature=1.0)
    utils.completion_request("http://x", "m", "p", 4, 7, True, temperature=1.0)
    assert "seed" not in bodies[0]
    assert bodies[1]["seed"] == 7
    assert "seed" not in bodies[2]
    assert bodies[2]["logprobs"] == 1
    assert bodies[2]["return_token_ids"] is True
    assert bodies[3]["seed"] == 7
    assert bodies[4]["logprobs"] == 0
    assert bodies[4]["return_token_ids"] is True


def test_ensure_servable_adapter_exports_peft_files_once(modules, monkeypatch, tmp_path):
    import argparse

    utils, _ = modules
    args = argparse.Namespace(adapter_type="lora", jobs_dir=str(tmp_path), image="img")
    calls = []

    def fake_run_in_image(image, script_args, mounts, **kwargs):
        calls.append((image, script_args, mounts))
        return 0

    monkeypatch.setattr(utils, "run_in_image", fake_run_in_image)
    assert utils.ensure_servable_adapter(args, "missing") == 0.0
    job = tmp_path / "job1"
    job.mkdir()
    assert utils.ensure_servable_adapter(args, "job1") >= 0.0
    assert len(calls) == 1
    assert calls[0][1][:3] == ["export", "--job-dir", "/jobs/job1"]
    (job / "adapter_config.json").write_text("{}")
    (job / "adapter_model.safetensors").write_bytes(b"")
    assert utils.ensure_servable_adapter(args, "job1") == 0.0
    assert len(calls) == 1


def test_neuron_run_in_image_uses_training_venv_and_disables_backend_autoload(modules, monkeypatch, tmp_path):
    utils, _ = modules
    utils.PLATFORM = "neuron"
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(utils.subprocess, "run", fake_run)
    rc = utils.run_in_image("img", ["export"], [(str(tmp_path), "/jobs", "rw")])
    assert rc == 0
    cmd = calls[0]
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD=0" in cmd
    assert cmd[cmd.index("--entrypoint") + 1] == "/opt/venv/bin/python"


def test_neuron_device_normalization_rejects_gpu_paths(modules):
    utils, _ = modules
    utils.PLATFORM = "neuron"
    with pytest.raises(ValueError, match="invalid Neuron device"):
        utils._gpu_args(["/dev/dri/renderD128"])


def test_existing_platform_args_are_unchanged(modules):
    utils, _ = modules
    utils.PLATFORM = "cuda"
    assert utils._gpu_args(["0", "/dev/dri/renderD1"]) == ["--gpus", '"device=0,1"']
    utils.PLATFORM = "rocm"
    assert utils._gpu_args(["/dev/dri/renderD128"]) == [
        "--device=/dev/kfd",
        "--device=/dev/dri/renderD128",
        "--group-add",
        "video",
    ]


def test_neuron_dry_run_prints_neuron_device_command(modules, monkeypatch, tmp_path, capsys):
    utils, driver = modules
    monkeypatch.setattr(utils, "PLATFORM", "neuron")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": ["ExampleForCausalLM"]}))
    data = tmp_path / "data.jsonl"
    data.write_text("")
    monkeypatch.setattr(sys, "argv", [
        "train_llm_grpo_scalarlm.py",
        "--model", str(model),
        "--data", str(data),
        "--output-dir", str(tmp_path / "out"),
        "--dry-run",
        "--start-server",
        "--render-nodes", "0", "1",
        "--max-gpus", "16",
        "--tensor-parallel-size", "16",
    ])
    driver.main()
    output = json.loads(capsys.readouterr().out)
    cmd = output["server_command"]
    assert "--device=/dev/neuron0" in cmd
    assert "--device=/dev/neuron1" in cmd
    assert "--device=/dev/kfd" not in cmd
    assert "SCALARLM_TENSOR_PARALLEL_SIZE=16" in cmd
    assert "SCALARLM_ENABLE_LORA=true" in cmd
    assert "train_job_entrypoint_gpu_pinned.sh" not in cmd
