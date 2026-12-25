from unittest.mock import patch

import pytest

from cray_infra.api.fastapi.generate.get_adaptors import get_adaptors
from cray_infra.api.fastapi.routers.request_types.get_adaptors_request import (
    GetAdaptorsRequest,
)


class _FakeManager:
    def __init__(self, models):
        self._models = list(models)
        self.unregistered = []

    def get_registered_models(self):
        return list(self._models)

    def unregister_model(self, model):
        self.unregistered.append(model)
        self._models.remove(model)


def _write_adapter_files(job_dir, *, config=True, weights=True):
    job_dir.mkdir(parents=True, exist_ok=True)
    if config:
        (job_dir / "adapter_config.json").write_text("{}")
    if weights:
        (job_dir / "adapter_model.safetensors").write_bytes(b"")


def _write_job(job_dir, adapter_type):
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "config.yaml").write_text(f"adapter_type: {adapter_type}\n")


async def _get(manager, loaded=0):
    with patch(
        "cray_infra.api.fastapi.generate.get_adaptors.get_vllm_model_manager",
        return_value=manager,
    ):
        return await get_adaptors(GetAdaptorsRequest(loaded_adaptor_count=loaded))


@pytest.mark.asyncio
async def test_get_adaptors_prunes_missing_pending_registration(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SCALARLM_TRAINING_JOB_DIRECTORY", str(tmp_path))
    _write_job(tmp_path / "job1", "tokenformer")
    _write_adapter_files(tmp_path / "job1", config=False, weights=False)

    manager = _FakeManager(["missing", "job1"])
    response = await _get(manager)

    assert response.new_adaptors == ["job1"]
    assert manager.unregistered == ["missing"]


@pytest.mark.asyncio
async def test_get_adaptors_keeps_checkpoint_adapter_flow_outside_neuron(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SCALARLM_TRAINING_JOB_DIRECTORY", str(tmp_path))
    monkeypatch.delenv("VLLM_TARGET_DEVICE", raising=False)
    _write_job(tmp_path / "job1", "lora")
    (tmp_path / "job1" / "checkpoint_0.pt").write_bytes(b"")

    response = await _get(_FakeManager(["job1"]))

    assert response.new_adaptors == ["job1"]


@pytest.mark.asyncio
async def test_get_adaptors_waits_for_peft_export_on_neuron(tmp_path, monkeypatch):
    monkeypatch.setenv("SCALARLM_TRAINING_JOB_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "neuron")
    job_dir = tmp_path / "job1"
    _write_job(job_dir, "lora")
    (job_dir / "checkpoint_0.pt").write_bytes(b"")

    manager = _FakeManager(["job1"])
    assert (await _get(manager)).new_adaptors == []

    _write_adapter_files(job_dir, weights=False)
    assert (await _get(manager)).new_adaptors == []

    (job_dir / "adapter_model.bin").write_bytes(b"")
    assert (await _get(manager)).new_adaptors == ["job1"]


@pytest.mark.asyncio
async def test_get_adaptors_returns_ready_prefix_on_neuron(tmp_path, monkeypatch):
    monkeypatch.setenv("SCALARLM_TRAINING_JOB_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "neuron")
    _write_job(tmp_path / "ready1", "lora")
    _write_adapter_files(tmp_path / "ready1")
    job_dir = tmp_path / "pending"
    _write_job(job_dir, "lora")
    (job_dir / "checkpoint_0.pt").write_bytes(b"")

    manager = _FakeManager(["ready1", "pending"])
    assert (await _get(manager)).new_adaptors == ["ready1"]

    assert (await _get(manager, loaded=1)).new_adaptors == []

    _write_adapter_files(job_dir)
    assert (await _get(manager)).new_adaptors == ["ready1", "pending"]
    assert (await _get(manager, loaded=1)).new_adaptors == ["pending"]
    assert (await _get(manager, loaded=2)).new_adaptors == []
