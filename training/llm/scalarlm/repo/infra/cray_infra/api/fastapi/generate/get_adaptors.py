import logging
import os

import yaml

from cray_infra.api.fastapi.routers.request_types.get_adaptors_response import (
    GetAdaptorsResponse,
)

from cray_infra.training.vllm_model_manager import get_vllm_model_manager
from cray_infra.util.get_config import get_config

logger = logging.getLogger(__name__)

_PEFT_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def _job_adapter_type(job_dir: str) -> str:
    try:
        with open(os.path.join(job_dir, "config.yaml"), "r") as f:
            job_config = yaml.safe_load(f) or {}
    except (FileNotFoundError, yaml.YAMLError):
        return "tokenformer"
    return job_config.get("adapter_type", "tokenformer")


def _adapter_ready(job_dir: str) -> bool:
    """Return whether the job directory has all files the serving engine needs.

    ScalarLM's default tokenformer adapters (and the GPU fork's LoRA checkpoints)
    are loaded from the job's ``.pt`` checkpoint, which registration already
    requires. On Neuron, vLLM uses the standard PEFT LoRA loader, which needs the
    exported ``adapter_config.json`` and adapter weights; wait for the PEFT export
    to finish instead of calling ``add_lora`` on a half-exported directory.
    """
    if os.environ.get("VLLM_TARGET_DEVICE") != "neuron":
        return True
    if _job_adapter_type(job_dir) != "lora":
        return True
    if not os.path.isfile(os.path.join(job_dir, "adapter_config.json")):
        return False
    return any(
        os.path.isfile(os.path.join(job_dir, name)) for name in _PEFT_WEIGHT_FILES
    )


async def get_adaptors(request):
    already_loaded_adaptor_count = request.loaded_adaptor_count

    vllm_model_manager = get_vllm_model_manager()
    base_path = get_config()["training_job_directory"]

    registered_models = list(vllm_model_manager.get_registered_models())

    # Drop pending registrations whose job directory disappeared so a deleted
    # job can never block later adapters from being delivered.
    for model in registered_models[already_loaded_adaptor_count:]:
        if not os.path.isdir(os.path.join(base_path, model)):
            vllm_model_manager.unregister_model(model)
            logger.warning(f"Unregistered missing adaptor job {model}")
    registered_models = list(vllm_model_manager.get_registered_models())

    # Only hand over a contiguous prefix of adapters that are ready to load.
    pending = registered_models[already_loaded_adaptor_count:]
    new_adaptors = []
    for model in pending:
        if not _adapter_ready(os.path.join(base_path, model)):
            break
        new_adaptors.append(model)

    logger.info(
        f"Returning {len(new_adaptors)} new adaptors, "
        f"already loaded adaptor count: {already_loaded_adaptor_count}"
    )

    return GetAdaptorsResponse(new_adaptors=new_adaptors)
