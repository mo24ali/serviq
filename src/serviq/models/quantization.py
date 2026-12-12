"""BitsAndBytes helpers for loading and preparing QLoRA models."""

import os
from typing import Any

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from serviq.utils.config import load_config

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_compute_dtype(preferred: str = "bfloat16") -> tuple[str, torch.dtype]:
    """Use bf16 only when the installed GPU supports it; otherwise use fp16."""
    if preferred not in _DTYPES:
        raise ValueError(f"Unsupported quantization compute dtype: {preferred}")
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit BitsAndBytes model loading requires CUDA.")
    if preferred == "bfloat16" and not torch.cuda.is_bf16_supported():
        preferred = "float16"
    return preferred, _DTYPES[preferred]


def create_quantization_config(config: dict[str, Any] | None = None):
    """Build a Transformers BitsAndBytesConfig from qlora_config.yaml."""
    settings = config or load_config("qlora_config")
    dtype_name, dtype = resolve_compute_dtype(settings["bnb_4bit_compute_dtype"])
    quantization = BitsAndBytesConfig(
        load_in_4bit=settings["load_in_4bit"],
        bnb_4bit_quant_type=settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=dtype,
    )
    return quantization, dtype_name


def get_gpu_memory(reset_peak: bool = False) -> dict[str, Any] | None:
    """Return current and peak CUDA memory measurements in GiB."""
    if not torch.cuda.is_available():
        return None
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    }


def _training_device_map(config: dict[str, Any]):
    """Put this process's model on its local GPU to avoid meta/offloaded weights."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA device(s) are visible")
    # For a single-process trainer, even if multiple GPUs are visible, keep all
    # layers on the process GPU; automatic layer sharding can create meta/offload
    # parameters that cannot participate in gradient computation.
    return {"": local_rank}


def load_quantized_model(
    config: dict[str, Any] | None = None,
    *,
    model_name: str | None = None,
    training: bool = True,
):
    """Load a Qwen base model in 4-bit NF4 and prepare it for QLoRA training.

    Returns ``(model, details)``. Details include effective precision, memory
    snapshots, and a positive 4-bit load check for experiment reporting.
    """
    settings = config or load_config("qlora_config")
    quantization, dtype_name = create_quantization_config(settings)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        before = get_gpu_memory(reset_peak=True)
    else:
        before = None
    model = AutoModelForCausalLM.from_pretrained(
        model_name or settings["model_name"],
        quantization_config=quantization,
        torch_dtype=_DTYPES[dtype_name],
        device_map=_training_device_map(settings) if training else "auto",
    )
    model.config.use_cache = not training
    if training and settings["prepare_model_for_kbit_training"]:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=settings["gradient_checkpointing"],
        )
    is_4bit = bool(getattr(model, "is_loaded_in_4bit", False)) or any(
        "Params4bit" in type(parameter).__name__
        for parameter in model.parameters()
    )
    if not is_4bit:
        raise RuntimeError("Model did not load with 4-bit BitsAndBytes weights.")
    details = {
        "model_name": model_name or settings["model_name"],
        "load_in_4bit": True,
        "quant_type": settings["bnb_4bit_quant_type"],
        "double_quant": settings["bnb_4bit_use_double_quant"],
        "compute_dtype": dtype_name,
        "bitsandbytes_version": _package_version("bitsandbytes"),
        "transformers_version": _package_version("transformers"),
        "memory_before": before,
        "memory_after_load": get_gpu_memory() if torch.cuda.is_available() else None,
        "gpu_model": torch.cuda.get_device_name(torch.cuda.current_device()),
        "total_gpu_memory_gb": round(
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1024**3,
            3,
        ),
        "is_4bit": is_4bit,
    }
    return model, details


def _package_version(package: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"
