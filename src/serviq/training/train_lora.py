"""Shared, opt-in LoRA and QLoRA supervised fine-tuning workflow."""

import inspect
import platform
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from serviq.models.load_tokenizer import load_tokenizer
from serviq.models.lora import configure_lora, load_lora_config
from serviq.models.quantization import get_gpu_memory, load_quantized_model
from serviq.training.callbacks import TrainingMonitorCallback
from serviq.training.save_adapter import save_adapter, write_json
from serviq.utils.config import PROJECT_ROOT, load_config
from serviq.utils.seed import set_seed

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATASET_PATH = PROJECT_ROOT / "data/processed/bitext_tokenized"


def prepare_prompt_completion(dataset):
    """Convert message lists to TRL prompt/completion rows for completion loss."""
    if "messages" not in dataset.column_names:
        if {"prompt", "completion"}.issubset(dataset.column_names):
            return dataset
        raise ValueError("Dataset must include messages or prompt/completion columns")

    def convert(row):
        messages = row["messages"]
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("Each conversation must end with an assistant response")
        if messages[-2].get("role") != "user":
            raise ValueError("Each completion must follow a user message")
        return {"prompt": messages[:-1], "completion": messages[-1:]}

    return dataset.map(convert, remove_columns=dataset.column_names)


def load_training_datasets(dataset_path: str | Path = DATASET_PATH):
    """Load only the train and validation splits; test is never returned."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {path}")
    datasets = load_from_disk(str(path))
    missing = {"train", "validation"} - set(datasets)
    if missing:
        raise ValueError(f"Prepared dataset is missing splits: {sorted(missing)}")
    return {
        split: prepare_prompt_completion(datasets[split])
        for split in ("train", "validation")
    }


def _package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _gpu_details():
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA/QLoRA training requires a CUDA GPU")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "gpu_model": properties.name,
        "total_gpu_memory_gb": round(properties.total_memory / 1024**3, 3),
    }


def _training_arguments(config, output_dir, quantized=False):
    """Create SFTConfig using only arguments supported by the installed TRL."""
    values = dict(config)
    values["output_dir"] = str(output_dir)
    values["completion_only_loss"] = True
    values["gradient_checkpointing"] = bool(config["gradient_checkpointing"])
    cuda_available = torch.cuda.is_available()
    bf16_supported = cuda_available and torch.cuda.is_bf16_supported()
    values["fp16"] = cuda_available and not bf16_supported
    values["bf16"] = bf16_supported
    values["use_cpu"] = not torch.cuda.is_available()
    values["use_cache"] = False
    values["logging_nan_inf_filter"] = False
    if quantized:
        # The 4-bit base is already precision-selected by BitsAndBytes.
        values["fp16"] = False
        values["bf16"] = False
    supported = set(inspect.signature(SFTConfig).parameters)
    values = {key: value for key, value in values.items() if key in supported}
    return SFTConfig(**values)


def train_adapter(
    mode: str = "lora",
    *,
    dataset_path: str | Path = DATASET_PATH,
    training_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_steps: int | None = None,
):
    """Run a LoRA or QLoRA training job; call explicitly to start training.

    ``max_steps`` is intended for short smoke tests. No training starts merely
    by importing this module.
    """
    if mode not in {"lora", "qlora"}:
        raise ValueError("mode must be 'lora' or 'qlora'")
    gpu = _gpu_details()
    training = load_config("training_config", config_dir=Path(training_config_path).parent) if training_config_path else load_config("training_config")
    lora = load_lora_config()
    qlora = load_config("qlora_config") if mode == "qlora" else None
    base_config = load_config("model_config")
    model_name = lora["model_name"]
    if model_name != base_config["model_id"]:
        raise ValueError("LoRA and model configs must identify the same base model")

    destination = Path(output_dir or (
        PROJECT_ROOT / ("artifacts/lora_full" if mode == "lora" else "artifacts/qlora")
    ))
    destination.mkdir(parents=True, exist_ok=True)
    set_seed(training["seed"])
    datasets = load_training_datasets(dataset_path)
    tokenizer = load_tokenizer(base_config)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    quantization_report = None
    if mode == "qlora":
        model, quantization_report = load_quantized_model(qlora, model_name=model_name)
        write_json(PROJECT_ROOT / "reports/qlora/quantization_report.json", quantization_report)
    else:
        # Training needs a concrete GPU placement; auto placement can offload
        # trainable layers to meta/CPU devices and break autograd.
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            device_map={"": torch.cuda.current_device()},
            trust_remote_code=base_config["trust_remote_code"],
        )
        model.config.use_cache = False

    meta_parameters = [name for name, parameter in model.named_parameters() if parameter.is_meta]
    if meta_parameters:
        raise RuntimeError(
            "Training model contains meta-device parameters; refusing to start "
            f"backpropagation. Examples: {meta_parameters[:5]}"
        )
    if hasattr(model, "peft_config") and model.peft_config:
        raise RuntimeError("Base model already has PEFT adapters; refusing to initialize LoRA twice")
    adapter_config = qlora if mode == "qlora" else lora
    model, adapter_stats = configure_lora(model, adapter_config)
    model.config.use_cache = False
    if training["gradient_checkpointing"] and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    args = _training_arguments(training, destination / "checkpoints", quantized=mode == "qlora")
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        args.max_steps = max_steps
        args.eval_strategy = "steps"
        args.eval_steps = max(1, min(max_steps, max_steps // 2))
        args.save_strategy = "no"

    monitor = TrainingMonitorCallback()
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        callbacks=[monitor],
    )
    started = time.perf_counter()
    result = trainer.train()
    duration = time.perf_counter() - started
    metrics = dict(result.metrics)
    metrics["training_duration_seconds"] = round(duration, 3)
    logs = trainer.state.log_history
    training_loss = next((entry["loss"] for entry in reversed(logs) if "loss" in entry), None)
    validation_loss = next((entry["eval_loss"] for entry in reversed(logs) if "eval_loss" in entry), None)
    memory = get_gpu_memory() or {}
    metrics.update({
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "peak_allocated_gpu_memory_gb": memory.get("peak_allocated_gb"),
        "peak_reserved_gpu_memory_gb": memory.get("peak_reserved_gb"),
    })
    adapter_dir = save_adapter(trainer, tokenizer, destination, metrics)
    report = {
        "mode": mode,
        "base_model": model_name,
        "dataset": DATASET_NAME,
        "dataset_path": str(dataset_path),
        "dataset_sizes": {key: len(value) for key, value in datasets.items()},
        "lora_config": adapter_config,
        "training_config": training,
        "package_versions": {name: _package_version(name) for name in ("torch", "transformers", "trl", "peft", "datasets", "bitsandbytes", "accelerate")},
        **gpu,
        "training_duration_seconds": round(duration, 3),
        "peak_allocated_gpu_memory_gb": memory.get("peak_allocated_gb"),
        "peak_reserved_gpu_memory_gb": memory.get("peak_reserved_gb"),
        "number_of_training_steps": int(trainer.state.global_step),
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "training_stability": "passed finite loss checks",
        "final_adapter_location": str(adapter_dir),
        "adapter_parameter_statistics": adapter_stats,
        "quantization": quantization_report,
        "python_version": platform.python_version(),
        "memory_samples": monitor.memory_samples,
    }
    write_json(destination / "experiment_report.json", report)
    if mode == "qlora":
        write_json(PROJECT_ROOT / "reports/qlora/experiment_report.json", report)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report
