
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


# ---------------------------------------------------------
# Configuration schemas
# ---------------------------------------------------------

CONFIG_SCHEMAS = {
    "data_config": {
        "dataset_id": str,
        "raw_dir": str,
        "interim_dir": str,
        "processed_dir": str,
        "train_ratio": (int, float),
        "validation_ratio": (int, float),
        "test_ratio": (int, float),
        "seed": int,
        "remove_duplicates": bool,
        "handle_missing_values": bool,
        "normalize_whitespace": bool,
        "max_seq_length": int,
        "truncation": bool,
    },

    "model_config": {
        "model_id": str,
        "tokenizer_id": str,
        "trust_remote_code": bool,
        "torch_dtype": str,
        "device_map": str,
        "use_cache": bool,
        "max_seq_length": int,
        "padding_side": str,
    },

    "lora_config": {
        "model_name": str,
        "r": int,
        "lora_alpha": int,
        "lora_dropout": (int, float),
        "target_modules": list,
        "bias": str,
        "task_type": str,
        "init_lora_weights": bool,
    },

    "qlora_config": {
        "load_in_4bit": bool,
        "bnb_4bit_quant_type": str,
        "bnb_4bit_use_double_quant": bool,
        "bnb_4bit_compute_dtype": str,
        "prepare_model_for_kbit_training": bool,
        "gradient_checkpointing": bool,
        "model_name": str,
        "r": int,
        "lora_alpha": int,
        "lora_dropout": (int, float),
        "target_modules": list,
        "bias": str,
        "task_type": str,
        "init_lora_weights": bool,
        "device_map": str,
    },

    "training_config": {
        "num_train_epochs": (int, float),
        "per_device_train_batch_size": int,
        "per_device_eval_batch_size": int,
        "gradient_accumulation_steps": int,
        "learning_rate": (int, float),
        "weight_decay": (int, float),
        "warmup_steps": (int, float),
        "lr_scheduler_type": str,
        "optim": str,
        "max_grad_norm": (int, float),
        "gradient_checkpointing": bool,
        "max_length": int,
        "completion_only_loss": bool,
        "packing": bool,
        "fp16": bool,
        "bf16": bool,
        "eval_strategy": str,
        "save_strategy": str,
        "logging_strategy": str,
        "logging_steps": int,
        "save_total_limit": int,
        "seed": int,
        "output_dir": str,
        "report_to": str,
    },

    "evaluation_config": {
        "split": str,
        "num_samples": int,
        "batch_size": int,
        "metrics": list,
        "max_new_tokens": int,
        "do_sample": bool,
        "human_evaluation_samples": int,
        "enable_hallucination_analysis": bool,
        "output_dir": str,
        "dataset_path": str,
        "artifact_origin": str,
    },

    "inference_config": {
        "engine": str,
        "max_new_tokens": int,
        "temperature": (int, float),
        "top_p": (int, float),
        "top_k": int,
        "repetition_penalty": (int, float),
        "do_sample": bool,
        "max_input_length": int,
        "timeout": int,
        "use_adapter": bool,
        "adapter_type": str,
        "adapter_path": str,
        "adapter_repo_id": str,
        "base_model_id": str,
        "tokenizer_id": str,
        "vllm_api_url": str,
    },
}


# ---------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------

def _validate_types(
    config: dict[str, Any],
    schema: dict[str, type | tuple],
    config_name: str,
) -> None:
    """Validate required fields and their Python types."""

    for key, expected_type in schema.items():

        if key not in config:
            raise ValueError(
                f"[{config_name}] Missing required configuration field: '{key}'"
            )

        value = config[key]

        # bool is a subclass of int in Python.
        # Explicitly prevent booleans from passing numeric checks.
        if isinstance(value, bool) and expected_type != bool:
            raise TypeError(
                f"[{config_name}] '{key}' must be "
                f"{expected_type}, not bool."
            )

        if not isinstance(value, expected_type):
            raise TypeError(
                f"[{config_name}] Invalid type for '{key}'. "
                f"Expected {expected_type}, "
                f"received {type(value).__name__}."
            )


def _validate_common(config: dict[str, Any], name: str) -> None:
    """Validate common value constraints."""

    for key, value in config.items():

        if isinstance(value, str) and not value.strip():
            raise ValueError(
                f"[{name}] Configuration field '{key}' cannot be empty."
            )


def _validate_specific(
    config: dict[str, Any],
    name: str,
) -> None:
    """Validate configuration-specific business rules."""

    if name == "data_config":

        ratios = [
            config["train_ratio"],
            config["validation_ratio"],
            config["test_ratio"],
        ]

        if any(r <= 0 or r >= 1 for r in ratios):
            raise ValueError(
                "[data_config] Split ratios must be greater than 0 "
                "and smaller than 1."
            )

        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError(
                "[data_config] train_ratio + validation_ratio "
                "+ test_ratio must equal 1.0."
            )

        if config["max_seq_length"] <= 0:
            raise ValueError(
                "[data_config] max_seq_length must be positive."
            )

        if config["seed"] < 0:
            raise ValueError("[data_config] seed cannot be negative.")

    elif name == "model_config":

        if config["padding_side"] not in ("left", "right"):
            raise ValueError(
                "[model_config] padding_side must be 'left' or 'right'."
            )

        if config["max_seq_length"] <= 0:
            raise ValueError(
                "[model_config] max_seq_length must be positive."
            )

        allowed_dtypes = ("auto", "float16", "bfloat16", "float32")

        if config["torch_dtype"] not in allowed_dtypes:
            raise ValueError(
                f"[model_config] torch_dtype must be one of {allowed_dtypes}."
            )

    elif name == "lora_config":

        if config["r"] <= 0 or config["lora_alpha"] <= 0:
            raise ValueError(
                "[lora_config] r and lora_alpha must be positive."
            )

        if not 0 <= config["lora_dropout"] < 1:
            raise ValueError(
                "[lora_config] lora_dropout must be between 0 and 1."
            )

        if not config["target_modules"]:
            raise ValueError(
                "[lora_config] target_modules cannot be empty."
            )

        if not all(isinstance(item, str) for item in config["target_modules"]):
            raise TypeError(
                "[lora_config] Every target_modules entry must be a string."
            )

    elif name == "qlora_config":

        if config["bnb_4bit_quant_type"] not in ("nf4", "fp4"):
            raise ValueError(
                "[qlora_config] Quantization type must be 'nf4' or 'fp4'."
            )

        if config["bnb_4bit_compute_dtype"] not in (
            "float16",
            "bfloat16",
            "float32",
        ):
            raise ValueError(
                "[qlora_config] Unsupported compute dtype."
            )

        if config["r"] <= 0 or config["lora_alpha"] <= 0:
            raise ValueError("[qlora_config] LoRA rank and alpha must be positive.")

        if not 0 <= config["lora_dropout"] < 1:
            raise ValueError("[qlora_config] lora_dropout must be in [0, 1).")

        if not config["load_in_4bit"] or not config["target_modules"]:
            raise ValueError("[qlora_config] 4-bit loading and target modules are required.")

    elif name == "training_config":

        positive_fields = (
            "num_train_epochs",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "max_grad_norm",
            "logging_steps",
            "save_total_limit",
        )

        for field in positive_fields:
            if config[field] <= 0:
                raise ValueError(
                    f"[training_config] '{field}' must be positive."
                )

        if config["warmup_steps"] < 0:
            raise ValueError(
                "[training_config] warmup_steps cannot be negative."
            )

        if config["weight_decay"] < 0:
            raise ValueError(
                "[training_config] weight_decay cannot be negative."
            )

        if config["seed"] < 0:
            raise ValueError("[training_config] seed cannot be negative.")

        if config["fp16"] and config["bf16"]:
            raise ValueError(
                "[training_config] fp16 and bf16 cannot both be enabled."
            )

    elif name == "evaluation_config":

        if config["split"] not in ("validation", "test"):
            raise ValueError(
                "[evaluation_config] split must be 'validation' or 'test'."
            )

        if config["num_samples"] <= 0:
            raise ValueError(
                "[evaluation_config] num_samples must be positive."
            )

        if config["batch_size"] <= 0:
            raise ValueError(
                "[evaluation_config] batch_size must be positive."
            )

        if config["max_new_tokens"] <= 0:
            raise ValueError(
                "[evaluation_config] max_new_tokens must be positive."
            )

        if not config["metrics"]:
            raise ValueError(
                "[evaluation_config] At least one metric is required."
            )

        allowed_metrics = {"bleu", "rouge", "bertscore"}

        unknown = set(config["metrics"]) - allowed_metrics

        if unknown:
            raise ValueError(
                f"[evaluation_config] Unknown metrics: {sorted(unknown)}."
            )

    elif name == "inference_config":

        if config["engine"] not in ("transformers", "vllm"):
            raise ValueError(
                "[inference_config] engine must be 'transformers' or 'vllm'."
            )

        if config["adapter_type"] not in ("lora", "qlora"):
            raise ValueError(
                "[inference_config] adapter_type must be 'lora' or 'qlora'."
            )

        if config["max_new_tokens"] <= 0:
            raise ValueError(
                "[inference_config] max_new_tokens must be positive."
            )

        if not 0 < config["temperature"]:
            raise ValueError(
                "[inference_config] temperature must be positive."
            )

        if not 0 < config["top_p"] <= 1:
            raise ValueError(
                "[inference_config] top_p must be in (0, 1]."
            )

        if config["top_k"] < 0:
            raise ValueError(
                "[inference_config] top_k cannot be negative."
            )

        if config["repetition_penalty"] <= 0:
            raise ValueError(
                "[inference_config] repetition_penalty must be positive."
            )


# ---------------------------------------------------------
# Main configuration loader
# ---------------------------------------------------------

def load_config(
    config_name: str,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Load and validate a YAML configuration.

    Example:
        config = load_config("model_config")
        model_id = config["model_id"]
    """

    # Accept both "model_config" and "model_config.yaml".
    name = Path(config_name).stem

    if name not in CONFIG_SCHEMAS:
        available = ", ".join(sorted(CONFIG_SCHEMAS))

        raise ValueError(
            f"Unknown configuration '{config_name}'. "
            f"Available configurations: {available}"
        )

    directory = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    config_path = directory / f"{name}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML syntax in {config_path}: {exc}"
        ) from exc

    if not isinstance(config, dict):
        raise ValueError(
            f"[{name}] Configuration must contain a YAML mapping."
        )

    schema = CONFIG_SCHEMAS[name]

    # Reject unknown keys to catch spelling mistakes.
    unknown_keys = set(config) - set(schema)

    if unknown_keys:
        raise ValueError(
            f"[{name}] Unknown configuration fields: "
            f"{sorted(unknown_keys)}"
        )

    _validate_types(config, schema, name)
    _validate_common(config, name)
    _validate_specific(config, name)

    return config


def load_all_configs(
    config_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and validate all project configurations."""

    return {
        name: load_config(name, config_dir)
        for name in CONFIG_SCHEMAS
    }
