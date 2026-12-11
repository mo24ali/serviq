import yaml 
from pathlib import Path

from peft import LoraConfig, TaskType, get_peft_model


CURRENT_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = next(
    parent for parent in CURRENT_DIR.parents
    if (parent / "configs").is_dir()
)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "lora_config.yaml"
# DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/lora_config.yaml"


def load_lora_config(config_path=DEFAULT_CONFIG_PATH):
    """
        Load and validate the Lora yaml configuration
    """

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)


    required = {
        "model_name",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "bias",
        "task_type",
        "init_lora_weights",
    }

    missing = required - set(config)


    if missing:
        raise ValueError(f"Missing Loara configuration keys: {missing}")

    if config["r"] <= 0 or config["lora_alpha"] <= 0:
        raise ValueError("LoRA rank and alpha must be positive.")
    
    if not 0 <= config["lora_dropout"] < 1:
        raise ValueError("LoRA dropout must be between 0 and 1.")

    if not config["target_modules"]:
        raise ValueError("At least one target module is required")

    return config

def inspect_target_modules(model, target_modules):
    """Verify that all requested target module names exist."""

    available_modules = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
    }

    missing = set(target_modules) - available_modules

    if missing:
        raise ValueError(
            f"Target modules not found in model: {sorted(missing)}"
        )

    matches = {
        target: [
            name for name, _ in model.named_modules()
            if name.rsplit(".", 1)[-1] == target
        ]
        for target in target_modules
    }

    return matches


def configure_lora(model, config):
    """Freeze the base model and attach trainable LoRA adapters."""

    matches = inspect_target_modules(
        model,
        config["target_modules"],
    )

    # Explicitly freeze the original model parameters.
    for parameter in model.parameters():
        parameter.requires_grad = False

    lora_config = LoraConfig(
        r=config["r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
        bias=config["bias"],
        task_type=TaskType.CAUSAL_LM,
        init_lora_weights=config["init_lora_weights"],
    )

    peft_model = get_peft_model(model, lora_config)

    # Count trainable and total parameters.
    total_parameters = sum(
        parameter.numel()
        for parameter in peft_model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in peft_model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = total_parameters - trainable_parameters

    statistics = {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": frozen_parameters,
        "trainable_percentage": (
            100 * trainable_parameters / total_parameters
        ),
        "target_module_matches": {
            name: len(module_names)
            for name, module_names in matches.items()
        },
    }

    return peft_model, statistics
