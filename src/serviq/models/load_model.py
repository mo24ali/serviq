import torch
from transformers import AutoModelForCausalLM

from serviq.utils.config import load_config


def load_model(model_config=None, adapter_path=None):
    """Load the configured causal language model, optionally with a PEFT adapter."""
    config = model_config or load_config("model_config")
    dtype_name = config["torch_dtype"]
    dtype = {"auto": "auto", "float16": torch.float16,
             "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"], torch_dtype=dtype, device_map=config["device_map"],
        trust_remote_code=config["trust_remote_code"],
    )
    model.config.use_cache = config["use_cache"]
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model
