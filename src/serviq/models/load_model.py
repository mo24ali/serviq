import torch
from transformers import AutoModelForCausalLM
import json
from pathlib import Path

from serviq.utils.config import load_config


def load_model(model_config=None, adapter_path=None):
    """Load the configured causal language model, optionally with a PEFT adapter."""
    config = model_config or load_config("model_config")
    dtype_name = config["torch_dtype"]
    dtype = {"auto": "auto", "float16": torch.float16,
             "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    adapter_config = None
    if adapter_path:
        from huggingface_hub import snapshot_download
        adapter_path = str(adapter_path)
        if not Path(adapter_path).exists() and "/" in adapter_path:
            adapter_path = snapshot_download(repo_id=adapter_path)
        config_file = Path(adapter_path) / "adapter_config.json"
        if config_file.exists():
            adapter_config = json.loads(config_file.read_text(encoding="utf-8"))
    source = config.get("base_model_id", config["model_id"])
    model_kwargs = {"torch_dtype": dtype, "device_map": config["device_map"],
                    "trust_remote_code": config["trust_remote_code"]}
    adapter_base = (adapter_config or {}).get("base_model_name_or_path", "")
    if "bnb-4bit" in adapter_base.lower() or "4bit" in adapter_base.lower():
        if not torch.cuda.is_available():
            raise RuntimeError("This QLoRA adapter requires a CUDA GPU with bitsandbytes 4-bit support.")
        from transformers import BitsAndBytesConfig
        source = adapter_base
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
    model.config.use_cache = config["use_cache"]
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model
