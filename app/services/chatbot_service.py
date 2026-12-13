from functools import lru_cache
from pathlib import Path
import requests

from serviq.models.generate import generate_response
from serviq.models.load_model import load_model
from serviq.models.load_tokenizer import load_tokenizer
from serviq.utils.config import load_config


@lru_cache(maxsize=1)
def _load_runtime():
    inference = load_config("inference_config")
    model_config = load_config("model_config")
    model_config = dict(model_config)
    model_config["base_model_id"] = inference.get("base_model_id", model_config["model_id"])
    model_config["inference_tokenizer_id"] = inference.get("tokenizer_id", model_config["tokenizer_id"])
    adapter = None
    if inference["use_adapter"]:
        adapter = inference["adapter_path"]
        if not adapter or (not Path(adapter).exists() and "/" not in adapter):
            adapter = inference["adapter_repo_id"]
    return load_model(model_config, adapter), load_tokenizer(model_config), inference


def backend_info():
    inference = load_config("inference_config")
    return {"engine": inference["engine"], "adapter_type": inference["adapter_type"] if inference["use_adapter"] else "base",
            "adapter": inference["adapter_path"] if inference["use_adapter"] else None}


def chat(messages, generation_overrides=None):
    """Run a chat turn and return the generated assistant text."""
    inference = load_config("inference_config")
    settings = {key: inference[key] for key in (
        "max_new_tokens", "temperature", "top_p", "top_k",
        "repetition_penalty", "do_sample",
    )}
    settings.update(generation_overrides or {})
    if inference["engine"] == "vllm":
        response = requests.post(inference.get("vllm_api_url", "http://localhost:8000/v1/chat/completions"),
                                  json={"model": "serviq", "messages": messages,
                                        "max_tokens": settings["max_new_tokens"],
                                        "temperature": settings["temperature"] if settings["do_sample"] else 0},
                                  timeout=inference["timeout"])
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    model, tokenizer, inference = _load_runtime()
    if not settings["do_sample"]:
        settings.pop("temperature", None)
        settings.pop("top_p", None)
        settings.pop("top_k", None)
    return generate_response(model, tokenizer, messages, settings)
