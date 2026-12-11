from functools import lru_cache

from serviq.models.generate import generate_response
from serviq.models.load_model import load_model
from serviq.models.load_tokenizer import load_tokenizer
from serviq.utils.config import load_config


@lru_cache(maxsize=1)
def _load_runtime():
    inference = load_config("inference_config")
    model_config = load_config("model_config")
    adapter = inference["adapter_path"] if inference["use_adapter"] else None
    return load_model(model_config, adapter), load_tokenizer(model_config), inference


def chat(messages, generation_overrides=None):
    """Run a chat turn and return the generated assistant text."""
    model, tokenizer, inference = _load_runtime()
    settings = {key: inference[key] for key in (
        "max_new_tokens", "temperature", "top_p", "top_k",
        "repetition_penalty", "do_sample",
    )}
    settings.update(generation_overrides or {})
    if not settings["do_sample"]:
        settings.pop("temperature", None)
        settings.pop("top_p", None)
        settings.pop("top_k", None)
    return generate_response(model, tokenizer, messages, settings)
