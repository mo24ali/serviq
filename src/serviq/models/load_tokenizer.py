from transformers import AutoTokenizer

from serviq.utils.config import load_config


def load_tokenizer(model_config=None):
    """Load the configured tokenizer and apply project padding settings."""
    config = model_config or load_config("model_config")
    tokenizer = AutoTokenizer.from_pretrained(
        config.get("inference_tokenizer_id", config["tokenizer_id"]),
        trust_remote_code=config["trust_remote_code"],
    )
    tokenizer.padding_side = config["padding_side"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
