import torch
from .chat_template import validate_messages


def generate_response(model, tokenizer, messages, generation_config=None):
    """Generate an assistant completion for a chat-template message sequence."""
    messages = validate_messages(messages)
    options = dict(generation_config or {})
    max_new_tokens = options.pop("max_new_tokens", 128)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    )
    device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=max_new_tokens, **options)
    prompt_length = encoded["input_ids"].shape[-1]
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()
