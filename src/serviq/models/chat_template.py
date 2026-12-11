"""Chat-template helpers shared by training and inference workflows."""


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    allowed = {"system", "user", "assistant"}
    normalized = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TypeError(f"Message {index} must be a mapping")
        role, content = message.get("role"), message.get("content")
        if role not in allowed:
            raise ValueError(f"Unsupported role in message {index}: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Message {index} content must be non-empty text")
        normalized.append({"role": role, "content": content})
    if normalized[-1]["role"] != "user":
        raise ValueError("The final message must be from the user")
    return normalized


def format_messages(tokenizer, messages, **kwargs):
    """Render messages using the tokenizer's native chat template."""
    return tokenizer.apply_chat_template(messages, **kwargs)
