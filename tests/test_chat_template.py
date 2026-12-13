import pytest

from serviq.models.chat_template import validate_messages


def test_valid_messages_are_normalized_copy():
    messages = [{"role": "user", "content": "Hello"}]
    assert validate_messages(messages) == messages
    assert validate_messages(messages) is not messages


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": " "}],
                                      [{"role": "system", "content": "only system"}],
                                      [{"role": "tool", "content": "no"}]])
def test_invalid_chat_messages_rejected(messages):
    with pytest.raises((ValueError, TypeError)):
        validate_messages(messages)
