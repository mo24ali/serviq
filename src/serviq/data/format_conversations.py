from typing import Any, Mapping

from datasets import DatasetDict


def format_conversation(example: Mapping[str, Any]) -> dict:
    """Convert a customer-support record into user-assistant messages."""

    instruction = example.get("instruction")
    response = example.get("response")

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Invalid or empty customer instruction.")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Invalid or empty assistant response.")

    return {
        "messages": [
            {
                "role": "user",
                "content": instruction.strip(),
            },
            {
                "role": "assistant",
                "content": response.strip(),
            },
        ]
    }


def validate_formatted_split(dataset, split_name: str) -> None:
    """Validate formatted conversations and metadata."""

    required_columns = {"messages", "category", "intent", "flags"}
    missing = required_columns - set(dataset.column_names)

    if missing:
        raise ValueError(
            f"{split_name}: missing columns {sorted(missing)}"
        )

    for index, example in enumerate(dataset):
        messages = example["messages"]

        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(
                f"{split_name}, row {index}: expected exactly two messages."
            )

        for message, expected_role in zip(
            messages, ("user", "assistant")
        ):
            if not isinstance(message, dict):
                raise ValueError(
                    f"{split_name}, row {index}: invalid message structure."
                )

            if message.get("role") != expected_role:
                raise ValueError(
                    f"{split_name}, row {index}: expected role {expected_role}."
                )

            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"{split_name}, row {index}: empty message content."
                )

        for field in ("category", "intent", "flags"):
            if not isinstance(example[field], str):
                raise ValueError(
                    f"{split_name}, row {index}: invalid {field} metadata."
                )


def format_dataset(dataset: DatasetDict) -> DatasetDict:
    """Format every dataset split and preserve metadata."""

    if not isinstance(dataset, DatasetDict):
        raise TypeError("Expected a Hugging Face DatasetDict.")

    required_columns = {
        "instruction",
        "response",
        "category",
        "intent",
        "flags",
    }

    formatted_splits = {}

    for split_name, split in dataset.items():
        missing = required_columns - set(split.column_names)

        if missing:
            raise ValueError(
                f"{split_name}: missing source columns {sorted(missing)}"
            )

        formatted_split = split.map(
            format_conversation,
            remove_columns=["instruction", "response"],
            desc=f"Formatting {split_name}",
        )

        validate_formatted_split(formatted_split, split_name)
        formatted_splits[split_name] = formatted_split

    return DatasetDict(formatted_splits)


# def apply_qwen_chat_template(dataset: DatasetDict, tokenizer) -> DatasetDict:
#     """Apply the Qwen chat template to every conversation."""

#     if not tokenizer.chat_template:
#         raise ValueError("The tokenizer does not have a chat template.")

#     def apply_template(example):
#         messages = example["messages"]

#         # Training sequence ends after the assistant response.
#         # No additional assistant generation prompt is appended.
#         text = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=False,
#         )

#         if not isinstance(text, str) or not text:
#             raise ValueError("Chat template returned empty text.")

#         user_marker = "<|im_start|>user"
#         assistant_marker = "<|im_start|>assistant"

#         if text.count(user_marker) != 1:
#             raise ValueError("Expected exactly one user role marker.")

#         if text.count(assistant_marker) != 1:
#             raise ValueError("Expected exactly one assistant role marker.")

#         if text.count("<|im_end|>") != 2:
#             raise ValueError("Expected exactly two message-ending tokens.")

#         return {"text": text}

#     result = DatasetDict()

#     for split_name, split in dataset.items():
#         formatted_split = split.map(
#             apply_template,
#             desc=f"Applying Qwen chat template to {split_name}",
#         )

#         result[split_name] = formatted_split

#     return result


def apply_qwen_chat_template(dataset: DatasetDict, tokenizer) -> DatasetDict:
    """Apply and validate Qwen's chat template."""

    if not tokenizer.chat_template:
        raise ValueError("The tokenizer does not have a chat template.")

    def apply_template(example):
        messages = example["messages"]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        if not isinstance(text, str) or not text:
            raise ValueError("Chat template returned empty text.")

        # Qwen automatically inserts a default system message
        # when the first message is not a system message.
        expected_markers = {
            "<|im_start|>system": 1,
            "<|im_start|>user": 1,
            "<|im_start|>assistant": 1,
        }

        for marker, expected_count in expected_markers.items():
            actual_count = text.count(marker)

            if actual_count != expected_count:
                raise ValueError(
                    f"Expected {expected_count} occurrences of {marker}, "
                    f"found {actual_count}."
                )

        # Three messages: system, user, assistant.
        if text.count("<|im_end|>") != 3:
            raise ValueError(
                "Expected three message-ending tokens: "
                "system, user, and assistant."
            )

        # Exactly one assistant response, with no generation prompt.
        if text.rstrip().endswith("<|im_start|>assistant"):
            raise ValueError("Unexpected assistant generation prompt.")

        if len(messages) != 2:
            raise ValueError("Expected exactly two source messages.")

        if messages[0]["role"] != "user":
            raise ValueError("First source message must be user.")

        if messages[1]["role"] != "assistant":
            raise ValueError("Second source message must be assistant.")

        return {"text": text}

    result = DatasetDict()

    for split_name, split in dataset.items():
        formatted_split = split.map(
            apply_template,
            desc=f"Applying Qwen chat template to {split_name}",
        )

        result[split_name] = formatted_split

    return result

# def validate_qwen_tokens(dataset: DatasetDict, tokenizer) -> None:
#     """Validate Qwen special tokens and conversation markers."""

#     required_tokens = [
#         "<|im_start|>",
#         "<|im_end|>",
#     ]

#     for token in required_tokens:
#         token_id = tokenizer.convert_tokens_to_ids(token)

#         if token_id is None or token_id == tokenizer.unk_token_id:
#             raise ValueError(f"Qwen special token not recognized: {token}")

#     for split_name, split in dataset.items():
#         for index, example in enumerate(split):
#             text = example["text"]

#             if "<|im_start|>user" not in text:
#                 raise ValueError(
#                     f"{split_name}, row {index}: missing user marker."
#                 )

#             if "<|im_start|>assistant" not in text:
#                 raise ValueError(
#                     f"{split_name}, row {index}: missing assistant marker."
#                 )

#             token_ids = tokenizer.apply_chat_template(
#                 example["messages"],
#                 tokenize=True,
#                 add_generation_prompt=False,
#             )

#             if not isinstance(token_ids, list) or not token_ids:
#                 raise ValueError(
#                     f"{split_name}, row {index}: tokenization failed."
#                 )



def validate_qwen_tokens(dataset: DatasetDict, tokenizer) -> None:
    """Validate Qwen special tokens and conversation tokenization."""

    required_tokens = [
        "<|im_start|>",
        "<|im_end|>",
    ]

    for token in required_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)

        if token_id is None or token_id == tokenizer.unk_token_id:
            raise ValueError(
                f"Qwen special token not recognized: {token}"
            )

    for split_name, split in dataset.items():
        for index, example in enumerate(split):
            messages = example["messages"]
            text = example["text"]

            if not text:
                raise ValueError(
                    f"{split_name}, row {index}: empty formatted text."
                )

            if len(messages) != 2:
                raise ValueError(
                    f"{split_name}, row {index}: expected two messages."
                )

            if messages[0]["role"] != "user":
                raise ValueError(
                    f"{split_name}, row {index}: invalid user role."
                )

            if messages[1]["role"] != "assistant":
                raise ValueError(
                    f"{split_name}, row {index}: invalid assistant role."
                )

            token_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )

            if token_ids is None or len(token_ids) == 0:
                raise ValueError(
                    f"{split_name}, row {index}: tokenization failed."
                )