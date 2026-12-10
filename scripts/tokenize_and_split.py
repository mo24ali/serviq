import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/bitext_conversations"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/bitext_tokenized"
REPORT_PATH = PROJECT_ROOT / "reports/tokenization_split_report.json"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

MAX_LENGTH = 576
RANDOM_SEED = 42


def normalize_instruction(instruction):
    """Normalize instructions for leakage detection."""

    return re.sub(
        r"\s+",
        " ",
        instruction.strip()
    ).casefold()


def create_grouped_splits(dataset, seed=RANDOM_SEED):
    """Split records while keeping identical instructions together."""

    groups = {}

    for index, example in enumerate(dataset):
        key = normalize_instruction(
            example["messages"][0]["content"]
        )

        groups.setdefault(key, []).append(index)

    rng = random.Random(seed)

    group_items = list(groups.items())
    rng.shuffle(group_items)

    # Process larger groups first.
    group_items.sort(
        key=lambda item: len(item[1]),
        reverse=True,
    )

    total = len(dataset)

    targets = {
        "train": total * 0.80,
        "validation": total * 0.10,
        "test": total * 0.10,
    }

    indices = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for _, group_indices in group_items:
        selected_split = max(
            targets,
            key=lambda name: (
                targets[name] - len(indices[name])
            ),
        )

        indices[selected_split].extend(group_indices)

    # Shuffle records within each split reproducibly.
    for split_name in indices:
        rng.shuffle(indices[split_name])

    return indices


def tokenize_example(example, tokenizer):
    """Tokenize a rendered Qwen conversation without truncation."""

    encoded = tokenizer(
        example["text"],
        add_special_tokens=False,
        truncation=False,
        padding=False,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    if not input_ids:
        raise ValueError("Empty token sequence detected.")

    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            f"Sequence length {len(input_ids)} exceeds "
            f"MAX_LENGTH={MAX_LENGTH}."
        )

    if not all(
        isinstance(token, (int, np.integer))
        and 0 <= token < len(tokenizer)
        for token in input_ids
    ):
        raise ValueError("Invalid token ID detected.")

    if len(input_ids) != len(attention_mask):
        raise ValueError("Input IDs and attention mask lengths differ.")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "length": len(input_ids),
    }


def validate_no_leakage(splits):
    """Check that normalized instructions do not cross splits."""

    instruction_sets = {}

    for split_name, split in splits.items():
        instruction_sets[split_name] = {
            normalize_instruction(
                example["messages"][0]["content"]
            )
            for example in split
        }

    names = list(instruction_sets)

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = (
                instruction_sets[first]
                & instruction_sets[second]
            )

            if overlap:
                raise ValueError(
                    f"Instruction leakage between {first} and {second}: "
                    f"{len(overlap)} overlapping instructions."
                )

    return {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tokenize and split Serviq conversations."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Formatted dataset not found: {INPUT_PATH}"
        )

    if OUTPUT_PATH.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}. "
            "Use --overwrite to replace it."
        )

    print("=" * 65)
    print("SERVIQ - TOKENIZATION AND DATASET SPLITTING")
    print("=" * 65)

    print("\n[1/7] Loading formatted dataset...")
    dataset = load_from_disk(str(INPUT_PATH))

    if not isinstance(dataset, DatasetDict):
        raise TypeError("Expected a DatasetDict.")

    if "train" not in dataset:
        raise ValueError("Training split not found.")

    source = dataset["train"]

    print(f"Records: {len(source)}")

    print("\n[2/7] Loading Qwen tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Model: {MODEL_NAME}")
    print(f"Tokenizer size: {len(tokenizer)}")
    print(f"Maximum sequence length: {MAX_LENGTH}")

    print("\n[3/7] Creating reproducible grouped splits...")

    split_indices = create_grouped_splits(source)

    # Verify reproducibility.
    repeated_indices = create_grouped_splits(source)

    if split_indices != repeated_indices:
        raise RuntimeError("Dataset splitting is not reproducible.")

    splits = {
        name: source.select(indices)
        for name, indices in split_indices.items()
    }

    print("\nSplit sizes:")

    for name, split in splits.items():
        percentage = len(split) / len(source) * 100

        print(
            f"{name}: {len(split)} "
            f"({percentage:.2f}%)"
        )

    print("\n[4/7] Tokenizing conversations...")

    tokenized_splits = {}

    for split_name, split in splits.items():
        tokenized_splits[split_name] = split.map(
            lambda example: tokenize_example(
                example,
                tokenizer,
            ),
            desc=f"Tokenizing {split_name}",
        )

    tokenized_dataset = DatasetDict(tokenized_splits)

    print("\n[5/7] Validating tokenized datasets...")

    length_statistics = {}

    for split_name, split in tokenized_dataset.items():
        lengths = split["length"]

        if not lengths:
            raise ValueError(f"{split_name} is empty.")

        if max(lengths) > MAX_LENGTH:
            raise ValueError(
                f"{split_name} contains an oversized sequence."
            )

        length_statistics[split_name] = {
            "records": len(split),
            "minimum": int(np.min(lengths)),
            "maximum": int(np.max(lengths)),
            "mean": round(float(np.mean(lengths)), 2),
            "median": float(np.median(lengths)),
        }

        print(
            f"{split_name}: "
            f"{len(split)} records, "
            f"maximum {max(lengths)} tokens"
        )

    print("\n[6/7] Checking duplicate leakage...")

    leakage_results = validate_no_leakage(splits)

    print("No instruction leakage detected.")

    print("\n[7/7] Saving processed datasets...")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    tokenized_dataset.save_to_disk(str(OUTPUT_PATH))
    tokenizer.save_pretrained(str(OUTPUT_PATH / "tokenizer"))

    report = {
        "project": "Serviq",
        "model": MODEL_NAME,
        "source_dataset": str(
            INPUT_PATH.relative_to(PROJECT_ROOT)
        ),
        "processed_dataset": str(
            OUTPUT_PATH.relative_to(PROJECT_ROOT)
        ),
        "processed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "random_seed": RANDOM_SEED,
        "max_length": MAX_LENGTH,
        "truncation_enabled": False,
        "truncation_policy": (
            "No truncation. Sequences exceeding max_length "
            "are rejected for investigation."
        ),
        "split_ratios": {
            "train": 0.80,
            "validation": 0.10,
            "test": 0.10,
        },
        "splits": {
            name: {
                "records": len(split),
                "percentage": round(
                    len(split) / len(source) * 100,
                    2,
                ),
            }
            for name, split in splits.items()
        },
        "token_length_statistics": length_statistics,
        "leakage_checks": leakage_results,
        "reproducibility_check": True,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nVerifying saved dataset...")

    reloaded = load_from_disk(str(OUTPUT_PATH))

    if not isinstance(reloaded, DatasetDict):
        raise TypeError("Reloaded data is not a DatasetDict.")

    if set(reloaded.keys()) != {
        "train",
        "validation",
        "test",
    }:
        raise RuntimeError("Unexpected split names.")

    for name in tokenized_dataset:
        if len(reloaded[name]) != len(tokenized_dataset[name]):
            raise RuntimeError(
                f"{name}: saved record count mismatch."
            )

    print("\n" + "=" * 65)
    print("TOKENIZATION AND SPLITTING COMPLETED")
    print("=" * 65)

    print(f"Dataset: {OUTPUT_PATH}")
    print(f"Tokenizer: {OUTPUT_PATH / 'tokenizer'}")
    print(f"Report: {REPORT_PATH}")

    print("\nAll validations passed.")


if __name__ == "__main__":
    main()