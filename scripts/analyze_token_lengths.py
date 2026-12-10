from numbers import Integral
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data/processed/bitext_conversations"
REPORT_PATH = PROJECT_ROOT / "reports/token_length_analysis.json"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

CANDIDATE_LENGTHS = [128, 256, 384, 512, 768, 1024]


# def get_token_ids(tokenizer, messages):
#     token_ids = tokenizer.apply_chat_template(
#         messages,
#         tokenize=True,
#         add_generation_prompt=False,
#     )

#     if hasattr(token_ids, "tolist"):
#         token_ids = token_ids.tolist()

#     if token_ids and isinstance(token_ids[0], list):
#         token_ids = token_ids[0]

#     return token_ids


def get_token_ids(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )

    # Extract token IDs from BatchEncoding.
    if hasattr(encoded, "input_ids"):
        token_ids = encoded.input_ids
    else:
        token_ids = encoded["input_ids"]

    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()

    # Remove batch dimension if present.
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]

    return token_ids

def main():
    print("=" * 65)
    print("SERVIQ - TOKEN LENGTH ANALYSIS")
    print("=" * 65)

    print("\n[1/3] Loading formatted dataset...")
    dataset = load_from_disk(str(DATASET_PATH))

    if "train" not in dataset:
        raise ValueError("Training split not found.")

    print(f"Records: {len(dataset['train'])}")

    print("\n[2/3] Loading Qwen tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Tokenizer: {MODEL_NAME}")
    print(f"Vocabulary size: {len(tokenizer)}")

    print("\n[3/3] Measuring token lengths...")

    lengths = []

    for index, example in enumerate(dataset["train"]):
        token_ids = get_token_ids(
            tokenizer,
            example["messages"],
        )

        if not token_ids:
            raise ValueError(
                f"Example {index} produced empty token IDs."
            )

        if not all(
            isinstance(token, Integral)
            and 0 <= token < len(tokenizer)
            for token in token_ids
        ):
            raise ValueError(
                f"Invalid token ID detected in example {index}."
            )

        lengths.append(len(token_ids))

    lengths_array = np.array(lengths)

    statistics = {
        "records": len(lengths),
        "minimum": int(np.min(lengths_array)),
        "maximum": int(np.max(lengths_array)),
        "mean": round(float(np.mean(lengths_array)), 2),
        "median": float(np.median(lengths_array)),
        "std": round(float(np.std(lengths_array)), 2),
        "percentiles": {
            str(p): float(np.percentile(lengths_array, p))
            for p in [90, 95, 97, 98, 99]
        },
    }

    print("\n" + "=" * 65)
    print("TOKEN LENGTH STATISTICS")
    print("=" * 65)

    for key, value in statistics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 65)
    print("CANDIDATE MAXIMUM SEQUENCE LENGTHS")
    print("=" * 65)

    candidate_results = {}

    for limit in CANDIDATE_LENGTHS:
        exceeding = int(np.sum(lengths_array > limit))
        percentage = exceeding / len(lengths_array) * 100

        candidate_results[str(limit)] = {
            "exceeding_records": exceeding,
            "exceeding_percentage": round(percentage, 2),
        }

        print(
            f"{limit:>4} tokens | "
            f"{exceeding:>5} records exceed | "
            f"{percentage:.2f}%"
        )

    report = {
        "project": "Serviq",
        "model": MODEL_NAME,
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
        "statistics": statistics,
        "candidate_max_lengths": candidate_results,
        "max_length_decision": None,
        "truncation_policy": None,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nAnalysis completed.")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()