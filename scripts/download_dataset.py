
from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

from datasets import DatasetDict, load_dataset, load_from_disk


DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
OUTPUT_DIR = Path("data/raw/bitext")
METADATA_PATH = Path("data/raw/bitext_metadata.json")
SOURCE_URL = (
    "https://huggingface.co/datasets/"
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
)
LICENSE = "CDLA-Sharing-1.0"
RANDOM_SEED = 42
N_EXAMPLES = 5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and inspect the Bitext customer-support dataset."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing local raw dataset.",
    )
    return parser.parse_args()


def inspect_dataset(dataset: DatasetDict) -> dict:
    """Display splits, schema, and five deterministic sample records."""

    print("\n" + "=" * 70)
    print("DATASET INSPECTION")
    print("=" * 70)

    metadata = {
        "dataset_id": DATASET_ID,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "splits": {},
    }

    print("\nAvailable splits:")
    for split_name, split_data in dataset.items():
        print(f"  - {split_name}: {len(split_data):,} rows")

        metadata["splits"][split_name] = {
            "num_rows": len(split_data),
            "columns": split_data.column_names,
            "features": {
                column: str(feature)
                for column, feature in split_data.features.items()
            },
        }

    # The dataset is expected to have the same columns in each split.
    first_split_name = next(iter(dataset))
    first_split = dataset[first_split_name]

    print(f"\nColumns and data types ({first_split_name}):")
    for column, feature in first_split.features.items():
        print(f"  - {column}: {feature}")

    print(f"\nFive representative records ({first_split_name}):")
    sample_count = min(N_EXAMPLES, len(first_split))
    sample_indices = random.Random(RANDOM_SEED).sample(
        range(len(first_split)),
        sample_count,
    )

    for number, index in enumerate(sample_indices, start=1):
        print(f"\n--- Example {number} (row index: {index}) ---")
        print(json.dumps(first_split[index], indent=2, ensure_ascii=False))

    return metadata


def main():
    args = parse_args()

    print(f"Dataset: {DATASET_ID}")
    print(f"Destination: {OUTPUT_DIR}")

    if OUTPUT_DIR.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{OUTPUT_DIR} already exists. "
                "Use --overwrite only if you intentionally want to replace it."
            )

        print("\nRemoving existing local dataset because --overwrite was set.")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    # 1. Download the original dataset from Hugging Face.
    print("\n[1/4] Downloading dataset...")
    dataset = load_dataset(DATASET_ID)

    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected DatasetDict, received {type(dataset).__name__}."
        )

    if not dataset:
        raise ValueError("The downloaded dataset contains no splits.")

    # 2. Inspect splits, columns, types, and examples.
    print("\n[2/4] Inspecting dataset...")
    metadata = inspect_dataset(dataset)

    # 3. Save the untouched dataset.
    print(f"\n[3/4] Saving original dataset to {OUTPUT_DIR}...")
    dataset.save_to_disk(str(OUTPUT_DIR))

    # 4. Reload and verify the local copy.
    print("\n[4/4] Reloading saved dataset for verification...")
    reloaded_dataset = load_from_disk(str(OUTPUT_DIR))

    if set(dataset.keys()) != set(reloaded_dataset.keys()):
        raise AssertionError("The split names changed after reloading.")

    for split_name in dataset.keys():
        original = dataset[split_name]
        reloaded = reloaded_dataset[split_name]

        if len(original) != len(reloaded):
            raise AssertionError(
                f"Row count mismatch in split '{split_name}'."
            )

        if original.features != reloaded.features:
            raise AssertionError(
                f"Schema mismatch in split '{split_name}'."
            )

        if original[0] != reloaded[0]:
            raise AssertionError(
                f"First record mismatch in split '{split_name}'."
            )

        print(
            f"  {split_name}: verified "
            f"({len(reloaded):,} rows, {len(reloaded.column_names)} columns)"
        )

    metadata["verification"] = {
        "reloaded_successfully": True,
        "split_names_match": True,
        "row_counts_match": True,
        "schemas_match": True,
        "first_records_match": True,
    }

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("DATASET DOWNLOAD AND VERIFICATION COMPLETED")
    print("=" * 70)
    print(f"Saved dataset: {OUTPUT_DIR}")
    print(f"Metadata report: {METADATA_PATH}")
    print(f"Total rows: {sum(len(split) for split in reloaded_dataset.values()):,}")
    print(f"Available splits: {list(reloaded_dataset.keys())}")


if __name__ == "__main__":
    main()
