import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk
import shutil

from serviq.data.clean import (
    clean_dataset,
    validate_cleaned_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bitext"
INTERIM_DATA_PATH = (
    PROJECT_ROOT / "data" / "interim" / "bitext_cleaned"
)
REPORT_PATH = (
    PROJECT_ROOT / "reports" / "cleaning_report.json"
)




def preprocess_dataset(
        malformed_policy: str = "keep",
        overwrite: bool = False
):
    """
        load, clean, validate, and save the Bitext dataset
    """
    print("Loading raw dataset... ")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    if INTERIM_DATA_PATH.exists():
        shutil.rmtree(INTERIM_DATA_PATH)

    if INTERIM_DATA_PATH.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {INTERIM_DATA_PATH}\n"
            "Use --overwrite if you intentionally want to replace it."
        )

    raw_dataset = load_from_disk(str(RAW_DATA_PATH))

    cleaned_splits = {}
    split_reports = {}

    for split_name, split_dataset in raw_dataset.items():

        print(f"\nProcessing split: {split_name}")

        # Convert the Hugging Face split to a DataFrame.
        original_df = split_dataset.to_pandas()

        # Apply the reusable cleaning functions.
        cleaned_df, cleaning_report = clean_dataset(
            original_df,
            malformed_policy=malformed_policy,
        )

        # Validate the cleaned DataFrame.
        validation_report = validate_cleaned_dataset(
            cleaned_df
        )

        # Convert the DataFrame back to a Hugging Face Dataset.
        cleaned_hf_dataset = Dataset.from_pandas(
            cleaned_df,
            preserve_index=False,
        )

        cleaned_splits[split_name] = cleaned_hf_dataset

        split_reports[split_name] = {
            **cleaning_report,
            "validation": validation_report,
        }

        print(
            f"Initial records: {cleaning_report['initial_records']}"
        )
        print(
            f"Final records: {cleaning_report['final_records']}"
        )
        print(
            f"Removed records: {cleaning_report['total_records_removed']}"
        )
        print("Validation: passed")

    # Reconstruct the DatasetDict with all original splits.
    cleaned_dataset = DatasetDict(cleaned_splits)

    # Create output directories.
    INTERIM_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the cleaned dataset separately from the raw dataset.
    print("\nSaving cleaned dataset...")

    cleaned_dataset.save_to_disk(
        str(INTERIM_DATA_PATH)
    )

    # Reload it to verify that it was saved successfully.
    reloaded_dataset = load_from_disk(
        str(INTERIM_DATA_PATH)
    )

    for split_name in cleaned_dataset:
        if len(reloaded_dataset[split_name]) != len(
            cleaned_dataset[split_name]
        ):
            raise RuntimeError(
                f"Saved row count mismatch for split: {split_name}"
            )

    # Generate the JSON cleaning report.
    report = {
        "project": "Serviq",
        "dataset": (
            "bitext/"
            "Bitext-customer-support-llm-chatbot-training-dataset"
        ),
        "processed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "raw_dataset_path": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
        "cleaned_dataset_path": str(
            INTERIM_DATA_PATH.relative_to(PROJECT_ROOT)
        ),
        "cleaning_policy": {
            "malformed_placeholders": malformed_policy,
            "length_anomalies": "flag_only",
            "exact_duplicates": "remove",
            "missing_conversation_fields": "remove",
            "whitespace": "normalize",
        },
        "splits": split_reports,
        "save_verification": {
            "reloaded_successfully": True,
            "split_names_match": (
                set(cleaned_dataset.keys())
                == set(reloaded_dataset.keys())
            ),
            "row_counts_match": all(
                len(cleaned_dataset[name])
                == len(reloaded_dataset[name])
                for name in cleaned_dataset
            ),
        },
    }

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nPreprocessing completed successfully.")
    print(f"Cleaned dataset: {INTERIM_DATA_PATH}")
    print(f"Cleaning report: {REPORT_PATH}")

    return report

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess the Serviq customer-support dataset."
    )

    parser.add_argument(
        "--malformed-policy",
        choices=["keep", "drop"],
        default="keep",
        help="Keep or remove records with malformed placeholders.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing cleaned dataset.",
    )

    args = parser.parse_args()

    preprocess_dataset(
        malformed_policy=args.malformed_policy,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
