from typing import Any

import pandas as pd


# Columns expected in the original Bitext dataset
EXPECTED_COLUMNS = [
    "flags",
    "instruction",
    "category",
    "intent",
    "response",
]

# Fields that must contain usable text for a conversation
REQUIRED_FIELDS = [
    "instruction",
    "response",
]


def validate_columns(df: pd.DataFrame) -> None:
    """
    Verify that all expected dataset columns are present.

    Raises:
        ValueError: If one or more expected columns are missing.
    """
    missing_columns = [
        column for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def validate_dataset(
    df: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Any]]:
    """
    Inspect the dataset without modifying it.

    Returns:
        invalid_mask: Boolean mask identifying invalid rows.
        report: Summary of structural and data-quality checks.
    """
    validate_columns(df)

    # Start by assuming every row is valid
    invalid_mask = pd.Series(False, index=df.index)

    report = {
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {},
        "empty_strings": {},
        "invalid_types": {},
        "invalid_records": 0,
    }

    # Check every expected column for missing values and empty strings
    for column in EXPECTED_COLUMNS:
        missing_count = int(df[column].isna().sum())

        empty_count = int(
            df[column]
            .map(lambda value: isinstance(value, str) and not value.strip())
            .sum()
        )

        report["missing_values"][column] = missing_count
        report["empty_strings"][column] = empty_count

    # A conversation is invalid if its instruction or response
    # is missing, empty, or not a string.
    for column in REQUIRED_FIELDS:
        missing_mask = df[column].isna()

        non_string_mask = ~df[column].map(
            lambda value: isinstance(value, str)
        )

        empty_mask = df[column].map(
            lambda value: isinstance(value, str) and not value.strip()
        )

        invalid_column_mask = (
            missing_mask | non_string_mask | empty_mask
        )

        invalid_mask |= invalid_column_mask

        report["invalid_types"][column] = int(
            (non_string_mask & ~missing_mask).sum()
        )

    report["invalid_records"] = int(invalid_mask.sum())
    report["valid_records"] = int(len(df) - invalid_mask.sum())

    return invalid_mask, report