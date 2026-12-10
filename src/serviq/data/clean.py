
import re
from typing import Any

import pandas as pd


# The dataset schema: these columns must exist.
REQUIRED_COLUMNS = [
    "flags",
    "instruction",
    "category",
    "intent",
    "response",
]

# These two fields are essential for a conversational training example.
CONVERSATION_COLUMNS = ["instruction", "response"]

TEXT_COLUMNS = ["instruction", "response"]

# Expected placeholder format: {{Placeholder Name}}
VALID_PLACEHOLDER_PATTERN = re.compile(r"\{\{[^{}]+\}\}")


def normalize_text(text: str) -> str:
    """
    Normalize unnecessary whitespace while preserving paragraphs.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def has_malformed_placeholder(text: str) -> bool:
    """
    Detect unmatched or nested braces.

    Valid placeholders such as {{Order Number}} are preserved.
    This function only flags records; it does not modify them.
    """
    remaining = VALID_PLACEHOLDER_PATTERN.sub("", text)

    return "{" in remaining or "}" in remaining


def detect_length_anomalies(
    df: pd.DataFrame,
    columns=TEXT_COLUMNS,
):
    """
    Detect unusually short or long messages using the IQR method.

    Anomalies are flagged, not automatically removed.
    """
    length_stats = {}
    anomaly_mask = pd.Series(False, index=df.index)

    for column in columns:
        lengths = df[column].str.len()

        q1 = lengths.quantile(0.25)
        q3 = lengths.quantile(0.75)
        iqr = q3 - q1

        lower_bound = max(0, q1 - 1.5 * iqr)
        upper_bound = q3 + 1.5 * iqr

        short_mask = lengths < lower_bound
        long_mask = lengths > upper_bound

        column_anomaly_mask = short_mask | long_mask
        anomaly_mask |= column_anomaly_mask

        length_stats[column] = {
            "mean_characters": round(float(lengths.mean()), 2),
            "median_characters": round(float(lengths.median()), 2),
            "minimum_characters": int(lengths.min()),
            "maximum_characters": int(lengths.max()),
            "q1": round(float(q1), 2),
            "q3": round(float(q3), 2),
            "iqr": round(float(iqr), 2),
            "lower_bound": round(float(lower_bound), 2),
            "upper_bound": round(float(upper_bound), 2),
            "short_anomalies": int(short_mask.sum()),
            "long_anomalies": int(long_mask.sum()),
        }

    return length_stats, anomaly_mask


def clean_dataset(
    df: pd.DataFrame,
    malformed_policy: str = "keep",
):
    """
    Clean a DataFrame and return:
        cleaned_df
        cleaning_report

    malformed_policy:
        "keep" - retain malformed-placeholder records and report them.
        "drop" - remove those records and report them.

    Length anomalies are always retained and reported.
    """

    if malformed_policy not in {"keep", "drop"}:
        raise ValueError(
            "malformed_policy must be either 'keep' or 'drop'."
        )

    cleaned_df = df.copy(deep=True)
    initial_count = len(cleaned_df)

    # 1. Validate the dataset schema.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in cleaned_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 2. Identify missing, empty, or non-string conversation fields.
    invalid_mask = pd.Series(False, index=cleaned_df.index)

    for column in CONVERSATION_COLUMNS:
        invalid_mask |= cleaned_df[column].isna()
        invalid_mask |= ~cleaned_df[column].map(
            lambda value: isinstance(value, str)
        )
        invalid_mask |= cleaned_df[column].map(
            lambda value: isinstance(value, str)
            and not value.strip()
        )

    invalid_records_removed = int(invalid_mask.sum())
    cleaned_df = cleaned_df.loc[~invalid_mask].copy()

    # 3. Normalize whitespace in conversational text.
    normalization_stats = {}

    for column in TEXT_COLUMNS:
        original = cleaned_df[column].copy()

        cleaned_df[column] = original.map(normalize_text)

        modified_count = int(
            (original != cleaned_df[column]).sum()
        )

        normalization_stats[column] = {
            "modified_records": modified_count
        }

    # 4. Remove exact duplicate rows after normalization.
    duplicate_count = int(cleaned_df.duplicated().sum())

    cleaned_df = cleaned_df.drop_duplicates().copy()

    # 5. Detect malformed placeholders.
    malformed_mask = (
        cleaned_df["instruction"].map(has_malformed_placeholder)
        | cleaned_df["response"].map(has_malformed_placeholder)
    )

    malformed_count = int(malformed_mask.sum())

    malformed_indices = [
        str(index)
        for index in cleaned_df.index[malformed_mask]
    ]

    if malformed_policy == "drop":
        cleaned_df = cleaned_df.loc[~malformed_mask].copy()

    # 6. Detect length anomalies without deleting records.
    length_stats, anomaly_mask = detect_length_anomalies(
        cleaned_df
    )

    anomaly_count = int(anomaly_mask.sum())

    anomaly_indices = [
        str(index)
        for index in cleaned_df.index[anomaly_mask]
    ]

    # 7. Build the cleaning report.
    final_count = len(cleaned_df)

    cleaning_report: dict[str, Any] = {
        "initial_records": initial_count,
        "invalid_records_removed": invalid_records_removed,
        "exact_duplicates_removed": duplicate_count,
        "malformed_placeholder_records_detected": malformed_count,
        "malformed_placeholder_policy": malformed_policy,
        "malformed_placeholder_records_removed": (
            malformed_count if malformed_policy == "drop" else 0
        ),
        "malformed_placeholder_record_indices": malformed_indices,
        "length_anomaly_records_detected": anomaly_count,
        "length_anomaly_record_indices": anomaly_indices,
        "length_statistics": length_stats,
        "normalization": normalization_stats,
        "final_records": final_count,
        "total_records_removed": initial_count - final_count,
    }

    return cleaned_df, cleaning_report


def validate_cleaned_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the cleaned conversational dataset.
    Raises ValueError if required checks fail.
    """

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    for column in CONVERSATION_COLUMNS:
        if df[column].isna().any():
            raise ValueError(
                f"Null values found in {column}."
            )

        if not df[column].map(
            lambda value: isinstance(value, str)
        ).all():
            raise ValueError(
                f"Non-string values found in {column}."
            )

        if df[column].str.strip().eq("").any():
            raise ValueError(
                f"Empty values found in {column}."
            )

    return {
        "required_columns_present": True,
        "conversation_fields_are_strings": True,
        "no_missing_conversation_fields": True,
        "no_empty_conversation_fields": True,
        "exact_duplicates_remaining": int(df.duplicated().sum()),
    }
