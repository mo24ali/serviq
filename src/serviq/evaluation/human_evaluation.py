"""Human review rubric template generation."""

import csv


RUBRIC = {"relevance": "1-5: addresses the customer request", "correctness": "1-5: correct and supported",
          "coherence": "1-5: clear, consistent response", "quality": "1-5: helpful and professional",
          "factuality": "1-5: no unsupported claims", "hallucination": "yes/no: unsupported factual claim"}


def write_rubric_template(records, path):
    """Write anonymized predictions with blank reviewer scores."""
    fields = ["sample_id", "model", "instruction", "reference", "prediction", *RUBRIC]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow({"sample_id": record.get("sample_id", index), **record})
    return path
