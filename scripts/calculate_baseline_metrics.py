
import json
from pathlib import Path

from serviq.evaluation.metrics import calculate_text_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "reports/baseline/evaluation_results.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports/baseline/text_metrics.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        report = json.load(f)

    results = report["results"]

    references = [
        item["reference_response"] for item in results
    ]

    predictions = [
        item["generated_response"] for item in results
    ]

    metrics = calculate_text_metrics(
        references,
        predictions,
    )

    metrics_report = {
        "model": report["metadata"]["model"],
        "number_of_test_cases": len(results),
        "metrics": metrics,
        "metric_definitions": {
            "BLEU": "Corpus-level n-gram precision with brevity penalty.",
            "ROUGE-1": "Average unigram F1 overlap.",
            "ROUGE-2": "Average bigram F1 overlap.",
            "ROUGE-L": "Average longest-common-subsequence F1 overlap.",
        },
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            metrics_report,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("=" * 50)
    print("BASELINE TEXT METRICS")
    print("=" * 50)

    for name, value in metrics.items():
        print(f"{name.upper():10s}: {value:.4f}")

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
