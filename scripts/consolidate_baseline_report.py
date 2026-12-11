
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports/baseline"

with open(REPORT_DIR / "baseline_report.json", encoding="utf-8") as f:
    performance = json.load(f)

with open(REPORT_DIR / "evaluation_results.json", encoding="utf-8") as f:
    evaluation = json.load(f)

with open(REPORT_DIR / "text_metrics.json", encoding="utf-8") as f:
    text_metrics = json.load(f)

final_report = {
    "experiment": "Pretrained Qwen Baseline Evaluation",
    "model": performance["model"],
    "dataset": "Bitext Customer Support",
    "evaluation_split": "test",
    "number_of_test_cases": len(evaluation["results"]),
    "generation_config": evaluation["metadata"]["generation_config"],
    "performance": {
        "average_latency_seconds":
            evaluation["metadata"]["average_latency_seconds"],
        "minimum_latency_seconds":
            evaluation["metadata"]["minimum_latency_seconds"],
        "maximum_latency_seconds":
            evaluation["metadata"]["maximum_latency_seconds"],
        "gpu_memory":
            evaluation["metadata"]["gpu_memory"],
    },
    "text_metrics": text_metrics["metrics"],
    "limitations": [
        "Some responses are generic and lack specific guidance.",
        "Some answers contain irrelevant recommendations.",
        "Some responses may be incomplete due to generation limits.",
        "The model may request unnecessary personal information.",
        "Lexical similarity metrics do not directly measure factual correctness."
    ]
}

output_path = REPORT_DIR / "final_baseline_report.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_report, f, indent=4, ensure_ascii=False)

print(json.dumps(final_report, indent=4))
print("\nFinal report saved:", output_path)
