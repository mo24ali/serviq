"""LoRA/QLoRA model comparison report generation."""

import csv
from pathlib import Path

from serviq.training.save_adapter import write_json
from serviq.utils.config import PROJECT_ROOT

METRICS = (
    "training_duration_seconds",
    "peak_allocated_gpu_memory_gb",
    "peak_reserved_gpu_memory_gb",
    "training_loss",
    "validation_loss",
    "mean_inference_latency_seconds",
    "evaluation_metrics",
)


def _read_json(path):
    import json

    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_comparison(lora_report, qlora_report, lora_inference=None, qlora_inference=None):
    """Build comparison values, preserving missing experiment results as null."""
    rows = {}
    for key in METRICS:
        lo = (lora_report or {}).get(key)
        qo = (qlora_report or {}).get(key)
        if key == "mean_inference_latency_seconds":
            lo = (lora_inference or {}).get(key)
            qo = (qlora_inference or {}).get(key)
        if key == "evaluation_metrics":
            lo = (lora_inference or {}).get(key)
            qo = (qlora_inference or {}).get(key)
        rows[key] = {"lora": lo, "qlora": qo}
    rows["quantization"] = {"lora": "none", "qlora": "4-bit NF4"}
    rows["training_stability"] = {
        "lora": (lora_report or {}).get("training_stability", "not recorded"),
        "qlora": (qlora_report or {}).get("training_stability", "not recorded"),
    }
    rows["response_quality"] = {
        "lora": (lora_inference or {}).get("qualitative_observations", "not evaluated"),
        "qlora": (qlora_inference or {}).get("qualitative_observations", "not evaluated"),
    }
    return rows


def write_comparison_reports(output_dir: str | Path | None = None):
    output_dir = Path(output_dir or PROJECT_ROOT / "reports/comparison")
    lora_path = PROJECT_ROOT / "artifacts/lora_full/experiment_report.json"
    qlora_path = PROJECT_ROOT / "artifacts/qlora/experiment_report.json"
    lora_infer_path = PROJECT_ROOT / "reports/lora/inference/inference_report.json"
    qlora_infer_path = PROJECT_ROOT / "reports/qlora/inference/inference_report.json"
    comparison = build_comparison(
        _read_json(lora_path), _read_json(qlora_path),
        _read_json(lora_infer_path), _read_json(qlora_infer_path),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "lora_vs_qlora.json", comparison)
    with (output_dir / "lora_vs_qlora.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Metric", "LoRA", "QLoRA"])
        for name, values in comparison.items():
            writer.writerow([name, _display(values["lora"]), _display(values["qlora"])])
    lines = ["# LoRA vs QLoRA comparison", "", "Values are taken from saved experiment reports. Missing results are shown as `not available`; no results are inferred.", "", "| Metric | LoRA | QLoRA |", "|---|---:|---:|"]
    for name, values in comparison.items():
        lines.append(f"| {name.replace('_', ' ').title()} | {_display(values['lora'])} | {_display(values['qlora'])} |")
    lines += ["", "## Interpretation", "", "QLoRA trades quantized base weights and potentially lower memory use for quantization/dequantization overhead. Compare measured losses, runtime, latency, and human-reviewed outputs before choosing a winner."]
    (output_dir / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison


def _display(value):
    if value is None:
        return "not available"
    if isinstance(value, (dict, list)):
        import json

        return json.dumps(value, ensure_ascii=False)
    return value
