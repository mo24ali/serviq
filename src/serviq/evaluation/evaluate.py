"""Held-out generation evaluation with explicit artifact provenance."""

import json
from pathlib import Path

from serviq.evaluation.metrics import calculate_text_metrics, calculate_bertscore
from serviq.evaluation.human_evaluation import write_rubric_template
from serviq.evaluation.hallucination_analysis import analyze_hallucinations
from serviq.models.generate import generate_response


def evaluate_model(model, tokenizer, dataset, *, model_name, max_samples=None,
                   max_new_tokens=128, output_dir="reports/evaluation"):
    rows = list(dataset)
    if max_samples:
        rows = rows[:max_samples]
    references, predictions, review = [], [], []
    for index, row in enumerate(rows):
        messages = row.get("messages")
        if not messages:
            raise ValueError("Dataset row is missing formatted messages")
        reference = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), None)
        if not reference:
            raise ValueError(f"Row {index} has no assistant reference")
        prediction = generate_response(model, tokenizer, messages[:-1],
                                       {"max_new_tokens": max_new_tokens, "do_sample": False})
        references.append(reference)
        predictions.append(prediction)
        review.append({"model": model_name, "instruction": messages[-1]["content"],
                       "reference": reference, "prediction": prediction})
    result = {"model": model_name, "artifact_origin": "downloaded/pretrained artifact; not trained locally",
              "examples": len(rows), "metrics": calculate_text_metrics(references, predictions),
              "predictions": review,
              "hallucination_triage": analyze_hallucinations(review)}
    try:
        result["metrics"].update(calculate_bertscore(references, predictions))
    except (ImportError, OSError) as exc:
        result["bertscore_unavailable"] = str(exc)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("/", "_")
    (destination / f"{safe_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_rubric_template(review, destination / f"{safe_name}_human_review.csv")
    return result
