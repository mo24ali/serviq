
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from serviq.inference import (
    MODEL_NAME,
    load_model,
    load_tokenizer,
    generate_response,
    get_gpu_memory,
)


EVALUATION_FILE = (
    PROJECT_ROOT / "data/processed/evaluation/baseline_evaluation.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports/baseline"
OUTPUT_FILE = OUTPUT_DIR / "evaluation_results.json"

SYSTEM_PROMPT = (
    "You are Serviq, a professional customer support assistant. "
    "Provide clear, helpful and concise responses. "
    "Never invent order details or claim to have performed actions "
    "you cannot perform. Ask for clarification when necessary."
)

GENERATION_CONFIG = {
    "max_new_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9,
    "do_sample": False,
}


def save_results(results, metadata):
    """Save results after every example to protect completed work."""

    report = {
        "metadata": metadata,
        "results": results,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)


def main():
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(EVALUATION_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(EVALUATION_FILE, "r", encoding="utf-8") as f:
        evaluation_data = json.load(f)

    print(f"Evaluation examples: {len(evaluation_data)}")
    print(f"Model: {MODEL_NAME}")

    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer()

    print("Loading model...")
    model_start = time.perf_counter()
    model = load_model()
    model_load_time = time.perf_counter() - model_start

    print(f"Model loaded in {model_load_time:.2f} seconds")
    print("Device:", next(model.parameters()).device)
    print("Precision:", next(model.parameters()).dtype)

    results = []

    metadata = {
        "model": MODEL_NAME,
        "architecture": model.config.model_type,
        "precision": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "model_loading_time_seconds": round(model_load_time, 3),
        "generation_config": GENERATION_CONFIG,
        "number_of_test_cases": len(evaluation_data),
        "decoding_strategy": "greedy",
        "gpu_memory": None,
    }

    for i, example in enumerate(evaluation_data, start=1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
        ]

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        response = generate_response(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            **GENERATION_CONFIG,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = time.perf_counter() - start_time

        result = {
            "id": example["id"],
            "category": example["category"],
            "intent": example["intent"],
            "question": example["question"],
            "reference_response": example["reference_response"],
            "generated_response": response,
            "latency_seconds": round(latency, 3),
            "generated_words": len(response.split()),
        }

        results.append(result)

        metadata["gpu_memory"] = get_gpu_memory()
        save_results(results, metadata)

        print(f"\n[{i}/{len(evaluation_data)}] {example['id']}")
        print("Category:", example["category"])
        print(f"Latency: {latency:.2f}s")
        print("Response:", response[:250])

    latencies = [item["latency_seconds"] for item in results]

    metadata.update({
        "average_latency_seconds": round(
            sum(latencies) / len(latencies), 3
        ),
        "minimum_latency_seconds": min(latencies),
        "maximum_latency_seconds": max(latencies),
        "gpu_memory": get_gpu_memory(),
    })

    save_results(results, metadata)

    print("\n" + "=" * 60)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 60)
    print("Test cases:", len(results))
    print("Average latency:", metadata["average_latency_seconds"], "s")
    print("Minimum latency:", metadata["minimum_latency_seconds"], "s")
    print("Maximum latency:", metadata["maximum_latency_seconds"], "s")
    print("GPU memory:", metadata["gpu_memory"])
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
