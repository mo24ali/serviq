"""Side-by-side base/adapter inference using identical prompt settings."""

import gc
import random
import statistics
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM

from serviq.evaluation.metrics import calculate_text_metrics
from serviq.inference.transformers_engine import generate_response
from serviq.models.load_tokenizer import load_tokenizer
from serviq.training.save_adapter import write_json
from serviq.utils.config import PROJECT_ROOT, load_config

SYSTEM_PROMPT = "You are a helpful, accurate customer support assistant. Ask for clarification when needed."
TEST_CASES = [
    ("order_cancellation", "I need to cancel my order. What information do you need?"),
    ("refund_request", "My order arrived damaged. How can I request a refund?"),
    ("payment_problem", "My card was charged twice for one purchase. Can you help?"),
    ("delivery_delay", "My package is late and the tracking has not updated. What should I do?"),
    ("account_problem", "I cannot access my customer account. How can I recover it?"),
    ("password_recovery", "I forgot my password and the reset email has not arrived."),
    ("order_tracking", "Where can I find the tracking information for my order?"),
]
TEST_DATASET_PATH = PROJECT_ROOT / "data/processed/bitext_tokenized"


def _memory_snapshot():
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    }


def _load_test_cases(sample_count: int, seed: int):
    if not TEST_DATASET_PATH.exists():
        raise FileNotFoundError(f"Prepared evaluation dataset not found: {TEST_DATASET_PATH}")
    data = load_from_disk(str(TEST_DATASET_PATH))
    if "test" not in data:
        raise ValueError("Prepared evaluation dataset has no test split")
    test = data["test"]
    if "messages" not in test.column_names:
        raise ValueError("Test split must contain conversational messages")
    indices = list(range(len(test)))
    random.Random(seed).shuffle(indices)
    selected = []
    for index in indices[:min(sample_count, len(indices))]:
        messages = test[index]["messages"]
        user_turns = [message["content"] for message in messages if message["role"] == "user"]
        assistant_turns = [message["content"] for message in messages if message["role"] == "assistant"]
        if user_turns and assistant_turns:
            selected.append((f"test-{index}", user_turns[-1], assistant_turns[-1]))
    return selected


def _evaluate_one_model(model, tokenizer, generation, adapter_name, cases):
    records = []
    for case_id, question, reference in cases:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        start = time.perf_counter()
        response = generate_response(model, tokenizer, messages, **generation)
        latency = time.perf_counter() - start
        records.append({
            "case_id": case_id,
            "prompt": messages,
            "response": response,
            "reference_response": reference,
            "latency_seconds": round(latency, 4),
        })
    valid = [row for row in records if row["reference_response"]]
    metrics = calculate_text_metrics(
        [row["reference_response"] for row in valid],
        [row["response"] for row in valid],
    ) if valid else None
    return {
        "model": adapter_name,
        "results": records,
        "mean_inference_latency_seconds": round(
            statistics.mean(row["latency_seconds"] for row in records), 4
        ),
        "gpu_memory": _memory_snapshot(),
        "evaluation_metrics": metrics,
    }


def validate_lora_inference(
    adapter_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    model_name: str | None = None,
    generation: dict | None = None,
    adapter_label: str = "lora",
):
    """Evaluate a saved adapter and original base on the same seven questions."""
    adapter_path = Path(adapter_path)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Saved adapter not found: {adapter_path}")
    model_config = load_config("model_config")
    evaluation = load_config("evaluation_config")
    base_name = model_name or model_config["model_id"]
    adapter_config = PeftConfig.from_pretrained(adapter_path)
    configured_base = getattr(adapter_config, "base_model_name_or_path", None)
    if configured_base and configured_base != base_name:
        raise ValueError(f"Adapter expects base {configured_base!r}, got {base_name!r}")
    tokenizer = load_tokenizer(model_config)
    settings = generation or {
        "max_new_tokens": evaluation["max_new_tokens"],
        "do_sample": evaluation["do_sample"],
    }
    evaluation_cases = [(case_id, question, None) for case_id, question in TEST_CASES]
    evaluation_cases.extend(
        _load_test_cases(evaluation["num_samples"], load_config("data_config")["seed"])
    )
    results = {}
    if adapter_label not in {"lora", "qlora"}:
        raise ValueError("adapter_label must be 'lora' or 'qlora'")
    for variant in ("base", adapter_label):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        base = AutoModelForCausalLM.from_pretrained(
            base_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=model_config["trust_remote_code"],
        )
        model = PeftModel.from_pretrained(base, str(adapter_path)) if variant == "lora" else base
        model.eval()
        results[variant] = _evaluate_one_model(model, tokenizer, settings, variant, evaluation_cases)
        del model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    paired = []
    for base_row, adapter_row in zip(results["base"]["results"], results[adapter_label]["results"]):
        paired.append({
            "case_id": base_row["case_id"],
            "prompt": base_row["prompt"],
            "reference_response": base_row["reference_response"],
            "base_response": base_row["response"],
            f"{adapter_label}_response": adapter_row["response"],
            "base_latency_seconds": base_row["latency_seconds"],
            f"{adapter_label}_latency_seconds": adapter_row["latency_seconds"],
            "qualitative_observation": None,
        })
    output_dir = Path(output_dir or (PROJECT_ROOT / "reports" / adapter_label / "inference"))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "inference_results.json", results)
    report = {
        "base_model": base_name,
        "adapter_path": str(adapter_path),
        "generation_settings": settings,
        "test_case_count": len(paired),
        "held_out_test_split_samples": len(evaluation_cases) - len(TEST_CASES),
        "evaluation_metrics": results[adapter_label]["evaluation_metrics"],
        "mean_inference_latency_seconds": results[adapter_label]["mean_inference_latency_seconds"],
        "gpu_memory": {key: results[key]["gpu_memory"] for key in results},
        "qualitative_observations": "Not annotated; review paired outputs before drawing quality conclusions.",
    }
    write_json(output_dir / "inference_report.json", report)
    write_json(output_dir / f"base_vs_{adapter_label}_comparison.json", paired)
    return report
