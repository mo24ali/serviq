"""Small, dependency-light benchmark utilities for inference engines."""

from time import perf_counter
import json
from pathlib import Path


def benchmark_generation(generate, cases, warmup=1):
    """Measure per-request latency and tokens/second for an iterable of cases.

    ``generate(case)`` must return response text; warm-up results are excluded.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("At least one benchmark case is required")
    for case in cases[:max(0, warmup)]:
        generate(case)
    durations, first_token, outputs = [], [], []
    for case in cases:
        start = perf_counter()
        output = generate(case)
        elapsed = perf_counter() - start
        durations.append(elapsed)
        # Non-streaming engines expose completion only; this is a conservative
        # TTFT proxy and is labelled as such in the report.
        first_token.append(elapsed)
        outputs.append(str(output))
    total = sum(durations)
    words = sum(len(text.split()) for text in outputs)
    return {
        "requests": len(cases),
        "total_seconds": round(total, 4),
        "mean_latency_seconds": round(total / len(cases), 4),
        "mean_ttft_seconds": round(sum(first_token) / len(first_token), 4),
        "ttft_method": "completion latency proxy (engine API is non-streaming)",
        "words_per_second": round(words / total, 2) if total else 0.0,
        "outputs": outputs,
    }


def save_benchmark(results, path="artifacts/benchmarks/latest.json", metadata=None):
    output = {"metadata": metadata or {}, "results": results}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return destination
