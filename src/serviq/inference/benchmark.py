"""Small, dependency-light benchmark utilities for inference engines."""

from time import perf_counter


def benchmark_generation(generate, cases, warmup=1):
    """Measure per-request latency and tokens/second for an iterable of cases.

    ``generate(case)`` must return response text; warm-up results are excluded.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("At least one benchmark case is required")
    for case in cases[:max(0, warmup)]:
        generate(case)
    durations, outputs = [], []
    for case in cases:
        start = perf_counter()
        output = generate(case)
        durations.append(perf_counter() - start)
        outputs.append(str(output))
    total = sum(durations)
    words = sum(len(text.split()) for text in outputs)
    return {
        "requests": len(cases),
        "total_seconds": round(total, 4),
        "mean_latency_seconds": round(total / len(cases), 4),
        "words_per_second": round(words / total, 2) if total else 0.0,
        "outputs": outputs,
    }
