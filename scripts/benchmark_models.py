"""Matched local Transformers and OpenAI-compatible vLLM benchmark."""
import argparse
import json
from pathlib import Path
import requests

from datasets import load_from_disk
from serviq.inference.benchmark import benchmark_generation, save_benchmark
from serviq.models.load_model import load_model
from serviq.models.load_tokenizer import load_tokenizer
from serviq.models.generate import generate_response
from serviq.utils.config import load_config, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["transformers", "vllm", "both"], default="both")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1/chat/completions")
    args = parser.parse_args()
    cfg = load_config("inference_config")
    ds = load_from_disk(str(PROJECT_ROOT / "data/processed/bitext_conversations"))["test"]
    cases = [r["messages"][:-1] for r in list(ds.select(range(min(args.samples, len(ds))))) if r.get("messages")]
    results = {}
    if args.engine in ("transformers", "both"):
        model_cfg = load_config("model_config")
        adapter = cfg["adapter_path"] if cfg["use_adapter"] else None
        model, tokenizer = load_model(model_cfg, adapter), load_tokenizer(model_cfg)
        results["transformers"] = benchmark_generation(
            lambda m: generate_response(model, tokenizer, m, {"max_new_tokens": cfg["max_new_tokens"], "do_sample": False}), cases)
    if args.engine in ("vllm", "both"):
        def request(messages):
            response = requests.post(args.vllm_url, json={"model": "serviq", "messages": messages,
                                      "max_tokens": cfg["max_new_tokens"], "temperature": 0}, timeout=180)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        results["vllm"] = benchmark_generation(request, cases)
    metadata = {"artifact_origin": "downloaded pretrained/adapters; not a local fine-tuning run",
                "sample_count": len(cases), "vllm_url": args.vllm_url}
    save_benchmark(results, metadata=metadata)
    print(json.dumps({k: {x: v for x, v in value.items() if x != "outputs"} for k, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
