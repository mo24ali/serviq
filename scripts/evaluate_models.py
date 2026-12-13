"""Run matched held-out evaluation for base, LoRA and QLoRA artifacts."""
import argparse
import json
from pathlib import Path
from datasets import load_from_disk

from serviq.evaluation.evaluate import evaluate_model
from serviq.models.load_model import load_model
from serviq.models.load_tokenizer import load_tokenizer
from serviq.utils.config import load_config, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "lora", "qlora"], choices=["base", "lora", "qlora"])
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    cfg, model_cfg = load_config("evaluation_config"), load_config("model_config")
    dataset_path = PROJECT_ROOT / "data/processed/bitext_conversations"
    dataset = load_from_disk(str(dataset_path))[cfg["split"]]
    if cfg["num_samples"]:
        dataset = dataset.select(range(min(cfg["num_samples"], len(dataset))))
    summaries = {}
    for kind in args.models:
        adapter = None if kind == "base" else str(PROJECT_ROOT / "artifacts/adapters" / kind)
        if adapter and not (PROJECT_ROOT / "artifacts/adapters" / kind / "adapter_config.json").exists():
            raise FileNotFoundError(f"Downloaded {kind} adapter not found at {adapter}")
        model = load_model(model_cfg, adapter)
        tokenizer = load_tokenizer(model_cfg)
        summaries[kind] = evaluate_model(model, tokenizer, dataset, model_name=kind,
                       max_samples=args.max_samples or cfg["num_samples"],
                       max_new_tokens=cfg["max_new_tokens"], output_dir=cfg["output_dir"])
        del model, tokenizer
    output = PROJECT_ROOT / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    comparison = {"artifact_origin": cfg["artifact_origin"], "matched_split": cfg["split"],
                  "models": {name: {"examples": value["examples"], "metrics": value["metrics"]}
                             for name, value in summaries.items()}}
    (output / "three_way_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
