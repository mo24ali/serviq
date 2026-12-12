"""Adapter and training-report persistence helpers."""

import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, data: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)
    return target


def save_adapter(trainer, tokenizer, output_dir: str | Path, metrics: dict):
    output_dir = Path(output_dir)
    adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    write_json(output_dir / "training_metrics.json", metrics)
    write_json(output_dir / "training_logs.json", trainer.state.log_history)
    return adapter_dir
