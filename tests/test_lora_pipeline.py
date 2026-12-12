import json

import pytest
from datasets import Dataset

from serviq.evaluation.compare_models import build_comparison, write_comparison_reports
from serviq.models.quantization import create_quantization_config, resolve_compute_dtype
from serviq.training.callbacks import TrainingMonitorCallback
from serviq.training.save_adapter import save_adapter
from serviq.training.train_lora import (
    _training_arguments,
    load_training_datasets,
    prepare_prompt_completion,
)
from serviq.utils.config import load_all_configs, load_config


def test_lora_qlora_and_training_configs_validate():
    configs = load_all_configs()
    assert configs["lora_config"]["r"] == configs["qlora_config"]["r"] == 8
    assert configs["qlora_config"]["bnb_4bit_quant_type"] == "nf4"
    assert configs["training_config"]["completion_only_loss"] is True


def test_dataset_is_prompt_completion_and_excludes_test_split():
    datasets = load_training_datasets()
    assert set(datasets) == {"train", "validation"}
    assert datasets["train"].column_names == ["prompt", "completion"]
    row = datasets["train"][0]
    assert row["prompt"][-1]["role"] == "user"
    assert row["completion"][-1]["role"] == "assistant"


def test_prompt_completion_rejects_invalid_turn():
    data = Dataset.from_list([{"messages": [{"role": "assistant", "content": "answer"}]}])
    with pytest.raises(ValueError, match="end with an assistant"):
        prepare_prompt_completion(data)


def test_quantization_configuration_uses_nf4_double_quant():
    settings = load_config("qlora_config")
    if not __import__("torch").cuda.is_available():
        pytest.skip("BitsAndBytesConfig helper requires CUDA")
    bnb, dtype_name = create_quantization_config(settings)
    assert bnb.load_in_4bit
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant
    assert dtype_name in {"float16", "bfloat16"}


def test_training_arguments_enable_completion_only_loss(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = load_config("training_config")
    args = _training_arguments(config, tmp_path)
    assert args.completion_only_loss is True
    assert args.output_dir == str(tmp_path)
    assert args.max_length == config["max_length"]


def test_non_finite_training_loss_is_rejected():
    callback = TrainingMonitorCallback()
    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        callback.on_log(None, type("State", (), {"global_step": 2})(), None, {"loss": float("nan")})


def test_adapter_and_report_saving(tmp_path):
    class Trainer:
        def __init__(self):
            self.state = type("State", (), {"log_history": [{"loss": 1.2}]})()

        def save_model(self, path):
            from pathlib import Path

            Path(path).mkdir(parents=True)
            (Path(path) / "adapter_config.json").write_text("{}")

    class Tokenizer:
        def save_pretrained(self, path):
            from pathlib import Path

            (Path(path) / "tokenizer_config.json").write_text("{}")

    output = save_adapter(Trainer(), Tokenizer(), tmp_path, {"eval_loss": 0.9})
    assert (output / "adapter_config.json").exists()
    assert json.loads((tmp_path / "training_metrics.json").read_text())["eval_loss"] == 0.9


def test_comparison_keeps_missing_values_unavailable(tmp_path):
    result = build_comparison({"training_loss": 1.1}, None)
    assert result["training_loss"] == {"lora": 1.1, "qlora": None}
    write_comparison_reports(tmp_path)
    assert (tmp_path / "lora_vs_qlora.json").exists()
    assert (tmp_path / "lora_vs_qlora.csv").exists()
    assert (tmp_path / "comparison_report.md").exists()


def test_compute_dtype_does_not_accept_unknown_value():
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_compute_dtype("int8")
