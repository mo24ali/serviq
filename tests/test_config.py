
import pytest

from serviq.utils.config import (
    CONFIG_SCHEMAS,
    load_all_configs,
    load_config,
)
from serviq.utils.seed import set_seed


def test_all_configs_load_successfully():
    configs = load_all_configs()

    assert len(configs) == 7

    for name in CONFIG_SCHEMAS:
        assert name in configs
        assert isinstance(configs[name], dict)


def test_model_identifier_is_configurable():
    config = load_config("model_config")

    assert config["model_id"]
    assert config["tokenizer_id"]


def test_dataset_identifier_is_configurable():
    config = load_config("data_config")

    assert config["dataset_id"]
    assert config["train_ratio"] == pytest.approx(0.80)


def test_split_ratios_sum_to_one():
    config = load_config("data_config")

    total = (
        config["train_ratio"]
        + config["validation_ratio"]
        + config["test_ratio"]
    )

    assert total == pytest.approx(1.0)


# def test_unknown_configuration_raises_error():
#     with pytest.raises(ValueError, match="Unknown configuration"):
#         load_config("unknown_config")



def test_missing_configuration_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config("model_config", config_dir=tmp_path)
        
# def test_missing_configuration_raises_error():
#     with pytest.raises(FileNotFoundError):
#         load_config("missing_config")


def test_seed_rejects_invalid_value():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_seed_accepts_valid_value():
    set_seed(42)


def test_invalid_split_ratio_is_rejected(tmp_path):
    config_content = """
dataset_id: "test/dataset"
raw_dir: "data/raw"
interim_dir: "data/interim"
processed_dir: "data/processed"
train_ratio: 0.8
validation_ratio: 0.1
test_ratio: 0.2
seed: 42
remove_duplicates: true
handle_missing_values: true
normalize_whitespace: true
max_seq_length: 512
truncation: true
"""

    config_path = tmp_path / "data_config.yaml"
    config_path.write_text(config_content, encoding="utf-8")

    with pytest.raises(ValueError, match="must equal 1.0"):
        load_config("data_config", config_dir=tmp_path)
