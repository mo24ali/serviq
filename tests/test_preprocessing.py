import pandas as pd
import pytest

from serviq.data.clean import clean_dataset, normalize_text, has_malformed_placeholder


def test_clean_normalizes_and_drops_invalid_and_malformed_rows():
    frame = pd.DataFrame({"flags": ["", ""], "instruction": ["  hello   there ", "bad {x"],
                         "category": ["x", "x"], "intent": ["y", "y"],
                         "response": ["  welcome\n\n\n back ", "no"]})
    result, report = clean_dataset(frame, malformed_policy="drop")
    assert len(result) == 1
    assert result.iloc[0].instruction == "hello there"
    assert result.iloc[0].response == "welcome\n\nback"
    assert report["malformed_placeholder_records_removed"] == 1


def test_placeholder_normalization_and_bad_policy():
    assert normalize_text(" a\t b\r\n\n c ") == "a b\n\nc"
    assert not has_malformed_placeholder("Hello {{Order Number}}")
    with pytest.raises(ValueError, match="malformed_policy"):
        clean_dataset(pd.DataFrame(), malformed_policy="discard")
