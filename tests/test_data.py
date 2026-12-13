import pandas as pd
import pytest

from serviq.data.validate import validate_dataset


def test_dataset_validation_marks_bad_conversation_rows():
    frame = pd.DataFrame({"flags": [""], "instruction": [None], "category": [""],
                         "intent": [""], "response": ["answer"]})
    invalid, report = validate_dataset(frame)
    assert invalid.tolist() == [True]
    assert report["invalid_records"] == 1


def test_dataset_validation_requires_schema():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(pd.DataFrame({"instruction": ["x"]}))
