import pandas as pd
import pytest
from pydantic import ValidationError
from ai_firewall.data import clean_data
from ai_firewall.data import extract_features
from ai_firewall.schemas import Prompt

def test_cleaning():
    df = pd.DataFrame({"text": ["a", " A ", "", "b", "b", "c"], "label": [0,0,1,0,1,2]})
    result = clean_data(df)
    assert result.text.tolist() == ["a"]

def test_features():
    features = extract_features("What is Python?")
    assert len(features) == 8
    assert features["word_count"] == 3
    assert features["prompt_form"] == "question"

@pytest.mark.parametrize("value", ["", "  ", 123, None])
def test_invalid_prompt(value):
    with pytest.raises(ValidationError):
        Prompt(text=value)
