"""Tests for dataset loading and validation."""

import json
import sys
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import (
    get_required_fields_from_spec_mapping,
    load_jsonl,
    validate_samples,
    write_jsonl,
)


def test_load_jsonl():
    """Test loading a JSONL file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"input": "question 1", "ideal": "answer 1"}) + "\n")
        f.write(json.dumps({"input": "question 2", "ideal": "answer 2"}) + "\n")
        path = f.name

    samples = load_jsonl(path)
    assert len(samples) == 2
    assert samples[0]["input"] == "question 1"
    assert samples[1]["ideal"] == "answer 2"


def test_write_jsonl():
    """Test writing a JSONL file."""
    samples = [
        {"input": "q1", "ideal": "a1"},
        {"input": "q2", "ideal": "a2"},
    ]
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name

    write_jsonl(samples, path)
    loaded = load_jsonl(path)
    assert len(loaded) == 2
    assert loaded[0] == samples[0]


def test_validate_samples_all_valid():
    """Test validation with all required fields present."""
    samples = [
        {"input": "q1", "ideal": "a1"},
        {"input": "q2", "ideal": "a2"},
    ]
    warnings = validate_samples(samples, ["input", "ideal"])
    assert warnings == []


def test_validate_samples_missing_fields():
    """Test validation with missing fields."""
    samples = [
        {"input": "q1"},
        {"input": "q2", "ideal": "a2"},
    ]
    warnings = validate_samples(samples, ["input", "ideal"])
    assert len(warnings) == 1
    assert "ideal" in warnings[0]


def test_get_required_fields():
    """Test extracting required fields from input_outputs mapping."""
    mapping = {"input": "completion", "ideal": "ideal"}
    fields = get_required_fields_from_spec_mapping(mapping)
    assert "input" in fields
    assert "ideal" in fields
    # "completion" is generated at eval time, should not be required
    assert "completion" not in fields


if __name__ == "__main__":
    test_load_jsonl()
    test_write_jsonl()
    test_validate_samples_all_valid()
    test_validate_samples_missing_fields()
    test_get_required_fields()
    print("All tests passed!")
