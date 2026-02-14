"""Tests for model-graded spec loading and parsing."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.specs.model_graded_spec import ModelGradedSpec
from src.specs.loader import load_spec_from_file, resolve_spec


def test_model_graded_spec_basic():
    """Test basic ModelGradedSpec creation."""
    spec = ModelGradedSpec(
        prompt="Is {completion} correct?",
        choice_strings=["Y", "N"],
        input_outputs={"completion": "completion"},
        choice_scores={"Y": 1.0, "N": 0.0},
    )
    assert spec.get_expanded_choice_strings() == ["Y", "N"]
    assert spec.get_choice_score("Y") == 1.0
    assert spec.get_choice_score("N") == 0.0


def test_choice_string_expansion_abcde():
    """Test expanding a string of characters into a list."""
    spec = ModelGradedSpec(
        prompt="test",
        choice_strings="ABCDE",
        input_outputs={"input": "completion"},
    )
    assert spec.get_expanded_choice_strings() == ["A", "B", "C", "D", "E"]


def test_choice_string_expansion_from_n():
    """Test expanding from_n choice strings."""
    spec = ModelGradedSpec(
        prompt="test",
        choice_strings="from_n",
        input_outputs={"input": "completion"},
    )
    assert spec.get_expanded_choice_strings(n=3) == ["1", "2", "3"]


def test_choice_string_expansion_from_n_abc():
    """Test expanding from_n_abc choice strings."""
    spec = ModelGradedSpec(
        prompt="test",
        choice_strings="from_n_abc",
        input_outputs={"input": "completion"},
    )
    assert spec.get_expanded_choice_strings(n=4) == ["a", "b", "c", "d"]


def test_choice_score_none():
    """Test that None scoring returns None."""
    spec = ModelGradedSpec(
        prompt="test",
        choice_strings=["Y", "N"],
        input_outputs={"input": "completion"},
        choice_scores=None,
    )
    assert spec.get_choice_score("Y") is None


def test_choice_score_from_strings():
    """Test from_strings scoring parses the choice as a float."""
    spec = ModelGradedSpec(
        prompt="test",
        choice_strings=["1", "2", "3"],
        input_outputs={"input": "completion"},
        choice_scores="from_strings",
    )
    assert spec.get_choice_score("3") == 3.0
    assert spec.get_choice_score("invalid") == 0.0


def test_load_spec_from_yaml():
    """Test loading specs from a YAML file."""
    spec_path = Path(__file__).resolve().parent.parent / "config" / "modelgraded_specs" / "fact.yaml"
    if spec_path.exists():
        specs = load_spec_from_file(spec_path)
        assert "fact" in specs
        assert specs["fact"].choice_strings == "ABCDE"
        assert "input" in specs["fact"].input_outputs


def test_resolve_builtin_spec():
    """Test resolving a built-in spec by name."""
    spec_dir = Path(__file__).resolve().parent.parent / "config" / "modelgraded_specs"
    if spec_dir.exists():
        spec = resolve_spec("closedqa", spec_dirs=[spec_dir])
        assert spec.eval_type == "cot_classify"
        assert spec.choice_scores == {"Y": 1.0, "N": 0.0}


if __name__ == "__main__":
    test_model_graded_spec_basic()
    test_choice_string_expansion_abcde()
    test_choice_string_expansion_from_n()
    test_choice_string_expansion_from_n_abc()
    test_choice_score_none()
    test_choice_score_from_strings()
    test_load_spec_from_yaml()
    test_resolve_builtin_spec()
    print("All tests passed!")
