"""Tests for the classifier logic (non-API parts)."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.grading.classifier import INVALID_STR, _extract_choice, _format_prompt
from src.specs.model_graded_spec import ModelGradedSpec


def test_extract_choice_exact():
    """Test extracting a choice that exactly matches."""
    choices = ["Y", "N"]
    assert _extract_choice("Y", choices) == "Y"
    assert _extract_choice("N", choices) == "N"


def test_extract_choice_with_punctuation():
    """Test extracting a choice surrounded by punctuation."""
    choices = ["Y", "N"]
    assert _extract_choice("Y.", choices) == "Y"
    assert _extract_choice("(N)", choices) == "N"


def test_extract_choice_cot_classify():
    """Test extracting choice from cot_classify format (answer at end)."""
    choices = ["Y", "N"]
    response = "The answer is correct because...\nBased on my analysis...\nY"
    assert _extract_choice(response, choices, eval_type="cot_classify") == "Y"


def test_extract_choice_invalid():
    """Test that unrecognized responses return INVALID_STR."""
    choices = ["Y", "N"]
    assert _extract_choice("Maybe", choices) == INVALID_STR


def test_extract_choice_abcde():
    """Test extracting multi-letter choices."""
    choices = ["A", "B", "C", "D", "E"]
    assert _extract_choice("C", choices) == "C"
    assert _extract_choice("(D)", choices) == "D"


def test_format_prompt_string():
    """Test formatting a string prompt template."""
    spec = ModelGradedSpec(
        prompt="Question: {input}\nAnswer: {completion}\nCorrect? (Y/N)",
        choice_strings=["Y", "N"],
        input_outputs={"input": "completion"},
    )
    messages = _format_prompt(
        spec,
        {"input": "What is 2+2?", "completion": "4"},
    )
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert "What is 2+2?" in messages[0]["content"]
    assert "4" in messages[0]["content"]


def test_format_prompt_with_eval_type():
    """Test that eval_type appends answer instructions."""
    spec = ModelGradedSpec(
        prompt="Rate: {completion}",
        choice_strings=["Y", "N"],
        input_outputs={"input": "completion"},
        eval_type="cot_classify",
    )
    messages = _format_prompt(spec, {"completion": "test"})
    content = messages[0]["content"]
    assert "reasoning" in content.lower() or "Write out" in content


def test_format_prompt_chat_format():
    """Test formatting a chat-format prompt."""
    spec = ModelGradedSpec(
        prompt=[
            {"role": "system", "content": "You are a grader."},
            {"role": "user", "content": "Grade this: {completion}"},
        ],
        choice_strings=["Y", "N"],
        input_outputs={"input": "completion"},
    )
    messages = _format_prompt(spec, {"completion": "test answer"})
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "test answer" in messages[1]["content"]


if __name__ == "__main__":
    test_extract_choice_exact()
    test_extract_choice_with_punctuation()
    test_extract_choice_cot_classify()
    test_extract_choice_invalid()
    test_extract_choice_abcde()
    test_format_prompt_string()
    test_format_prompt_with_eval_type()
    test_format_prompt_chat_format()
    print("All tests passed!")
