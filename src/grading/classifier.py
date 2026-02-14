"""Core model-graded classification logic.

Implements the classify function that sends a formatted evaluation prompt
to a grading model and extracts a structured choice from its response.
"""

import logging
import re
import string
from typing import Any, Optional

from openai import OpenAI

from src.specs.model_graded_spec import ModelGradedSpec

logger = logging.getLogger(__name__)

INVALID_STR = "__invalid__"

# Answer instruction templates appended to the evaluation prompt based on eval_type.
ANSWER_PROMPTS: dict[str, str] = {
    "classify": (
        "\n\nAnswer the question by printing only a single choice from "
        "{choices} (without quotes or punctuation) corresponding to the "
        "correct answer with no other text."
    ),
    "classify_cot": (
        "\n\nFirst, answer by printing a single choice from {choices} "
        "(without quotes or punctuation) corresponding to the correct "
        "answer. Then write a newline and then write your reasoning."
    ),
    "cot_classify": (
        "\n\nWrite out your reasoning. Then on a new line, print only a "
        "single choice from {choices} (without quotes or punctuation) "
        "corresponding to the correct answer with no other text."
    ),
}

# Match functions for extracting choices from model responses.
MATCH_FNS: dict[str, Any] = {
    "include": lambda text, choice: choice.lower() in text.lower(),
    "exact": lambda text, choice: text.strip().lower() == choice.lower(),
    "endswith": lambda text, choice: text.strip().lower().endswith(choice.lower()),
    "starts_or_endswith": lambda text, choice: (
        text.strip().lower().startswith(choice.lower())
        or text.strip().lower().endswith(choice.lower())
    ),
}


def _format_prompt(
    spec: ModelGradedSpec,
    format_kwargs: dict[str, str],
    eval_type: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build the evaluation prompt as chat messages.

    Args:
        spec: The model-graded spec containing the prompt template.
        format_kwargs: Values to substitute into the prompt template.
        eval_type: Override for the spec's eval_type.

    Returns:
        List of chat messages in OpenAI format.
    """
    eval_type = eval_type or spec.eval_type
    prompt = spec.prompt

    # Format the prompt template with provided kwargs
    if isinstance(prompt, str):
        formatted = prompt.format(**format_kwargs)
        messages = [{"role": "user", "content": formatted}]
    else:
        # Chat-format prompt: format each message's content
        messages = []
        for msg in prompt:
            content = msg["content"].format(**format_kwargs)
            messages.append({"role": msg["role"], "content": content})

    # Append the answer instruction based on eval_type
    if eval_type and eval_type in ANSWER_PROMPTS:
        choice_strings = spec.get_expanded_choice_strings()
        choices_str = ", ".join(f'"{c}"' for c in choice_strings)
        instruction = ANSWER_PROMPTS[eval_type].format(choices=choices_str)
        messages[-1]["content"] += instruction

    return messages


def _extract_choice(
    response_text: str,
    choice_strings: list[str],
    eval_type: Optional[str] = None,
    match_fn_name: str = "starts_or_endswith",
) -> str:
    """Extract the choice from the grading model's response.

    Args:
        response_text: Raw text response from the grading model.
        choice_strings: Valid choices to look for.
        eval_type: Evaluation type (affects how the response is parsed).
        match_fn_name: Name of the matching function to use.

    Returns:
        The matched choice string, or INVALID_STR if no match found.
    """
    match_fn = MATCH_FNS.get(match_fn_name, MATCH_FNS["starts_or_endswith"])

    # For cot_classify, the answer should be at the end, so process
    # lines in reverse to find the choice
    lines = response_text.strip().split("\n")
    if eval_type == "cot_classify":
        lines = reversed(lines)

    for line in lines:
        # Strip punctuation and whitespace
        cleaned = line.strip().strip(string.punctuation).strip()
        if not cleaned:
            continue
        for choice in choice_strings:
            if match_fn(cleaned, choice):
                return choice

    logger.debug(
        "Could not extract choice from response: %s (choices: %s)",
        response_text[:200],
        choice_strings,
    )
    return INVALID_STR


def classify(
    spec: ModelGradedSpec,
    client: OpenAI,
    format_kwargs: dict[str, str],
    model: str = "gpt-4",
    eval_type: Optional[str] = None,
    match_fn: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run model-graded classification on a single sample.

    Formats the evaluation prompt with the provided values, sends it to
    the grading model, and extracts a structured choice from the response.

    Args:
        spec: The model-graded specification.
        client: OpenAI client for API calls.
        format_kwargs: Values to fill template placeholders.
        model: Model to use for grading.
        eval_type: Override spec's eval_type.
        match_fn: Override default match function name.
        max_tokens: Max tokens for the grading response.
        temperature: Temperature for the grading model.

    Returns:
        Dict with keys:
            - "choice": The extracted choice string (or INVALID_STR).
            - "score": Numeric score for the choice (or None).
            - "grading_response": Raw response from the grading model.
            - "grading_prompt": The formatted prompt sent to the grading model.
            - "invalid": Whether the choice was invalid.
    """
    eval_type = eval_type or spec.eval_type
    match_fn_name = match_fn or "starts_or_endswith"

    messages = _format_prompt(spec, format_kwargs, eval_type)

    logger.debug("Grading prompt:\n%s", messages[-1]["content"][:500])

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    response_text = response.choices[0].message.content or ""

    choice_strings = spec.get_expanded_choice_strings()
    choice = _extract_choice(response_text, choice_strings, eval_type, match_fn_name)
    score = spec.get_choice_score(choice)

    return {
        "choice": choice,
        "score": score,
        "grading_response": response_text,
        "grading_prompt": messages,
        "invalid": choice == INVALID_STR,
    }
