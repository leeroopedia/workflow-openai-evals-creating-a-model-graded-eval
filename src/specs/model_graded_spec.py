"""Model-graded specification dataclass.

Defines the structure of a model-graded evaluation specification,
including the evaluation prompt template, valid choices, scoring,
and input-output field mappings.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Union


@dataclass
class ModelGradedSpec:
    """Specification for a model-graded evaluation.

    Attributes:
        prompt: Evaluation prompt template with {placeholder} variables.
            Can be a plain string or a list of chat messages
            (OpenAI chat format: [{"role": "...", "content": "..."}]).
        choice_strings: Valid answer choices the grading model can produce.
            - A list of strings: e.g. ["Yes", "No"]
            - A string of single chars: e.g. "ABCDE" (expanded to ["A","B","C","D","E"])
            - Special value "from_n": generates ["1","2",...] based on number of completions
        input_outputs: Maps template placeholder names to sample field names.
            e.g. {"input": "completion"} means the {input} placeholder in the
            prompt will be filled from the sample's "completion" field.
        eval_type: Classification strategy controlling how the grading model
            formats its response.
            - "classify": Direct answer only.
            - "classify_cot": Answer first, then chain-of-thought reasoning.
            - "cot_classify": Chain-of-thought reasoning first, then answer.
        choice_scores: Numeric score assigned to each choice for metric aggregation.
            - A dict mapping choice strings to floats: e.g. {"Y": 1.0, "N": 0.0}
            - Special value "from_strings": parse the choice itself as a float.
            - None: no scoring (only choice distribution is reported).
        output_template: Template for formatting multiple completions.
            Uses {i} for the 1-based index and {output} for the completion text.

    Example:
        >>> spec = ModelGradedSpec(
        ...     prompt="Is this answer correct?\\n{completion}\\nAnswer Y or N.",
        ...     choice_strings=["Y", "N"],
        ...     input_outputs={"completion": "completion"},
        ...     eval_type="cot_classify",
        ...     choice_scores={"Y": 1.0, "N": 0.0},
        ... )
    """

    prompt: Union[str, list[dict[str, str]]]
    choice_strings: Union[list[str], str]
    input_outputs: dict[str, str]
    eval_type: Optional[str] = None
    choice_scores: Optional[Union[dict[str, float], str]] = None
    output_template: Optional[str] = None

    def get_expanded_choice_strings(self, n: int = 1) -> list[str]:
        """Expand choice_strings into an explicit list.

        Args:
            n: Number of completions (used with "from_n" variants).

        Returns:
            List of valid choice strings.

        Raises:
            ValueError: If choice_strings format is unrecognized.
        """
        if isinstance(self.choice_strings, list):
            return self.choice_strings

        cs = self.choice_strings
        if cs == "from_n":
            return [str(i + 1) for i in range(n)]
        if cs == "from_n_abc":
            return [chr(ord("a") + i) for i in range(n)]
        if cs == "from_n_ABC":
            return [chr(ord("A") + i) for i in range(n)]

        # Treat as a string of single characters, e.g. "ABCDE" -> ["A","B","C","D","E"]
        return list(cs)

    def get_choice_score(self, choice: str) -> Optional[float]:
        """Map a choice string to its numeric score.

        Args:
            choice: The choice string returned by the grading model.

        Returns:
            The numeric score, or None if scoring is not configured.
        """
        if self.choice_scores is None:
            return None
        if self.choice_scores == "from_strings":
            try:
                return float(choice)
            except (ValueError, TypeError):
                return 0.0
        if isinstance(self.choice_scores, dict):
            return self.choice_scores.get(choice)
        return None
