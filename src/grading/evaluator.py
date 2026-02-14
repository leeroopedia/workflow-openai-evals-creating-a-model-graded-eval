"""High-level model-graded evaluator.

Orchestrates the full evaluation pipeline: loading the spec and dataset,
running the policy model, grading each sample, and aggregating results.
"""

import logging
from collections import Counter
from typing import Any, Optional

from openai import OpenAI

from src.grading.classifier import INVALID_STR, classify
from src.specs.model_graded_spec import ModelGradedSpec

logger = logging.getLogger(__name__)


class ModelGradedEvaluator:
    """Runs a model-graded evaluation over a dataset of samples.

    This evaluator:
    1. Runs the policy model on each sample's input prompt.
    2. Uses a grading model to classify the policy model's response.
    3. Aggregates scores and choice distributions.

    Attributes:
        spec: The model-graded specification defining the evaluation prompt.
        client: OpenAI API client.
        policy_model: Model that generates completions to be evaluated.
        grading_model: Model that grades the completions.
        eval_type: Classification strategy override.
        match_fn: Choice extraction method override.
        max_policy_tokens: Max tokens for the policy model response.
        max_grading_tokens: Max tokens for the grading model response.
    """

    def __init__(
        self,
        spec: ModelGradedSpec,
        client: OpenAI,
        policy_model: str = "gpt-3.5-turbo",
        grading_model: str = "gpt-4",
        eval_type: Optional[str] = None,
        match_fn: Optional[str] = None,
        max_policy_tokens: int = 1024,
        max_grading_tokens: int = 1024,
    ) -> None:
        self.spec = spec
        self.client = client
        self.policy_model = policy_model
        self.grading_model = grading_model
        self.eval_type = eval_type or spec.eval_type
        self.match_fn = match_fn
        self.max_policy_tokens = max_policy_tokens
        self.max_grading_tokens = max_grading_tokens

    def _get_policy_completion(
        self,
        input_prompt: Any,
        temperature: float = 0.0,
    ) -> str:
        """Get a completion from the policy model.

        Args:
            input_prompt: The prompt to send. Can be a string or a list
                of chat messages.
            temperature: Sampling temperature.

        Returns:
            The policy model's response text.
        """
        if isinstance(input_prompt, str):
            messages = [{"role": "user", "content": input_prompt}]
        elif isinstance(input_prompt, list):
            messages = input_prompt
        else:
            messages = [{"role": "user", "content": str(input_prompt)}]

        response = self.client.chat.completions.create(
            model=self.policy_model,
            messages=messages,
            max_tokens=self.max_policy_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def _build_format_kwargs(
        self,
        sample: dict[str, Any],
        completion: str,
    ) -> dict[str, str]:
        """Build the template substitution dict for the grading prompt.

        Maps spec input_outputs keys to their values from the sample and
        the generated completion.

        Args:
            sample: The dataset sample.
            completion: The policy model's response.

        Returns:
            Dict of template variable names to their values.
        """
        format_kwargs: dict[str, str] = {}
        for template_key, sample_key in self.spec.input_outputs.items():
            if sample_key == "completion":
                format_kwargs[template_key] = completion
            elif sample_key in sample:
                format_kwargs[template_key] = str(sample[sample_key])
            else:
                logger.warning(
                    "Sample missing field '%s' for template key '%s'",
                    sample_key,
                    template_key,
                )
                format_kwargs[template_key] = ""

        # Also make the raw "input" and "completion" available directly
        if "input" not in format_kwargs and "input" in sample:
            format_kwargs["input"] = str(sample["input"])
        if "completion" not in format_kwargs:
            format_kwargs["completion"] = completion
        if "ideal" not in format_kwargs and "ideal" in sample:
            format_kwargs["ideal"] = str(sample["ideal"])

        return format_kwargs

    def eval_sample(
        self,
        sample: dict[str, Any],
        completion: Optional[str] = None,
    ) -> dict[str, Any]:
        """Evaluate a single sample.

        If no completion is provided, the policy model is called to
        generate one.

        Args:
            sample: Dataset sample containing at least "input" and any
                additional fields required by the spec.
            completion: Pre-generated completion (skips policy model call).

        Returns:
            Dict with evaluation results including choice, score, and
            grading details.
        """
        # Step 1: Get the policy model's completion
        if completion is None:
            completion = self._get_policy_completion(sample["input"])

        # Step 2: Build format kwargs from sample + completion
        format_kwargs = self._build_format_kwargs(sample, completion)

        # Step 3: Run the grading model
        result = classify(
            spec=self.spec,
            client=self.client,
            format_kwargs=format_kwargs,
            model=self.grading_model,
            eval_type=self.eval_type,
            match_fn=self.match_fn,
            max_tokens=self.max_grading_tokens,
        )

        # Step 4: Add metascore if ground truth is available
        if "expected" in sample or "choice" in sample:
            expected = sample.get("expected") or sample.get("choice")
            result["metascore"] = 1.0 if result["choice"] == expected else 0.0

        result["completion"] = completion
        result["sample"] = sample

        return result

    def evaluate(
        self,
        samples: list[dict[str, Any]],
        max_samples: Optional[int] = None,
    ) -> dict[str, Any]:
        """Run evaluation over all samples and aggregate results.

        Args:
            samples: List of dataset samples.
            max_samples: Limit number of samples to evaluate.

        Returns:
            Dict with aggregated metrics:
                - "score": Average score across samples (if scoring configured).
                - "metascore": Average metascore (if ground truth available).
                - "choice_counts": Counter of each choice.
                - "invalid_count": Number of samples with invalid choices.
                - "num_samples": Total samples evaluated.
                - "per_sample": List of per-sample results.
        """
        if max_samples is not None:
            samples = samples[:max_samples]

        choice_counts: Counter = Counter()
        scores: list[float] = []
        metascores: list[float] = []
        per_sample: list[dict[str, Any]] = []

        for i, sample in enumerate(samples):
            logger.info("Evaluating sample %d/%d", i + 1, len(samples))
            result = self.eval_sample(sample)
            per_sample.append(result)

            choice_counts[result["choice"]] += 1

            if result["score"] is not None:
                scores.append(result["score"])
            if "metascore" in result:
                metascores.append(result["metascore"])

        # Aggregate
        report: dict[str, Any] = {
            "num_samples": len(samples),
            "choice_counts": dict(choice_counts),
            "invalid_count": choice_counts.get(INVALID_STR, 0),
        }

        if scores:
            report["score"] = sum(scores) / len(scores)
        if metascores:
            report["metascore"] = sum(metascores) / len(metascores)

        report["per_sample"] = per_sample

        return report
