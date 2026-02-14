"""Eval registration utilities.

Provides functions to create and validate eval registration YAML
files that wire together a model-graded spec with a dataset for use
with the OpenAI Evals framework.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

import yaml

logger = logging.getLogger(__name__)


def create_eval_yaml(
    eval_name: str,
    modelgraded_spec: str,
    samples_jsonl: str,
    eval_type: Optional[str] = "cot_classify",
    output_path: Optional[Union[str, Path]] = None,
    metaeval: bool = False,
    extra_args: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Generate an eval registration YAML config.

    Creates the YAML structure needed to register a model-graded eval
    with the OpenAI Evals framework.

    Args:
        eval_name: Name for the eval (e.g. "my-custom-eval").
        modelgraded_spec: Name of the modelgraded spec YAML (e.g. "fact").
        samples_jsonl: Path to the JSONL dataset file.
        eval_type: Classification strategy. Defaults to "cot_classify".
        output_path: If provided, writes the YAML to this file.
        metaeval: If True, creates a companion meta-eval entry.
        extra_args: Additional arguments for the eval class.

    Returns:
        The YAML config as a dict.

    Example:
        >>> config = create_eval_yaml(
        ...     eval_name="my-fact-eval",
        ...     modelgraded_spec="fact",
        ...     samples_jsonl="data/my_samples.jsonl",
        ... )
    """
    eval_class = "evals.elsuite.modelgraded.classify:ModelBasedClassify"

    args: dict[str, Any] = {
        "samples_jsonl": samples_jsonl,
        "modelgraded_spec": modelgraded_spec,
    }
    if eval_type:
        args["eval_type"] = eval_type
    if extra_args:
        args.update(extra_args)

    config: dict[str, Any] = {
        eval_name: {
            "id": f"{eval_name}.dev.v0",
            "metrics": ["accuracy"],
        },
        f"{eval_name}.dev.v0": {
            "class": eval_class,
            "args": args,
        },
    }

    if metaeval:
        meta_args = dict(args)
        meta_args["metaeval"] = True
        config[f"{eval_name}.dev.meta.v0"] = {
            "class": eval_class,
            "args": meta_args,
        }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info("Wrote eval registration YAML to %s", output_path)

    return config


def create_modelgraded_spec_yaml(
    spec_name: str,
    prompt: str,
    choice_strings: Union[list[str], str],
    input_outputs: dict[str, str],
    eval_type: Optional[str] = None,
    choice_scores: Optional[dict[str, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Generate a model-graded spec YAML config.

    Creates the YAML structure for a custom evaluation prompt spec.

    Args:
        spec_name: Name for the spec (e.g. "my-custom-criteria").
        prompt: Evaluation prompt template with {placeholder} variables.
        choice_strings: Valid choices (list or string of chars).
        input_outputs: Maps template placeholders to sample field names.
        eval_type: Classification strategy (appended to prompt).
        choice_scores: Numeric scores for each choice.
        output_path: If provided, writes the YAML to this file.

    Returns:
        The YAML config as a dict.

    Example:
        >>> config = create_modelgraded_spec_yaml(
        ...     spec_name="helpfulness",
        ...     prompt="Is this response helpful?\\n{completion}",
        ...     choice_strings=["Y", "N"],
        ...     input_outputs={"completion": "completion"},
        ...     choice_scores={"Y": 1.0, "N": 0.0},
        ... )
    """
    spec_config: dict[str, Any] = {
        "prompt": prompt,
        "choice_strings": choice_strings,
        "input_outputs": input_outputs,
    }
    if eval_type:
        spec_config["eval_type"] = eval_type
    if choice_scores:
        spec_config["choice_scores"] = choice_scores

    config = {spec_name: spec_config}

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info("Wrote modelgraded spec YAML to %s", output_path)

    return config
