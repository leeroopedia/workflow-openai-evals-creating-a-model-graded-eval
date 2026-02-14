"""Dataset loading and validation for model-graded evaluations.

Handles reading JSONL datasets and validating that samples contain
the fields required by a given ModelGradedSpec.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


def load_jsonl(path: Union[str, Path]) -> list[dict[str, Any]]:
    """Load samples from a JSONL file.

    Each line in the file must be a valid JSON object.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of sample dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If a line is not valid JSON.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    samples: list[dict[str, Any]] = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as e:
                raise json.JSONDecodeError(
                    f"Invalid JSON on line {line_num}: {e.msg}",
                    e.doc,
                    e.pos,
                )
            samples.append(sample)

    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples


def write_jsonl(
    samples: list[dict[str, Any]],
    path: Union[str, Path],
) -> None:
    """Write samples to a JSONL file.

    Args:
        samples: List of sample dicts to write.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    logger.info("Wrote %d samples to %s", len(samples), path)


def validate_samples(
    samples: list[dict[str, Any]],
    required_fields: list[str],
    spec_name: Optional[str] = None,
) -> list[str]:
    """Validate that samples contain all required fields.

    Args:
        samples: List of sample dicts to validate.
        required_fields: Field names that must be present in each sample.
        spec_name: Name of the spec (for error messages).

    Returns:
        List of warning messages (empty if all samples are valid).
    """
    warnings: list[str] = []
    for i, sample in enumerate(samples):
        missing = [f for f in required_fields if f not in sample]
        if missing:
            context = f" (spec: {spec_name})" if spec_name else ""
            warnings.append(
                f"Sample {i}: missing fields {missing}{context}"
            )
    return warnings


def get_required_fields_from_spec_mapping(
    input_outputs: dict[str, str],
) -> list[str]:
    """Extract the sample field names required by a spec's input_outputs mapping.

    The input_outputs dict maps template placeholder names to sample field names.
    For standard model-graded evals, the "input" key is provided by running the
    policy model, so the required sample fields are the *values* minus "completion"
    (which is generated at eval time), plus "input" (the prompt to the policy model).

    For simplicity, this returns all unique values from the mapping, plus "input"
    if not already present.

    Args:
        input_outputs: The spec's input_outputs mapping.

    Returns:
        List of field names the dataset should contain.
    """
    fields = set(input_outputs.values())
    fields.add("input")
    # "completion" is generated at eval time, not required in dataset
    fields.discard("completion")
    return sorted(fields)
