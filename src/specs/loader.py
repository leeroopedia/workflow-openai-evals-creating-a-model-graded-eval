"""Load model-graded specifications from YAML files.

Handles resolving spec names to YAML files and parsing them
into ModelGradedSpec instances.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import yaml

from src.specs.model_graded_spec import ModelGradedSpec

logger = logging.getLogger(__name__)

# Default directories to search for modelgraded spec YAML files.
DEFAULT_SPEC_DIRS: list[Path] = [
    Path("config/modelgraded_specs"),
]


def load_spec_from_file(path: Union[str, Path]) -> dict[str, ModelGradedSpec]:
    """Load all model-graded specs from a single YAML file.

    Args:
        path: Path to a YAML file containing one or more spec definitions.

    Returns:
        Dict mapping spec name to ModelGradedSpec instance.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Spec file not found: {path}")

    logger.info("Loading model-graded spec from %s", path)
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    specs: dict[str, ModelGradedSpec] = {}
    for name, config in raw.items():
        specs[name] = ModelGradedSpec(
            prompt=config["prompt"],
            choice_strings=config["choice_strings"],
            input_outputs=config["input_outputs"],
            eval_type=config.get("eval_type"),
            choice_scores=config.get("choice_scores"),
            output_template=config.get("output_template"),
        )
    return specs


def resolve_spec(
    spec_name: str,
    spec_dirs: Optional[list[Path]] = None,
) -> ModelGradedSpec:
    """Resolve a spec name to a ModelGradedSpec instance.

    Searches through spec directories for a YAML file containing the
    named spec. The spec name can be:
    - A bare name like "fact" (searches spec_dirs for fact.yaml or
      any YAML containing a "fact" key)
    - A path to a YAML file (loads directly)

    Args:
        spec_name: Name of the spec or path to a YAML file.
        spec_dirs: Directories to search. Defaults to DEFAULT_SPEC_DIRS.

    Returns:
        The resolved ModelGradedSpec.

    Raises:
        FileNotFoundError: If the spec cannot be found.
    """
    # If it looks like a file path, load directly
    if spec_name.endswith((".yaml", ".yml")):
        specs = load_spec_from_file(spec_name)
        # Return the first (or only) spec in the file
        if len(specs) == 1:
            return next(iter(specs.values()))
        # If the filename stem matches a key, prefer that
        stem = Path(spec_name).stem
        if stem in specs:
            return specs[stem]
        return next(iter(specs.values()))

    dirs = spec_dirs or DEFAULT_SPEC_DIRS
    for spec_dir in dirs:
        spec_dir = Path(spec_dir)
        if not spec_dir.exists():
            continue

        # Try direct filename match
        for ext in (".yaml", ".yml"):
            candidate = spec_dir / f"{spec_name}{ext}"
            if candidate.exists():
                specs = load_spec_from_file(candidate)
                if spec_name in specs:
                    return specs[spec_name]
                # Fallback: return first spec in the file
                return next(iter(specs.values()))

        # Search all YAML files in directory
        for yaml_file in sorted(spec_dir.glob("*.yaml")) + sorted(spec_dir.glob("*.yml")):
            specs = load_spec_from_file(yaml_file)
            if spec_name in specs:
                return specs[spec_name]

    raise FileNotFoundError(
        f"Model-graded spec '{spec_name}' not found in directories: "
        f"{[str(d) for d in dirs]}"
    )
