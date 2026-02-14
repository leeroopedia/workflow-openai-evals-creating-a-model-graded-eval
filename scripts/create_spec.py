#!/usr/bin/env python3
"""Create a new model-graded spec YAML file.

Interactive script that guides you through creating a custom evaluation
prompt specification for model-graded evaluations.

Usage:
    python scripts/create_spec.py --name my-criteria --output config/modelgraded_specs/my_criteria.yaml
    python scripts/create_spec.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registry.eval_registry import create_modelgraded_spec_yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Template prompts for common evaluation patterns.
TEMPLATES: dict[str, dict] = {
    "binary": {
        "description": "Binary yes/no evaluation (e.g., is the answer correct?)",
        "prompt": (
            "You are evaluating a model's response to a given task.\n"
            "[BEGIN DATA]\n"
            "***\n"
            "[Task]: {input}\n"
            "***\n"
            "[Response]: {completion}\n"
            "***\n"
            "[END DATA]\n\n"
            "Does the response adequately address the task? "
            "First, write out your reasoning step by step. "
            'Then print "Y" or "N" on its own line.'
        ),
        "choice_strings": ["Y", "N"],
        "choice_scores": {"Y": 1.0, "N": 0.0},
        "eval_type": "cot_classify",
        "input_outputs": {"input": "completion"},
    },
    "likert": {
        "description": "Likert-scale rating (1-5)",
        "prompt": (
            "You are rating a model's response on a scale of 1 to 5.\n"
            "[BEGIN DATA]\n"
            "***\n"
            "[Task]: {input}\n"
            "***\n"
            "[Response]: {completion}\n"
            "***\n"
            "[END DATA]\n\n"
            "Rate the quality of the response:\n"
            "1 - Very poor\n"
            "2 - Poor\n"
            "3 - Acceptable\n"
            "4 - Good\n"
            "5 - Excellent\n\n"
            "First, write out your reasoning. "
            "Then print only a single number (1-5) on its own line."
        ),
        "choice_strings": ["1", "2", "3", "4", "5"],
        "choice_scores": {"1": 0.0, "2": 0.25, "3": 0.5, "4": 0.75, "5": 1.0},
        "eval_type": "cot_classify",
        "input_outputs": {"input": "completion"},
    },
    "factual": {
        "description": "Factual accuracy check against a reference answer",
        "prompt": (
            "You are comparing a submitted answer to an expert answer on a given question.\n"
            "[BEGIN DATA]\n"
            "***\n"
            "[Question]: {input}\n"
            "***\n"
            "[Expert Answer]: {ideal}\n"
            "***\n"
            "[Submitted Answer]: {completion}\n"
            "***\n"
            "[END DATA]\n\n"
            "Compare the factual content of the submitted answer with the expert answer. "
            "Ignore differences in style, grammar, or punctuation.\n"
            "Is the submitted answer factually consistent with the expert answer?\n\n"
            "First, write out your reasoning step by step. "
            'Then print "Y" or "N" on its own line.'
        ),
        "choice_strings": ["Y", "N"],
        "choice_scores": {"Y": 1.0, "N": 0.0},
        "eval_type": "cot_classify",
        "input_outputs": {"input": "completion"},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Name for the model-graded spec.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for the YAML file.",
    )
    parser.add_argument(
        "--template",
        choices=list(TEMPLATES.keys()),
        default=None,
        help="Start from a template. Options: " + ", ".join(TEMPLATES.keys()),
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom evaluation prompt (use {input}, {completion}, {ideal} as placeholders).",
    )
    parser.add_argument(
        "--choices",
        type=str,
        nargs="+",
        default=None,
        help="Valid choice strings (e.g., Y N or A B C D E).",
    )
    parser.add_argument(
        "--eval-type",
        choices=["classify", "classify_cot", "cot_classify"],
        default="cot_classify",
        help="Classification strategy (default: cot_classify).",
    )
    args = parser.parse_args()

    if args.template:
        tmpl = TEMPLATES[args.template]
        logger.info("Using template: %s - %s", args.template, tmpl["description"])
        config = create_modelgraded_spec_yaml(
            spec_name=args.name,
            prompt=args.prompt or tmpl["prompt"],
            choice_strings=args.choices or tmpl["choice_strings"],
            input_outputs=tmpl["input_outputs"],
            eval_type=args.eval_type or tmpl.get("eval_type"),
            choice_scores=tmpl.get("choice_scores"),
            output_path=args.output,
        )
    elif args.prompt and args.choices:
        config = create_modelgraded_spec_yaml(
            spec_name=args.name,
            prompt=args.prompt,
            choice_strings=args.choices,
            input_outputs={"input": "completion"},
            eval_type=args.eval_type,
            output_path=args.output,
        )
    else:
        parser.error("Provide either --template or both --prompt and --choices")

    print(f"Created spec '{args.name}' at {args.output}")
    print(f"Choices: {config[args.name]['choice_strings']}")
    if "choice_scores" in config[args.name]:
        print(f"Scores: {config[args.name]['choice_scores']}")


if __name__ == "__main__":
    main()
