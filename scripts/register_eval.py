#!/usr/bin/env python3
"""Register a model-graded eval for the OpenAI Evals framework.

Generates the YAML registration file that wires together a model-graded
spec with a dataset, making the eval runnable via the `oaieval` CLI.

Usage:
    python scripts/register_eval.py \\
        --name my-custom-eval \\
        --spec closedqa \\
        --dataset evals/registry/data/my_data/samples.jsonl \\
        --output evals/registry/evals/my_custom_eval.yaml

    python scripts/register_eval.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registry.eval_registry import create_eval_yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Name for the eval (e.g. my-fact-eval).",
    )
    parser.add_argument(
        "--spec",
        required=True,
        help="Name of the modelgraded spec (e.g. fact, closedqa).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the JSONL dataset file.",
    )
    parser.add_argument(
        "--eval-type",
        choices=["classify", "classify_cot", "cot_classify"],
        default="cot_classify",
        help="Classification strategy (default: cot_classify).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for the eval YAML file.",
    )
    parser.add_argument(
        "--metaeval",
        action="store_true",
        help="Also create a meta-eval entry for evaluator quality validation.",
    )
    args = parser.parse_args()

    config = create_eval_yaml(
        eval_name=args.name,
        modelgraded_spec=args.spec,
        samples_jsonl=args.dataset,
        eval_type=args.eval_type,
        output_path=args.output,
        metaeval=args.metaeval,
    )

    print(f"Registered eval '{args.name}'")
    print(f"YAML written to: {args.output}")
    print("\nTo run with oaieval:")
    print(f"  oaieval gpt-3.5-turbo {args.name}")
    if args.metaeval:
        print(f"\nMeta-eval entry also created: {args.name}.dev.meta.v0")
        print(f"  oaieval gpt-3.5-turbo {args.name}.dev.meta.v0")


if __name__ == "__main__":
    main()
