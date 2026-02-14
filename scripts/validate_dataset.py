#!/usr/bin/env python3
"""Validate a JSONL dataset against a model-graded spec.

Checks that all samples contain the required fields for the evaluation
prompt template and reports any issues.

Usage:
    python scripts/validate_dataset.py --spec fact --dataset examples/data/factual_qa.jsonl
    python scripts/validate_dataset.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import (
    get_required_fields_from_spec_mapping,
    load_jsonl,
    validate_samples,
)
from src.specs.loader import resolve_spec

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
        "--spec",
        required=True,
        help="Model-graded spec name or path to YAML file.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to JSONL dataset file.",
    )
    parser.add_argument(
        "--spec-dir",
        type=str,
        action="append",
        default=None,
        help="Additional directory to search for spec YAML files.",
    )
    args = parser.parse_args()

    # Load spec
    spec_dirs = [Path(d) for d in args.spec_dir] if args.spec_dir else None
    spec = resolve_spec(args.spec, spec_dirs=spec_dirs)

    # Load dataset
    samples = load_jsonl(args.dataset)

    # Determine required fields
    required = get_required_fields_from_spec_mapping(spec.input_outputs)
    print(f"Spec: {args.spec}")
    print(f"Required sample fields: {required}")
    print(f"Samples loaded: {len(samples)}")

    # Validate
    warnings = validate_samples(samples, required, spec_name=args.spec)

    if warnings:
        print(f"\nFound {len(warnings)} issue(s):")
        for w in warnings[:20]:  # Show first 20
            print(f"  - {w}")
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")
        sys.exit(1)
    else:
        print("\nAll samples valid.")

    # Show sample preview
    if samples:
        print(f"\nSample preview (first sample):")
        for key, value in samples[0].items():
            val_str = str(value)
            if len(val_str) > 80:
                val_str = val_str[:77] + "..."
            print(f"  {key}: {val_str}")


if __name__ == "__main__":
    main()
