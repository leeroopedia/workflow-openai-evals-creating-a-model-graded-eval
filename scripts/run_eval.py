#!/usr/bin/env python3
"""Run a model-graded evaluation.

Loads a model-graded spec and dataset, runs the policy model to generate
completions, grades each completion using the evaluation prompt, and
reports aggregate metrics.

Usage:
    python scripts/run_eval.py --spec fact --dataset examples/data/factual_qa.jsonl
    python scripts/run_eval.py --spec config/modelgraded_specs/closedqa.yaml --dataset data.jsonl
    python scripts/run_eval.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from src.data.dataset import load_jsonl
from src.grading.evaluator import ModelGradedEvaluator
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
        help=(
            "Model-graded spec name or path to YAML file. "
            "Built-in specs: fact, closedqa, battle. "
            "Custom specs: path/to/my_spec.yaml"
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to JSONL dataset file.",
    )
    parser.add_argument(
        "--policy-model",
        default="gpt-3.5-turbo",
        help="Model to evaluate (default: gpt-3.5-turbo).",
    )
    parser.add_argument(
        "--grading-model",
        default="gpt-4",
        help="Model to use for grading (default: gpt-4).",
    )
    parser.add_argument(
        "--eval-type",
        choices=["classify", "classify_cot", "cot_classify"],
        default=None,
        help="Override the spec's eval_type.",
    )
    parser.add_argument(
        "--match-fn",
        choices=["include", "exact", "endswith", "starts_or_endswith"],
        default=None,
        help="Override choice extraction method.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of samples to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write detailed results as JSON.",
    )
    parser.add_argument(
        "--spec-dir",
        type=str,
        action="append",
        default=None,
        help="Additional directory to search for spec YAML files.",
    )
    args = parser.parse_args()

    # Resolve the spec
    spec_dirs = [Path(d) for d in args.spec_dir] if args.spec_dir else None
    logger.info("Loading model-graded spec: %s", args.spec)
    spec = resolve_spec(args.spec, spec_dirs=spec_dirs)
    logger.info(
        "Spec loaded: %d choices, eval_type=%s, scoring=%s",
        len(spec.get_expanded_choice_strings()),
        spec.eval_type,
        "yes" if spec.choice_scores else "no",
    )

    # Load dataset
    logger.info("Loading dataset: %s", args.dataset)
    samples = load_jsonl(args.dataset)

    # Create evaluator
    client = OpenAI()
    evaluator = ModelGradedEvaluator(
        spec=spec,
        client=client,
        policy_model=args.policy_model,
        grading_model=args.grading_model,
        eval_type=args.eval_type,
        match_fn=args.match_fn,
    )

    # Run evaluation
    logger.info(
        "Starting evaluation: policy=%s, grading=%s, samples=%d",
        args.policy_model,
        args.grading_model,
        min(len(samples), args.max_samples or len(samples)),
    )
    results = evaluator.evaluate(samples, max_samples=args.max_samples)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Samples evaluated: {results['num_samples']}")
    print(f"Choice distribution: {results['choice_counts']}")
    print(f"Invalid responses:  {results['invalid_count']}")
    if "score" in results:
        print(f"Average score:      {results['score']:.4f}")
    if "metascore" in results:
        print(f"Meta-eval score:    {results['metascore']:.4f}")
    print("=" * 60)

    # Write detailed results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Remove non-serializable sample data for clean output
        serializable = {
            k: v for k, v in results.items() if k != "per_sample"
        }
        serializable["per_sample"] = [
            {
                "choice": r["choice"],
                "score": r["score"],
                "invalid": r["invalid"],
                "completion": r["completion"],
                "grading_response": r["grading_response"],
                **({"metascore": r["metascore"]} if "metascore" in r else {}),
            }
            for r in results["per_sample"]
        ]
        with open(output_path, "w") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        logger.info("Detailed results written to %s", output_path)


if __name__ == "__main__":
    main()
