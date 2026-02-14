# Creating a Model-Graded Eval (OpenAI Evals)

> Build LLM-as-a-judge evaluations where a grading model assesses the quality of another model's completions using custom evaluation prompts.

## Overview

### What is this?

Model-graded evaluations use a second LLM call to judge the quality of a model's response, instead of relying on simple string matching. You define an evaluation prompt (a rubric), and the grading model reads the original question plus the model's answer, then produces a structured judgment (e.g., Yes/No, A/B/C/D/E, or a 1-5 rating). This approach lets you evaluate open-ended, creative, or nuanced responses that can't be checked by exact or fuzzy text matching.

### Why use this?

Simple string-matching evals break down when valid answers have significant variation. "What causes rain?" can be answered correctly in many different ways. Model-graded evals let you define a rubric and have an LLM apply it consistently across hundreds or thousands of samples, giving you scalable evaluation of subjective or open-ended tasks.

### When to use this?

Use model-graded evals when:

- Expected responses have significant natural variation
- You need rubric-based assessment (correctness, helpfulness, safety)
- You're comparing responses from multiple models head-to-head
- Exact/fuzzy string matching would produce unreliable metrics

**Example use cases:**
- Evaluating factual accuracy of free-form answers against reference answers
- Assessing whether responses meet specific criteria (safety, helpfulness, conciseness)
- Running head-to-head comparisons between two models
- Validating that model outputs follow specific formatting or reasoning requirements

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (set as `OPENAI_API_KEY` environment variable)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-evals-creating-a-model-graded-eval.git
cd workflow-openai-evals-creating-a-model-graded-eval
pip install -r requirements.txt
export OPENAI_API_KEY="your-api-key"
```

### Basic Usage

```bash
# Run a factual accuracy eval using the built-in "fact" spec
python scripts/run_eval.py \
    --spec fact \
    --dataset examples/data/factual_qa.jsonl \
    --policy-model gpt-3.5-turbo \
    --grading-model gpt-4 \
    --max-samples 5
```

---

## Project Structure

```
workflow-openai-evals-creating-a-model-graded-eval/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── modelgraded_specs/       # Evaluation prompt specifications (YAML)
│       ├── fact.yaml            # Factual accuracy evaluator
│       ├── closedqa.yaml        # Closed-form QA with criteria
│       └── battle.yaml          # Head-to-head model comparison
├── src/
│   ├── __init__.py
│   ├── specs/                   # Spec dataclass and loading
│   │   ├── __init__.py
│   │   ├── model_graded_spec.py # ModelGradedSpec dataclass
│   │   └── loader.py            # YAML spec resolution
│   ├── grading/                 # Core grading logic
│   │   ├── __init__.py
│   │   ├── classifier.py        # Prompt formatting + choice extraction
│   │   └── evaluator.py         # High-level evaluation orchestrator
│   ├── data/                    # Dataset utilities
│   │   ├── __init__.py
│   │   └── dataset.py           # JSONL loading and validation
│   └── registry/                # Eval registration helpers
│       ├── __init__.py
│       └── eval_registry.py     # YAML config generation
├── scripts/                     # CLI entry points
│   ├── run_eval.py              # Run a model-graded evaluation
│   ├── create_spec.py           # Create a new evaluation prompt spec
│   ├── register_eval.py         # Generate eval registration YAML
│   └── validate_dataset.py      # Validate dataset against a spec
├── examples/
│   └── data/                    # Example datasets
│       ├── factual_qa.jsonl     # Factual QA samples
│       ├── closedqa_with_criteria.jsonl  # Criteria-based QA samples
│       └── metaeval_sample.jsonl         # Meta-eval samples with labels
└── tests/
    ├── __init__.py
    ├── test_spec.py             # Spec parsing tests
    ├── test_dataset.py          # Dataset loading tests
    └── test_classifier.py       # Choice extraction tests
```

**Why this structure?** Model-graded evals have three distinct concerns: defining the evaluation rubric (specs), executing the grading pipeline (grading), and managing datasets (data). The `config/` directory holds the YAML specs separately from code, making it easy to add new evaluation criteria without touching Python files. The `scripts/` directory provides clear entry points for each step of the workflow.

---

## Configuration

### Model-Graded Spec Format

Each spec is a YAML file in `config/modelgraded_specs/` with this structure:

```yaml
my_spec:
  prompt: |-
    Your evaluation prompt with {input}, {completion}, {ideal} placeholders.
  choice_strings: ["Y", "N"]         # Valid answer choices
  choice_scores:                      # Optional numeric scoring
    "Y": 1.0
    "N": 0.0
  eval_type: cot_classify             # Optional: classify, classify_cot, cot_classify
  input_outputs:                      # Maps template vars to sample fields
    input: completion
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `prompt` | Evaluation prompt template with `{placeholder}` variables | Required |
| `choice_strings` | Valid choices: a list (`["Y","N"]`), a char string (`"ABCDE"`), or `"from_n"` | Required |
| `input_outputs` | Maps template placeholder names to dataset field names | Required |
| `eval_type` | How the grading model responds: `classify`, `classify_cot`, or `cot_classify` | `None` |
| `choice_scores` | Maps each choice to a numeric score for aggregation | `None` |
| `output_template` | Template for formatting multiple completions | `None` |

### Eval Type Options

| Eval Type | Description | Recommended For |
|-----------|-------------|-----------------|
| `classify` | Grading model outputs only the choice | Simple binary judgments |
| `classify_cot` | Choice first, then reasoning | When you want reasoning but reliable parsing |
| `cot_classify` | Reasoning first, then choice | Most accurate; grading model "thinks" before deciding |

---

## Detailed Usage

### Step 1: Design the Evaluation Prompt

Choose a built-in spec or create your own.

**Built-in specs:**

| Spec | Purpose | Choices |
|------|---------|---------|
| `fact` | Compare factual content against a reference | A/B/C/D/E (subset/superset/same/disagree/irrelevant) |
| `closedqa` | Check if a response meets specific criteria | Y/N with chain-of-thought |
| `battle` | Compare two model responses head-to-head | Yes/No |

**Create a custom spec from a template:**

```bash
# Binary evaluation (pass/fail)
python scripts/create_spec.py \
    --name my-criteria \
    --template binary \
    --output config/modelgraded_specs/my_criteria.yaml

# Likert scale (1-5 rating)
python scripts/create_spec.py \
    --name quality-rating \
    --template likert \
    --output config/modelgraded_specs/quality_rating.yaml

# Factual accuracy check
python scripts/create_spec.py \
    --name fact-check \
    --template factual \
    --output config/modelgraded_specs/fact_check.yaml
```

### Step 2: Prepare the Dataset

Create a JSONL file where each line is a JSON object with the fields your spec needs:

```jsonl
{"input": [{"role": "user", "content": "What is 2+2?"}], "ideal": "4"}
{"input": [{"role": "user", "content": "Capital of France?"}], "ideal": "Paris"}
```

Validate your dataset against the spec:

```bash
python scripts/validate_dataset.py --spec fact --dataset my_data.jsonl
```

### Step 3: Run the Evaluation

```bash
python scripts/run_eval.py \
    --spec fact \
    --dataset examples/data/factual_qa.jsonl \
    --policy-model gpt-3.5-turbo \
    --grading-model gpt-4 \
    --eval-type cot_classify \
    --output results/my_eval_results.json
```

### Step 4: Register for OpenAI Evals Framework (Optional)

If you want to use the eval with the `oaieval` CLI from the OpenAI Evals framework:

```bash
python scripts/register_eval.py \
    --name my-fact-eval \
    --spec fact \
    --dataset evals/registry/data/my_data/samples.jsonl \
    --eval-type cot_classify \
    --output evals/registry/evals/my_fact_eval.yaml \
    --metaeval
```

Then run with:

```bash
oaieval gpt-3.5-turbo my-fact-eval
```

### Advanced Options

**Using a custom spec directory:**

```bash
python scripts/run_eval.py \
    --spec my-custom-spec \
    --spec-dir /path/to/custom/specs \
    --dataset data.jsonl
```

**Meta-evaluation** (validating the evaluator itself):

Include `expected` fields in your dataset with ground-truth judgments, then check the `metascore` in the output. A metascore close to 1.0 means the grading model agrees with human labels.

---

## Development

### Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run without pytest
python tests/test_spec.py
python tests/test_dataset.py
python tests/test_classifier.py
```

### Code Style

- Type hints on all function signatures
- Docstrings with Args/Returns sections
- Logging via the `logging` module (INFO for progress, DEBUG for details)

---

## How It Works

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Dataset    │────>│   Policy Model   │────>│  Grading Model  │
│  (JSONL)     │     │  (generates      │     │  (evaluates     │
│              │     │   completion)    │     │   completion)   │
└─────────────┘     └──────────────────┘     └────────┬────────┘
                                                       │
                                              ┌────────▼────────┐
                                              │  Choice + Score  │
                                              │  (Y/N, A-E, etc)│
                                              └────────┬────────┘
                                                       │
                                              ┌────────▼────────┐
                                              │  Aggregate       │
                                              │  Metrics         │
                                              └─────────────────┘
```

1. Each sample's `input` is sent to the **policy model** to generate a completion.
2. The completion is inserted into the **evaluation prompt template** alongside reference data.
3. The **grading model** reads the evaluation prompt and produces a judgment.
4. The judgment is parsed into a choice string and mapped to a numeric score.
5. Scores are aggregated across all samples into a final report.

---

## References

- [OpenAI Evals Repository](https://github.com/openai/evals)
- [Build Eval Guide](https://github.com/openai/evals/blob/main/docs/build-eval.md)
- [Eval Templates Documentation](https://github.com/openai/evals/blob/main/docs/eval-templates.md)

---

## License

MIT
