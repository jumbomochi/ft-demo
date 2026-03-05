# Llama 3 QLoRA Fine-Tuning on PubMedQA — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fine-tune Meta-Llama-3-8B-Instruct with LoRA (4-bit quantized via MLX) on PubMedQA `pqa_labeled`, then evaluate accuracy against a zero-shot baseline.

**Architecture:** Download a pre-quantized 4-bit Llama 3 8B Instruct from HuggingFace (`mlx-community/Meta-Llama-3-8B-Instruct-4bit`), format PubMedQA examples as Llama 3 Instruct prompts, fine-tune LoRA adapters using `mlx_lm.lora`, then fuse and evaluate on a held-out test split. Training and evaluation are driven by Python scripts; `mlx-lm` handles quantization, LoRA, and inference natively on Apple Silicon.

**Tech Stack:** Python 3.10+, mlx-lm, HuggingFace `datasets`, pyyaml, numpy

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `data/.gitkeep`
- Create: `adapters/.gitkeep`

**Step 1: Create requirements.txt**

```
mlx-lm>=0.19.0
datasets>=2.18.0
huggingface-hub>=0.22.0
pyyaml>=6.0
numpy>=1.26.0
```

**Step 2: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install without error. `mlx-lm` will pull in `mlx` as a transitive dependency.

**Step 3: Verify mlx-lm is working**

```bash
python -c "import mlx_lm; print('mlx-lm OK')"
```

Expected: prints `mlx-lm OK`

**Step 4: Create directories and gitkeep files**

```bash
mkdir -p data adapters
touch data/.gitkeep adapters/.gitkeep
```

**Step 5: Commit**

```bash
git init
git add requirements.txt data/.gitkeep adapters/.gitkeep
git commit -m "chore: project scaffolding"
```

---

## Task 2: Data Preparation Script

**Files:**
- Create: `data/prepare.py`
- Create: `tests/test_prepare.py`

**Context:** PubMedQA `pqa_labeled` is loaded via HuggingFace `datasets` using `load_dataset("qiaojin/PubMedQA", "pqa_labeled")`. Each example has:
- `question` (str)
- `context` (dict with key `contexts`: list of strings)
- `final_decision` (str: "yes", "no", or "maybe")

The output format for `mlx-lm` is JSONL where each line is `{"text": "<full prompt>"}`.

**Step 1: Write failing tests**

```python
# tests/test_prepare.py
import sys
sys.path.insert(0, ".")
import pytest

def test_format_prompt_contains_question():
    from data.prepare import format_prompt
    example = {
        "question": "Does aspirin reduce fever?",
        "context": {"contexts": ["Aspirin is an NSAID.", "It inhibits COX enzymes."]},
        "final_decision": "yes",
    }
    result = format_prompt(example)
    assert "Does aspirin reduce fever?" in result

def test_format_prompt_contains_answer():
    from data.prepare import format_prompt
    example = {
        "question": "Does aspirin reduce fever?",
        "context": {"contexts": ["Aspirin is an NSAID."]},
        "final_decision": "maybe",
    }
    result = format_prompt(example)
    assert "maybe" in result

def test_format_prompt_llama3_tokens():
    from data.prepare import format_prompt
    example = {
        "question": "Q?",
        "context": {"contexts": ["Context sentence."]},
        "final_decision": "no",
    }
    result = format_prompt(example)
    assert "<|begin_of_text|>" in result
    assert "<|start_header_id|>assistant<|end_header_id|>" in result
    assert "<|eot_id|>" in result

def test_truncate_context_under_limit():
    from data.prepare import truncate_context
    # Each word ~1 token; 10000 words should get truncated to ~1500 tokens
    long_contexts = ["word " * 500] * 20  # 10000 words total
    result = truncate_context(long_contexts, max_tokens=1500)
    assert len(result.split()) <= 1600  # some slack

def test_split_sizes():
    from data.prepare import make_splits
    # 10 examples -> 8 train, 1 valid, 1 test
    examples = list(range(10))
    train, valid, test = make_splits(examples, seed=42)
    assert len(train) == 8
    assert len(valid) == 1
    assert len(test) == 1
    assert set(train) | set(valid) | set(test) == set(examples)
```

**Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_prepare.py -v
```

Expected: `ImportError` or `ModuleNotFoundError` — `data.prepare` doesn't exist yet.

**Step 3: Implement data/prepare.py**

```python
# data/prepare.py
import json
import random
from pathlib import Path
from datasets import load_dataset

MAX_CONTEXT_TOKENS = 1500  # conservative token budget for context

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the question based on the provided context. "
    "Answer with exactly one word: yes, no, or maybe."
)

def truncate_context(contexts: list[str], max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Join context sentences, truncate to approximately max_tokens (by word count)."""
    joined = " ".join(contexts)
    words = joined.split()
    # Rough heuristic: 1 word ≈ 1.3 tokens for biomedical text
    word_limit = int(max_tokens / 1.3)
    if len(words) > word_limit:
        words = words[:word_limit]
    return " ".join(words)

def format_prompt(example: dict) -> str:
    """Format a PubMedQA example as a Llama 3 Instruct prompt."""
    context_text = truncate_context(example["context"]["contexts"])
    question = example["question"]
    answer = example["final_decision"]

    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Context: {context_text}\n\n"
        f"Question: {question}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
        f"{answer}<|eot_id|>"
    )

def make_splits(examples: list, seed: int = 42) -> tuple[list, list, list]:
    """Shuffle and split into 80/10/10 train/valid/test."""
    rng = random.Random(seed)
    data = list(examples)
    rng.shuffle(data)
    n = len(data)
    n_train = int(n * 0.8)
    n_valid = int(n * 0.1)
    train = data[:n_train]
    valid = data[n_train:n_train + n_valid]
    test = data[n_train + n_valid:]
    return train, valid, test

def write_jsonl(examples: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps({"text": format_prompt(ex)}) + "\n")
    print(f"Wrote {len(examples)} examples to {path}")

def main():
    print("Loading PubMedQA pqa_labeled...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    examples = list(ds)
    print(f"Loaded {len(examples)} examples")

    train, valid, test = make_splits(examples, seed=42)
    print(f"Split: {len(train)} train / {len(valid)} valid / {len(test)} test")

    data_dir = Path(__file__).parent
    write_jsonl(train, data_dir / "train.jsonl")
    write_jsonl(valid, data_dir / "valid.jsonl")
    write_jsonl(test, data_dir / "test.jsonl")
    print("Done.")

if __name__ == "__main__":
    main()
```

**Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_prepare.py -v
```

Expected: all 5 tests PASS.

**Step 5: Run the script to generate data**

```bash
python data/prepare.py
```

Expected output:
```
Loading PubMedQA pqa_labeled...
Loaded 1000 examples
Split: 800 train / 100 valid / 100 test
Wrote 800 examples to data/train.jsonl
Wrote 100 examples to data/valid.jsonl
Wrote 100 examples to data/test.jsonl
Done.
```

**Step 6: Spot-check the output**

```bash
head -n 1 data/train.jsonl | python -m json.tool
```

Expected: a single JSON object with a `text` key containing a Llama 3 Instruct prompt. Verify it contains `<|begin_of_text|>`, a context paragraph, a question, and ends with `yes`, `no`, or `maybe`.

**Step 7: Commit**

```bash
git add data/prepare.py tests/test_prepare.py data/train.jsonl data/valid.jsonl data/test.jsonl
git commit -m "feat: data preparation script for PubMedQA pqa_labeled"
```

---

## Task 3: Training Configuration

**Files:**
- Create: `config.yaml`
- Create: `train.py`

**Context:** `mlx-lm` provides a built-in LoRA training command `mlx_lm.lora`. We wrap it with a Python script that validates the config and invokes the command. The `config.yaml` file is passed directly to `mlx_lm.lora` via `--config`.

**Step 1: Create config.yaml**

```yaml
# LoRA fine-tuning config for mlx-lm
# Run via: python train.py

model: "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
train: true
data: "data"            # directory containing train.jsonl and valid.jsonl

# LoRA hyperparameters
lora_layers: 8          # number of transformer layers to apply LoRA to (from top)
lora_rank: 8            # rank of LoRA matrices
lora_alpha: 16          # scaling factor (alpha/rank = 2 is standard)

# Training hyperparameters
batch_size: 4
iters: 600              # ~3 epochs: 800 examples / 4 batch_size = 200 steps/epoch
learning_rate: 1e-4
lr_schedule:
  name: cosine_decay
  warmup: 50            # warmup steps

# Evaluation and checkpointing
val_batches: 25
steps_per_eval: 100
steps_per_report: 10
save_every: 200         # save adapter checkpoint every N steps

# Output
adapter_path: "adapters"
```

**Step 2: Create train.py**

```python
#!/usr/bin/env python3
"""
Wrapper for mlx_lm.lora training.
Validates environment and config, then launches training.
"""
import subprocess
import sys
from pathlib import Path


def check_requirements():
    required_files = [
        "config.yaml",
        "data/train.jsonl",
        "data/valid.jsonl",
    ]
    missing = [f for f in required_files if not Path(f).exists()]
    if missing:
        print("ERROR: Missing required files:")
        for f in missing:
            print(f"  {f}")
        print("\nRun: python data/prepare.py")
        sys.exit(1)
    print("Requirements check passed.")


def main():
    check_requirements()
    print("Starting LoRA fine-tuning with mlx-lm...")
    print("Config: config.yaml")
    print("Output: adapters/")
    print("-" * 60)

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--config", "config.yaml",
    ]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
```

**Step 3: Verify train.py runs the requirements check correctly**

```bash
# Move train.jsonl temporarily to test the check
mv data/train.jsonl data/train.jsonl.bak
python train.py
mv data/train.jsonl.bak data/train.jsonl
```

Expected: prints error about missing `data/train.jsonl` and exits with non-zero code.

**Step 4: Commit**

```bash
git add config.yaml train.py
git commit -m "feat: training config and launcher script"
```

---

## Task 4: Evaluation Script

**Files:**
- Create: `evaluate.py`
- Create: `tests/test_evaluate.py`

**Context:** After training, `mlx-lm` saves adapter weights to `adapters/`. `mlx_lm.load` accepts an `adapter_path` argument to fuse adapters at load time. We run greedy decoding with `max_tokens=5` and parse the first word of the response. The test split (`data/test.jsonl`) contains the ground truth labels.

**Step 1: Write failing tests**

```python
# tests/test_evaluate.py
import sys
sys.path.insert(0, ".")
import pytest

def test_parse_prediction_yes():
    from evaluate import parse_prediction
    assert parse_prediction("yes") == "yes"

def test_parse_prediction_uppercase():
    from evaluate import parse_prediction
    assert parse_prediction("Yes.") == "yes"

def test_parse_prediction_with_trailing_text():
    from evaluate import parse_prediction
    # Model may generate "yes, based on..." — we only want the first word
    assert parse_prediction("yes, this is correct") == "yes"

def test_parse_prediction_no():
    from evaluate import parse_prediction
    assert parse_prediction("No") == "no"

def test_parse_prediction_maybe():
    from evaluate import parse_prediction
    assert parse_prediction("Maybe") == "maybe"

def test_parse_prediction_unknown():
    from evaluate import parse_prediction
    # If the model generates garbage, return "unknown"
    assert parse_prediction("I cannot determine") == "unknown"

def test_compute_metrics_perfect():
    from evaluate import compute_metrics
    preds = ["yes", "no", "maybe", "yes"]
    labels = ["yes", "no", "maybe", "yes"]
    metrics = compute_metrics(preds, labels)
    assert metrics["overall_accuracy"] == 1.0

def test_compute_metrics_partial():
    from evaluate import compute_metrics
    preds = ["yes", "no", "maybe", "yes"]
    labels = ["yes", "yes", "maybe", "no"]
    metrics = compute_metrics(preds, labels)
    assert metrics["overall_accuracy"] == 0.5

def test_compute_metrics_per_class():
    from evaluate import compute_metrics
    preds = ["yes", "no", "maybe"]
    labels = ["yes", "no", "yes"]
    metrics = compute_metrics(preds, labels)
    assert metrics["per_class"]["yes"] == 1.0   # 1/1 correct
    assert metrics["per_class"]["no"] == 1.0    # 1/1 correct
    assert metrics["per_class"]["maybe"] == 0.0 # 0/1 correct
```

**Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_evaluate.py -v
```

Expected: `ImportError` — `evaluate` module doesn't exist yet.

**Step 3: Implement evaluate.py**

```python
#!/usr/bin/env python3
"""
Evaluate fine-tuned Llama 3 on PubMedQA test split.
Compares fine-tuned model (with adapters) vs zero-shot baseline.
"""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

VALID_LABELS = {"yes", "no", "maybe"}

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the question based on the provided context. "
    "Answer with exactly one word: yes, no, or maybe."
)


def parse_prediction(raw: str) -> str:
    """Extract the first valid label word from model output."""
    raw = raw.strip().lower()
    # Take only the first word, strip punctuation
    first_word = re.split(r"[\s,.:;!?]", raw)[0].strip(".,!?")
    if first_word in VALID_LABELS:
        return first_word
    return "unknown"


def compute_metrics(preds: list[str], labels: list[str]) -> dict:
    """Compute overall and per-class accuracy."""
    correct = sum(p == l for p, l in zip(preds, labels))
    overall = correct / len(labels) if labels else 0.0

    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    for pred, label in zip(preds, labels):
        per_class_total[label] += 1
        if pred == label:
            per_class_correct[label] += 1

    per_class = {
        cls: per_class_correct[cls] / per_class_total[cls]
        for cls in per_class_total
    }

    return {
        "overall_accuracy": overall,
        "correct": correct,
        "total": len(labels),
        "per_class": per_class,
    }


def build_inference_prompt(example: dict) -> str:
    """Build the inference-time prompt (no answer included)."""
    from data.prepare import truncate_context
    context_text = truncate_context(example["context"]["contexts"])
    question = example["question"]
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Context: {context_text}\n\n"
        f"Question: {question}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )


def run_evaluation(model, tokenizer, examples: list[dict], label: str) -> dict:
    """Run inference on examples and return metrics."""
    from mlx_lm import generate

    preds = []
    labels = []

    for i, example in enumerate(examples):
        prompt = build_inference_prompt(example)
        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=5,
            verbose=False,
        )
        pred = parse_prediction(response)
        preds.append(pred)
        labels.append(example["final_decision"])

        if (i + 1) % 10 == 0:
            print(f"  [{label}] {i+1}/{len(examples)} evaluated...", flush=True)

    return compute_metrics(preds, labels)


def print_results(metrics: dict, label: str) -> None:
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Overall accuracy: {metrics['overall_accuracy']:.1%}  ({metrics['correct']}/{metrics['total']})")
    print(f"\n  Per-class accuracy:")
    for cls in ["yes", "no", "maybe"]:
        if cls in metrics["per_class"]:
            print(f"    {cls:8s}: {metrics['per_class'][cls]:.1%}")
    print()


def load_test_examples() -> list[dict]:
    """Load the test split from HuggingFace (same seed/split as prepare.py)."""
    from datasets import load_dataset
    from data.prepare import make_splits

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    _, _, test = make_splits(list(ds), seed=42)
    return test


def main():
    from mlx_lm import load

    adapter_path = "adapters"
    has_adapters = Path(adapter_path).exists() and any(Path(adapter_path).iterdir())

    print("Loading test examples...")
    test_examples = load_test_examples()
    print(f"Test set: {len(test_examples)} examples")

    results = {}

    # --- Zero-shot baseline ---
    print("\nLoading base model for zero-shot evaluation...")
    model, tokenizer = load("mlx-community/Meta-Llama-3-8B-Instruct-4bit")
    print("Running zero-shot baseline...")
    results["zero_shot"] = run_evaluation(model, tokenizer, test_examples, "Zero-shot baseline")
    del model  # free memory before loading fine-tuned model

    # --- Fine-tuned model ---
    if has_adapters:
        print("\nLoading fine-tuned model (base + LoRA adapters)...")
        model, tokenizer = load(
            "mlx-community/Meta-Llama-3-8B-Instruct-4bit",
            adapter_path=adapter_path,
        )
        print("Running fine-tuned evaluation...")
        results["fine_tuned"] = run_evaluation(model, tokenizer, test_examples, "Fine-tuned (LoRA)")
    else:
        print(f"\nWARNING: No adapters found at '{adapter_path}'. Skipping fine-tuned evaluation.")
        print("Run: python train.py")

    # --- Print results ---
    print_results(results["zero_shot"], "Zero-shot baseline")
    if "fine_tuned" in results:
        print_results(results["fine_tuned"], "Fine-tuned (LoRA)")
        delta = results["fine_tuned"]["overall_accuracy"] - results["zero_shot"]["overall_accuracy"]
        print(f"  Accuracy delta (fine-tuned vs zero-shot): {delta:+.1%}\n")

    # --- Save results ---
    out_path = Path("results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
```

**Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_evaluate.py -v
```

Expected: all 9 tests PASS.

**Step 5: Commit**

```bash
git add evaluate.py tests/test_evaluate.py
git commit -m "feat: evaluation script with accuracy metrics"
```

---

## Task 5: Run Training

**Context:** This step downloads the model (~4.5GB) and runs LoRA fine-tuning. Training takes 30–60 minutes on Apple Silicon M-series. Ensure you have a stable power connection and at least 20GB free disk space.

**Step 1: Run training**

```bash
python train.py
```

Expected output (abbreviated):
```
Requirements check passed.
Starting LoRA fine-tuning with mlx-lm...
Fetching 5 files: 100%|████| 5/5 [...]
Loading pretrained model
...
Iter 10: Train loss 1.234, Learning Rate 1.000e-05, It/sec 2.34
Iter 20: Train loss 0.987, ...
...
Iter 100: Val loss 0.654, Val took 12.34s
...
Iter 600: Train loss 0.123, ...
Saved final adapter weights to adapters/adapters.safetensors
```

**Step 2: Verify adapter weights were saved**

```bash
ls -lh adapters/
```

Expected: `adapters.safetensors` file (typically 10–50MB for rank-8 LoRA on 8B model).

**Step 3: Commit adapter config (not weights)**

```bash
# Don't commit large binary weights — only the adapter config if present
git add adapters/adapter_config.json 2>/dev/null || true
git commit -m "chore: save adapter config after training" --allow-empty
```

---

## Task 6: Run Evaluation

**Step 1: Run evaluation**

```bash
python evaluate.py
```

Expected output:
```
Loading test examples...
Test set: 100 examples

Loading base model for zero-shot evaluation...
Running zero-shot baseline...
  [Zero-shot baseline] 10/100 evaluated...
  ...

Loading fine-tuned model (base + LoRA adapters)...
Running fine-tuned evaluation...
  [Fine-tuned (LoRA)] 10/100 evaluated...
  ...

==================================================
  Zero-shot baseline
==================================================
  Overall accuracy: 55.0%  (55/100)

  Per-class accuracy:
    yes     : 72.7%
    no      : 36.4%
    maybe   :  0.0%

==================================================
  Fine-tuned (LoRA)
==================================================
  Overall accuracy: 74.0%  (74/100)

  Per-class accuracy:
    yes     : 85.5%
    no      : 63.6%
    maybe   : 33.3%

  Accuracy delta (fine-tuned vs zero-shot): +19.0%

Results saved to results.json
```

Note: exact numbers will vary. A meaningful improvement (>10 percentage points) indicates successful fine-tuning.

**Step 2: Review results.json**

```bash
python -m json.tool results.json
```

**Step 3: Commit results**

```bash
git add results.json
git commit -m "results: zero-shot vs fine-tuned evaluation on PubMedQA test set"
```

---

## Task 7: Add .gitignore

**Files:**
- Create: `.gitignore`

**Step 1: Create .gitignore**

```
# Model weights and large binaries
adapters/*.safetensors
adapters/*.bin
*.mlx

# HuggingFace cache
~/.cache/huggingface/

# Python
__pycache__/
*.pyc
*.pyo
.venv/
venv/
*.egg-info/

# Data (regenerate with prepare.py)
data/train.jsonl
data/valid.jsonl
data/test.jsonl
```

**Step 2: Commit**

```bash
git add .gitignore
git commit -m "chore: add .gitignore"
```

---

## Summary

| Task | Output |
|------|--------|
| 1. Scaffolding | `requirements.txt`, project dirs |
| 2. Data prep | `data/prepare.py` + 3 JSONL splits |
| 3. Training config | `config.yaml`, `train.py` |
| 4. Evaluation | `evaluate.py` with full metrics |
| 5. Training | `adapters/adapters.safetensors` |
| 6. Evaluation run | `results.json` with accuracy numbers |
| 7. .gitignore | Clean repo |

**Validation criteria:**
- All tests pass: `python -m pytest tests/ -v`
- Training completes without OOM (64GB unified memory is sufficient)
- Fine-tuned accuracy > zero-shot accuracy on test set
