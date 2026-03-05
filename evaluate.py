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
        per_class_total[pred] += 1
        if pred == label:
            per_class_correct[pred] += 1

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
    """Load the test split using the same seed as prepare.py."""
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

    # Zero-shot baseline
    print("\nLoading base model for zero-shot evaluation...")
    model, tokenizer = load("mlx-community/Meta-Llama-3-8B-Instruct-4bit")
    print("Running zero-shot baseline...")
    results["zero_shot"] = run_evaluation(model, tokenizer, test_examples, "Zero-shot baseline")
    del model

    # Fine-tuned model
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

    # Print results
    print_results(results["zero_shot"], "Zero-shot baseline")
    if "fine_tuned" in results:
        print_results(results["fine_tuned"], "Fine-tuned (LoRA)")
        delta = results["fine_tuned"]["overall_accuracy"] - results["zero_shot"]["overall_accuracy"]
        print(f"  Accuracy delta (fine-tuned vs zero-shot): {delta:+.1%}\n")

    # Save results
    out_path = Path("results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
