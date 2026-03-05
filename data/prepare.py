# data/prepare.py
import json
import random
from pathlib import Path
from datasets import load_dataset

MAX_CONTEXT_TOKENS = 1500

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the question based on the provided context. "
    "Answer with exactly one word: yes, no, or maybe."
)

def truncate_context(contexts: list[str], max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Join context sentences, truncate to approximately max_tokens (by word count)."""
    joined = " ".join(contexts)
    words = joined.split()
    word_limit = int(max_tokens / 1.3)
    if len(words) > word_limit:
        words = words[:word_limit]
    return " ".join(words)

def format_prompt(example: dict) -> str:
    """Format a PubMedQA example as a Llama 3 Instruct prompt."""
    context_text = truncate_context(example["context"]["contexts"])
    question = example["question"]
    answer = example["final_decision"]
    assert answer in {"yes", "no", "maybe"}, f"Unexpected label: {answer!r}"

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
