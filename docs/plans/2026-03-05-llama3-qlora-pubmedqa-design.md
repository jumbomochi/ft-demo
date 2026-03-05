# Llama 3 8B QLoRA Fine-Tuning on PubMedQA — Design Doc

**Date:** 2026-03-05
**Model:** meta-llama/Meta-Llama-3-8B-Instruct (4-bit quantized via MLX)
**Dataset:** PubMedQA `pqa_labeled` (1,000 expert-labeled examples)
**Framework:** MLX + mlx-lm (Apple Silicon native)
**Hardware:** Mac mini, 64GB unified memory
**Goal:** Research — evaluate accuracy on held-out test split, compare fine-tuned vs zero-shot baseline

---

## Project Structure

```
ft-demo/
├── data/
│   ├── prepare.py          # Download PubMedQA, split, format to JSONL
│   ├── train.jsonl         # 800 examples (80%)
│   ├── valid.jsonl         # 100 examples (10%)
│   └── test.jsonl          # 100 examples (10%)
├── train.py                # Wrapper around mlx_lm.lora with config
├── evaluate.py             # Load adapter, run inference, compute accuracy
├── config.yaml             # LoRA hyperparameters
├── adapters/               # Saved LoRA adapter weights (output of training)
└── requirements.txt        # mlx-lm, datasets, huggingface-hub, etc.
```

---

## Data Pipeline

**Dataset:** `bigbio/pubmed_qa` → `pqa_labeled` subset from HuggingFace.

**Split:** Fixed-seed shuffle → 800 train / 100 valid / 100 test.

**Prompt template** (Llama 3 Instruct format):

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a biomedical expert. Answer the question based on the provided context.
Answer with exactly one word: yes, no, or maybe.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Context: {context}

Question: {question}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{final_decision}<|eot_id|>
```

**Context construction:** Join `context.contexts` sentences, truncate to ~1,500 tokens to fit within the model's 8K context window.

**Output format:** JSONL with a single `text` field containing the full formatted prompt (mlx-lm default format).

---

## Training Configuration

**Base model:** `mlx-community/Meta-Llama-3-8B-Instruct-4bit` (pre-quantized, ~4.5GB)

**`config.yaml`:**
```yaml
model: "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
train: true
data: data/
lora_layers: 8
batch_size: 4
iters: 600
learning_rate: 1e-4
lora_rank: 8
lora_alpha: 16
val_batches: 25
steps_per_eval: 100
steps_per_report: 10
adapter_path: adapters/
```

**Rationale:**
- `lora_rank=8` — conservative, appropriate for a 3-class classification task on 800 examples
- `iters=600` — ~3 epochs over 800 examples at batch_size=4
- `lr=1e-4` — safe for instruct models, avoids catastrophic forgetting
- Expected training time: 30–60 min on Apple Silicon M-series

---

## Evaluation

**`evaluate.py` logic:**
1. Load base model + fuse LoRA adapters via `mlx_lm.load(adapter_path=...)`
2. For each test example, run greedy decoding with `max_tokens=5`
3. Parse first meaningful token — extract `yes`, `no`, or `maybe` (case-insensitive)
4. Compare against `final_decision` ground truth

**Metrics:**
- Overall accuracy (primary)
- Per-class accuracy (yes / no / maybe) — dataset is imbalanced (~55% yes, ~33% no, ~12% maybe)
- Confusion matrix printed to terminal

**Baseline:** Same evaluation on untuned `mlx-community/Meta-Llama-3-8B-Instruct-4bit` (zero-shot) for before/after comparison.

**Output:** Summary table printed to terminal + `results.json` saved to project root.

---

## Dependencies

- `mlx-lm` — training and inference
- `datasets` — HuggingFace dataset loading
- `huggingface-hub` — model download
- `pyyaml` — config parsing
- `numpy` — metric computation
