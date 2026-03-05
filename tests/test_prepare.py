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
    long_contexts = ["word " * 500] * 20  # 10000 words total
    result = truncate_context(long_contexts, max_tokens=1500)
    assert len(result.split()) <= 1600

def test_split_sizes():
    from data.prepare import make_splits
    examples = list(range(10))
    train, valid, test = make_splits(examples, seed=42)
    assert len(train) == 8
    assert len(valid) == 1
    assert len(test) == 1
    assert set(train) | set(valid) | set(test) == set(examples)
