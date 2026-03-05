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
    assert parse_prediction("yes, this is correct") == "yes"

def test_parse_prediction_no():
    from evaluate import parse_prediction
    assert parse_prediction("No") == "no"

def test_parse_prediction_maybe():
    from evaluate import parse_prediction
    assert parse_prediction("Maybe") == "maybe"

def test_parse_prediction_unknown():
    from evaluate import parse_prediction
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
    assert metrics["per_class"]["yes"] == 1.0
    assert metrics["per_class"]["no"] == 1.0
    assert metrics["per_class"]["maybe"] == 0.0
