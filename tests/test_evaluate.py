"""Metric functions against hand-computed values."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from drishti.actions.evaluate import (
    bootstrap_f1_ci,
    build_report,
    choose_threshold,
    compute_metrics,
    expected_calibration_error,
    macro_f1,
    recall_at_precision,
)

LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
PROBS = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.6, 0.7, 0.9])


def test_metrics_match_hand_computed_values() -> None:
    metrics = compute_metrics(LABELS, PROBS, threshold=0.5, n_resamples=200)
    assert metrics["n"] == 8
    assert metrics["confusion_matrix"] == [[3, 1], [1, 3]]
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(0.75)
    assert metrics["roc_auc"] == pytest.approx(13 / 16)  # correctly ordered pairs
    assert metrics["pr_auc"] == pytest.approx((1 + 3 / 4 + 4 / 5 + 4 / 6) / 4)
    assert metrics["fight_recall_at_90_precision"] == pytest.approx(0.25)
    low, high = metrics["macro_f1_ci95"]
    assert 0 <= low <= 0.75 <= high <= 1


def test_recall_at_precision_is_zero_when_unreachable() -> None:
    assert recall_at_precision(np.array([0, 1]), np.array([0.9, 0.1])) == 0.0


def test_ece_zero_when_calibrated_and_large_when_overconfident() -> None:
    probs = np.full(4, 0.75)
    assert expected_calibration_error(np.array([1, 1, 1, 0]), probs) == pytest.approx(0.0)
    assert expected_calibration_error(np.array([0, 0, 0, 0]), probs) == pytest.approx(0.75)
    assert expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_bootstrap_ci_is_seeded_and_degenerate_for_perfect_predictions() -> None:
    preds = (PROBS >= 0.5).astype(int)
    assert bootstrap_f1_ci(LABELS, preds, seed=1) == bootstrap_f1_ci(LABELS, preds, seed=1)
    labels = np.array([0, 1] * 50)
    assert bootstrap_f1_ci(labels, labels) == (1.0, 1.0)


def test_threshold_from_f1_and_from_precision() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.45])  # separable, but all below 0.5
    threshold = choose_threshold(labels, probs)
    assert threshold == pytest.approx(0.325)
    assert macro_f1(labels, (probs >= threshold).astype(int)) == 1.0
    # Precision >= 0.9 allows only the single top-scored fight here.
    assert choose_threshold(LABELS, PROBS, criterion="precision") == pytest.approx(0.85)
    with pytest.raises(ValueError, match="no threshold"):
        choose_threshold(np.array([0, 1]), np.array([0.9, 0.1]), criterion="precision")


def test_report_takes_threshold_from_select_not_test() -> None:
    select = (np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
    test = (np.array([0, 0, 1, 1]), np.array([0.6, 0.7, 0.8, 0.9]))
    report = build_report(select, test, n_resamples=50)
    assert report["threshold"] == pytest.approx(0.25)
    assert report["test"]["confusion_matrix"] == [[0, 2], [0, 2]]


@pytest.mark.parametrize(
    ("labels", "probs"),
    [([1, 1], [0.2, 0.3]), ([0, 1], [0.2]), ([0, 1], [0.2, float("nan")]), ([0, 1], [0.2, 1.5])],
)
def test_metrics_reject_bad_input(labels: list, probs: list) -> None:
    with pytest.raises(ValueError):
        compute_metrics(np.array(labels), np.array(probs))


def test_errors_are_sorted_by_confidence() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_errors.py"
    spec = importlib.util.spec_from_file_location("analyze_errors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    predictions = [
        {"path": "right.avi", "label": 1, "fight_probability": 0.9},
        {"path": "mild.avi", "label": 0, "fight_probability": 0.6},
        {"path": "bad.avi", "label": 1, "fight_probability": 0.02},
    ]
    errors = module.find_errors(predictions, threshold=0.5)
    assert [e["path"] for e in errors] == ["bad.avi", "mild.avi"]
    assert errors[0]["predicted_label"] == "NonFight"
    assert errors[0]["confidence"] == pytest.approx(0.98)
