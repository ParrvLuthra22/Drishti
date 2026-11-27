"""Metric functions against hand-computed values."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from drishti.actions.evaluate import (
    bootstrap_ci,
    build_report,
    choose_threshold,
    compute_metrics,
    expected_calibration_error,
    macro_f1,
    recall_at_precision,
)

LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
PROBS = np.array([0.1, 0.2, 0.3, 0.8, 0.4, 0.6, 0.7, 0.9])
SOURCES = ["a", "a", "b", "c", "d", "d", "e", "f"]


def test_metrics_match_hand_computed_values() -> None:
    metrics = compute_metrics(LABELS, PROBS, SOURCES, threshold=0.5, n_resamples=200)
    assert metrics["n"] == 8
    assert metrics["confusion_matrix"] == [[3, 1], [1, 3]]
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_f1"] == pytest.approx(0.75)
    assert metrics["roc_auc"] == pytest.approx(13 / 16)  # correctly ordered pairs
    assert metrics["pr_auc"] == pytest.approx((1 + 3 / 4 + 4 / 5 + 4 / 6) / 4)
    assert metrics["fight_recall_at_90_precision"] == pytest.approx(0.25)
    assert metrics["n_sources"] == 6
    for level in ("ci95_clip", "ci95_source"):
        for name in ("macro_f1", "accuracy"):
            low, high = metrics[level][name]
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
    assert bootstrap_ci(LABELS, preds, seed=1) == bootstrap_ci(LABELS, preds, seed=1)
    labels = np.array([0, 1] * 50)
    assert bootstrap_ci(labels, labels) == {"macro_f1": [1.0, 1.0], "accuracy": [1.0, 1.0]}


def test_cluster_bootstrap_keeps_each_source_together() -> None:
    # Two sources of 50 clips: one entirely right, one entirely wrong. Drawing whole sources can
    # only give accuracy 0, 0.5 or 1, so the interval spans everything; clip resampling cannot.
    labels = np.array([0, 1] * 50)
    preds = labels.copy()
    preds[50:] = 1 - preds[50:]
    sources = ["right"] * 50 + ["wrong"] * 50
    assert bootstrap_ci(labels, preds, sources)["accuracy"] == [0.0, 1.0]
    low, high = bootstrap_ci(labels, preds)["accuracy"]
    assert 0.3 < low < 0.5 < high < 0.7


def test_cluster_bootstrap_with_one_clip_per_source_equals_clip_bootstrap() -> None:
    preds = (PROBS >= 0.5).astype(int)
    assert bootstrap_ci(LABELS, preds, [f"s{i}" for i in range(8)]) == bootstrap_ci(LABELS, preds)
    with pytest.raises(ValueError, match="one group per clip"):
        bootstrap_ci(LABELS, preds, ["s"])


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
    select = (np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]), ["a", "b", "c", "d"])
    test = (np.array([0, 0, 1, 1]), np.array([0.6, 0.7, 0.8, 0.9]), ["e", "e", "f", "f"])
    report = build_report(select, test, n_resamples=50)
    assert report["threshold"] == pytest.approx(0.25)
    assert report["test"]["confusion_matrix"] == [[0, 2], [0, 2]]
    assert report["test"]["n_sources"] == 2


@pytest.mark.parametrize(
    ("labels", "probs"),
    [([1, 1], [0.2, 0.3]), ([0, 1], [0.2]), ([0, 1], [0.2, float("nan")]), ([0, 1], [0.2, 1.5])],
)
def test_metrics_reject_bad_input(labels: list, probs: list) -> None:
    with pytest.raises(ValueError):
        compute_metrics(np.array(labels), np.array(probs), list(range(len(labels))))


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
