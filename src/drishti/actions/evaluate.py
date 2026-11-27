"""Evaluate the fight detector: pick a threshold on "select", report on "test".

    uv run python -m drishti.actions.evaluate --data-root data/rwf2000 \\
        --model models/videomae_fight --output results/phase4_eval.json

The select numbers are only honest for a model that was not trained on the select clips.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from drishti.actions.dataset import RWF2000Dataset
from drishti.actions.fight_detector import load_model
from drishti.actions.trainer import collate_clips, resolve_device

console = Console()

FIGHT = 1
DEFAULT_THRESHOLD = 0.5
TARGET_PRECISION = 0.9
ECE_BINS = 15
BOOTSTRAP_RESAMPLES = 1000


def predict_labels(probs: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(probs) >= threshold).astype(int)


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    return float(f1_score(labels, preds, labels=[0, 1], average="macro", zero_division=0))


def recall_at_precision(labels: np.ndarray, probs: np.ndarray, target: float = TARGET_PRECISION) -> float:
    """Best fight recall over all thresholds whose precision reaches `target` (0 if none does)."""
    precision, recall, _ = precision_recall_curve(labels, probs)
    # The last point (precision 1, recall 0) is added by sklearn and matches no threshold.
    reachable = recall[:-1][precision[:-1] >= target]
    return float(reachable.max()) if reachable.size else 0.0


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Top-label ECE: gap between confidence and accuracy, averaged over equal-width bins.

    Confidence is the probability of the more likely class, so this does not depend on the
    decision threshold.
    """
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    confidence = np.maximum(probs, 1 - probs)
    correct = (predict_labels(probs, DEFAULT_THRESHOLD) == labels).astype(float)
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    error = 0.0
    for b in np.unique(bins):
        inside = bins == b
        error += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(error)


def bootstrap_f1_ci(
    labels: np.ndarray,
    preds: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for macro-F1, resampling clips with replacement."""
    labels, preds = np.asarray(labels), np.asarray(preds)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_resamples):
        sample = rng.integers(0, len(labels), size=len(labels))
        scores.append(macro_f1(labels[sample], preds[sample]))
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(scores, [tail, 100 - tail])
    return float(low), float(high)


def choose_threshold(
    labels: np.ndarray, probs: np.ndarray, criterion: str = "f1", target_precision: float = TARGET_PRECISION
) -> float:
    """Pick a threshold for `prob >= threshold` means Fight.

    "f1": highest macro-F1. "precision": highest fight recall with precision >= target_precision.
    Ties go to the threshold closest to 0.5. Candidates lie midway between neighbouring scores,
    which leaves a margin on both sides when the threshold is applied to new clips.
    """
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    scores = np.unique(probs)
    candidates = np.concatenate([[scores[0]], (scores[:-1] + scores[1:]) / 2, [DEFAULT_THRESHOLD]])

    scored = []
    for threshold in candidates:
        preds = predict_labels(probs, threshold)
        if criterion == "f1":
            score = macro_f1(labels, preds)
        elif criterion == "precision":
            if precision_score(labels, preds, zero_division=0) < target_precision:
                continue
            score = float(recall_score(labels, preds, zero_division=0))
        else:
            raise ValueError(f"unknown criterion: {criterion!r}")
        scored.append((score, -abs(threshold - DEFAULT_THRESHOLD), float(threshold)))

    if not scored:
        raise ValueError(f"no threshold reaches precision {target_precision}")
    return max(scored)[2]


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> dict:
    """All report metrics for fight probabilities against 0/1 labels.

    ROC-AUC, PR-AUC, recall at 90% precision and ECE ignore `threshold`.
    """
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    if labels.shape != probs.shape or labels.size == 0:
        raise ValueError(f"need matching, non-empty labels and probs, got {labels.shape} and {probs.shape}")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("labels must contain both classes, coded 0 and 1")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError("probs must be finite and within [0, 1]")

    preds = predict_labels(probs, threshold)
    return {
        "n": int(labels.size),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": macro_f1(labels, preds),
        "macro_f1_ci95": list(bootstrap_f1_ci(labels, preds, n_resamples, seed=seed)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "fight_recall_at_90_precision": recall_at_precision(labels, probs),
        "ece": expected_calibration_error(labels, probs),
        # Rows are true labels, columns predictions, both ordered NonFight, Fight.
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """(labels, fight probabilities) in loader order. The loader must not shuffle."""
    model = model.to(device).eval()
    fight_index = int(model.config.label2id.get("Fight", FIGHT))
    labels: list[int] = []
    probs: list[float] = []
    for pixel_values, batch_labels in loader:
        logits = model(pixel_values=pixel_values.to(device)).logits
        probs += torch.softmax(logits, dim=-1)[:, fight_index].tolist()
        labels += batch_labels.tolist()
    return np.asarray(labels), np.asarray(probs)


def build_report(
    select: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
    criterion: str = "f1",
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """`select` and `test` are (labels, probs). The threshold is chosen on `select` only."""
    threshold = choose_threshold(*select, criterion=criterion)
    return {
        "threshold": threshold,
        "threshold_criterion": criterion,
        "select": compute_metrics(*select, threshold=threshold, n_resamples=n_resamples),
        "test": compute_metrics(*test, threshold=threshold, n_resamples=n_resamples),
        "test_at_0.5": compute_metrics(*test, threshold=DEFAULT_THRESHOLD, n_resamples=n_resamples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data/rwf2000", help="folder holding manifest.csv")
    parser.add_argument("--model", default="Parrv/drishti-fight-detector", help="Hub repo id or local folder")
    parser.add_argument("--output", type=Path, default=Path("results/phase4_eval.json"))
    parser.add_argument("--criterion", choices=["f1", "precision"], default="f1", help="threshold rule on select")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0, help="keep 0 on MPS")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = load_model(args.model)
    runs, test_set = {}, None
    for split in ("select", "test"):
        dataset = RWF2000Dataset(args.data_root, split=split, strict=True)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_clips
        )
        runs[split] = predict_probabilities(model, loader, device)
        if split == "test":
            test_set = dataset

    report = {
        "model": args.model,
        "data_root": args.data_root,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **build_report(runs["select"], runs["test"], criterion=args.criterion),
        "test_predictions": [
            {"path": source, "label": int(label), "fight_probability": float(prob)}
            for source, label, prob in zip(test_set.sources, *runs["test"], strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    console.print_json(data={k: v for k, v in report.items() if k != "test_predictions"})
    console.print(f"[green]saved {args.output}[/green]")


if __name__ == "__main__":
    main()
