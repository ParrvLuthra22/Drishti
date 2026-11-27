"""List every misclassified test clip, most confidently wrong first.

    uv run python scripts/analyze_errors.py --results results/phase4_eval.json
"""

import argparse
import csv
import json
from pathlib import Path

from rich.console import Console

console = Console()

NAMES = {0: "NonFight", 1: "Fight"}
FIELDS = ["path", "true_label", "predicted_label", "fight_probability", "confidence"]


def find_errors(predictions: list[dict], threshold: float) -> list[dict]:
    """`confidence` is the probability the model gave to its (wrong) answer."""
    errors = []
    for item in predictions:
        prob = item["fight_probability"]
        predicted = int(prob >= threshold)
        if predicted != item["label"]:
            errors.append(
                {
                    "path": item["path"],
                    "true_label": NAMES[item["label"]],
                    "predicted_label": NAMES[predicted],
                    "fight_probability": prob,
                    "confidence": prob if predicted == 1 else 1 - prob,
                }
            )
    return sorted(errors, key=lambda e: (-e["confidence"], e["path"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/phase4_eval.json"))
    parser.add_argument("--out", type=Path, default=Path("results/phase4_errors.csv"))
    parser.add_argument("--threshold", type=float, help="default: the threshold chosen on select")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    threshold = results["threshold"] if args.threshold is None else args.threshold
    errors = find_errors(results["test_predictions"], threshold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(errors)
    console.print(
        f"{len(errors)} of {len(results['test_predictions'])} test clips misclassified "
        f"at threshold {threshold:.4f} -> {args.out}"
    )


if __name__ == "__main__":
    main()
