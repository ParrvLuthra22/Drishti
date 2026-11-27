"""The train / select / test manifest for RWF-2000.

train: used to fit weights.
select: a stratified slice of the official train set, for choosing epochs and thresholds.
test: the official val set, for final reporting only.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

MANIFEST_FILE = "manifest.csv"
MANIFEST_FIELDS = ["path", "label", "split", "source"]
SPLIT_NAMES = ("train", "select", "test")
SELECT_FRACTION = 0.15
SPLIT_SEED = 42


def stratified_holdout(
    items: list[tuple[str, int]], fraction: float = SELECT_FRACTION, seed: int = SPLIT_SEED
) -> set[str]:
    """Pick `fraction` of the keys within each label. `items` holds (key, label) pairs.

    The result depends only on the set of items and the seed, not on the order they arrive in.
    """
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")
    by_label: dict[int, list[str]] = defaultdict(list)
    for key, label in items:
        by_label[label].append(key)

    rng = random.Random(seed)
    held_out: set[str] = set()
    for label in sorted(by_label):
        keys = sorted(by_label[label])
        held_out.update(rng.sample(keys, round(len(keys) * fraction)))
    return held_out


def write_manifest(path: Path, rows: list[dict]) -> None:
    partial = path.with_suffix(".part")
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def read_manifest(path: Path) -> list[dict]:
    """Rows with `label` as int. `path` and `source` are relative to the manifest's folder."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label"] = int(row["label"])
        if row["split"] not in SPLIT_NAMES:
            raise ValueError(f"unknown split {row['split']!r} in {path}")
    return rows
