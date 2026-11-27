"""The train / select / test manifest for RWF-2000.

train: used to fit weights.
select: a stratified slice of the official train set, for choosing epochs and thresholds.
test: the official val set, for final reporting only.

RWF-2000 clips are cut from longer videos. All clips of one source video (`source_id`) go to the
same side of the train/select split.
"""

import csv
import re
from fractions import Fraction
from pathlib import Path, PurePosixPath

from sklearn.model_selection import StratifiedGroupKFold

MANIFEST_FILE = "manifest.csv"
MANIFEST_FIELDS = ["path", "label", "split", "source", "source_id"]
DECODE_FAILURES_FILE = "decode_failures.csv"
DECODE_FAILURE_FIELDS = ["path", "label", "split", "reason"]
EXTRACTION_MAP_FILE = "extraction_map.csv"
SPLIT_NAMES = ("train", "select", "test")
SELECT_FRACTION = 0.15
SPLIT_SEED = 42


def source_id(original_name: str) -> str:
    """The source video of a clip: its original file stem before the final _<number>."""
    return re.sub(r"_\d+$", "", PurePosixPath(original_name).stem)


def read_extraction_map(path: Path) -> dict[str, str]:
    """Sanitized relative path -> original zip member name."""
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["path"]: row["original_name"] for row in csv.DictReader(handle)}


def grouped_holdout(
    items: list[tuple[str, int, str]], fraction: float = SELECT_FRACTION, seed: int = SPLIT_SEED
) -> set[str]:
    """Pick about `fraction` of the keys, stratified by label, never dividing a group.

    `items` holds (key, label, group). StratifiedGroupKFold makes n folds and m of them are held
    out, where m/n is `fraction` (3/20 for 0.15). The share is approximate because groups stay
    whole. The result depends only on the set of items and the seed, not on their order.
    """
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction}")
    ratio = Fraction(fraction).limit_denominator(20)
    if not 0 < ratio < 1:
        raise ValueError(f"fraction {fraction} is too close to 0 or 1")

    keys, labels, groups = zip(*sorted(items), strict=True)
    folds = StratifiedGroupKFold(n_splits=ratio.denominator, shuffle=True, random_state=seed)
    held_out: set[str] = set()
    for number, (_, indices) in enumerate(folds.split(keys, labels, groups)):
        if number == ratio.numerator:
            break
        held_out.update(keys[i] for i in indices)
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
