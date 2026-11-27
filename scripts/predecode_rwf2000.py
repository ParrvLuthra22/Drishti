"""Decode every RWF-2000 clip once into a uint8 array and write the split manifest.

Each .npy holds 32 evenly spaced RGB frames, shape (32, H, W, 3), with the short side at 256.
manifest.csv assigns every clip to train, select (about 15% of official train, stratified by
label, whole source videos only) or test (official val). A clip that cannot be decoded is logged,
listed in decode_failures.csv and left out of the manifest. Needs the extraction_map.csv written
by extract_rwf2000.py. Budget about 22 GB of disk for all 2000 clips at 16:9.

    uv run python scripts/predecode_rwf2000.py --data-root data/rwf2000
"""

import argparse
import csv
import logging
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import track

from drishti.actions.dataset import LABELS
from drishti.actions.splits import (
    DECODE_FAILURE_FIELDS,
    DECODE_FAILURES_FILE,
    EXTRACTION_MAP_FILE,
    MANIFEST_FILE,
    SELECT_FRACTION,
    SPLIT_SEED,
    grouped_holdout,
    read_extraction_map,
    source_id,
    write_manifest,
)

logger = logging.getLogger(__name__)
console = Console()

NUM_FRAMES = 32
SHORT_SIDE = 256


def resize_short_side(frame: np.ndarray, short_side: int = SHORT_SIDE) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = short_side / min(height, width)
    size = (round(width * scale), round(height * scale))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def decode_clip(video_path: Path, num_frames: int = NUM_FRAMES, short_side: int = SHORT_SIDE) -> np.ndarray:
    """Return (num_frames, H, W, 3) uint8 RGB frames, evenly spaced over the whole clip.

    The clip is read to the end rather than trusting the container's frame count. Clips with
    fewer than `num_frames` frames repeat some of them instead of being dropped.
    """
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(resize_short_side(frame, short_side))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames could be decoded from {video_path}")

    indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    return np.stack([cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in indices])


def find_clips(data_root: Path) -> list[tuple[Path, str, int]]:
    """(video path, official split, label) for every clip under data_root."""
    clips = []
    for split in ("train", "val"):
        for class_name, label in LABELS.items():
            class_dir = data_root / split / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"RWF-2000 class folder not found: {class_dir}")
            clips += [
                (p, split, label)
                for p in sorted(class_dir.iterdir())
                if p.suffix.lower() == ".avi" and not p.name.startswith(".")
            ]
    return clips


def is_valid_array(path: Path) -> bool:
    """True if `path` holds a complete (NUM_FRAMES, H, W, 3) uint8 array."""
    try:
        stored = np.load(path, mmap_mode="r")  # fails on missing or truncated files
    except (OSError, ValueError, EOFError):
        return False
    return stored.ndim == 4 and stored.shape[0] == NUM_FRAMES and stored.shape[3] == 3 and stored.dtype == np.uint8


def predecode(
    data_root: Path,
    out_dir: Path,
    fraction: float = SELECT_FRACTION,
    seed: int = SPLIT_SEED,
    overwrite: bool = False,
) -> list[dict]:
    """Write one .npy per clip plus the manifest, and return the manifest rows.

    Valid existing arrays are reused, so an interrupted run can be resumed. Clips that fail to
    decode are logged, recorded in decode_failures.csv and left out of the manifest.
    """
    map_path = data_root / EXTRACTION_MAP_FILE
    if not map_path.is_file():
        raise FileNotFoundError(f"{map_path} not found; extract with scripts/extract_rwf2000.py first")
    originals = read_extraction_map(map_path)

    clips = find_clips(data_root)
    unmapped = [p for p, _, _ in clips if p.relative_to(data_root).as_posix() not in originals]
    if unmapped:
        raise ValueError(f"{len(unmapped)} clips are not in {map_path}, e.g. {unmapped[0]}")
    ids = {relative: source_id(name) for relative, name in originals.items()}

    # Chosen before decoding, so a decode failure never moves other clips between splits.
    train_items = [
        (relative, label, ids[relative])
        for relative, label in ((p.relative_to(data_root).as_posix(), label) for p, s, label in clips if s == "train")
    ]
    select = grouped_holdout(train_items, fraction, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    # A manifest left over from an earlier run must not survive an interrupted one.
    (out_dir / MANIFEST_FILE).unlink(missing_ok=True)

    rows: list[dict] = []
    failures: list[dict] = []
    for video_path, split, label in track(clips, description="decoding", console=console):
        relative = video_path.relative_to(data_root)
        key = relative.as_posix()
        target = out_dir / relative.with_suffix(".npy")
        if split == "val":
            manifest_split = "test"
        else:
            manifest_split = "select" if key in select else "train"

        if overwrite or not is_valid_array(target):
            try:
                frames = decode_clip(video_path)
            except (OSError, ValueError, cv2.error) as exc:
                logger.warning("skipping %s: %s", video_path, exc)
                failures.append(
                    {"path": str(video_path), "label": label, "split": manifest_split, "reason": str(exc)}
                )
                target.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            with partial.open("wb") as handle:
                np.save(handle, frames)
            partial.replace(target)

        rows.append(
            {
                "path": relative.with_suffix(".npy").as_posix(),
                "label": label,
                "split": manifest_split,
                "source": Path(os.path.relpath(video_path, out_dir)).as_posix(),
                "source_id": ids[key],
            }
        )

    # Rewritten on every run, so an empty file means nothing failed.
    with (out_dir / DECODE_FAILURES_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DECODE_FAILURE_FIELDS)
        writer.writeheader()
        writer.writerows(failures)
    if not rows:
        raise RuntimeError(f"no clip could be decoded; see {out_dir / DECODE_FAILURES_FILE}")
    write_manifest(out_dir / MANIFEST_FILE, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data/rwf2000"), help="extracted .avi tree")
    parser.add_argument("--out-dir", type=Path, help="where to write .npy and manifest (default: data root)")
    parser.add_argument("--select-fraction", type=float, default=SELECT_FRACTION)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--overwrite", action="store_true", help="decode again even if the .npy exists")
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s")

    out_dir = args.out_dir or args.data_root
    rows = predecode(args.data_root, out_dir, args.select_fraction, args.seed, args.overwrite)

    counts = Counter((row["split"], row["label"]) for row in rows)
    names = {label: name for name, label in LABELS.items()}
    for (split, label), n in sorted(counts.items()):
        console.print(f"{split:>6} {names[label]:>8}: {n}")
    console.print(f"manifest: {out_dir / MANIFEST_FILE} ({len(rows)} clips, seed {args.seed})")
    skipped = len(find_clips(args.data_root)) - len(rows)
    if skipped:
        console.print(f"[bold red]{skipped} clips skipped; see {out_dir / DECODE_FAILURES_FILE}[/bold red]")


if __name__ == "__main__":
    main()
