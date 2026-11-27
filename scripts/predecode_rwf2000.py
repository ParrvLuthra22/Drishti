"""Decode every RWF-2000 clip once into a uint8 array and write the split manifest.

Each .npy holds 32 evenly spaced RGB frames, shape (32, H, W, 3), with the short side at 256.
manifest.csv assigns every clip to train, select (stratified 15% of official train) or test
(official val). Budget about 22 GB of disk for all 2000 clips at 16:9.

    uv run python scripts/predecode_rwf2000.py --data-root data/rwf2000
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console
from rich.progress import track

from drishti.actions.dataset import LABELS
from drishti.actions.splits import (
    MANIFEST_FILE,
    SELECT_FRACTION,
    SPLIT_SEED,
    stratified_holdout,
    write_manifest,
)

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


def predecode(
    data_root: Path,
    out_dir: Path,
    fraction: float = SELECT_FRACTION,
    seed: int = SPLIT_SEED,
    overwrite: bool = False,
) -> list[dict]:
    """Write one .npy per clip plus the manifest, and return the manifest rows.

    Existing arrays are reused, so an interrupted run can be resumed. If any clip fails, the
    others are still decoded, no manifest is written and the failures are raised together.
    """
    clips = find_clips(data_root)
    select = stratified_holdout(
        [(p.relative_to(data_root).as_posix(), label) for p, split, label in clips if split == "train"],
        fraction,
        seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    # A manifest left over from an earlier run must not survive a failed one.
    (out_dir / MANIFEST_FILE).unlink(missing_ok=True)

    rows: list[dict] = []
    failures: list[str] = []
    for video_path, split, label in track(clips, description="decoding", console=console):
        relative = video_path.relative_to(data_root)
        target = out_dir / relative.with_suffix(".npy")
        if overwrite or not target.exists():
            try:
                frames = decode_clip(video_path)
            except (ValueError, cv2.error) as exc:
                failures.append(f"{video_path}: {exc}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            with partial.open("wb") as handle:
                np.save(handle, frames)
            partial.replace(target)

        if split == "val":
            manifest_split = "test"
        else:
            manifest_split = "select" if relative.as_posix() in select else "train"
        rows.append(
            {
                "path": relative.with_suffix(".npy").as_posix(),
                "label": label,
                "split": manifest_split,
                "source": Path(os.path.relpath(video_path, out_dir)).as_posix(),
            }
        )

    if failures:
        raise RuntimeError(f"{len(failures)} clips failed to decode:\n" + "\n".join(failures))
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

    out_dir = args.out_dir or args.data_root
    rows = predecode(args.data_root, out_dir, args.select_fraction, args.seed, args.overwrite)

    counts = Counter((row["split"], row["label"]) for row in rows)
    names = {label: name for name, label in LABELS.items()}
    for (split, label), n in sorted(counts.items()):
        console.print(f"{split:>6} {names[label]:>8}: {n}")
    console.print(f"manifest: {out_dir / MANIFEST_FILE} ({len(rows)} clips, seed {args.seed})")


if __name__ == "__main__":
    main()
