import csv
import logging
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
from rich.console import Console
from torch.utils.data import Dataset

from drishti.actions.splits import DECODE_FAILURES_FILE, MANIFEST_FILE, read_manifest

logger = logging.getLogger(__name__)
console = Console()

# Expected layout: <root>/{train,val}/{Fight,NonFight}/*.{avi,npy}
# With <root>/manifest.csv (see scripts/predecode_rwf2000.py) the splits are train/select/test;
# without it they are the folder names, train/val.
LABELS = {"NonFight": 0, "Fight": 1}
VIDEO_EXTENSIONS = {".avi", ".mp4"}
IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RWF2000Dataset(Dataset):
    """RWF-2000 fight / non-fight clips, returned as (3, num_frames, 224, 224) tensors.

    A pre-decoded .npy is used when present, otherwise the video is decoded on the fly. Clips that
    failed to pre-decode are not in the manifest, so they are not counted or served.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        num_frames: int = 16,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """`transform`, if given, is applied to the normalised (3, T, H, W) tensor."""
        self.root = Path(root).expanduser()
        self.split = split
        self.num_frames = num_frames
        self.transform = transform

        manifest = self.root / MANIFEST_FILE
        # `sources` holds the original video for each sample, for reviewing mistakes. `source_ids`
        # names the longer video each clip was cut from; only the manifest knows it.
        self.source_ids: list[str] | None = None
        if manifest.is_file():
            self.samples, self.sources = self._samples_from_manifest(manifest)
            self._log_skipped_clips()
        else:
            self.samples = self._samples_from_folders()
            self.sources = [path for path, _ in self.samples]

        counts = self.class_counts()
        console.print(
            f"RWF-2000 [bold]{split}[/bold]: "
            f"[red]{counts['Fight']} Fight[/red], [green]{counts['NonFight']} NonFight[/green]"
        )

    def _samples_from_manifest(self, manifest: Path) -> tuple[list[tuple[str, int]], list[str]]:
        rows = [row for row in read_manifest(manifest) if row["split"] == self.split]
        if not rows:
            raise ValueError(f"no clips for split {self.split!r} in {manifest} (use train, select or test)")

        samples, sources = [], []
        for row in rows:
            array, video = self.root / row["path"], self.root / row["source"]
            if not array.is_file() and not video.is_file():
                raise FileNotFoundError(f"listed in {manifest} but missing: {array}")
            samples.append((str(array if array.is_file() else video), row["label"]))
            sources.append(str(video if video.is_file() else array))
        self.source_ids = [row["source_id"] for row in rows]
        return samples, sources

    def _log_skipped_clips(self) -> None:
        """Repeat the pre-decode failures of this split, so they show up in the training log."""
        failures = self.root / DECODE_FAILURES_FILE
        if not failures.is_file():
            return
        with failures.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["split"] == self.split:
                    logger.warning("excluded from %s: %s (%s)", self.split, row["path"], row["reason"])

    def _samples_from_folders(self) -> list[tuple[str, int]]:
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"RWF-2000 split folder not found: {split_dir}")

        samples: list[tuple[str, int]] = []
        for class_name, label in sorted(LABELS.items(), key=lambda kv: -kv[1]):  # Fight first
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"RWF-2000 class folder not found: {class_dir}")
            files = sorted(
                p
                for p in class_dir.iterdir()
                if p.suffix.lower() in VIDEO_EXTENSIONS | {".npy"} and not p.name.startswith(".")
            )
            # One sample per clip: the .npy replaces the video of the same name.
            clips = {p.stem: p for p in files if p.suffix.lower() != ".npy"}
            clips.update({p.stem: p for p in files if p.suffix.lower() == ".npy"})
            samples.extend((str(clips[stem]), label) for stem in sorted(clips))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        clip_path, label = self.samples[idx]
        if clip_path.endswith(".npy"):
            frames = self._load_predecoded(clip_path)
        else:
            frames = self._load_frames(clip_path)
        if frames is None:
            # Never substitute a blank clip: it would train or score a made-up example.
            raise RuntimeError(f"could not decode {clip_path}; run scripts/predecode_rwf2000.py to exclude it")

        video = (frames.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD  # (T, H, W, 3)
        tensor = torch.from_numpy(video).permute(3, 0, 1, 2).contiguous()  # (3, T, H, W)
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, label

    def _load_predecoded(self, array_path: str) -> np.ndarray:
        """Return (num_frames, 224, 224, 3) from a stored (T, H, W, 3) uint8 array.

        Frames are squashed to a square, not cropped, to match FightDetector at inference.
        A corrupt array raises: it means pre-decoding has to be redone.
        """
        stored = np.load(array_path, mmap_mode="r")
        if stored.ndim != 4 or stored.shape[-1] != 3 or stored.dtype != np.uint8:
            raise ValueError(f"{array_path}: expected (T, H, W, 3) uint8, got {stored.shape} {stored.dtype}")
        indices = np.linspace(0, len(stored) - 1, self.num_frames).round().astype(int)
        return np.stack([cv2.resize(np.array(stored[i]), (IMAGE_SIZE, IMAGE_SIZE)) for i in indices])

    def _load_frames(self, video_path: str) -> np.ndarray | None:
        """Return (num_frames, 224, 224, 3) uint8 RGB frames, evenly spaced, or None on failure."""
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                logger.warning("could not open %s", video_path)
                return None
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total < self.num_frames:
                logger.warning("%s has %d frames, need %d", video_path, total, self.num_frames)
                return None

            wanted = set(np.linspace(0, total - 1, self.num_frames).astype(int).tolist())
            frames: list[np.ndarray] = []
            # Decode sequentially: seeking inside AVI files is slow and not frame-accurate.
            for frame_idx in range(total):
                if not cap.grab():
                    break
                if frame_idx in wanted:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if len(frames) == self.num_frames:
                        break
            if len(frames) != self.num_frames:
                logger.warning("%s: only decoded %d/%d frames", video_path, len(frames), self.num_frames)
                return None
            return np.stack(frames)
        finally:
            cap.release()

    def class_counts(self) -> dict[str, int]:
        fights = sum(label for _, label in self.samples)
        return {"Fight": fights, "NonFight": len(self.samples) - fights}
