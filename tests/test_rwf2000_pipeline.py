"""Extraction, pre-decoding, splits and the dataset, on synthetic clips."""

import csv
import importlib.util
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from drishti.actions.dataset import RWF2000Dataset
from drishti.actions.splits import read_manifest, stratified_holdout

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LONG_NAME = "Драка_на_улице_" * 20  # far beyond the 255-byte file name limit


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extractor = load_script("extract_rwf2000")
predecoder = load_script("predecode_rwf2000")


def write_video(path: Path, n_frames: int, width: int = 160, height: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    for i in range(n_frames):
        writer.write(np.full((height, width, 3), (i * 6) % 256, dtype=np.uint8))
    writer.release()


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


# ── extraction ──────────────────────────────────────────────────────────────


def test_extraction_names_are_sanitized_and_nothing_is_lost(tmp_path: Path) -> None:
    members = {
        f"RWF-2000/train/Fight/{LONG_NAME}_0.avi": b"a",
        f"RWF-2000/train/Fight/{LONG_NAME}_1.avi": b"b",
        "RWF-2000/train/Fight/upper.AVI": b"c",
        "RWF-2000/train/NonFight/x y (1).avi": b"d",
        "RWF-2000/val/Fight/q.avi": b"e",
        "RWF-2000/val/NonFight/q.avi": b"f",
        "__MACOSX/RWF-2000/val/NonFight/._q.avi": b"junk",
        "RWF-2000/readme.txt": b"junk",
    }
    out = tmp_path / "out"
    counts = extractor.extract(make_zip(tmp_path / "d.zip", members), out)

    written = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.avi"))
    assert written == [
        "train/Fight/Fight_0000.avi",
        "train/Fight/Fight_0001.avi",
        "train/Fight/Fight_0002.avi",
        "train/NonFight/NonFight_0000.avi",
        "val/Fight/Fight_0000.avi",
        "val/NonFight/NonFight_0000.avi",
    ]
    assert counts == {("train", "Fight"): 3, ("train", "NonFight"): 1, ("val", "Fight"): 1, ("val", "NonFight"): 1}
    assert sorted((out / p).read_bytes() for p in written) == [b"a", b"b", b"c", b"d", b"e", b"f"]
    with (out / extractor.NAME_MAP_FILE).open(encoding="utf-8") as handle:
        mapping = {row["path"]: row["original_name"] for row in csv.DictReader(handle)}
    assert set(mapping) == set(written)
    for relative, original in mapping.items():
        assert (out / relative).read_bytes() == members[original]


def test_extraction_names_do_not_depend_on_zip_order() -> None:
    names = ["d/train/Fight/b.avi", "d/train/Fight/a.avi", "d/val/NonFight/c.avi"]
    plans = [
        {info.filename: target for info, target in extractor.plan_extraction([zipfile.ZipInfo(n) for n in order])}
        for order in (names, names[::-1])
    ]
    assert plans[0] == plans[1]
    assert plans[0]["d/train/Fight/a.avi"] == "train/Fight/Fight_0000.avi"


def test_extraction_fails_rather_than_skipping_an_unplaceable_clip(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "d.zip", {"d/train/Fight/a.avi": b"a", "d/extra/b.avi": b"b"})
    with pytest.raises(ValueError, match="split/class"):
        extractor.extract(archive, tmp_path / "out")


def test_extraction_refuses_a_folder_with_other_clips(tmp_path: Path) -> None:
    out = tmp_path / "out"
    stale = out / "train" / "Fight" / "old_name.avi"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        extractor.extract(make_zip(tmp_path / "d.zip", {"d/train/Fight/a.avi": b"a"}), out)


# ── splits ──────────────────────────────────────────────────────────────────

ITEMS = [(f"Fight_{i:04d}", 1) for i in range(800)] + [(f"NonFight_{i:04d}", 0) for i in range(800)]


def test_holdout_is_stratified() -> None:
    held_out = stratified_holdout(ITEMS, fraction=0.15, seed=42)
    assert Counter(label for key, label in ITEMS if key in held_out) == {0: 120, 1: 120}


def test_holdout_is_reproducible_and_order_independent() -> None:
    first = stratified_holdout(ITEMS, seed=42)
    assert stratified_holdout(ITEMS[::-1], seed=42) == first
    assert stratified_holdout(ITEMS, seed=43) != first


# ── pre-decoding and dataset ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def video_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("rwf")
    for split, per_class in (("train", 8), ("val", 2)):
        for class_name in ("Fight", "NonFight"):
            for i in range(per_class):
                write_video(root / split / class_name / f"{class_name}_{i:04d}.avi", n_frames=40)
    return root


def test_decode_clip_shape_and_short_side(tmp_path: Path) -> None:
    write_video(tmp_path / "wide.avi", n_frames=40)
    frames = predecoder.decode_clip(tmp_path / "wide.avi")
    assert frames.shape == (32, 256, 455, 3)
    assert frames.dtype == np.uint8
    assert frames[0].mean() < frames[-1].mean()  # spans the clip from first to last frame


def test_short_clip_is_padded_by_repeating_not_dropped(tmp_path: Path) -> None:
    write_video(tmp_path / "short.avi", n_frames=5)
    assert predecoder.decode_clip(tmp_path / "short.avi").shape[0] == 32


def test_predecode_writes_three_way_manifest(video_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "npy"
    predecoder.predecode(video_root, out, fraction=0.25)
    rows = read_manifest(out / "manifest.csv")

    assert Counter((r["split"], r["label"]) for r in rows) == {
        ("train", 0): 6,
        ("train", 1): 6,
        ("select", 0): 2,
        ("select", 1): 2,
        ("test", 0): 2,
        ("test", 1): 2,
    }
    for row in rows:
        assert (out / row["path"]).is_file() and (out / row["source"]).is_file()
        assert (row["split"] == "test") == row["path"].startswith("val/")

    dataset = RWF2000Dataset(str(out), split="select", strict=True)
    video, label = dataset[0]
    assert dataset.samples[0][0].endswith(".npy")
    assert dataset.sources[0].endswith(".avi")
    assert tuple(video.shape) == (3, 16, 224, 224)
    assert label in (0, 1)
    with pytest.raises(ValueError, match="no clips for split"):
        RWF2000Dataset(str(out), split="val")


def test_predecode_reports_failures_and_writes_no_manifest(tmp_path: Path) -> None:
    for split in ("train", "val"):
        for class_name in ("Fight", "NonFight"):
            write_video(tmp_path / split / class_name / "ok.avi", n_frames=4)
    (tmp_path / "train" / "Fight" / "broken.avi").write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="broken.avi"):
        predecoder.predecode(tmp_path, tmp_path)
    assert not (tmp_path / "manifest.csv").exists()


def test_dataset_prefers_npy_without_manifest(tmp_path: Path) -> None:
    for class_name in ("Fight", "NonFight"):
        write_video(tmp_path / "train" / class_name / "clip.avi", n_frames=20)
    np.save(tmp_path / "train" / "Fight" / "clip.npy", np.zeros((32, 256, 455, 3), dtype=np.uint8))
    dataset = RWF2000Dataset(str(tmp_path), split="train")
    assert [Path(p).suffix for p, _ in dataset.samples] == [".npy", ".avi"]


def test_strict_dataset_raises_on_unreadable_clip(tmp_path: Path) -> None:
    for class_name in ("Fight", "NonFight"):
        (tmp_path / "train" / class_name).mkdir(parents=True)
        (tmp_path / "train" / class_name / "bad.avi").write_bytes(b"junk")
    with pytest.raises(RuntimeError):
        RWF2000Dataset(str(tmp_path), split="train", strict=True)[0]
