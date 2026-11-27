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
from drishti.actions.splits import grouped_holdout, read_manifest, source_id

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


def write_map(root: Path) -> None:
    """An extraction map where every two consecutive clips of a folder share a source video."""
    rows = []
    for video in sorted(root.rglob("*.avi")):
        split, class_name = video.parts[-3:-1]
        index = len([r for r in rows if r[0].startswith(f"{split}/{class_name}/")])
        original = f"RWF-2000/{split}/{class_name}/{split}-{class_name}-src{index // 2}_{index % 2}.avi"
        rows.append((video.relative_to(root).as_posix(), original))
    with (root / "extraction_map.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([("path", "original_name"), *rows])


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

def grouped_items() -> list[tuple[str, int, str]]:
    """800 clips per label in source videos of 1 to 9 clips."""
    items = []
    for label, name in enumerate(("NonFight", "Fight")):
        clip, source = 0, 0
        while clip < 800:
            for _ in range(min(source % 9 + 1, 800 - clip)):
                items.append((f"{name}_{clip:04d}", label, f"{name}-src{source}"))
                clip += 1
            source += 1
    return items


def test_source_id_is_the_stem_before_the_final_number() -> None:
    assert source_id("RWF-2000/train/Fight/-1l5631l3fg_0.avi") == "-1l5631l3fg"
    assert source_id("d/val/Fight/0_DzLlklZa0_12.avi") == "0_DzLlklZa0"
    assert source_id("d/val/Fight/Драка_на_улице_3.avi") == "Драка_на_улице"
    assert source_id("no_number.avi") == "no_number"


def test_no_source_appears_in_both_train_and_select() -> None:
    items = grouped_items()
    select = grouped_holdout(items)
    train_sources = {group for key, _, group in items if key not in select}
    select_sources = {group for key, _, group in items if key in select}
    assert train_sources.isdisjoint(select_sources)

    per_label = Counter(label for key, label, _ in items if key in select)
    for label in (0, 1):
        assert 0.13 <= per_label[label] / 800 <= 0.17


def test_a_source_with_both_labels_stays_on_one_side() -> None:
    items = [(f"clip{i}", i % 2, f"src{i // 4}") for i in range(400)]
    select = grouped_holdout(items)
    sides = {}
    for key, _, group in items:
        sides.setdefault(group, set()).add(key in select)
    assert all(len(side) == 1 for side in sides.values())


def test_holdout_is_reproducible_and_order_independent() -> None:
    items = grouped_items()
    first = grouped_holdout(items, seed=42)
    assert grouped_holdout(items[::-1], seed=42) == first
    assert grouped_holdout(items, seed=43) != first


# ── pre-decoding and dataset ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def video_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("rwf")
    for split, per_class in (("train", 8), ("val", 2)):
        for class_name in ("Fight", "NonFight"):
            for i in range(per_class):
                write_video(root / split / class_name / f"{class_name}_{i:04d}.avi", n_frames=40)
    write_map(root)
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
        assert row["source_id"].startswith(row["path"].split("/")[0])
    train_sources = {r["source_id"] for r in rows if r["split"] == "train"}
    assert train_sources.isdisjoint(r["source_id"] for r in rows if r["split"] == "select")

    dataset = RWF2000Dataset(str(out), split="select")
    video, label = dataset[0]
    assert dataset.samples[0][0].endswith(".npy")
    assert dataset.sources[0].endswith(".avi")
    assert dataset.source_ids == [r["source_id"] for r in rows if r["split"] == "select"]
    assert tuple(video.shape) == (3, 16, 224, 224)
    assert label in (0, 1)
    with pytest.raises(ValueError, match="no clips for split"):
        RWF2000Dataset(str(out), split="val")


def test_corrupt_fight_clip_is_excluded_not_relabelled(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for split, per_class in (("train", 8), ("val", 2)):
        for class_name in ("Fight", "NonFight"):
            for i in range(per_class):
                write_video(tmp_path / split / class_name / f"{class_name}_{i:04d}.avi", n_frames=8)
    corrupt = tmp_path / "val" / "Fight" / "Fight_0001.avi"
    corrupt.write_bytes(b"not a video")
    write_map(tmp_path)

    rows = predecoder.predecode(tmp_path, tmp_path, fraction=0.25)

    assert len(rows) == 19
    assert "val/Fight/Fight_0001.npy" not in {r["path"] for r in read_manifest(tmp_path / "manifest.csv")}
    assert "Fight_0001.avi" in caplog.text and "no frames could be decoded" in caplog.text
    with (tmp_path / "decode_failures.csv").open(encoding="utf-8") as handle:
        [failure] = list(csv.DictReader(handle))
    assert (failure["path"], failure["label"], failure["split"]) == (str(corrupt), "1", "test")

    caplog.clear()
    dataset = RWF2000Dataset(str(tmp_path), split="test")
    assert "Fight_0001.avi" in caplog.text
    assert len(dataset) == 3
    assert dataset.class_counts() == {"Fight": 1, "NonFight": 2}
    for index in range(len(dataset)):
        video, label = dataset[index]
        assert label == int(Path(dataset.sources[index]).parent.name == "Fight")
        assert video.abs().sum() > 0


def test_predecode_replaces_a_truncated_array(tmp_path: Path) -> None:
    for split in ("train", "val"):
        for class_name in ("Fight", "NonFight"):
            for i in range(8):
                write_video(tmp_path / split / class_name / f"{class_name}_{i:04d}.avi", n_frames=4)
    write_map(tmp_path)
    predecoder.predecode(tmp_path, tmp_path, fraction=0.25)
    array = tmp_path / "val" / "Fight" / "Fight_0000.npy"
    array.write_bytes(array.read_bytes()[:1000])
    predecoder.predecode(tmp_path, tmp_path, fraction=0.25)
    assert np.load(array).shape[0] == 32


def test_dataset_prefers_npy_without_manifest(tmp_path: Path) -> None:
    for class_name in ("Fight", "NonFight"):
        write_video(tmp_path / "train" / class_name / "clip.avi", n_frames=20)
    np.save(tmp_path / "train" / "Fight" / "clip.npy", np.zeros((32, 256, 455, 3), dtype=np.uint8))
    dataset = RWF2000Dataset(str(tmp_path), split="train")
    assert [Path(p).suffix for p, _ in dataset.samples] == [".npy", ".avi"]


def test_dataset_never_returns_a_blank_clip(tmp_path: Path) -> None:
    for class_name in ("Fight", "NonFight"):
        (tmp_path / "train" / class_name).mkdir(parents=True)
        (tmp_path / "train" / class_name / "bad.avi").write_bytes(b"junk")
    with pytest.raises(RuntimeError):
        RWF2000Dataset(str(tmp_path), split="train")[0]
