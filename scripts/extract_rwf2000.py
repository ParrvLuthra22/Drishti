"""Losslessly extract RWF-2000 from its zip under short, safe file names.

Several clips have Cyrillic names too long for Linux filesystems, so members are never extracted
under their own names: each one is read as bytes and written to
{out}/{split}/{class}/{class}_{index:04d}.avi. Nothing is skipped; any failure aborts the run.

    uv run python scripts/extract_rwf2000.py --zip data/rwf2000.zip --out data/rwf2000
"""

import argparse
import csv
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from rich.console import Console
from rich.table import Table

from drishti.actions.splits import EXTRACTION_MAP_FILE as NAME_MAP_FILE

console = Console()

SPLITS = {"train": "train", "val": "val"}
CLASSES = {"fight": "Fight", "nonfight": "NonFight"}
TARGET_COUNTS = {
    ("train", "Fight"): 800,
    ("train", "NonFight"): 800,
    ("val", "Fight"): 200,
    ("val", "NonFight"): 200,
}


def is_clip(info: zipfile.ZipInfo) -> bool:
    """True for every .avi member except macOS resource forks, which are metadata, not video."""
    path = PurePosixPath(info.filename)
    return (
        not info.is_dir()
        and path.suffix.lower() == ".avi"
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    )


def split_and_class(member_name: str) -> tuple[str, str]:
    """Read (split, class) from the two folders that contain the clip."""
    parts = PurePosixPath(member_name).parts
    split = SPLITS.get(parts[-3].lower()) if len(parts) >= 3 else None
    class_name = CLASSES.get(parts[-2].lower()) if len(parts) >= 3 else None
    if split is None or class_name is None:
        raise ValueError(f"cannot tell split/class of zip member: {member_name!r}")
    return split, class_name


def plan_extraction(members: list[zipfile.ZipInfo]) -> list[tuple[zipfile.ZipInfo, str]]:
    """Pair every clip with its sanitized relative path.

    Indices run per split and class, in order of original name, so reruns give identical names.
    """
    next_index: dict[tuple[str, str], int] = {}
    plan = []
    for info in sorted((m for m in members if is_clip(m)), key=lambda m: m.filename):
        key = split_and_class(info.filename)
        index = next_index.get(key, 0)
        next_index[key] = index + 1
        split, class_name = key
        plan.append((info, f"{split}/{class_name}/{class_name}_{index:04d}.avi"))
    return plan


def extract(zip_path: Path, out_dir: Path) -> dict[tuple[str, str], int]:
    """Extract all clips and return the number written per (split, class)."""
    with zipfile.ZipFile(zip_path) as archive:
        plan = plan_extraction(archive.infolist())
        if not plan:
            raise ValueError(f"no .avi files in {zip_path}")

        # Leftovers from an earlier extraction would be picked up by the dataset as extra clips.
        planned = {out_dir / relative for _, relative in plan}
        stray = sorted(
            p
            for split in SPLITS.values()
            for p in (out_dir / split).rglob("*")
            if p.suffix.lower() == ".avi" and p not in planned
        )
        if stray:
            raise FileExistsError(
                f"{out_dir} already holds {len(stray)} other .avi files (e.g. {stray[0]}); "
                "remove them or choose an empty --out"
            )

        counts = dict.fromkeys(TARGET_COUNTS, 0)
        for info, relative in plan:
            target = out_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            # Opening by ZipInfo reads the bytes without ever using the original name on disk.
            # zipfile checks the CRC at end of stream, so a corrupt member raises here.
            with archive.open(info) as source, partial.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            partial.replace(target)
            counts[split_and_class(info.filename)] += 1

    with (out_dir / NAME_MAP_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "original_name"])
        writer.writerows((relative, info.filename) for info, relative in plan)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=Path("data/rwf2000.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/rwf2000"))
    args = parser.parse_args()

    counts = extract(args.zip, args.out)

    table = Table("split", "class", "extracted", "target")
    for (split, class_name), target in TARGET_COUNTS.items():
        table.add_row(split, class_name, str(counts[(split, class_name)]), str(target))
    console.print(table)
    console.print(f"total: {sum(counts.values())} clips -> {args.out}")

    if counts != TARGET_COUNTS:
        console.print("[bold red]Counts do not match the RWF-2000 targets.[/bold red]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
