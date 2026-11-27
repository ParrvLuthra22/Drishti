"""Report how RWF-2000 clips share source videos, and write docs/rwf2000_leakage.md.

Reads only file names, from the extraction map of an extracted dataset.

    uv run python scripts/report_rwf2000_leakage.py --map data/rwf2000/extraction_map.csv
"""

import argparse
import re
import statistics
from collections import Counter
from pathlib import Path

from rich.console import Console

from drishti.actions.splits import grouped_holdout, read_extraction_map, source_id

console = Console()

CLASSES = ("Fight", "NonFight")


def summarize(name_map: dict[str, str]) -> dict:
    """`name_map` maps {split}/{class}/{file} to the original name."""
    clips = []
    for path, original in name_map.items():
        split, class_name, _ = path.split("/")
        clips.append((path, split, class_name, source_id(original)))

    def stats(selected: list[tuple]) -> dict:
        sizes = Counter(source for *_, source in selected).values()
        return {
            "clips": len(selected),
            "sources": len(sizes),
            "multi_sources": sum(n > 1 for n in sizes),
            "multi_clips": sum(n for n in sizes if n > 1),
            "min": min(sizes),
            "median": statistics.median(sizes),
            "max": max(sizes),
        }

    train = [c for c in clips if c[1] == "train"]
    val = [c for c in clips if c[1] == "val"]
    shared = {c[3] for c in train} & {c[3] for c in val}
    by_class = {name: {c[3] for c in clips if c[2] == name} for name in CLASSES}

    # Names like "0AvTZRYx" used by a single clip look machine-generated: they say nothing about
    # which video the clip was cut from.
    per_source = Counter(c[3] for c in clips)
    opaque = Counter(c[1] for c in clips if per_source[c[3]] == 1 and re.fullmatch(r"[A-Za-z0-9]{8}", c[3]))

    select = grouped_holdout([(path, CLASSES.index(name), source) for path, _, name, source in train])
    return {
        "opaque": opaque,
        "stats": {"all": stats(clips), "official train": stats(train), "official val": stats(val)},
        "shared_sources": sorted(shared),
        "val_clips_shared": Counter(c[2] for c in val if c[3] in shared),
        "train_clips_shared": Counter(c[2] for c in train if c[3] in shared),
        "val_clips": Counter(c[2] for c in val),
        "cross_class": {
            source: Counter((c[1], c[2]) for c in clips if c[3] == source)
            for source in sorted(by_class["Fight"] & by_class["NonFight"])
        },
        "split": Counter(("select" if c[0] in select else "train", c[2]) for c in train),
        "split_sources_shared": len(
            {c[3] for c in train if c[0] in select} & {c[3] for c in train if c[0] not in select}
        ),
    }


def to_markdown(summary: dict, origin: str) -> str:
    shared, val_shared, val_clips = summary["shared_sources"], summary["val_clips_shared"], summary["val_clips"]
    n_shared, n_val = sum(val_shared.values()), sum(val_clips.values())
    lines = [
        "# RWF-2000 source overlap",
        "",
        (
            "`source_id` is the original file stem before the final `_<number>`. It is a name-based proxy: "
            "it cannot detect one video uploaded under two names."
        ),
        "",
        f"Names read from: {origin}",
        "",
        "## Clips per source",
        "",
        "| Set | Clips | Unique sources | Sources with >1 clip | Clips in those | Min | Median | Max |",
        "|-----|------:|---------------:|---------------------:|---------------:|----:|-------:|----:|",
    ]
    lines += [
        (
            f"| {name} | {s['clips']} | {s['sources']} | {s['multi_sources']} | {s['multi_clips']} "
            f"| {s['min']} | {s['median']:g} | {s['max']} |"
        )
        for name, s in summary["stats"].items()
    ]
    lines += [
        "",
        "## Official train / val overlap",
        "",
        (
            f"- **{len(shared)} source_ids appear in both** official train and official val "
            f"(of {summary['stats']['official val']['sources']} sources in val)."
        ),
        f"- **{n_shared} of {n_val} val clips ({n_shared / n_val:.1%})** come from a source also in train: "
        + ", ".join(f"{val_shared[c]} of {val_clips[c]} {c}" for c in CLASSES)
        + ".",
        f"- {sum(summary['train_clips_shared'].values())} train clips come from those shared sources.",
        f"- {len(summary['cross_class'])} source_ids have both Fight and NonFight clips (listed below).",
        "",
        "The official val set is used unchanged as `test`, so any overlap above remains in the test numbers.",
        "",
        "## What this does not show",
        "",
        (
            f"{sum(summary['opaque'].values())} clips ({summary['opaque']['train']} train, "
            f"{summary['opaque']['val']} val) have a random-looking 8-character name used by no other clip. "
            "Their names cannot reveal a shared source, so related footage among them would go unnoticed, "
            "both between train and val and between train and select. Ruling that out needs a comparison "
            "of the video content."
        ),
        "",
        "## Train / select split",
        "",
        "Group-aware and stratified by label (StratifiedGroupKFold, seed 42, 3 of 20 folds).",
        "",
        "| Split | Fight | NonFight |",
        "|-------|------:|---------:|",
    ]
    lines += [
        f"| {side} | {summary['split'][(side, 'Fight')]} | {summary['split'][(side, 'NonFight')]} |"
        for side in ("train", "select")
    ]
    lines += ["", f"source_ids in both train and select: {summary['split_sources_shared']}.", ""]
    if shared:
        lines += ["## Shared source_ids", ""] + [f"- `{s}`" for s in shared] + [""]

    columns = [(split, name) for split in ("train", "val") for name in CLASSES]
    lines += [
        "## Sources with both labels",
        "",
        "Clip counts per official split and class.",
        "",
        "| source_id | " + " | ".join(f"{split} {name}" for split, name in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for source, counts in summary["cross_class"].items():
        cell = source.replace("|", "\\|")
        lines.append(f"| `{cell}` | " + " | ".join(str(counts[key]) for key in columns) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=Path("data/rwf2000/extraction_map.csv"))
    parser.add_argument("--out", type=Path, default=Path("docs/rwf2000_leakage.md"))
    parser.add_argument("--origin", help="where the names came from (default: the --map path)")
    args = parser.parse_args()

    summary = summarize(read_extraction_map(args.map))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(summary, args.origin or f"`{args.map}`"), encoding="utf-8")
    console.print(f"{len(summary['shared_sources'])} source_ids shared by train and val -> {args.out}")


if __name__ == "__main__":
    main()
