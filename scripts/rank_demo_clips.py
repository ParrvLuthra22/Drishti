"""Rank RWF-2000 val clips by fight probability, to pick clips for a demo.

Prints the Fight clips the model is most sure about and the NonFight clips it is least likely to
call a fight. Clips are loaded through RWF2000Dataset, so sampling matches training.

    uv run python scripts/rank_demo_clips.py
    uv run python scripts/rank_demo_clips.py --root /path/to/RWF-2000 --top 5
"""

import argparse
import sys
from pathlib import Path

import torch
from rich.progress import track

from drishti.actions.dataset import LABELS, RWF2000Dataset
from drishti.actions.fight_detector import load_model
from drishti.actions.trainer import collate_clips, resolve_device

MODEL_REPO = "Parrv/drishti-fight-detector"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="~/Downloads/RWF-2000", help="folder that contains val/")
    parser.add_argument("--model", default=MODEL_REPO, help="Hub repo id or local checkpoint folder")
    parser.add_argument("--top", type=int, default=10, help="clips to print per class")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not (root / "val").is_dir():
        print(f"No val folder at {root / 'val'}. Pass --root with the folder that contains val/.")
        return 1
    dataset = RWF2000Dataset(str(root), split="val", num_frames=16)

    device = resolve_device(args.device)
    model = load_model(args.model).to(device).eval()
    fight_index = int(model.config.label2id.get("Fight", 1))

    scores: list[tuple[float, int, str]] = []  # (fight probability, label, path)
    skipped: list[str] = []
    batch: list[tuple[torch.Tensor, int]] = []
    paths: list[str] = []

    def score_batch() -> None:
        pixel_values, labels = collate_clips(batch)
        with torch.no_grad():
            probs = torch.softmax(model(pixel_values=pixel_values.to(device)).logits, dim=-1)[:, fight_index]
        scores.extend(zip(probs.cpu().tolist(), labels.tolist(), paths, strict=True))
        batch.clear()
        paths.clear()

    for index in track(range(len(dataset)), description="Scoring"):
        path = dataset.samples[index][0]
        try:
            batch.append(dataset[index])
        except Exception as exc:  # noqa: BLE001 - one bad clip must not end a long run
            skipped.append(f"{path} ({exc})")
            continue
        paths.append(path)
        if len(batch) == args.batch_size:
            score_batch()
    if batch:
        score_batch()

    for class_name, title, highest in (
        ("Fight", "Fight clips with the highest fight probability", True),
        ("NonFight", "NonFight clips with the lowest fight probability", False),
    ):
        ranked = sorted((s for s in scores if s[1] == LABELS[class_name]), reverse=highest)
        print(f"\n{title}:")
        for prob, _, path in ranked[: args.top]:
            print(f"  {prob:.4f}  {path}")

    if skipped:
        print(f"\nSkipped {len(skipped)} clips:", *skipped, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
