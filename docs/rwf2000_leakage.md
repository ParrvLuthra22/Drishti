# RWF-2000 source overlap

`source_id` is the original file stem before the final `_<number>`. It is a name-based proxy: it cannot detect one video uploaded under two names.

Names read from: the file listing of the public Hugging Face mirror `A1mal/RWF-2000-Dataset`, which keeps non-ASCII names. This is not the Kaggle download used for training: regenerate from your own `extraction_map.csv` to confirm. A second mirror (`backseollgi/RWF-2000`, zip table of contents), which replaces non-ASCII characters with `_`, gives 939 sources instead of 945 and the same zero train/val overlap.

## Clips per source

| Set | Clips | Unique sources | Min | Median | Max |
|-----|------:|---------------:|----:|-------:|----:|
| all | 2000 | 945 | 1 | 1 | 22 |
| official train | 1600 | 765 | 1 | 1 | 22 |
| official val | 400 | 180 | 1 | 1 | 13 |

## Official train / val overlap

- **0 source_ids appear in both** official train and official val (of 180 sources in val).
- **0 of 400 val clips (0.0%)** come from a source also in train: 0 of 200 Fight, 0 of 200 NonFight.
- 0 train clips come from those shared sources.
- 150 source_ids have both Fight and NonFight clips.

The official val set is used unchanged as `test`, so any overlap above remains in the test numbers.

## What this does not show

560 clips (443 train, 117 val) have a random-looking 8-character name used by no other clip. Their names cannot reveal a shared source, so related footage among them would go unnoticed, both between train and val and between train and select. Ruling that out needs a comparison of the video content.

## Train / select split

Group-aware and stratified by label (StratifiedGroupKFold, seed 42, 3 of 20 folds).

| Split | Fight | NonFight |
|-------|------:|---------:|
| train | 682 | 679 |
| select | 118 | 121 |

source_ids in both train and select: 0.
