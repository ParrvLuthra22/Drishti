# RWF-2000 source overlap

`source_id` is the original file stem before the final `_<number>`. It is a name-based proxy: it cannot detect one video uploaded under two names.

Names read from: the file listing of the public Hugging Face mirror `A1mal/RWF-2000-Dataset`. On the real zip the following were separately confirmed: 2000 clips, 945 unique sources, 317 sources with more than one clip (max 22) and 0 shared between official train and val. All other figures here come from the mirror only; regenerate from your own `extraction_map.csv` to confirm them.

## Clips per source

| Set | Clips | Unique sources | Sources with >1 clip | Clips in those | Min | Median | Max |
|-----|------:|---------------:|---------------------:|---------------:|----:|-------:|----:|
| all | 2000 | 945 | 317 | 1372 | 1 | 1 | 22 |
| official train | 1600 | 765 | 263 | 1098 | 1 | 1 | 22 |
| official val | 400 | 180 | 54 | 274 | 1 | 1 | 13 |

## Official train / val overlap

- **0 source_ids appear in both** official train and official val (of 180 sources in val).
- **0 of 400 val clips (0.0%)** come from a source also in train: 0 of 200 Fight, 0 of 200 NonFight.
- 0 train clips come from those shared sources.
- 150 source_ids have both Fight and NonFight clips (listed below).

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

## Sources with both labels

Clip counts per official split and class.

| source_id | train Fight | train NonFight | val Fight | val NonFight |
|---|---:|---:|---:|---:|
| `-1l5631l3fg` | 3 | 2 | 0 | 0 |
| `0H2s9UJcNJ0` | 5 | 3 | 0 | 0 |
| `0TFi8D8IBg4` | 1 | 1 | 0 | 0 |
| `0_DzLlklZa0` | 4 | 4 | 0 | 0 |
| `0vasozvJYvk` | 1 | 3 | 0 | 0 |
| `1MVS2QPWbHc` | 0 | 0 | 6 | 2 |
| `1O4KGHbRt3M` | 5 | 2 | 0 | 0 |
| `1dsLuL5Lvbc` | 4 | 1 | 0 | 0 |
| `1tU4kxa51vw` | 1 | 3 | 0 | 0 |
| `24E0xYYUz44` | 8 | 3 | 0 | 0 |
| `39BFeYnbu-I` | 0 | 0 | 9 | 1 |
| `3CQi0ZCCHvc` | 3 | 3 | 0 | 0 |
| `3OKArbzg1uc` | 5 | 1 | 0 | 0 |
| `3SS0E4SmTk8` | 2 | 3 | 0 | 0 |
| `3Vw7MoNBgx4` | 1 | 2 | 0 | 0 |
| `3kpviz7lAMY` | 5 | 1 | 0 | 0 |
| `4HH7yMU8y9A` | 2 | 4 | 0 | 0 |
| `4RqDG4I4iAk` | 9 | 3 | 0 | 0 |
| `4yTlGiDoxBo` | 6 | 3 | 0 | 0 |
| `6Dej3-k3MRE` | 6 | 3 | 0 | 0 |
| `6Rl7q_kXYbg` | 0 | 0 | 6 | 1 |
| `6mrIIcAQ2fI` | 3 | 2 | 0 | 0 |
| `7R1m3V8C30g` | 3 | 2 | 0 | 0 |
| `7gLKFV5voOg` | 0 | 0 | 2 | 1 |
| `7qtRgyFsk3s` | 2 | 2 | 0 | 0 |
| `88ndrvAZpE8` | 2 | 2 | 0 | 0 |
| `8SWZq5we_fk` | 2 | 3 | 0 | 0 |
| `8VqTmuq4HcI` | 1 | 3 | 0 | 0 |
| `8pKKdS7rhXo` | 3 | 1 | 0 | 0 |
| `9U8J4abJGDg` | 1 | 1 | 0 | 0 |
| `A7FCl8G35Cs` | 0 | 0 | 2 | 2 |
| `API3q8TBGu4` | 1 | 2 | 0 | 0 |
| `Am9mUxPTvK4` | 2 | 1 | 0 | 0 |
| `AsGAgf8U2rk` | 1 | 1 | 0 | 0 |
| `BpargJW29Wo` | 5 | 2 | 0 | 0 |
| `C4SQF-UZzkA` | 1 | 3 | 0 | 0 |
| `CqJB8ZWLZ-o` | 2 | 4 | 0 | 0 |
| `DIsQwAdR8MI` | 1 | 1 | 0 | 0 |
| `DTq6Gu30-uA` | 7 | 3 | 0 | 0 |
| `E0Huf4Qi0JE` | 2 | 1 | 0 | 0 |
| `E2gqgFNyPL8` | 1 | 3 | 0 | 0 |
| `EFv961C5RgY` | 0 | 0 | 2 | 1 |
| `F7W6PQ3V3y8` | 12 | 4 | 0 | 0 |
| `FSaZ8wiFw8Q` | 1 | 1 | 0 | 0 |
| `FZDDNtcaBcw` | 3 | 1 | 0 | 0 |
| `GhZRf4GIw0w` | 1 | 1 | 0 | 0 |
| `Gr3ikl6A2bE` | 2 | 1 | 0 | 0 |
| `H1AzC-GyKto` | 2 | 4 | 0 | 0 |
| `HVSv9sgz2ZI` | 5 | 4 | 0 | 0 |
| `HW48LUZKOL4` | 4 | 4 | 0 | 0 |
| `H_VQJU0Bqpc` | 2 | 4 | 0 | 0 |
| `I-QiUMPTWNE` | 0 | 0 | 9 | 3 |
| `I-x0G5pAan0` | 1 | 2 | 0 | 0 |
| `JECBfnp2ZXc` | 0 | 0 | 7 | 3 |
| `JPIeYvRgo6I` | 2 | 3 | 0 | 0 |
| `JwTPruSFTjk` | 2 | 2 | 0 | 0 |
| `K_7hT4N2QCE` | 3 | 1 | 0 | 0 |
| `LLo_TXIz5-g` | 1 | 2 | 0 | 0 |
| `MxkTo5F-nvU` | 0 | 0 | 5 | 1 |
| `N1Q9v-saJ_g` | 3 | 1 | 0 | 0 |
| `NPeKBgURcxI` | 3 | 3 | 0 | 0 |
| `NvYo6CS_i_A` | 4 | 2 | 0 | 0 |
| `NxtwlqSnLbY` | 4 | 2 | 0 | 0 |
| `OAfV0xPIhZw` | 5 | 2 | 0 | 0 |
| `OTVE3eLAuUM` | 3 | 3 | 0 | 0 |
| `PFw7SeFOD04` | 4 | 2 | 0 | 0 |
| `PJDdPv2b9-s` | 1 | 2 | 0 | 0 |
| `PTy2vx8Ejas` | 5 | 1 | 0 | 0 |
| `Pe1uIhp4dAQ` | 5 | 2 | 0 | 0 |
| `QUGT4a6qcJs` | 3 | 1 | 0 | 0 |
| `Qj3oZsaqNGE` | 0 | 0 | 2 | 1 |
| `R1A_AxUKosk` | 5 | 2 | 0 | 0 |
| `RGIpCpdlzI8` | 1 | 2 | 0 | 0 |
| `RIXaF_TkLlU` | 0 | 0 | 6 | 3 |
| `Ri_poPbOu-k` | 3 | 3 | 0 | 0 |
| `Ry5c1PbcIa0` | 0 | 0 | 1 | 1 |
| `SCnBiAteLVI` | 2 | 3 | 0 | 0 |
| `SJRnWfHAx_E` | 0 | 0 | 4 | 3 |
| `Suv_mMs8J9g` | 1 | 1 | 0 | 0 |
| `TJfoIe801t8` | 1 | 1 | 0 | 0 |
| `TuWan04E3gQ` | 2 | 2 | 0 | 0 |
| `UvLAudRA91Y` | 2 | 3 | 0 | 0 |
| `V726w0IKCp4` | 4 | 1 | 0 | 0 |
| `VYWWsld6ibI` | 1 | 1 | 0 | 0 |
| `VbwTMJroTbI` | 1 | 2 | 0 | 0 |
| `Vd27cYFthms` | 1 | 1 | 0 | 0 |
| `Wby1vUy8aYI` | 3 | 1 | 0 | 0 |
| `Wq0BuA8GM84` | 0 | 0 | 1 | 2 |
| `Xcd0v-KhKL4` | 0 | 0 | 1 | 1 |
| `YDOJvzChqSg` | 0 | 0 | 5 | 1 |
| `_q5Nwh4Z6ao` | 14 | 8 | 0 | 0 |
| `a2qLzOu_n0s` | 5 | 1 | 0 | 0 |
| `a7gBQaAFEtw` | 2 | 6 | 0 | 0 |
| `aKK0B4kpKZA` | 2 | 1 | 0 | 0 |
| `aKgSasWRJ2s` | 4 | 1 | 0 | 0 |
| `as4zD6d86q0` | 3 | 1 | 0 | 0 |
| `b6XfVAZC9Zs` | 7 | 3 | 0 | 0 |
| `bW2vHhYbzHM` | 0 | 0 | 1 | 2 |
| `bd48s5BpoGY` | 1 | 1 | 0 | 0 |
| `cAp5A44HRS8` | 2 | 2 | 0 | 0 |
| `cJvLTWGs-SE` | 2 | 2 | 0 | 0 |
| `cWJ92fkhME4` | 1 | 1 | 0 | 0 |
| `dOM7frJMFbc` | 3 | 4 | 0 | 0 |
| `dP20avzQAf8` | 2 | 1 | 0 | 0 |
| `dt8YUGoOSgQ` | 2 | 2 | 0 | 0 |
| `e4U3gEDEB58` | 1 | 1 | 0 | 0 |
| `etyiEs3j8x8` | 0 | 0 | 7 | 3 |
| `f50PQz7mXds` | 2 | 2 | 0 | 0 |
| `fwEk96k8g_I` | 4 | 2 | 0 | 0 |
| `gHcG_c1i4uE` | 1 | 2 | 0 | 0 |
| `gJDvtfRrM7k` | 2 | 1 | 0 | 0 |
| `gR4OsEPl894` | 2 | 4 | 0 | 0 |
| `i2sLegg2JPA` | 2 | 2 | 0 | 0 |
| `i5xJxtv4gXs` | 5 | 3 | 0 | 0 |
| `iquSbj5Wqj0` | 2 | 1 | 0 | 0 |
| `jILBnY3lB2Q` | 1 | 4 | 0 | 0 |
| `jTbvVbkUaPM` | 3 | 3 | 0 | 0 |
| `kExp3yhspR0` | 4 | 3 | 0 | 0 |
| `kLHNW0uRutY` | 6 | 1 | 0 | 0 |
| `kMI2JME3Aag` | 3 | 5 | 0 | 0 |
| `kOp57sQKMPY` | 2 | 3 | 0 | 0 |
| `l4gqDHx9_dI` | 4 | 2 | 0 | 0 |
| `lmfaDmCCRoY` | 8 | 1 | 0 | 0 |
| `mRqg-WXiR7Q` | 4 | 1 | 0 | 0 |
| `mX4cQM1xMFc` | 3 | 1 | 0 | 0 |
| `mwuiYEBdkJs` | 0 | 0 | 6 | 2 |
| `nVdn1krnTCQ` | 0 | 0 | 6 | 3 |
| `nuf-d5GugL0` | 0 | 0 | 10 | 3 |
| `oDGm-DOOyI4` | 2 | 3 | 0 | 0 |
| `oIEZ45OCmAw` | 5 | 1 | 0 | 0 |
| `oVMhWJIpHnc` | 1 | 3 | 0 | 0 |
| `oW8ySS0rN4Y` | 2 | 1 | 0 | 0 |
| `p19HiyCX7EQ` | 3 | 1 | 0 | 0 |
| `pKOUG5AqLpY` | 2 | 2 | 0 | 0 |
| `qaAclucigpY` | 0 | 0 | 4 | 3 |
| `qmvilMkD57M` | 2 | 2 | 0 | 0 |
| `qrWTk-2a13o` | 3 | 3 | 0 | 0 |
| `r8PX3ZJ1_II` | 1 | 1 | 0 | 0 |
| `s-jW4cyavW0` | 3 | 2 | 0 | 0 |
| `tILABXoHE7s` | 6 | 3 | 0 | 0 |
| `tIvvuvuJFYc` | 3 | 1 | 0 | 0 |
| `tf_X7GtOGyE` | 0 | 0 | 4 | 3 |
| `uXf4C-YwbtM` | 2 | 2 | 0 | 0 |
| `ug2tQMG8DC0` | 3 | 1 | 0 | 0 |
| `umOs1WLBkuo` | 3 | 3 | 0 | 0 |
| `v4dhdnsxiX4` | 0 | 0 | 4 | 3 |
| `vBwKQfJYG1Q` | 7 | 2 | 0 | 0 |
| `vQKHxtrdEHM` | 9 | 2 | 0 | 0 |
| `xKq3hlefCUI` | 2 | 1 | 0 | 0 |
| `zOqs7Oh9oDM` | 0 | 0 | 4 | 1 |
