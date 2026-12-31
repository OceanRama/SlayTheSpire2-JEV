# Training recipe selection at 2B and transfer to 9B

[中文](README.zh-CN.md) · [Per-game 2B history](evaluation/recipe_search.csv) · [Training lineage](evaluation/lineage.json) · [9B results](BENCHMARKS.md)

The initial Qwen3.5-2B experiments explored decision coverage, sampling ratios, sample weights and the point at which to introduce student trajectories. This smaller model allowed several local iterations before committing to a 9B run.

[YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet) supplied the headless host and S49 Ironclad expert for data collection, teacher labels and evaluation.

## Seven 2B experiments on the same 20 development seeds

<!-- results -->
| 2B run | Exposures | Act I boss entries | Act I clears | Act II boss entries | Wins | Deaths | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pack2_e1 | 24,000 | 10 | 3 | 1 | 0 | 20 | 0 |
| pack2_e2 | 48,000 | 12 | 4 | 1 | 0 | 20 | 0 |
| v4b | 24,000 | 14 | 6 | 1 | 0 | 19 | 1 |
| v5 | 44,000 | 12 | 5 | 4 | 0 | 20 | 0 |
| v6 | 24,000 | 7 | 3 | 2 | 0 | 20 | 0 |
| v7 | 44,000 | 15 | 7 | 3 | 0 | 20 | 0 |
| v8 | 54,000 | 14 | 6 | 2 | 0 | 20 | 0 |
<!-- results -->

The counts come from 140 archived attempts, with no missing games. An entry means that the fight began. All seven 2B versions had zero Act II clears. One v4b game hit the step cap. These were exploratory runs with changes to sampling, weights, input presentation and loop handling. They share seeds but do not isolate one causal variable.

### Selection criteria

**Foundation data.** A second pass over pack2 increased Act I clears from three to four. With a fresh 2B adapter, v4b reached six at 24,000 exposures. Changes included broader coverage across all three acts, adjusted weights for avoiding elite fights, and source-card context in selection menus. The 9B foundation reused this v4b index.

**Correction schedule.** The v5 curriculum emphasized potions, difficult encounters and pairs where changes in context should reverse an action preference. This student reached the Act II boss four times but cleared Act I less often than v4b. In v6, a fresh 24k run included 5,000 student-trajectory decisions and cleared Act I three times. Starting from the v4b checkpoint, v7 included 2,000 corrections in a 20k second phase and cleared Act I seven times. A further 10k in v8 reduced that count to six. These results motivated a broad foundation followed by smaller correction rounds. The optimal fraction remains unknown.

## Transfer between model sizes

```text
Qwen3.5-2B + fresh LoRA  →  v4b 24k  →  v5
                                    ↘  v7  →  v8
                              │
                   reuse the 24k data recipe
                              ↓
Qwen3.5-9B + fresh LoRA  →  v4b 24k  →  +3,200  →  +1,600  →  D33 WIN
```

Cold start here means a new **task adapter and scoring head** on an existing pretrained language model. Both sizes used rank-8 LoRA with zero-initialized B matrices and a head initialized from the respective backbone's Yes minus No projection. The base models were already pretrained. No 2B checkpoint was loaded into the 9B model. S49 provided supervision throughout.

The 2B v4b and 9B foundation jobs recorded the same original ordered training index below.

```text
508a4823656ee442ad4fd46c90df4829c71e59100c4959ee3e3f47f4b88c080f
```

The 9B run began at zero, reached 7,600 exposures and continued through same-size checkpoints to 24,000. The student then collected its **own** new trajectories. The two follow-ups used 600 and 320 student decisions respectively, mixed with earlier teacher examples. Their data, learning rates and weights are documented in [the method](METHOD.md).

## Verification scope

Run `python benchmarks.py` to rebuild both model histories. Run `python verify.py` to check the tables, compare the three training-index digests with the [foundation manifest](data/manifest.json), and audit the public artifacts.

[Lineage](evaluation/lineage.json) contains selected receipt fields and hashes of the original training reports and checkpoint manifests. A matching digest is a provenance reference. The original training index, full runtime logs and checkpoints are not in the public archive. The shared 24k index identifies the training recipe, while the released histogram files have their own hashes.

The 9B foundation cleared Act I seven times on Dev20. The final pilot cleared it nine times but still had **zero full Dev20 wins**. Its first full clear came on D33 in a separate development panel. Repeating that success on unseen seeds is the [next question](ROADMAP.md).
