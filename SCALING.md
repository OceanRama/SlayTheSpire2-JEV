# I found the recipe at 2B before scaling to 9B

[中文](README.zh-CN.md) · [Per-game 2B history](evaluation/recipe_search.csv) · [Training lineage](evaluation/lineage.json) · [9B results](BENCHMARKS.md)

I started locally with Qwen3.5-2B because I wanted to answer a cheaper question first. **Which decisions should the model see, in what proportions, and how much should each count?** For a long time the best evidence I had was a player getting a little farther before dying. I decided to share the project when the larger student finally finished the run.

[YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet) made the experiments possible. It supplied the host and the trained S49 Ironclad expert. I used those capabilities to collect examples, compare different curricula and review the states that my own students reached.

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

### What changed my mind

**Repeating the baseline helped a little.** A second pass over pack2 took Act I clears from three to four. With a fresh 2B adapter, the v4b mix reached six at 24,000 exposures. I expanded coverage across all three acts, adjusted the weighting of decisions to avoid an elite, and gave selection menus more context about the card prompting the choice. This gave me a concrete foundation to try at 9B.

**How the corrections entered training mattered to my recipe choice.** I tried concentrating on potions, elite fights, boss fights and pairs where a change in state should change the decision. The v5 student reached the second boss four times, yet cleared Act I less often than v4b. In v6 I included 5,000 student-trajectory decisions during a fresh 24k run. Only three games cleared Act I. For v7 I returned to the v4b checkpoint and used 2,000 corrections in a 20k second phase. Seven games cleared Act I. A further 10k in v8 took that count back to six. This motivated a broad foundation followed by smaller correction rounds. It did not establish an optimal fraction.

## The handoff between model sizes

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

## What can be checked

Run `python benchmarks.py` to rebuild both model histories. Run `python verify.py` to check the tables, compare the three training-index digests with the [foundation manifest](data/manifest.json), and audit the public artifacts.

[Lineage](evaluation/lineage.json) contains selected receipt fields and hashes of the original training reports and checkpoint manifests. A matching digest is a provenance reference. The original training index, full runtime logs and checkpoints are not in the public archive. The shared 24k index identifies the training recipe, while the released histogram files have their own hashes.

The 9B foundation cleared Act I seven times on Dev20. The final pilot cleared it nine times but still had **zero full Dev20 wins**. Its first full clear came on D33 in a separate development panel. Repeating that success on unseen seeds is the [next question](ROADMAP.md).
