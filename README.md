# Slay the Spire 2 — JEV

[![Research checks](https://github.com/OceanRama/SlayTheSpire2-JEV/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/OceanRama/SlayTheSpire2-JEV/actions/workflows/verify.yml) [![First clear](https://img.shields.io/badge/first_clear-v0.1.0-146b52)](https://github.com/OceanRama/SlayTheSpire2-JEV/releases/tag/v0.1.0) [![Source available](https://img.shields.io/badge/source_available-noncommercial-475569)](LICENSE)

**A local Qwen3.5-9B agent cleared Ascension 10 (A10) as Ironclad in Slay the Spire 2.** On development seed [D33](evaluation/run.json), it made 780 decisions and defeated four bosses, including both Act III bosses. This was our first clear. We have yet to measure the win rate on unseen seeds.

We used a single RTX 4090 for 9B post-training. Seven earlier Qwen3.5-2B experiments on 20 fixed development seeds produced no wins in 140 attempts. We transferred the 24,000-decision data recipe to a fresh 9B adapter, then collected trajectories from the 9B agent for two rounds of corrections.

The [JEV decision harness](HARNESS.md) turns visible game state and legal actions into candidate prompts. The local LLM scores the candidates jointly. The harness executes the highest-ranked allowed action.

**This clear would not have happened without [YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet).** SpireNet provided the headless host, legal-action interface and the trained S49 expert we learned from. Thank you, YuuLuo and contributors.

[中文介绍](README.zh-CN.md) · [Watch the 60-second decision replay](https://oceanrama.github.io/SlayTheSpire2-JEV/) · [Decision harness](HARNESS.md) · [2B to 9B](SCALING.md) · [Training method](METHOD.md) · [Benchmarks](BENCHMARKS.md)

[![Watch JEV play Bully and Bludgeon+ with 15 HP left. The chart shows the candidate probabilities and the S49 recommendation.](demo/D33-decisions-en.webp)](https://oceanrama.github.io/SlayTheSpire2-JEV/)

**15 HP, two decisions.** At [step 774](evaluation/decisions.jsonl#L775), S49 recommended Bludgeon+. JEV played Bully (28.94%), dealing 33 damage. With the boss at 69 HP, JEV ranked Bludgeon+ (27.40%) just ahead of Jackpot+ (26.36%) and finished the fight at [step 775](evaluation/decisions.jsonl#L776).

Green marks the action played. Percentages show the probability JEV assigned to each action class. S49 only observed. The [minute edit](https://oceanrama.github.io/SlayTheSpire2-JEV/) includes 32 of 96 decisions across the two fights. [Original clip without charts](demo/D33-60s.mp4).

## Reproduce the action selection

The public harness uses Python 3.11+ and the standard library. No game, GPU or model download is required for offline replay.

```sh
git clone https://github.com/OceanRama/SlayTheSpire2-JEV.git
cd SlayTheSpire2-JEV
python -m harness --step 774
python -m harness --step 775
python -m harness --step 89
python -m harness
python verify.py
python benchmarks.py
```

Step 775 shows an unmasked combat decision. Step 89 shows a reward-loop intervention. The [harness](HARNESS.md) reconstructs action classes, exclusions, selections and room history from projected observations and archived scores. The [adapter](harness/adapter.py) exposes a scoring interface for local integrations.

The release omits model weights, full game text, original token sequences and the playable runtime. The public records support selection replay and compressed-feature experiments. Regenerating the 9B scores or training the same checkpoint requires additional inputs. See the [model card](MODEL_CARD.md) and [dataset card](DATASET_CARD.md).

## Evaluation

| Development panel | Previous 9B (v9d) | Pilot (v0.1.0) |
| --- | --- | --- |
| [Dev20](evaluation/dev20.csv) | 0 wins · 18 deaths · 2 unresolved | 0 wins · 16 deaths · 4 unresolved |
| [D21–50](evaluation/pairs.csv) | 0 wins · 23 deaths · 7 unresolved | **1 win** · 27 deaths · 2 unresolved |

No missing games. D33 was a known development seed. The baseline hit a step limit on floor 24, so its outcome is unknown. These results document one clear. They do not establish an improvement in win rate.

The pilot reached the Act II boss five times in D21–50 and beat it once. Our [next experiments](ROADMAP.md) focus on reaching that fight more often and surviving it. Follow [all four checkpoints](BENCHMARKS.md), including regressions and changes to the evaluation limits.

The [winning run](evaluation/run.json) was played in the v0.114.0 headless engine, using public game state. S49 observed and forced zero moves. A reward-loop guard changed 17 raw first choices. The footage is a client v0.115.0 replay from two separate fight entries, edited to a minute. [All 96 fight decisions](demo/bosses.json) are indexed against the [780-step log](evaluation/decisions.jsonl).

## Training pipeline

1. **Teacher collection.** Record public states, all legal actions, the executed row and the full SpireNet S49 distribution. Sum the probability mass of interchangeable actions. The foundation set covers 24,000 decisions across three acts.
2. **Candidate ranking.** Following [Open-Jev](https://github.com/Zefan-Cai/Open-Jev), score each candidate with a shared language model and scalar head. Train rank-8 LoRA with soft cross-entropy and Brier loss. Prefix sharing and tiled backpropagation keep the full-menu objective within the GPU memory budget.
3. **Student-trajectory correction.** Advance the engine with the student's selected action. Label the resulting states with S49. The next two phases combine teacher replay and fresh student examples in batches of 3,200 and 1,600 decisions respectively. The evaluation games remain excluded.

[Training recipe](METHOD.md) · [PyTorch distillation](distill.py) · [9B prefix sharing](prefix9b.py) · [28,800 training records](data/README.md) covering 24,920 distinct frames.

For the CPU baseline, install NumPy and run `python ranker.py pilot`. The reported loss is measured during training on the projected features. Run `python test_harness.py` for replay checks and `python test_core.py` with PyTorch for gradient tests.

## Milestones

| Date (Pacific time) | What changed |
| --- | --- |
| Dec 30, 2026 | **First A10 double-boss clear** on D33. Shared the [v0.1.0 evidence and training core](CHANGELOG.md). |
| Dec 29, 2026 | Finished the 24,000-decision foundation evaluation and the first 3,200-decision correction round. Both had zero Dev20 wins. |
| Dec 27, 2026 | The early 7,600-decision checkpoint cleared Act I once on Dev20. |
| Dec 23–26, 2026 | Compared 2B curricula and selected the [v4b foundation and correction strategy](SCALING.md) for 9B. |

## Follow or contribute

See the [model card](MODEL_CARD.md) and [dataset card](DATASET_CARD.md) for what is available. [Report a reproduction issue or suggest an experiment](https://github.com/OceanRama/SlayTheSpire2-JEV/issues/new/choose). See [contributing](CONTRIBUTING.md), [citation](CITATION.cff) and [release history](CHANGELOG.md).

## Use and attribution

[Noncommercial research and sharing license](LICENSE). **Commercial use of our contributions requires prior written permission from OceanRama.** [Contact via Issues](https://github.com/OceanRama/SlayTheSpire2-JEV/issues). Upstream terms and third-party rights remain separate.

[Slay the Spire 2 by Mega Crit](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) · [SpireNet](https://github.com/YuuLuo/spirenet) · [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) · [Open-Jev](https://github.com/Zefan-Cai/Open-Jev) · [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B) · [Detailed credits](CREDITS.md)
