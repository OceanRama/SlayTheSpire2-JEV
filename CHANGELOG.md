# Changelog

## After v0.1.0

- The project formerly known as JEV Spire A10 is now [SlayTheSpire2-JEV](https://github.com/OceanRama/SlayTheSpire2-JEV). The [replay and results](https://oceanrama.github.io/SlayTheSpire2-JEV/) have moved. The v0.1.0 tag and its evidence are unchanged.

- Added [English](https://oceanrama.github.io/SlayTheSpire2-JEV/) and [Chinese](https://oceanrama.github.io/SlayTheSpire2-JEV/zh.html) video players. The README previews slow down the last two choices. The one-minute edit shows JEV action probabilities and S49 recommendations at 32 [recorded decision times](demo/bosses.json). The original clip and logs are unchanged.

- Added the [decision harness](HARNESS.md), per-row public menu projections and standard-library replay tests. Compare an unmasked decision at step 775 with reward-loop intervention at step 89. The original first-clear logs remain unchanged.

- Documented the [seven earlier 2B experiments](SCALING.md), 140 per-game records and the shared 24k training-index digest. These are historical results. The first-clear release and its results remain unchanged.

## [v0.1.0](https://github.com/OceanRama/SlayTheSpire2-JEV/releases/tag/v0.1.0) · 2026-12-30 · First A10 Double Boss Clear

Our first recorded full A10 Ironclad clear with a locally post-trained Qwen3.5-9B. Based on the [original research snapshot](https://github.com/OceanRama/SlayTheSpire2-JEV/commit/e874e17eae1d6cb7a9ddfeac9694fef383cc9d3a).

- Shared the silent client replay, D33 decision log, 96 boss action alignments and 30 paired development results.
- Published the [training method](METHOD.md), core PyTorch scoring and distillation code, projected training features and CPU baseline.
- Added [Dev20 checkpoint history](evaluation/dev20.csv) and an automated comparison between [reported results](BENCHMARKS.md) and both per-game CSVs.
- Documented [model](MODEL_CARD.md) and [dataset](DATASET_CARD.md) limitations, [research plans](ROADMAP.md), [upstream contributions](CREDITS.md) and [how to contribute](CONTRIBUTING.md).

This release preserves a development milestone. It does not establish a stable win rate. Model weights and the playable game runtime are excluded.
