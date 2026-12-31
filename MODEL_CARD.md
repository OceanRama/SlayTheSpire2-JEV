# Model card · A10 Ironclad pilot

| Item | v0.1.0 |
| --- | --- |
| Task | Rank the current menu of public legal actions for one Ironclad player on Ascension 10 |
| Backbone | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) text backbone, frozen BF16, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Adaptation | Rank-8 LoRA plus a float32 scalar head, 7,200 AdamW updates on one RTX 4090 |
| Supervision | [SpireNet S49](CREDITS.md) probability distributions on teacher and student trajectories |
| Input | English narration of public game state and menu, one candidate per prompt. No screen pixels or hidden draws. |
| Output | One score per action class. Choose a representative legal row with loop controls. |
| Training | 24,000 + 3,200 + 1,600 ordered decision exposures. [Method and learning rates](METHOD.md) |
| Evaluation | [Two development panels](BENCHMARKS.md), headless v0.114.0. D33 was the sole observed pilot win. |
| Checkpoint manifest SHA-256 | `c5068c3724874800cee51714f167ece9e309bc439a0480c6e2e1f0abd5afe302` |

## Intended use and limits

Study menu ranking, expert distillation and evaluation of long-horizon policies. There is no evidence here for other characters, game versions or general play from pixels. Scores express relative action preferences, not the probability of winning the game. An action can receive a low absolute probability and still rank first in a wide menu.

The player still loses early, and long inputs or menu loops can interrupt play. The pilot had four unresolved games on Dev20 and two on D21–50. The observed clear does not estimate a stable win rate on unseen seeds.

## What you can run

[Offline decision replay](HARNESS.md) recomputes the action selection for each D33 step from saved pre-mask probabilities. The [integration adapter](harness/adapter.py) accepts a local scorer and public narrator.

The [training core](distill.py) and [prefix implementation](prefix9b.py) are available for inspection and local adaptation. The NumPy example trains a separate small ranker on [lossy features](DATASET_CARD.md). The release omits the checkpoint, LoRA weights, full input sequences, client mod and game host. Its checks verify published records and gradient computations. They do not rerun D33.

[Noncommercial terms](LICENSE) · [Independent upstream licenses](CREDITS.md)
