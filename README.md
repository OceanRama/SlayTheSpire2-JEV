# JEV Spire A10

**A locally post-trained Qwen3.5-9B cleared Slay the Spire 2 on Ascension 10 as Ironclad, including both Act III bosses.** One RTX 4090, 780 decisions, 4 bosses. One recorded development win.

**This clear would not have happened without [YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet).** SpireNet provided the headless host, legal-action interface and the trained S49 expert we learned from. Thank you, YuuLuo and contributors.

[中文介绍和训练方式](README.zh-CN.md) · [Watch the 60-second replay](https://raw.githubusercontent.com/OceanRama/jev-spire-a10/main/demo/D33-60s.mp4) · [Method](METHOD.md) · [Training data](data/README.md) · [Credits](CREDITS.md)

[![15 HP left. Bludgeon+ finishes the second Act III boss. Click for the one-minute clip.](demo/finish.gif)](https://raw.githubusercontent.com/OceanRama/jev-spire-a10/main/demo/D33-60s.mp4)

**15 HP left.** With 69 HP to take off the last boss, the student ranked Bludgeon+ first by just 1.04 percentage points. [Inspect step 775](evaluation/decisions.jsonl#L776) or jump to 00:53 in the silent clip.

## How it learned

1. **Watch S49 play.** Collect public states, every legal action and the full teacher distribution. Combine interchangeable rows without losing their original indices. Train on 24,000 decisions across all three acts.
2. **Rank the menu.** Following [Open-Jev](https://github.com/Zefan-Cai/Open-Jev), score each candidate with the same language model and a scalar head. Fit rank-8 LoRA with soft cross-entropy plus Brier loss. A shared prefix and tiled gradients let a long menu fit on a single 24 GB card.
3. **Learn from the student's own trajectories.** Send the student's chosen action to the engine. Use S49 to label the states that choice leads to. Mix fresh corrections with earlier examples for another 3,200 then 1,600 decisions. Keep the winning evaluation game out of training.

See [the full training recipe](METHOD.md), [PyTorch distillation](distill.py), [9B prefix sharing](prefix9b.py) and [28,800 training records](data/README.md). The records cover 24,920 distinct frames. They include compressed numeric features, class labels, actions and per-decision weights. The original game text, ordered tokens, model weights and game runtime are excluded. This is a research snapshot. It cannot regenerate the exact 9B checkpoint or play the game on its own.

## What the win shows

| Development panel | Previous 9B (v9d) | Final pilot |
| --- | --- | --- |
| Dev20 | 0 wins · 18 deaths · 2 unresolved | 0 wins · 16 deaths · 4 unresolved |
| [D21–50](evaluation/pairs.csv) | 0 wins · 23 deaths · 7 unresolved | **1 win** · 27 deaths · 2 unresolved |

No missing games. D33 was a known development seed. The baseline hit a step limit on floor 24, so its outcome is unknown. We have evidence of a clear, **insufficient evidence of a win-rate improvement**.

The [winning run](evaluation/run.json) was played in the v0.114.0 headless engine, using public game state. S49 observed and forced zero moves. A reward-loop guard changed 17 raw first choices. The footage is a client v0.115.0 replay from two separate fight entries, edited to a minute. [All 96 fight decisions](demo/bosses.json) are indexed against the [780-step log](evaluation/decisions.jsonl).

## Try it locally

```sh
git clone https://github.com/OceanRama/jev-spire-a10.git
cd jev-spire-a10
python verify.py
python -m pip install numpy
python ranker.py pilot
```

Python 3.11+. Verification uses only the standard library. The small NumPy baseline trains on the published histograms and reports online training loss. With PyTorch installed, run `python test_core.py` to check label pooling, gradient tiling and prefix gradient sharing. No game or GPU needed for these checks.

## Use and attribution

[Noncommercial research and sharing license](LICENSE). **Commercial use of our contributions requires prior written permission from OceanRama.** [Contact via Issues](https://github.com/OceanRama/jev-spire-a10/issues). Upstream terms and third-party rights remain separate.

[Slay the Spire 2 by Mega Crit](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/) · [SpireNet](https://github.com/YuuLuo/spirenet) · [SpireAdvisor](https://github.com/YuuLuo/spire-advisor) · [Open-Jev](https://github.com/Zefan-Cai/Open-Jev) · [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B) · [Detailed credits](CREDITS.md)
