# Training and evaluation of the Ironclad action ranker

[中文训练说明](README.zh-CN.md) · [Evidence](evaluation/run.json) · [Attribution](CREDITS.md)

The [seven local 2B experiments](SCALING.md) informed the foundation mix and the decision to add corrections in later phases. The 9B student started its own adapter from zero prior task updates and reused the frozen v4b index.

## 1. Collect decisions with SpireNet

We did not train a reinforcement learning expert from scratch. [YuuLuo's SpireNet](https://github.com/YuuLuo/spirenet) supplied the headless host around the installed game, the public observation and legal-action interface, and the pretrained S49 Ironclad teacher. The game determines the outcomes. We used the solo Ironclad A10 configuration, reset flags 15131, game v0.114.0. For each training trajectory we reset the game and policy histories. For each decision we retained the legal menu, the current public state and history, S49's distribution, and the actual action sent to the engine.

We narrate visible state in English, including HP, resources, available cards, enemies and intents, inventory, map and relevant room history. Hidden draws, future results, teacher probabilities and the chosen label stay outside the input. The policy sees structured game information. It does not play from pixels.

## 2. Turn a variable menu into a ranking problem

Use conservative public equivalence classes. Preserve all legal rows, their order and their links to each class. For example, only merge interchangeable plays when card properties, position rules and target agree. Distinct targets stay separate. For a teacher distribution over rows, sum the mass of the rows inside each class. If the groups are [[0,1],[2]] and the row probabilities are [0.30,0.25,0.45], the class target is [0.55,0.45]. The most likely individual row and the most likely class need not coincide.

For each class render a separate candidate prompt with shared state and comparison menu. Use the Qwen user chat template with a generation prompt and thinking disabled. A scalar head reads the final non-padding hidden state. Normalize the scores jointly over the legal classes. Deploy a deterministic representative row, subject to loop controls. We do not decode free-form action strings.

## 3. Adapt a local 9B model

Start with [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), frozen BF16 text backbone, 4,096 hidden dimensions. Initialize a float32 scalar head from the output projection for “Yes” minus “No”, zero bias. Use fresh LoRA (rank 8, alpha 16, dropout 0, B matrices zero) on q_proj, k_proj, v_proj, o_proj, in_proj_qkv and out_proj. Train only adapters and head.

For eligible classes E, let p be the softmax of their scores and y the S49 class distribution. Minimize per decision

```text
weight × [ −Σᵢ yᵢ log pᵢ + 0.1 Σᵢ (pᵢ − yᵢ)² ]
```

Keep all classes in ordinary decisions. When an upgrade has already been committed, keep Cancel in the prompt but exclude that single class from the loss and renormalize the target. Other legal zero-target options remain in the denominator. The weighting unit is one decision, regardless of menu width.

On one 24 GB GPU we shared the common token prefix, used activation checkpointing, and tiled candidate suffixes. For wide menus we scored all tiles without gradients, computed **one** global logit gradient, then recomputed each tile to backpropagate its slice. A separate softmax per tile would change the objective. [distill.py](distill.py) implements the objective and two-pass gradient with a simple uncached scoring path. It does not implement the production memory manager.

[prefix9b.py](prefix9b.py) contains the actual shared-prefix path from the 9B experiment. For a local model wrapper, supply `backbone` (PEFT text backbone), `head`, `device_name` and `tokenizer`. Use the same split for every tile. Check that each sequence has the identical prefix before calling this function. It uses Qwen layer internals and SDPA. Our local environment reported torch 2.8.0+cu128, transformers 5.10.2, peft 0.19.1 and flash-linear-attention 0.5.2. The reference does not include the host activation offloader or a turnkey environment.

```python
from distill import backward
from prefix9b import shared_logits_9b

def train_decision(model, row, ids):
    split = row["split"]
    assert len(ids) == len(row["target"]) and list(map(len, ids)) == row["lengths"]
    assert all(seq[:split] == ids[0][:split] for seq in ids)
    tail = (max(map(len, ids)) - split + 31) // 32 * 32
    assert split >= 64 and 0 < tail <= 256
    budget = 4992 if split >= 3584 else 5248
    width = max(1, min(len(ids), 8, 1536 // tail, (budget - split) // tail))
    def evaluate(start, stop):
        return shared_logits_9b(model, {"input_ids": ids[start:stop]}, split)
    return backward(row, evaluate, width)
```

## 4. Train, collect student mistakes, and train again

| Ordered phase | S49 trajectory replay T | Student trajectory A | Optimizer updates | Adapter LR | Head LR |
| --- | ---: | ---: | ---: | --- | --- |
| Foundation | 24,000 | 0 | 6,000 | 5e-5 → 1.5e-5 | 1e-4 → 3e-5 |
| Corrections (v9d) | 2,600 | 600 | 800 | 2e-5 → 6e-6 | 4e-5 → 1.2e-5 |
| Pilot | 1,280 | 320 | 400 | 1.5e-5 → 4e-6 | 3e-5 → 8e-6 |

One ordered pass per phase, AdamW with weight decay 0.01, groups of four decisions, each weighted loss divided by four, gradient norm clipped at 1. Each new phase inherits model parameters and starts a new optimizer and cosine schedule. Within a phase, restore optimizer and RNG at recovery. Recomputed suffixes are counted once. Rates above are schedule endpoints. [Exact phase settings](data/manifest.json).

- Foundation spans all three acts, including 5,368 normal combats, 4,748 elite and 4,158 boss **decisions**, plus map, shop, camp, event and selection menus. We used a curated scene mix and per-row weights (mean 1, range 0.474–1.375 rounded). The data includes the actual training multipliers.
- For v9d we froze the 24k student and collected trajectories on 12 additional training seeds. We asked S49 about states reached by the student, retaining 600 verified corrections including 295 elite and 197 boss decisions. In 385 cases the student's executed row differed from S49's top row. Raw weights of 1 for replay and 1.35 for corrections were normalized to mean 1.
- For the pilot we collected fresh v9d trajectories. We selected unmasked student decisions with class disagreement or KL of at least 0.30, prioritizing later elites and bosses and limiting concentration by seed. The mix uses 20% new student decisions and unit weights throughout. We did not reuse older A0 successor-value weights without matched A10 evidence. Disagreement does not establish the value of changing a move.

All student-trajectory labels use the teacher distribution **at the visited state**. Advance both histories with the actual student action, even when S49 prefers something else. Join on trajectory, step and frame. Keep development games out of training. This is supervised distillation with DAgger-style corrections. There was no reward optimization on the winning replay.

## 5. D33 evaluation and action replay

The [decision harness](HARNESS.md) implements the public row mapping, reward exclusions and execution history used to audit these results.

The candidate played 780 decisions from start to terminal WIN in the headless engine. Its training cap was 4,352 tokens per candidate. Evaluation allowed 5,120 and peaked at 4,707 in this game. At temperature 1 the runner selected the top allowed action. The reward-loop rule changed 17 raw first choices. CPU S49 logged a separate recommendation and forced zero actions. Its top row differed from the executed row on 265 steps, including possible equivalent rows.

The recording replays the two Act III fights from separate entries in client v0.115.0. We checked the 55 and 41 actions against the source, including legal rows, HP and energy. At step 711 a Pen Nib counter displayed 10 versus 0 across versions. The action still matched. The minute edit retains 32 decision instants. See [frame alignment](demo/bosses.json) for the full 96. Null means that instant was cut. Step numbers are zero-based.

At step 775 the player had 15 HP and the enemy 69. The top two row probabilities were 27.40% and 26.36%. Bludgeon+ won the ranking and finished the fight. The episode then advanced through the final menus. That close ranking is one reason to publish the log alongside the clip.

D33 was a known development seed. The baseline hit the room limit on floor 24. Of 30 pairs, 23 produced two resolved outcomes, all double deaths. Among the other seven, the pilot won one, died four times and remained unresolved twice. This establishes one clear. It cannot establish a win-rate improvement, a causal effect of the pilot, or priority over other projects.
