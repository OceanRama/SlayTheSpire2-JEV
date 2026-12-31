# A10 decision harness

[中文说明](HARNESS.zh-CN.md) · [Source](harness/) · [D33 decision log](evaluation/decisions.jsonl) · [Projected menu records](evaluation/menu.jsonl)

The harness connects public observations to an executable action. It groups interchangeable choices, assembles model inputs, assigns scores to legal rows, enforces a reward-loop rule and records the action that advanced the game. The D33 policy used a local 9B scorer. It had no strategic reviewer, external LLM call or S49 override.

## Inspect the first clear

Run from the repository root with Python 3.11+. These commands use the standard library and require neither the game nor model weights.

```sh
python -m harness
python -m harness --step 9
python -m harness --step 89
python -m harness --step 775
python -m harness --changes
python test_harness.py
```

| Zero-based step | Question | Observation |
| --- | --- | --- |
| 9 | Why are two rows scored together? | Rows 2 and 3 are interchangeable plays under the public equivalence rule. Their class has 43.1987% mass. Row 5 wins with 44.5147%. |
| 89 | Can the runner change the model's first choice? | The student gave reopening a card offer 94.8625%. The same offer had just been skipped. The guard blocked row 1, leaving row 0, Explosive Ampoule, as the highest eligible action at 3.8005% raw probability. |
| 775 | Did a rule choose the final attack? | No row was blocked. Bludgeon+ led Jackpot+ by 1.04 percentage points. The selected row was 2, also S49's independent preference. |

These probabilities describe the menu ranking. A score does not predict the probability of beating the boss or establish why a neural network preferred one action.

## Data flow

```text
public frame + confirmed room history
    → legal rows → equivalence classes → comparison prompts
    → 9B scalar logits → one softmax → representative rows
    → reward-cycle mask → selected row → game step
                                            ↓
                                  confirmed action history

S49 observes the same state independently and updates its own
history with the executed action. Its recommendation is logged separately.
```

### 1. Public inputs and grouping

The headless host supplies legal rows in the order `verb, seat, source table, source row, target row, auxiliary value, flags`. A single row can be executed directly. For a larger menu [projection.py](harness/projection.py) derives source identities from visible card properties, references and previews. The participating hand cards are adjacent, unmodified Strike, Defend or Bash copies under a conservative identity test. An unordered choice may share its underlying pile link. Target, verb and every other wire field must still match. [group_rows](harness/policy.py) preserves first occurrence order.

The local comparison narrator renders the public state, room history, player resources, enemies, inventory, visible rules and a shared alphabetical menu. The short shop menu references positions whose details appear in the state. Each class gets one English candidate. Display order does not change the mapping back to game rows.

### 2. Prompt and score boundary

This small synthetic example illustrates the Open-Jev prompt format without game text. Only the two prompt strings reach the scorer.

```python
from harness.policy import prompts, score_menu, choose

state = "One action remaining. The visible counter is 2."
options = ["Wait", "Advance"]
print(prompts(state, options, menu=options)[0])
p = score_menu(state, options, lambda texts: [-0.4, 0.8], menu=options)
decision = choose([[0, 1], [2]], p)
assert decision.selected == 2
```

Each prompt includes the question “Best legal action?” and one proposed answer. No internal row IDs, teacher labels or future outcomes are appended. In the original run, Qwen's user chat template added a generation prompt with thinking disabled. A scalar head read the final valid hidden state. There was no decoding of action text. Apply one softmax across class logits at temperature 1. The headless player used accelerated prefix scoring where enabled. The [reference scorer](harness/adapter.py) evaluates candidates individually using caller-supplied model objects.

### 3. Execution, memory and limits

Only the first row in each class receives its probability in the wire vector. Other members have a zero placeholder. Never treat them as separate negative examples. Rank eligible representatives by descending raw mass, preserving the menu order on ties.

The cycle state tracks which reward pack was opened and then skipped. On returning to the same public reward screen it suppresses the declined opener. Inspecting a different pack resets earlier declines. This rule changed 17 raw choices on D33. The 9B path did not use the separate 2B smith-cancel runtime guard. The conditional smith **training loss** is a different mechanism.

Commit only the selected row. Both histories advance with the executed action. Student history resets when episode, act, floor, map coordinates or room type change. The runner capped a turn at 60 decisions, combat at 320, noncombat at 60, a candidate at 5,120 tokens and an episode at 2,400 decisions. The inherited room counter includes combat steps when the screen changes to a menu in that room. A limit leaves an unresolved outcome. Never infer death from a cutoff.

## Two ways to use this code

**Offline selection replay.** [The CLI](harness/__main__.py) joins the logs by step and frame. It reconstructs grouping and the reward mask from projected inputs, takes the stored pre-mask probabilities, chooses a row, then checks the recorded execution and histories. Teacher and executed rows are audit fields. A full run checks 780 steps, 4,275 legal rows, 4,174 classes, 72 steps with merged rows, 17 changed choices and 265 row-level differences from S49. Equivalent rows may account for some differences.

**Integration with local inputs.** [Player](harness/adapter.py) accepts a parsed public frame using the pinned SpireAdvisor schema, a comparison narrator, a set of vocabulary IDs for the three basic cards, a public action label function and a scoring callback. Supply a fresh player per episode. The caller validates the frame, controls deadlines and owns the engine, model lifecycle and terminal checks.

```python
from harness.adapter import Player

def run_policy(frames, schema, narrator, basic_ids, action_label, score, execute):
    player = Player(schema, narrator, basic_ids, action_label, score)
    for frame in frames:  # public observations from the caller's engine
        decision = player.decide(frame)
        executed = execute(decision.selected)
        player.commit(executed)  # raises on an unexpected row
```

The narrator must return ordered `groups`, `criteria` keyed by each representative's decimal string, and `state` including the comparison menu. The scoring callback receives prompt strings and returns one logit per class. The optional `torch_scorer` expects an initialized tokenizer, evaluation-mode text backbone and scalar head. It rejects over-limit inputs without truncation.

## Evidence and boundaries

[menu.jsonl](evaluation/menu.jsonl) contains regenerated public action labels, energy and block, combat flag, room identity, source-equivalence digests, reward screen identity and opener/skip rows. Null source identity leaves the original source row unchanged. The history digest covers the current room's prior action strings. The prompt digest covers the candidate string list before chat templating, regenerated during export. Digests use UTF-8 compact JSON with non-ASCII preserved. The public export contains no complete narration, game assets, saved games or model weights.

For the local cross-check we parsed the original D33 frames, regenerated candidate prompts, compared them with the local Open-Jev formatter and supplied logged probabilities converted to logits. All 780 selections, masks and room histories matched. Public replay starts at the projected records. It cannot reconstruct the original frame bytes, independently recompute the language model scores, or prove the terminal result by running the game.

[SpireNet, SpireAdvisor and Open-Jev credits](CREDITS.md) · [Third-party notices](THIRD_PARTY.md) · [Training objective](METHOD.md)
