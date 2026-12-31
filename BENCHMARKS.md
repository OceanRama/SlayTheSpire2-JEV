# From one clear to repeatable wins

[2B recipe search](SCALING.md) · [9B Dev20 records](evaluation/dev20.csv) · [D21–50 records](evaluation/pairs.csv) · [D33 terminal summary](evaluation/run.json) · [Training recipe](METHOD.md)

**v0.1.0 · First clear.** The pilot reached and defeated both Act III bosses on D33. It cleared Act I one more time on Dev20 and one fewer time on D21–50 than v9d. The stronger single run and the mixed early-game results both matter.

## Results by checkpoint

Each act column counts games with a confirmed boss defeat, even when play stopped later. IIIa and IIIb are the first and second bosses of Act III. The denominator is the full panel, including games that never reached that act. Exposures count training decisions, including replay. Actions count executed game steps across the panel.

<!-- results -->
| Panel | 9B checkpoint | Exposures | Games | Act I | Act II | IIIa | IIIb | Wins | Deaths | Unresolved | Missing | Actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev20 | early | 7,600 | 20 | 1 | 0 | 0 | 0 | 0 | 19 | 1 | 0 | 3,229 |
| Dev20 | foundation | 24,000 | 20 | 7 | 0 | 0 | 0 | 0 | 17 | 3 | 0 | 4,285 |
| Dev20 | v9d | 27,200 | 20 | 8 | 0 | 0 | 0 | 0 | 18 | 2 | 0 | 4,464 |
| Dev20 | pilot | 28,800 | 20 | 9 | 1 | 0 | 0 | 0 | 16 | 4 | 0 | 4,977 |
| D21–50 | v9d | 27,200 | 30 | 12 | 1 | 0 | 0 | 0 | 23 | 7 | 0 | 7,581 |
| D21–50 | pilot | 28,800 | 30 | 11 | 1 | 1 | 1 | 1 | 27 | 2 | 0 | 7,938 |
<!-- results -->

Recompute with `python benchmarks.py` or compare this table against both CSVs with `python benchmarks.py --check`. The two files contain per-game counts without the private training or evaluation infrastructure. They support arithmetic checks. Replaying the engine would also require the matching game, host, model and original inputs.

## Pairing matters

On D21–50 both versions died on the same 23 seeds. On the other seven, v9d stopped without an outcome. The pilot won D33, died four times and stopped twice. The v9d attempt on D33 reached floor 24 before a room limit. We cannot count this as a known loss converted into a win.

| D21–50 milestone | Only pilot reached it | Only v9d reached it |
| --- | --- | --- |
| Defeat Act I boss | D36, D41, D50 | D21, D24, D43, D46 |
| Defeat Act II boss | D33 | D28 |
| Defeat both Act III bosses | D33 | None |

These are observed milestones. For example, D28 passed Act II under v9d before a token limit. The pilot died on floor 33. Discarding interrupted games would erase the earlier milestone.

## Evaluation contract

- Solo Ironclad, Ascension 10, headless game v0.114.0, reset flags 15131. The client v0.115.0 replay is illustrative and contributes no additional game.
- Dev20 comprises D01–20. D21–50 is a separate previously used development panel. Each row pairs checkpoints on the same seed. Both panels are for diagnosis. Keep their denominators separate and reserve unseen seeds for future generalization claims.
- In D21–50, the student greedily chose the best allowed row at temperature 1 with prefix scoring. S49 recorded advice independently. The runner capped candidates at 5,120 tokens and games at 2,400 actions.
- The early checkpoint had an 80-action cap for the entire room. Later evaluations used limits of 60 for noncombat, 60 per combat turn and 320 per combat. The room counter could include previous combat steps when a menu appeared. D33's baseline illustrates this. Changes since the early checkpoint mix policy progress with harness changes.
- A win or death requires a terminal result. A room or input limit leaves the outcome unresolved. A missing record means no usable attempt. These archived panels have no missing attempts. The checker rejects missing or duplicate rows.

## Reporting the next model

Freeze the checkpoint identity, training exposure count, ordered panel, game and host revisions, action selection, limits and stop rules before evaluation. Compare the previous policy on matched settings. If the harness changes, mark a break in the series or rerun both versions. Keep both gains and regressions, all interruption reasons and per-act milestones. Archive the earlier table with its release. Only claim a change in win rate when independent evidence supports it.
