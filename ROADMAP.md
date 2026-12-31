# Research roadmap

**Question** — Can a locally post-trained 9B model clear Ascension 10 consistently on unfamiliar seeds?

## First clear · v0.1.0

- [x] Distill SpireNet S49 decisions from all three acts into a local Qwen3.5-9B ranker.
- [x] Train on one RTX 4090 and add corrections from student trajectories.
- [x] Complete an A10 Ironclad run through both Act III bosses.
- [x] Share the [replay](demo/D33-60s.mp4), [method](METHOD.md), [projected data](DATASET_CARD.md) and [paired results](BENCHMARKS.md).

## Public replay tooling

- [x] Reconstruct menu grouping and masked selection from the recorded probabilities in all 780 D33 steps. [Inspect the harness](HARNESS.md).

## Next experiments

| Question | Evidence to collect |
| --- | --- |
| Can we reach Act II more reliably? | Compare Act I elite deaths, boss entries and confirmed clears on matched seeds. The pilot passed Act I in 11 of 30 games on D21–50. |
| Can we survive Act II more often? | Separate how often the model reaches the boss from how often it defeats it. The pilot entered five times on D21–50 and won once. |
| Can we reduce unresolved games? | Track room loops and token limits separately. Re-evaluate both policies if the harness changes. |
| Does another correction round help? | Compare equal-budget training variants with and without new student trajectories. Keep evaluation games out of training. |
| Will the clear repeat? | Freeze the policy and rules before evaluating previously unseen seeds. Report all attempts and uncertainty. |

## Longer term

- Improve reproducibility with a documented local environment and player interface, subject to distribution rights.
- Test where a student can outperform S49 using matched outcomes. Disagreeing with the teacher alone is weak evidence.

These are research questions, without a release schedule or promised win rate. [Suggest an experiment](https://github.com/OceanRama/SlayTheSpire2-JEV/issues/new/choose) or [help reproduce a result](CONTRIBUTING.md).
