# Dataset card · A10 Ironclad decisions

[File hashes and optimizer settings](data/manifest.json) · [Field definitions and projection](data/README.md) · [Noncommercial terms](LICENSE)

We collected these decisions to study imitation learning on a changing set of legal actions. The [SpireNet S49 teacher](CREDITS.md) supplies the class probabilities. The executed action comes from whichever policy actually advanced the game.

| File | Teacher trajectory T | Student trajectory A | Classes | Conditional upgrades |
| --- | ---: | ---: | ---: | ---: |
| [Foundation](data/foundation.jsonl.gz) | 24,000 | 0 | 169,261 | 211 |
| [Corrections](data/corrections.jsonl.gz) | 2,600 | 600 | 24,501 | 60 |
| [Pilot](data/pilot.jsonl.gz) | 1,280 | 320 | 12,099 | 40 |
| **Total** | **27,880** | **920** | **205,861** | **311** |

## Sampling and reuse

The 28,800 exposures contain 24,920 distinct observation digests. The two later stages revisit 3,880 earlier examples. Sampling emphasizes difficult encounters and student disagreements. Frequent decisions in this release need not be frequent in normal gameplay.

All three files are training data. Keep whole trajectories together when making a split, then check frame overlap. Never train on the development records under `evaluation/`. Avoid using labels, trajectory identifiers, actual actions or teacher recommendations as model input.

## What survived the export

Each record keeps the class partition, soft targets, loss mask, training multiplier and executed row. The text representation is reduced to 128-bin shared-prefix and candidate-suffix histograms. These lose word order and merge tokens. Use them to test learning objectives or compressed-feature baselines. The winning 9B policy used full sequences.

No game files, original prompt text, base weights or sealed test data are included. To share results, cite this release and acknowledge YuuLuo's SpireNet. Commercial use of OceanRama's contributions requires prior written permission.
