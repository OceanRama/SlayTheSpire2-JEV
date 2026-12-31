# A10 decision data

28,800 ordered training exposures, **24,920 distinct frame hashes**, 205,861 candidate classes. The three compressed files are training phases in order, never a train/validation/test split. The later phases reuse T examples. If building your own validation split, group by trajectory and remove duplicate frames across splits.

[Foundation](foundation.jsonl.gz) · [Corrections](corrections.jsonl.gz) · [Pilot](pilot.jsonl.gz) · [Manifest](manifest.json) · [Noncommercial terms](../LICENSE)

Each gzip stream is UTF-8 JSON Lines, one complete decision per line. Read it with `ranker.rows("pilot")`.

| Field | Meaning |
| --- | --- |
| order, source, trajectory, step, frame | Zero-based order in this phase, T for teacher or A for student trajectories, hashed trajectory ID, source step and observation digest. Join using trajectory + step + frame. |
| act, scene, screen, round, hp, max_hp | Public context at decision time. |
| classes | Class index → ordered original legal row indices. Covers every legal row once. |
| target, action | S49 probability mass per class and its first maximum **class index**. |
| executed_row | Actual legal **row index** played. Use this for trajectory history. |
| student_row, teacher_row | On A trajectories, the student action and S49's preferred individual row. |
| objective, banned_rows, eligible_classes | Full or conditional upgrade loss, excluded raw row and retained class indices. |
| weight | Actual per-decision multiplier before dividing by four. |
| lengths, split | Original lengths for all candidate prompts and shared prefix length. |
| context, candidates | One 128-bin shared token histogram and one 128-bin suffix histogram per class, in class order. |

## Representation

To avoid distributing game text, this release replaces the original token sequences with counts. The model that cleared D33 used the ordered sequences. The following pure Python transform describes the projection. A common prefix may include shared menu text. Suffixes may contain more than the action name.

```python
def project(sequences):
    cap = min(map(len, sequences)) - 2
    common = 0
    while common < cap and len({s[common] for s in sequences}) == 1:
        common += 1
    split = (common // 64) * 64
    def histogram(ids):
        counts = [0] * 128
        for token in ids:
            counts[((int(token) * 2654435761) & 0xffffffff) >> 25] += 1
        return counts
    return histogram(sequences[0][:split]), [histogram(s[split:]) for s in sequences]
```

The export checked every underlying token block against its source SHA-256. The manifest includes source index hashes for provenance and separate file hashes for verification. Hash bins collide and discard order. They support compressed-feature experiments and objective checks but cannot reproduce the original 9B inputs. No weights, raw token IDs, game descriptions, executable assets, save files or sealed evaluation data are included.

**Do not feed labels, masks derived from teacher decisions, executed actions, identifiers or future outcomes into a player.** The NumPy example uses only the two feature arrays for scoring and applies the support mask when computing the loss. Evaluation logs in the sibling directory are for auditing only.

If you build on this data, credit OceanRama and [SpireNet by YuuLuo](https://github.com/YuuLuo/spirenet), the source of the S49 teacher. Commercial use of our contributions requires prior written permission.
