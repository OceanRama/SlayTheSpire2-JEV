"""Replay the selection layer from archived pre-mask probabilities."""
import argparse
import hashlib
import json
from pathlib import Path

from .policy import Episode, fingerprint, group_rows, require

DATA = Path(__file__).resolve().parents[1] / "evaluation"
MENU_SHA = "09fab3adc95111ed6f376f2e2b861056061d7d69b918b31bae6ad17c433572ca"


def replay():
    episode = Episode()
    with (DATA / "menu.jsonl").open(encoding="utf8") as menus, \
            (DATA / "decisions.jsonl").open(encoding="utf8") as trace:
        for step, (m, r) in enumerate(zip(map(json.loads, menus), map(json.loads, trace), strict=True)):
            require(m["step"] == step == r["step"] and m["frame"] == r["frame"], f"frame {step}")
            history = episode.begin(m["room_id"], r["turn"], m["combat"])
            require(fingerprint(history) == m["history_sha256"], f"room history {step}")
            groups = group_rows(r["legal_rows"], m["source_keys"])
            require(groups == r["classes"] and len(m["labels"]) == len(r["legal_rows"]),
                    f"class or label count {step}")
            # Replay takes recorded representative scores only. Bans, S49 and execution
            # are checked below, never used to select a row.
            scores = [r["probs"][g[0]] for g in groups]
            choice = episode.select(groups, scores, m["reward"])
            require(list(choice.probabilities) == r["probs"], f"representative padding {step}")
            require(list(choice.banned) == r["bans"] and not r["smith_bans"], f"mask {step}")
            require(not r["s49_forced"] and choice.selected == r["executed_row"], f"choice {step}")
            label = m["labels"][choice.selected]
            require(label == r["action"], f"action {step}")
            episode.commit(choice.selected, label)
            yield r, m, history, choice


def audit():
    counts = dict(steps=0, legal_rows=0, classes=0, merged_steps=0, changed=0, s49_row_differences=0)
    for r, m, history, choice in replay():
        counts["steps"] += 1
        counts["legal_rows"] += len(r["legal_rows"])
        counts["classes"] += len(r["classes"])
        counts["merged_steps"] += len(r["classes"]) < len(r["legal_rows"])
        counts["changed"] += choice.raw_top != choice.selected
        counts["s49_row_differences"] += choice.selected != r["s49_top"]
    require(counts["steps"] == 780 and counts["legal_rows"] == 4275 and
            counts["merged_steps"] == 72 and counts["changed"] == 17 and
            counts["s49_row_differences"] == 265, "D33 counts")
    require(hashlib.sha256((DATA / "menu.jsonl").read_bytes()).hexdigest() == MENU_SHA, "menu digest")
    return counts


def explain(step):
    for r, m, history, choice in replay():
        if r["step"] != step:
            continue
        print(f"D33 | step {step} | Act {r['act']} | floor {r['floor']} | {r['screen']} | "
              f"HP {r['hp']}" + (f" | turn {r['turn']} | block {m['block']} | energy {m['energy']}"
                                  if m["combat"] else ""))
        print(f"Previous actions in this room: {len(history)}")
        for label in history[-3:]:
            print(f"  {label}")
        print("Rows       Class mass   Flags                       Representative action")
        for group in sorted(r["classes"], key=lambda g: -choice.probabilities[g[0]]):
            i = group[0]
            flags = [name for name, active in [
                ("top", i == choice.raw_top), ("blocked", i in choice.banned),
                ("played", i == choice.selected), ("S49", r["s49_top"] in group)] if active]
            print(f"{','.join(map(str,group)):<10} {choice.probabilities[i]:>10.4%}   "
                  f"{', '.join(flags):<27} {m['labels'][i]}")
        print(f"S49 top row {r['s49_top']} (observer). Executed row {choice.selected}.")
        return
    raise ValueError("step outside trace")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--step", type=int, help="Inspect a zero-based step, 0 through 779")
    group.add_argument("--changes", action="store_true", help="Show reward-loop interventions")
    options = cli.parse_args()
    if options.step is not None:
        if not 0 <= options.step < 780:
            cli.error("step must be between 0 and 779")
        explain(options.step)
    elif options.changes:
        for r, m, _, choice in replay():
            if choice.raw_top != choice.selected:
                print(f"{r['step']:3d} | {m['labels'][choice.raw_top]} -> {r['action']}")
    else:
        print(json.dumps(audit(), indent=2))


if __name__ == "__main__":
    main()
