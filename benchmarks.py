"""Recompute the published milestone table from per-game development results."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = "<!-- results -->"
EXPOSURES = {"early": 7600, "foundation": 24000, "v9d": 27200, "pilot": 28800}
PANELS = [
    ("Dev20", "dev20.csv", range(1, 21), tuple(EXPOSURES)),
    ("D21–50", "pairs.csv", range(21, 51), ("v9d", "pilot")),
]
SEARCH = {"pack2_e1": 24000, "pack2_e2": 48000, "v4b": 24000, "v5": 44000,
          "v6": 24000, "v7": 44000, "v8": 54000}


def check_attempt(row, model):
    result = row[model + "_outcome"]
    stop = row[model + "_stop"]
    entries, kills, actions, floor = (
        int(row[model + "_" + key]) for key in ("boss_entries", "boss_kills", "actions", "floor")
    )
    allowed = {"unresolved": {"over_limit", "room_loop"}, "death": {"terminal"}, "win": {"terminal"}}
    if model == "v4b":
        allowed["unresolved"].add("step_cap")
    if stop not in allowed.get(result, set()):
        raise ValueError(f"Unexpected outcome/stop: {result}/{stop}")
    if not (0 <= kills <= entries <= 4 and actions > 0 and floor > 0):
        raise ValueError("Invalid episode counts")
    if result == "win" and kills != 4:
        raise ValueError("An A10 clear requires four boss wins")
    return result, kills, actions


def table():
    lines = [
        "| Panel | 9B checkpoint | Exposures | Games | Act I | Act II | IIIa | IIIb | Wins | Deaths | Unresolved | Missing | Actions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, filename, ids, models in PANELS:
        with (ROOT / "evaluation" / filename).open(encoding="utf8", newline="") as stream:
            records = list(csv.DictReader(stream))
        if [int(row["panel_id"]) for row in records] != list(ids):
            raise ValueError(f"{name}: missing, duplicate or out-of-order games")
        for model in models:
            games = [check_attempt(r, model) for r in records]
            outcomes = Counter(r[0] for r in games)
            progress = [sum(k >= n for _, k, _ in games) for n in range(1, 5)]
            cells = [name, model, f"{EXPOSURES[model]:,}", len(games), *progress,
                     outcomes["win"], outcomes["death"], outcomes["unresolved"],
                     len(ids) - len(games), f"{sum(g[2] for g in games):,}"]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def search_table():
    with (ROOT / "evaluation/recipe_search.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    if [int(row["panel_id"]) for row in records] != list(range(1, 21)):
        raise ValueError("Invalid 2B panel order")
    lines = [
        "| 2B run | Exposures | Act I boss entries | Act I clears | Act II boss entries | Wins | Deaths | Unresolved |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, count in SEARCH.items():
        games = [check_attempt(r, model) for r in records]
        entries = [int(r[model + "_boss_entries"]) for r in records]
        outcomes = Counter(g[0] for g in games)
        cells = [model, f"{count:,}", sum(k >= 1 for k in entries),
                 sum(g[1] >= 1 for g in games), sum(k >= 2 for k in entries),
                 outcomes["win"], outcomes["death"], outcomes["unresolved"]]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def verify_search():
    blocks = (ROOT / "SCALING.md").read_text(encoding="utf8").split(MARKER)
    if len(blocks) != 3 or blocks[1].strip() != search_table():
        raise ValueError("2B history differs from the 140 recorded attempts")
    lineage = json.loads((ROOT / "evaluation/lineage.json").read_bytes())
    key = "original_index_sha256"
    foundation = json.loads((ROOT / "data/manifest.json").read_bytes())[0]
    runs = lineage["foundation_receipts"]
    if [(r["model"], r["seen"]) for r in runs] != [
        ("Qwen/Qwen3.5-2B", 24000), ("Qwen/Qwen3.5-9B", 7600), ("Qwen/Qwen3.5-9B", 24000)
    ] or {r[key] for r in runs} != {foundation[key]}:
        raise ValueError("Foundation index or checkpoint lineage differs")
    if runs[1]["start_seen"] != 0 or runs[1]["resumed_from"] is not None:
        raise ValueError("Expected a fresh 9B start")
    if runs[0]["checkpoint_manifest_sha256"] != lineage["dev20_2b_checkpoint_manifest_sha256"]["v4b"]:
        raise ValueError("Wrong 2B parent")


def verify_table():
    verify_search()
    blocks = (ROOT / "BENCHMARKS.md").read_text(encoding="utf8").split(MARKER)
    if len(blocks) != 3 or blocks[1].strip() != table():
        raise ValueError("BENCHMARKS.md differs from the episode logs. Run python benchmarks.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published Markdown table")
    if parser.parse_args().check:
        verify_table()
    else:
        print(search_table(), end="\n\n")
        print(table())
