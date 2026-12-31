"""Recompute the published milestone table from per-game development results."""
import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = "<!-- results -->"
EXPOSURES = {"early": 7600, "foundation": 24000, "v9d": 27200, "pilot": 28800}
PANELS = [
    ("Dev20", "dev20.csv", range(1, 21), tuple(EXPOSURES)),
    ("D21–50", "pairs.csv", range(21, 51), ("v9d", "pilot")),
]


def check_attempt(row, model):
    result = row[model + "_outcome"]
    stop = row[model + "_stop"]
    entries, kills, actions, floor = (
        int(row[model + "_" + key]) for key in ("boss_entries", "boss_kills", "actions", "floor")
    )
    allowed = {"unresolved": {"over_limit", "room_loop"}, "death": {"terminal"}, "win": {"terminal"}}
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


def verify_table():
    blocks = (ROOT / "BENCHMARKS.md").read_text(encoding="utf8").split(MARKER)
    if len(blocks) != 3 or blocks[1].strip() != table():
        raise ValueError("BENCHMARKS.md differs from the episode logs. Run python benchmarks.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published Markdown table")
    if parser.parse_args().check:
        verify_table()
    else:
        print(table())
