"""Verify the public artifacts using only the Python standard library."""
import csv
import hashlib
import json
import math
from collections import Counter
from benchmarks import verify_table
from ranker import ROOT, rows, support


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def verify():
    verify_table()
    seen = set()
    manifest = read("data/manifest.json")
    totals = [(24000, 0, 211), (2600, 600, 60), (1280, 320, 40)]
    for item, (t, a, masks) in zip(manifest, totals, strict=True):
        path = ROOT / "data" / item["file"]
        check(digest(path) == item["sha256"], "data digest")
        count = Counter()
        for i, r in enumerate(rows(path.name.split(".")[0])):
            check(i == r["order"] and r["source"] in ("T", "A"), "order or source")
            count[r["source"]] += 1
            count[r["objective"]] += 1
            count["classes"] += len(r["classes"])
            seen.add(r["frame"])
            indices = [k for g in r["classes"] for k in g]
            check(all(r["classes"]) and sorted(indices) == list(range(len(indices))), "partition")
            check(r["executed_row"] in indices, "execution")
            if r["source"] == "A":
                check(r["student_row"] == r["executed_row"] and r["teacher_row"] in indices, "A")
            keep = support(r)
            y = r["target"]
            check(abs(sum(y)-1) < 1e-5 and min(y) >= 0 and y.index(max(y)) == r["action"]
                  and r["action"] in keep and 0 < r["weight"] < math.inf, "target")
            check(len(r["context"]) == 128 and sum(r["context"]) == r["split"], "prefix")
            check(len(r["candidates"]) == len(y), "candidate count")
            for feats, length in zip(r["candidates"], r["lengths"], strict=True):
                check(len(feats) == 128 and sum(feats) + r["split"] == length <= 4352, "suffix")
        check((count["T"],count["A"],count["committed_smith"]) == (t,a,masks), "mix")
        check(item["rows"] == t+a and count["classes"] == item["classes"], "counts")
        check(len(seen) == item["unique_frames_so_far"], "deduplication")
        print(path.name, t+a, "decisions,", count["classes"], "classes")
    check(len(seen) == 24920, "unique frames")
    run = read("evaluation/run.json")
    clip = run["clip"]
    check(digest(ROOT / "demo/D33-60s.mp4") == clip["sha256"], "movie")
    frames = [i for start, stop in clip["cuts"] for i in range(start, stop)]
    check(len(frames) == len(set(frames)) == clip["fps"] * 60 == clip["frames"], "cuts")
    with (ROOT / "evaluation/decisions.jsonl").open(encoding="utf8") as f:
        trace = list(map(json.loads, f))
    check(len(trace) == run["steps"] == 780 and run["win"] and run["bosses"] == 4, "run")
    changes = disagreements = 0
    for i, r in enumerate(trace):
        check(r["step"] == i and r["frame"] not in seen and not r["s49_forced"], "D33")
        p = r["probs"]
        legal = range(len(r["legal_rows"]))
        check(len(p) == len(legal) and min(p) >= 0 and abs(sum(p)-1) < 1e-5, "policy")
        allowed = [k for k in legal if k not in r["bans"] + r["smith_bans"]]
        check(max(allowed, key=p.__getitem__) == r["executed_row"], "executed action")
        disagreements += r["s49_top"] != r["executed_row"]
        changes += p.index(max(p)) != r["executed_row"]
    check((changes, disagreements) == (17,265), "diagnostics")
    events = read("demo/bosses.json")
    check([e["step"] for e in events] == [*range(678,733), *range(735,776)], "boss ranges")
    lookup = {v: k for k, v in enumerate(frames)}
    for e in events:
        r = trace[e["step"]]
        check(all(e[k] == r[k] for k in ("action", "hp", "executed_row", "turn")), "replay")
        check(lookup.get(e["source_frame"]) == e["clip_frame"], "alignment")
    with (ROOT / "evaluation/pairs.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    check([int(x["panel_id"]) for x in pairs] == list(range(21,51)), "panel")
    for key, expected in [("v9d", (0,23,7)), ("pilot", (1,27,2))]:
        counts = Counter(x[key+"_outcome"] for x in pairs)
        check(tuple(counts[k] for k in ("win","death","unresolved")) == expected, "outcomes")
    check(pairs[12]["pilot_outcome"] == "win" and pairs[12]["v9d_outcome"] == "unresolved",
          "D33 paired outcome")
    check(int(pairs[12]["pilot_actions"]) == len(trace)
          and int(pairs[12]["pilot_boss_kills"]) == run["bosses"]
          and int(pairs[12]["pilot_floor"]) == run["floor"], "D33 panel identity")
    print("OK: 24,920 unique training frames, 7 x 2B and 6 x 9B benchmark rows, 780 actions, 96 boss decisions, 60 s")


if __name__ == "__main__":
    verify()
