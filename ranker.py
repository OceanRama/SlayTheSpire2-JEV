"""Listwise distillation. No game, network access or language model required."""
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(stage):
    with gzip.open(ROOT / "data" / (stage + ".jsonl.gz"), "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def class_targets(classes, teacher):
    if sorted(i for group in classes for i in group) != list(range(len(teacher))) or not all(classes):
        raise ValueError("Incomplete legal partition")
    if not math.isclose(math.fsum(teacher), 1, abs_tol=1e-5) or not all(p >= 0 for p in teacher):
        raise ValueError("Invalid teacher distribution")
    return [math.fsum(teacher[i] for i in group) for group in classes]


def support(row):
    y = row["target"]
    keep = list(range(len(y)))
    if row["objective"] == "committed_smith":
        ban = row["banned_rows"]
        if len(ban) != 1 or row["executed_row"] in ban:
            raise ValueError("Invalid smith mask")
        excluded = row["classes"].index(ban)
        if y[excluded] != 0:
            raise ValueError("Teacher assigned mass to cancel")
        keep.remove(excluded)
    elif row["objective"] != "full" or row["banned_rows"]:
        raise ValueError("Unknown mask")
    if keep != row["eligible_classes"] or len(keep) < 2 or len(y) != len(row["classes"]):
        raise ValueError("Invalid support")
    return keep


def cosine(step, updates, high, low):
    return low + 0.5 * (high - low) * (1 + math.cos(math.pi * step / updates))


def train(stage, limit=None):
    """Small NumPy baseline on the published features. Training loss only."""
    import numpy as np

    # Learn a state-to-candidate bilinear comparison plus a candidate bias.
    w = np.zeros((129, 128))
    grad = np.zeros_like(w)
    total = count = 0
    for row in rows(stage):
        if limit is not None and count >= limit:
            break
        x = np.log1p(row["context"])
        x = np.r_[1., x / max(1., np.linalg.norm(x))]
        keep = support(row)
        a = np.log1p(np.asarray(row["candidates"])[keep])
        a /= np.maximum(1., np.linalg.norm(a, axis=1, keepdims=True))
        y = np.asarray(row["target"])[keep]
        if row["objective"] == "committed_smith":
            y /= y.sum()
        z = a @ (x @ w)
        z -= z.max()
        logp = z - np.log(np.exp(z).sum())
        p = np.exp(logp)
        delta = p - y
        total += row["weight"] * (-y @ logp + .1 * (delta @ delta))
        g = p * y.sum() - y + .2 * p * (delta - delta @ p)
        grad += row["weight"] * np.outer(x, g @ a) / 4
        count += 1
        if count % 4 == 0:
            w -= .2 * grad / max(1., np.linalg.norm(grad))
            grad.fill(0)
    if not count or count % 4:
        raise ValueError("Use complete groups of four")
    print(f"{stage}: {count} decisions, {count // 4} updates, mean online loss {total/count:.6f}")
    return w


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["foundation", "corrections", "pilot"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    train(args.stage, args.limit)
