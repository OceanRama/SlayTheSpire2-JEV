"""Public menu, class probabilities and confirmed actions. No teacher inputs."""
from dataclasses import dataclass
import hashlib
import json
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def group_rows(rows, source_keys):
    """Keep all seven fields. Substitute a public identity only for eligible sources."""
    require(rows and len(rows) == len(source_keys), "empty or incomplete legal menu")
    groups = {}
    for i, (row, source) in enumerate(zip(rows, source_keys, strict=True)):
        require(len(row) == 7 and all(type(v) is int for v in row), "invalid legal row")
        key = list(row)
        if source is not None:
            require(isinstance(source, str) and len(source) == 64, "invalid source identity")
            key[3] = source
        groups.setdefault(tuple(key), []).append(i)
    return list(groups.values())


def prompts(state, options, menu=None):
    """Open-Jev choice format, see THIRD_PARTY.md. Options are in representative order."""
    require(bool(options) and all(isinstance(x, str) and x for x in options), "missing option")
    if menu is not None:
        require(len(menu) == len(options), "menu size")
        state += "\n[Legal actions, alphabetical]\n" + "\n".join("- " + x for x in sorted(menu))
    prefix = f"Context:\n{state}\n\nQuestion: Best legal action?\n"
    return [prefix + f"Proposed answer: {text}\nIs this proposed answer correct? Answer Yes or No."
            for text in options]


def score_menu(state, options, score, menu=None):
    """score receives only prompts and returns one raw logit per action class."""
    inputs = prompts(state, options, menu)
    if len(inputs) == 1:
        return [1.0]
    logits = list(score(inputs))
    require(len(logits) == len(inputs) and all(math.isfinite(x) for x in logits), "invalid logits")
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = math.fsum(weights)
    return [x / total for x in weights]


@dataclass(frozen=True)
class Choice:
    raw_top: int
    selected: int
    banned: tuple
    probabilities: tuple


def choose(groups, probabilities, banned=()):
    """Map each class to its first row. Mask for execution without changing probabilities."""
    reps = [g[0] for g in groups if g]
    require(len(reps) == len(groups) == len(probabilities) > 0, "class count")
    indices = [i for g in groups for i in g]
    require(sorted(indices) == list(range(len(indices))), "invalid class partition")
    require(all(math.isfinite(x) and x >= 0 for x in probabilities)
            and abs(math.fsum(probabilities) - 1) < 1e-5, "invalid distribution")
    require(set(banned).issubset(indices), "unknown banned row")
    scores = dict(zip(reps, probabilities, strict=True))
    eligible = [i for i in reps if i not in banned]
    require(bool(eligible), "no eligible representative")
    return Choice(max(reps, key=scores.get), max(eligible, key=scores.get),
                  tuple(sorted(banned)), tuple(scores.get(i, 0.) for i in range(len(indices))))


@dataclass(frozen=True)
class RewardCycle:
    menu: str | None = None
    opening: int | None = None
    seen: frozenset = frozenset()
    declined: frozenset = frozenset()

    def bans(self, screen, count):
        if not screen or screen["key"] != self.menu or len(self.declined) >= count:
            return frozenset()
        return self.declined.intersection(screen["openers"])

    def record(self, screen, row):
        if screen and row in screen["openers"]:
            if screen["key"] == self.menu:
                return RewardCycle(self.menu, row, self.seen, self.declined)
            return RewardCycle(screen["key"], row)
        if screen and row in screen["skips"] and self.opening is not None:
            previous = self.declined if screen["key"] in self.seen else frozenset()
            return RewardCycle(self.menu, None, self.seen | {screen["key"]},
                               previous | {self.opening})
        return RewardCycle()


class Episode:
    """Single episode. Confirm one selected row before presenting the next frame."""
    def __init__(self):
        self.room = self.turn = self.pending = None
        self.history = []
        self.steps = self.turn_steps = 0
        self.cycle = RewardCycle()

    def begin(self, room, turn, combat):
        require(self.pending is None, "unconfirmed action")
        if self.room != room:
            self.history.clear()
            self.room = room
            self.turn = None
        if self.turn != turn:
            self.turn_steps = 0
            self.turn = turn
        if self.steps >= 2400:
            raise RuntimeError("step_cap")
        if (combat and self.turn_steps >= 60) or len(self.history) >= (320 if combat else 60):
            raise RuntimeError("room_loop")
        return tuple(self.history)

    def select(self, groups, class_probs, reward=None):
        require(self.room is not None and self.pending is None, "episode state")
        banned = self.cycle.bans(reward, sum(map(len, groups)))
        choice = choose(groups, class_probs, banned)
        self.pending = choice, reward
        return choice

    def commit(self, row, label):
        require(self.pending is not None and self.pending[0].selected == row, "execution mismatch")
        self.cycle = self.cycle.record(self.pending[1], row)
        self.history.append(label)
        self.steps += 1
        self.turn_steps += 1
        self.pending = None
