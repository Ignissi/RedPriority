"""How RedEngine reads a goal: six properties (form · split · repeat · effect · lag · pledge).

The language model reads them by meaning (app/llm.py → understand_goal). The client can correct any of them, and the
correction wins. The only other source is the hand labels of the three demo businesses' prepared goals (the labelled
corpus in the screen) — so the static demo page works without a server. There is no word classifier: a goal in the
client's own words is never «understood» by matching words against a list — until the language model has read it,
RedEngine does not plan it (GoalNotUnderstood)."""
from __future__ import annotations

import json
from pathlib import Path

T = json.loads((Path(__file__).with_name("tables.json")).read_text(encoding="utf-8"))
PROP = T["PROP"]
KEYS = [p["k"] for p in PROP]


class GoalNotUnderstood(Exception):
    """Neither the language model nor the client has given the goal's properties yet."""


def norm(s) -> str:
    return " ".join(str(s or "").lower().split())


def _demo_labels() -> dict:
    whats = {norm(w[0]) for co in T["COMPANIES"].values() for w in co["whats"].values()}
    out = {}
    for line in T["CORPUS"].strip().split("\n"):
        tile, why, text, lab = line.split("|")
        if norm(text) in whats and not why and (tile, norm(text)) not in out:
            out[(tile, norm(text))] = dict(zip(KEYS, lab.split(" ")))
    return out


DEMO_LABEL = _demo_labels()


def demo_label(gtype: str, what: str) -> dict | None:
    return DEMO_LABEL.get((gtype, norm(what)))


def goal_props(goal: dict, ai: dict | None = None) -> dict:
    """The client's corrections · what the language model understood · the demo label — as on the screen."""
    over, ai, lab = goal.get("over") or {}, ai or {}, demo_label(goal["type"], goal.get("what", "")) or {}
    out = {k: over.get(k) or ai.get(k) or lab.get(k) for k in KEYS}
    missing = [k for k, v in out.items() if not v]
    if missing:
        raise GoalNotUnderstood(", ".join(missing))
    return out
