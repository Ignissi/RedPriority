"""How RedEngine reads a goal: six properties from the client's words, the goal tile and the reason chip.

Multinomial naive Bayes on 74 labelled goals of small businesses (word stems of 4 and 6 letters). The browser runs the
same model for instant feedback; this module is the reference implementation the API uses."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

T = json.loads((Path(__file__).with_name("tables.json")).read_text(encoding="utf-8"))
PROP = T["PROP"]
STOP = {"для", "под", "или", "без", "это", "над", "при", "нужно", "нужен", "нужна", "хочу", "надо"}
FW = {"t": 0.55, "y": 1.3, "w": 1.0}
FW_T0 = 1.6   # no known word in the goal: the tile speaks for it, not the corpus average


def words(s: str) -> list[str]:
    s = str(s).lower().replace("ё", "е")
    return [w for w in re.split(r"[^a-zа-я0-9]+", s) if len(w) >= 3 and w not in STOP]


def feats(tile, why, text):
    f = []
    for w in words(text):
        f.append(("w:" + w[:4], w))
        if len(w) >= 7:
            f.append(("w:" + w[:6], w))
    if tile:
        f.append(("t:" + tile, None))
    if why:
        f.append(("y:" + why, None))
    return f


def _train():
    rows = []
    for line in T["CORPUS"].strip().split("\n"):
        tile, why, text, lab = line.split("|")
        rows.append(([x[0] for x in feats(tile, why, text)], lab.split(" ")))
    model = []
    for j, p in enumerate(PROP):
        cls = {v[0]: {"n": 0, "c": {}, "tot": 0} for v in p["v"]}
        for f, y in rows:
            c = cls[y[j]]; c["n"] += 1
            for x in f:
                c["c"][x] = c["c"].get(x, 0) + 1; c["tot"] += 1
        model.append(cls)
    voc = {x for f, _ in rows for x in f}
    return model, voc, len(rows)


MODEL, VOC, N = _train()


@lru_cache(maxsize=4096)
def classify(tile: str, why: str | None, text: str) -> dict:
    known = [x for x in feats(tile, why, text) if x[0] in VOC]
    tw = FW["t"] if any(f[0] == "w" for f, _ in known) else FW_T0
    out = {}
    for j, p in enumerate(PROP):
        cls = MODEL[j]; lp = {}
        for v, c in cls.items():
            lp[v] = math.log((c["n"] + 1) / (N + len(p["v"])))
            for f, _w in known:
                lp[v] += (tw if f[0] == "t" else FW[f[0]]) * math.log((c["c"].get(f, 0) + 0.5) / (c["tot"] + 0.5 * len(VOC)))
        mx = max(lp.values()); z = sum(math.exp(x - mx) for x in lp.values())
        pr = {v: math.exp(x - mx) / z for v, x in lp.items()}
        best = sorted(pr, key=lambda v: -pr[v])
        out[p["k"]] = {"v": best[0], "p": pr[best[0]], "pr": pr}
    return out


def goal_props(goal: dict, ai: dict | None = None) -> dict:
    """Three layers, as on the screen: what the client corrected · what the language model understood · the word model."""
    nb = classify(goal["type"], goal.get("why"), goal.get("what", ""))
    over, ai = goal.get("over") or {}, ai or {}
    return {p["k"]: over.get(p["k"]) or ai.get(p["k"]) or nb[p["k"]]["v"] for p in PROP} | {"_nb": nb}
