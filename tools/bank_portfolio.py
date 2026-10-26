"""The bank's page, computed: RedEngine and the models on a synthetic portfolio of small businesses.

Every number of the «Взгляд банка» page comes from here — how many goals the bank would not give «напрямую» and how many
RedPriority carries to the goal, products per client on the route, the expected disbursements by week, where clients drop
off, the PD on the route. The companies come from the same synthetic world the models were trained on; each gets its own
models (M1 formula, M2 steps, M3 effects); the kinds of transfer step come from the saved answers of the industry's demo
business (production, food service, retail), other industries are counted without a transfer.

    python -m tools.bank_portfolio [--n 240]   (tools/bake_ml.py calls it and bakes the result into the screen)
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from app.conveyor.service import STEP_TITLE
from app.engine.goal_nb import T
from app.engine.redengine import Company, Goal, RedEngine, State
from app.ml import world
from app.ml.runtime import scorer

ROOT = Path(__file__).resolve().parents[1]
DEMO_OF = {"manufacturing": "ceh", "cafe": "zerno", "retail": "polka"}
PRODUCT = {"acc": "Счёт", "od": "Овердрафт", "fk": "Факторинг", "ls": "Лизинг", "ob": "Эквайринг", "cr": "Кредит", "gg": "Гарантия МСП",
           "bg": "Банковская гарантия", "c1": "Кредит", "c2": "Кредит"}
NAMES = {"manufacturing": ["ООО «ТехПласт»", "ИП Ковалёв Д. С.", "ООО «Производство-7»", "ООО «Литера»", "ИП Носов А. Е."],
         "cafe": ["ИП Соколова А. В.", "ООО «Грин Фуд»", "ИП Мельников О. И.", "ООО «Вкусная точка»", "ИП Абрамова Е. Ю."],
         "retail": ["ИП Ахмедова Л. Р.", "ООО «Лавка»", "ИП Зайцев К. М.", "ООО «Торговый двор»", "ИП Фролова С. Г."],
         "services": ["ИП Белова Н. А.", "ООО «Сервис-Плюс»", "ИП Орлова М. В.", "ООО «Мастерская»", "ИП Кравцов П. Н."],
         "construction": ["ООО «Северный двор»", "ООО «Ремстрой»", "ИП Гусейнов Т. А."], "transport": ["ИП Ахмедов Р. Т.", "ООО «Быстрые грузы»", "ООО «Трасса»"]}
TYPES = ["equipment", "working", "expand", "tender", "gap"]


KEYS6 = [p["k"] for p in T["PROP"]]


def goals_by(okved: str, tile: str) -> list[tuple]:
    """Goals of this trade and tile with their labelled six properties — the reading the language model gives on the stand
    (make eval-llm measures how close it is); the synthetic portfolio is planned without calling the model 240 times."""
    out = []
    for line in (ROOT / "tests/golden/llm_goals.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            o, t, w, _ = line.split("\t")
            if o == okved and t == tile:
                out.append((w, dict(zip(KEYS6, _.split()))))
    return out


def run(n: int = 240, seed: int = 2031) -> dict:
    rng = np.random.default_rng(seed)
    comp = world.companies(10000, np.random.default_rng(2026)).sample(n, random_state=seed).reset_index(drop=True)
    sc = scorer()
    rows = []
    for i, c in comp.iterrows():
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        okv, rev = c["okved"], float(c["revenue_month"])
        gtype = str(rng.choice(TYPES, p=[0.3, 0.28, 0.17, 0.1, 0.15]))
        whats = goals_by(okv, gtype) or goals_by(okv, "equipment")
        what, props = whats[int(rng.integers(len(whats)))]
        amount = float(np.clip(round(rev * math.exp(rng.normal(0.6, 0.8)), -5), 1e5, 6e7))
        deadline = int(rng.choice([14, 30, 45, 60, 90]))
        max_pay = float(round(rev * 0.15, -3)) if rng.random() < 0.4 else None
        demo = DEMO_OF.get(okv)
        words = (T["STATIONS"].get(demo) or {}).get(gtype) if demo else None
        ml = sc.bundle(c)
        e = RedEngine(Company(f"syn{i}", rev, int(c["tenure_months"]), bool(c["is_client"]), False, c["receivables_share"] < 0.1),
                      Goal(gtype, what, amount, deadline, max_pay), State(), ml, words, props)
        d = e.plan()
        direct_p = e.appr("credit", amount, e.st0(), 36)
        pd_ = sc.score(c, {"type": gtype, "amount": amount})["pd"]
        rows.append({"okved": okv, "name": NAMES[okv][i % len(NAMES[okv])], "what": what, "amount": amount, "op": d["op"], "partial": bool(d["partial"]),
                     "red": d["red"], "direct_p": direct_p, "pd": pd_,
                     "covered": amount - ((d.get("split") or {}).get("left") or 0) if d["partial"] else amount})
    return summarize(rows, n)


def summarize(rows: list[dict], n: int) -> dict:
    routed = [r for r in rows if r["red"]]
    fail = [r for r in routed if r["op"] != "direct"]
    full = [r for r in fail if not r["partial"]]
    part = [r for r in fail if r["partial"]]
    prods = lambda r: len({PRODUCT[s] for s in r["red"]["all"] if s in PRODUCT})
    exp_money = sum(r["amount"] * r["red"]["P"] for r in full)
    drop = Counter()
    for r in fail:
        alive = 1.0
        for s in r["red"]["steps"]:
            drop[STEP_TITLE.get(s["id"], s["id"])] += alive * (1 - s["p"]); alive *= s["p"]
    tot = sum(drop.values()) or 1
    # the red conveyor: money the bank disburses on routes that «directly» it would not have — by month, × the route's chance;
    # the first money on its day, the rest when the route reaches the goal (stage 1 of a partial plan included)
    pipe = [0.0] * 6
    for r in fail:
        red, P = r["red"], r["red"]["P"]
        first = min(r["covered"], red.get("firstSum") or 0)
        pipe[min(5, int((red.get("firstDay") or red["days"]) // 30))] += first * P / 1e6
        pipe[min(5, int(red["days"] // 30))] += (r["covered"] - first) * P / 1e6
    mean = lambda xs: sum(xs) / len(xs) if xs else 0
    sample = sorted(fail, key=lambda r: -r["red"]["P"])[:5]
    return {
        "n": n, "at": date.today().isoformat(), "model": scorer().version,
        "kpi": {"carried": round(len(full) / max(1, len(fail)), 3), "carried_part": round(len(part) / max(1, len(fail)), 3), "fail": len(fail),
                "products": round(mean([prods(r) for r in fail]), 1), "products_direct": round(mean([prods(r) for r in routed if r["op"] == "direct"]), 1),
                "money": round(exp_money / 1e6, 1), "money_n": len(full),
                "conf": round(mean([r["red"]["P"] for r in fail]) / max(1e-6, mean([r["direct_p"] for r in fail])), 1),
                "pd": round(mean([r["pd"] for r in routed]), 4)},
        "funnel": [["Всего таких заявок", len(fail)], ["RedEngine построил им маршрут", len(full) + len(part)],
                   ["Пройдут все шаги — по оценке моделей", round(sum(r["red"]["P"] for r in fail), 1)],
                   ["Получат деньги в течение месяца — по оценке моделей", round(sum(r["red"]["P"] for r in fail if r["red"]["days"] <= 30), 1)]],
        "stuck": [[t, round(100 * v / tot)] for t, v in drop.most_common(5)],
        "pipe": [round(v, 1) for v in pipe],
        "table": [[r["name"], r["what"], r["amount"], " → ".join(STEP_TITLE.get(s, s) for s in r["red"]["all"]), STEP_TITLE.get(r["red"]["all"][0], ""),
                   int(r["red"]["days"]), round(r["red"]["P"], 3)] for r in sample],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=240)
    print(json.dumps(run(ap.parse_args().n), ensure_ascii=False, indent=1))
