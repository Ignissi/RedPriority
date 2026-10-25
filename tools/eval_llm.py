"""make eval-llm — the real language model on 308 labelled goals of small businesses.

For every goal the client types without choosing a tile (the tile stays «Оборудование», as on a fresh screen):
  understand_goal  → which tile it really is and the six properties, against the labels — and against the majority-label
                     baseline (the most frequent value of each property: what «no understanding» scores); is the goal valid;
  candidate_steps  → with the true tile: does the answer pass the checks, how many steps survive, do their kinds fit the goal,
                     are there three next goals.
Then the six acceptance businesses (salon, auto service, bakery, golf, cleaning, small production) are printed in full for
a person to read. Writes artifacts/llm_eval.json.

    LLM_URL=http://localhost:8080/v1 LLM_MODEL=qwen3-4b-instruct-2507 python -m tools.eval_llm [--limit 40] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import llm, settings
from app.engine.goal_nb import PROP

ROOT = Path(__file__).resolve().parents[1]
GOALS = ROOT / "tests" / "golden" / "llm_goals.tsv"
KEYS = [p["k"] for p in PROP]
ACCEPT = ["Маникюрный стол", "Подъёмник для автосервиса", "Ротационная печь для пекарни", "Электрокары для гольф-поля",
          "Профессиональная поломоечная машина", "Швейные машины для цеха"]
TITLE = {"services": "услуги", "cafe": "общепит", "retail": "розница", "manufacturing": "производство", "construction": "стройка", "transport": "перевозки"}


def plausible(op: str, lab: dict) -> bool:
    """Does a kind of step make sense for a goal with these properties (a loose check, not a label)."""
    return {"part": lab["split"] != "none" or lab["repeat"] == "cycle" or lab["form"] in ("cash", "liq"),
            "rent": lab["form"] in ("asset", "cash"), "used": lab["form"] == "asset",
            "demand": lab["effect"] == "rev" or lab["form"] in ("guar", "liq"), "bottleneck": lab["form"] in ("asset", "cash") or lab["effect"] == "rev"}[op]


def load(limit: int | None):
    rows = []
    for line in GOALS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        okv, tile, what, lab = line.split("\t")
        rows.append({"okved": okv, "tile": tile, "what": what, "lab": dict(zip(KEYS, lab.split()))})
    if limit:
        acc = [r for r in rows if r["what"] in ACCEPT]
        rest = [r for r in rows if r["what"] not in ACCEPT]
        rows = acc + rest[:: max(1, len(rest) // max(1, limit - len(acc)))][: max(0, limit - len(acc))]
    return rows


def company(r: dict, i: int) -> dict:
    return {"inn": f"99{i:08d}", "name": f"Малый бизнес · {TITLE[r['okved']]}", "okved": r["okved"], "okved_title": TITLE[r["okved"]]}


def one(args):
    i, r = args
    c = company(r, i)
    t0 = time.time(); g = llm.understand_goal(c, {"type": "equipment", "what": r["what"], "why": None}); tg = time.time() - t0
    t0 = time.time(); s = llm.candidate_steps(c, {"type": r["tile"], "what": r["what"], "why": None}); ts = time.time() - t0
    return {**r, "goal": g, "steps": s, "t_goal": tg, "t_steps": ts}


NOISE = ["ыыыыы", "асдфгх", "просто так", "купить счастье", "кот"]   # not a business goal: the model must ask to clarify


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="a subset (the six acceptance goals are always in it)")
    ap.add_argument("--workers", type=int, default=2, help="answers at a time (llama-server -np)")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "llm_eval.json"))
    a = ap.parse_args(argv)
    st = llm.status(fresh=True)
    if st["state"] != "ok":
        raise SystemExit(f"the language model is not reachable: {st} — set LLM_URL / LLM_MODEL (see README)")
    llm.STORE = None
    rows = load(a.limit)
    print(f"model {llm.label()} · {len(rows)} goals · {a.workers} at a time")
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, enumerate(rows)))
    ok_g = [r for r in res if r["goal"].get("state") == "ok"]
    major = {k: Counter(r["lab"][k] for r in res).most_common(1)[0][0] for k in KEYS}
    for r in res:
        r["nb"] = major
    noise = [llm.understand_goal(company(rows[0], 9999), {"type": "equipment", "what": w, "why": None}) for w in NOISE]
    ok_s = [r for r in res if r["steps"].get("state") == "ok"]
    acc = lambda src, k: sum((r["goal"]["props"].get(k) if src == "llm" else r["nb"][k]) == r["lab"][k] for r in ok_g) / max(1, len(ok_g))
    exact = lambda src: sum(all((r["goal"]["props"].get(k) if src == "llm" else r["nb"][k]) == r["lab"][k] for k in KEYS) for r in ok_g) / max(1, len(ok_g))
    rows_n = [len(r["steps"]["rows"]) for r in ok_s]
    plaus = [plausible(x["op"], r["lab"]) for r in ok_s for x in r["steps"]["rows"]]
    rep = {
        "model": llm.label(), "prompt_version": llm.PROMPT_VERSION, "goals": len(res), "seconds": round(time.time() - t0, 1),
        "goal": {"answered": len(ok_g) / len(res), "type_accuracy": sum(r["goal"].get("type_hint") == r["tile"] for r in ok_g) / max(1, len(ok_g)),
                 "props_accuracy": {k: round(acc("llm", k), 3) for k in KEYS}, "all_six_exact": round(exact("llm"), 3),
                 "valid_share": round(sum(r["goal"].get("valid") is not False for r in ok_g) / max(1, len(ok_g)), 3),
                 "noise_flagged": f'{sum(n.get("valid") is False for n in noise)}/{len(NOISE)}',
                 "majority_baseline": {"props_accuracy": {k: round(acc("nb", k), 3) for k in KEYS}, "all_six_exact": round(exact("nb"), 3)},
                 "latency_p50": round(statistics.median([r["t_goal"] for r in res]), 2)},
        "steps": {"answered": len(ok_s) / len(res), "steps_per_goal": round(statistics.mean(rows_n), 2) if rows_n else 0,
                  "kinds": dict(Counter(x["op"] for r in ok_s for x in r["steps"]["rows"])), "plausible_kind": round(sum(plaus) / max(1, len(plaus)), 3),
                  "three_next_goals": sum(len(r["steps"].get("next") or []) == 3 for r in ok_s) / max(1, len(ok_s)),
                  "digits_in_words": sum(any(ch.isdigit() for ch in x["what"] + x["why"]) for r in ok_s for x in r["steps"]["rows"]),
                  "latency_p50": round(statistics.median([r["t_steps"] for r in res]), 2)},
        "failures": Counter(r["steps"].get("state") for r in res if r["steps"].get("state") != "ok") + Counter("goal:" + str(r["goal"].get("state")) for r in res if r["goal"].get("state") != "ok"),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=dict))
    print("\nПриёмка — шесть бизнесов (читает человек):")
    for r in res:
        if r["what"] not in ACCEPT:
            continue
        g, s = r["goal"], r["steps"]
        print(f"\n■ {r['what']} ({TITLE[r['okved']]}) — плитка ИИ: {g.get('type_hint')} · {g.get('reading', g.get('reason'))}")
        print("  свойства:", g.get("props"), "· разметка:", r["lab"])
        for x in s.get("rows", []):
            print(f"  · [{x['op']}] {x['what']} — {x['why']} | условие: {x['cond']} | уточнить: {x['unknown']}")
        for n in s.get("next", []):
            print(f"  → {n['slot']}: {n['what']} — {n['why']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"report": rep, "answers": [{k: r[k] for k in ("okved", "tile", "what", "lab", "goal", "steps")} for r in res]},
                                      ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
