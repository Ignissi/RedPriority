"""Golden answers of the language model: take them from a running stand with the big model, ship them with the repo.

    python tools/ai_golden.py export --url http://localhost:8010 [--workers 3] [--limit N]   → artifacts/ai_golden.json

What it does: for the three demo businesses, every labelled goal of their industry (tests/golden/llm_goals.tsv) plus the
demo goals themselves go through the stand's own API — /api/ai/goal (the reading) and /api/ai/steps (the transfer steps).
The answers are saved as they are. At the next start of ANY stand, app.llm.load_golden puts them into the database under
the keys of that stand's model: a laptop with a small CPU model answers these goals at once with the big model's words
(the answer keeps the big model's label), and reads every other goal live. Standard library only — runs anywhere."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib import request

ROOT = Path(__file__).resolve().parents[1]
GOALS = ROOT / "tests" / "golden" / "llm_goals.tsv"
OUT = ROOT / "artifacts" / "ai_golden.json"
DEMO = {"manufacturing": "7700000007", "cafe": "772900000014", "retail": "7703000011"}   # industry → demo business (app.conveyor.companies.DEMO)
DEMO_KEY = {"7700000007": "ceh", "772900000014": "zerno", "7703000011": "polka"}


def call(url: str, path: str, body: dict, tok: str | None = None, timeout: float = 900) -> dict:
    req = request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                          headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})})
    with request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def goals() -> list[tuple[str, str, str]]:
    rows = []
    tables = json.loads((ROOT / "app" / "engine" / "tables.json").read_text(encoding="utf-8"))
    for inn, key in DEMO_KEY.items():   # the demo goals first: they must come from the big model on every stand
        for t, w in tables["COMPANIES"][key]["whats"].items():   # [what, done-label, short, idx]
            rows.append((inn, t, w[0]))
    for line in GOALS.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        okved, tile, what = line.split("\t")[:3]
        if okved in DEMO:
            rows.append((DEMO[okved], tile, what.strip()))
    seen, out = set(), []
    for r in rows:
        k = (r[0], r[2].lower())
        if k not in seen:
            seen.add(k); out.append(r)
    return out


def export(url: str, workers: int, limit: int | None) -> None:
    rows = goals()[:limit]
    toks = {inn: call(url, "/api/auth/client", {"inn": inn})["token"] for inn in DEMO_KEY}
    status = json.loads(request.urlopen(url + "/api/ai/status", timeout=30).read().decode())
    if status.get("state") != "ok":
        sys.exit(f"модель на стенде не отвечает: {status}")
    print(f"стенд {url} · модель {status['model']} · целей {len(rows)} · потоков {workers}", flush=True)
    t0, done, bad = time.time(), [], []

    def one(r):
        inn, tile, what = r
        body = {"inn": inn, "type": tile, "what": what}
        g = call(url, "/api/ai/goal", body, toks[inn])
        st = call(url, "/api/ai/steps", body, toks[inn]) if g.get("state") == "ok" and g.get("valid") else None
        return {"inn": inn, "type": tile, "what": what, "goal": g, "steps": st}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, it in enumerate(ex.map(one, rows), 1):
            (done if it["goal"].get("state") == "ok" else bad).append(it)
            g = it["goal"]
            print(f"{i:4}/{len(rows)} {it['what'][:34]:34} → {g.get('state')} {g.get('type_hint', '')} {'' if g.get('valid', True) else '(не цель)'}"
                  f"{' · шагов ' + str(len(it['steps'].get('rows', []))) if it['steps'] else ''}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"prompt_version": status.get("version"), "model": status["model"], "at": time.strftime("%Y-%m-%d %H:%M"),
                               "source": "tests/golden/llm_goals.tsv + demo goals", "items": done}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"\n{OUT.relative_to(ROOT)}: {len(done)} целей с ответами, {len(bad)} без ответа (state ≠ ok) · {time.time() - t0:.0f} с", flush=True)
    for it in bad[:10]:
        print("  без ответа:", it["what"], it["goal"].get("reason", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export"])
    ap.add_argument("--url", default="http://localhost:8010")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    export(a.url.rstrip("/"), a.workers, a.limit)
