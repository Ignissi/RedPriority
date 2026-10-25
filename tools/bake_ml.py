"""Bake the models' answer for the demo businesses into the screen and the engine tables.

The browser cannot run CatBoost, so for the three demo businesses (and a neutral default) the server's answer — M2 steps,
M1 distilled into a formula, M3 effect curves and peer counts, M0 PD on a grid of sums — is written into
frontend/src/app.html between the /*ml-baked*/ markers and into app/engine/tables.json["ML"]. The bank page's figures —
RedEngine on a synthetic portfolio (tools/bank_portfolio.py) — go between the /*bank-baked*/ markers. The page then works without the server and, with it, shows the
same numbers: tests/test_ml_bundle.py checks the baked object equals what the scorer returns now.

    python -m tools.bake_ml
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.conveyor import companies as C
from app.ml.runtime import scorer
from tools.bank_portfolio import run as bank_portfolio

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "frontend" / "src" / "app.html"
TABLES = ROOT / "app" / "engine" / "tables.json"
DEMO_INN = {"ceh": "7700000007", "zerno": "772900000014", "polka": "7703000011", "_default": "7801234567"}


def baked() -> dict:
    s = scorer()
    out = {}
    for key, inn in DEMO_INN.items():
        b = s.bundle(C.ml_company(inn))
        out[key] = {"steps": {k: {"p": v["p"], "days": v["days"]} for k, v in b["steps"].items()}, "appr": b["appr"], "eff": b["eff"], "pd": b["pd"],
                    "version": b["version"]}
    return out


def main():
    ml = baked()
    js = json.dumps(ml, ensure_ascii=False, separators=(",", ":"))
    html = HTML.read_text(encoding="utf-8")
    html, n = re.subn(r"/\*ml-baked\*/.*?/\*/ml-baked\*/", lambda _: f"/*ml-baked*/{js}/*/ml-baked*/", html, flags=re.S)
    assert n == 1, "marker /*ml-baked*/ not found"
    bank = json.dumps(bank_portfolio(), ensure_ascii=False, separators=(",", ":"))   # the bank page: RedEngine on a synthetic portfolio
    html, n = re.subn(r"/\*bank-baked\*/.*?/\*/bank-baked\*/", lambda _: f"/*bank-baked*/{bank}/*/bank-baked*/", html, flags=re.S)
    assert n == 1, "marker /*bank-baked*/ not found"
    HTML.write_text(html, encoding="utf-8")
    t = json.loads(TABLES.read_text(encoding="utf-8")); t["ML"] = ml
    TABLES.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"baked {', '.join(ml)} · {len(js)} bytes · model {ml['ceh']['version']}")


if __name__ == "__main__":
    main()
