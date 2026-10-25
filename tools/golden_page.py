"""The screen with a test hook (window.__rp) for tests/e2e/dump_golden.js — the source of the parity cases.

python tools/golden_page.py frontend/src/app.html /tmp/golden.html"""
import sys

ANCHOR = "// ================= init ================="
HOOK = ("window.__rp = { G, ST, plan, COMPANIES, setCo: k => { CO = COMPANIES[k]; applyML(); }, GP, trace: () => TRACE, mode: () => MODE, "
        "xfer: () => XFER, split: () => SPLIT, renderRoute, go, STATION_TXT, GOAL_AI, goalKey: () => goalKey() };\n  " + ANCHOR)

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    b = open(src, encoding="utf-8").read()
    assert b.count(ANCHOR) == 1
    b = b.replace(ANCHOR, HOOK).replace("https://fonts.googleapis.com", "http://127.0.0.1:9")   # no network needed
    open(out, "w", encoding="utf-8").write('<!doctype html><html lang="ru"><head><meta charset="utf-8">'
                                           '<meta name="viewport" content="width=device-width,initial-scale=1"></head><body>\n' + b + "</body></html>")
