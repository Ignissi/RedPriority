"""Build the served screen from the standalone one.

frontend/src/app.html is the screen exactly as published (it works alone, on its own numbers). The served build
  1. swaps Google Fonts for the local OFL copies (frontend/assets/fonts) — the stand runs without internet;
  2. adds one hook before the screen's init: window.__RP exposes the screen's state and lets the online layer wrap
     a few functions (choosePath, markDone, sign, renderPlan, renderBank, go) — no line of the screen is changed;
  3. embeds online.js into the same HTML response as the core: the two cannot be mixed by an old asset cache.

python tools/build_frontend.py   →   frontend/index.html"""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "frontend/src/app.html", ROOT / "frontend/index.html"

FONTS_OLD = [
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n',
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n',
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Unbounded:wght@400;500;700&family=Manrope:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap">\n',
]
WRAP = ["choosePath", "markDone", "sign", "renderPlan", "renderBank", "go", "renderRoute", "confirmTile", "switchType"]
ANCHOR = "  // ================= init =================\n"
HOOK = """  // ================= online hook (served build only — tools/build_frontend.py) =================
  window.__RP = {
    G, ST, S, COMPANIES, OPS, STATION_TXT, GOAL_AI, NEXT_AI, NEWDIR, CONFIRM, AI, ML_BAKED, customWhat: () => customWhat(),
    goalKey: () => goalKey(), mlOf: () => mlOf(), applyML: () => applyML(), stationWords: () => stationWords(), nextSlots: () => nextSlots(),
    payFloor: () => payFloor(), syncProps: () => syncProps(), renderNext: () => renderNext(), appr: (...a) => appr(...a), st0: () => st0(),
    GP: () => GP(), get TRACE() { return TRACE; }, directP: () => directP(), CAP: () => CAP(), limitOf: () => limitOf(), PROP,
    get CO() { return CO; }, set CO(v) { CO = v; },
    get MODE() { return MODE; }, get XFER() { return XFER; }, get SPLIT() { return SPLIT; }, get lastPl() { return lastPl; },
    plan: (...a) => plan(...a), go: (...a) => go(...a), renderRoute: (...a) => renderRoute(...a), renderPlan: () => renderPlan(),
    renderCta: () => renderCta(), chosen: () => chosen(), toast: t => toast(t), syncGoalForm: () => syncGoalForm(), useCompany: co => useCompany(co),
    routeName: m => routeName(m), stepName: id => stepName(id), edgeD: id => edgeEl[id] ? edgeEl[id].getAttribute('d') : null,
    wrap(name, f) { const o = this._fn[name][0](); this._fn[name][1]((...a) => f(o, ...a)); },
    _fn: { %s },
  };
""" % ", ".join(f"{n}: [() => {n}, v => {{ {n} = v; }}]" for n in WRAP)


def build() -> str:
    s = SRC.read_text(encoding="utf-8")
    online = (ROOT / "frontend/assets/online.js").read_text(encoding="utf-8")
    css = (ROOT / "frontend/assets/online.css").read_bytes()
    build_id = hashlib.sha256(s.encode() + online.encode() + css).hexdigest()[:16]
    for line in FONTS_OLD:
        assert s.count(line) == 1, line
    s = s.replace(FONTS_OLD[0], "").replace(FONTS_OLD[1], "").replace(FONTS_OLD[2], '<link rel="stylesheet" href="assets/fonts/fonts.css">\n')
    assert s.count(ANCHOR) == 1
    s = s.replace(ANCHOR, HOOK + "\n" + ANCHOR)
    # A single document carries both pieces of executable code. A stale or blocked online.js request cannot disable the API.
    online = re.sub(r'</script', r'<\\/script', online, flags=re.I)
    tail = (f'<link rel="stylesheet" href="assets/online.css?v={build_id}">\n'
            f'<script id="rp-online-code">\n{online}\n</script>\n')
    head = (f'<!doctype html>\n<html lang="ru" data-rp-served="1" data-rp-build="{build_id}">\n<head>\n'
            '<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
    i = s.index("<style>")
    s = head + s[:i] + s[i:].replace("</style>\n", "</style>\n</head>\n<body>\n", 1) + "\n" + tail + "</body>\n</html>\n"
    OUT.write_text(s, encoding="utf-8")
    (OUT.parent / "build.json").write_text(json.dumps({"build": build_id, "online": "embedded"}) + "\n", encoding="utf-8")
    return str(OUT)


if __name__ == "__main__":
    print(build())
