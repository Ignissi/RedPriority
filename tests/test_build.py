"""The served screen is the standalone one plus the hook — and the committed build is up to date."""
from pathlib import Path

import tools.build_frontend as b

ROOT = Path(__file__).resolve().parents[1]


def test_index_is_fresh(tmp_path, monkeypatch):
    committed = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    monkeypatch.setattr(b, "OUT", tmp_path / "index.html")
    assert Path(b.build()).read_text(encoding="utf-8") == committed, "run: python tools/build_frontend.py"


def test_standalone_untouched_and_served_offline_ready():
    src = (ROOT / "frontend/src/app.html").read_text(encoding="utf-8")
    out = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    assert "__RP" not in src and "online.js" not in src            # the published screen knows nothing about the server
    assert "fonts.googleapis.com" not in out                         # the stand works without internet
    assert out.count("window.__RP = {") == 1 and 'src="assets/online.js"' in out
    for f in ("online.js", "online.css", "fonts/fonts.css"):
        assert (ROOT / "frontend/assets" / f).exists()
