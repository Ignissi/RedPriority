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
    assert out.count("window.__RP = {") == 1 and 'id="rp-online-code"' in out
    assert 'src="assets/online.js' not in out
    assert 'data-rp-served="1"' in out
    for f in ("online.js", "online.css", "fonts/fonts.css"):
        assert (ROOT / "frontend/assets" / f).exists()


def test_page_script_parses():
    """The screen's script is valid JavaScript (a stray comment once swallowed half a line) — checked with node when present."""
    import re, shutil, subprocess, tempfile
    node = shutil.which("node")
    if not node:
        import pytest
        pytest.skip("node is not installed")
    src = (Path(__file__).resolve().parents[1] / "frontend" / "src" / "app.html").read_text(encoding="utf-8")
    for js in re.findall(r"<script>(.*?)</script>", src, re.S):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(js)
        r = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-400:]


def test_stand_layer_parses():
    """The stand's own layer (frontend/assets/online.js) is valid JavaScript too — a broken file would leave the stand a plain
    demo page («Свой бизнес работает на стенде…») with no error on the screen."""
    import shutil, subprocess
    node = shutil.which("node")
    if not node:
        import pytest
        pytest.skip("node is not installed")
    path = Path(__file__).resolve().parents[1] / "frontend" / "assets" / "online.js"
    r = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
