"""The language model writes words, the engine keeps the numbers — checked against a fake Ollama and without any."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import llm, settings
from app.conveyor import service as svc
from app.engine.goal_nb import T


class FakeOllama(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.calls.append(body["prompt"])
        if "stations" in body["prompt"]:
            resp = {"stations": [{"what": "Печь поменьше под текущие заказы 1,5 млн", "short": "Печь поменьше", "why": "Снимает очередь на выпечку — выручка растёт на 20%", "peer": "так делают пекарни района"},
                                 {"what": "Печь с пробегом от дилера", "short": "Печь б/у", "why": "Закрывает основной объём", "peer": "дилер даёт гарантию"},
                                 {"what": "Аренда печи с выкупом", "short": "Аренда печи", "why": "Работает сразу", "peer": "выкуп из выручки"}]}
        else:
            resp = {"type": "equipment", "what": "Печь для пекарни", "amount": 3000000, "deadline_days": 60}
        out = json.dumps({"response": json.dumps(resp, ensure_ascii=False)}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def ollama(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    monkeypatch.setattr(settings, "OLLAMA_URL", f"http://127.0.0.1:{srv.server_port}")
    llm._cache.clear(); FakeOllama.calls.clear()
    yield srv
    srv.shutdown()


GOAL = {"type": "equipment", "what": "Печки", "amount": 3000000, "deadline": 45}


def test_without_llm_the_template_speaks(monkeypatch):
    monkeypatch.setattr(settings, "OLLAMA_URL", "")
    r = svc.stations("7700000007", GOAL)
    assert r["custom"] and r["source"] == "template" and r["stations"][0]["what"] == T["STATION_TPL"]["equipment"][0]["what"]
    d = svc.plan("7700000007", GOAL)
    assert d["xfer"] is None or d["xfer"]["what"] in [t["what"] for t in T["STATION_TPL"]["equipment"]]


def test_demo_goal_keeps_the_hand_written_stations(monkeypatch):
    monkeypatch.setattr(settings, "OLLAMA_URL", "")
    r = svc.stations("7700000007", {"type": "equipment", "what": "Станок ЧПУ", "amount": 3000000})
    assert not r["custom"] and r["source"] == "hand" and r["stations"] == []


def test_llm_words_in_numbers_out(ollama):
    r = svc.stations("7700000007", GOAL)
    assert r["source"].startswith("llm:") and r["stations"][0]["short"] == "Печь поменьше"
    assert "1,5" not in r["stations"][0]["what"] and "20%" not in r["stations"][0]["why"], "digits the model wrote are dropped"
    big = dict(GOAL, amount=13600000)
    d = svc.plan("7700000007", big, {"prio": "balance"})
    shorts = {"Печь поменьше": 0, "Печь б/у": 1, "Аренда печи": 2}
    assert d["op"] == "xfer" and d["xfer"]["short"] in shorts, "the engine picked a station; the model only named it"
    tpl = T["STATION_TPL"]["equipment"][shorts[d["xfer"]["short"]]]
    assert d["xfer"]["a"] == max(150000, round(13600000 * tpl["frac"] / 50000) * 50000), "the sum of the station is the template's, not the model's"
    assert len(FakeOllama.calls) == 1
    svc.plan("7700000007", big, {"prio": "speed"})
    assert len(FakeOllama.calls) == 1, "cached: the screen and the submit get the same words"


def test_parse_goal_reads_only(ollama):
    from fastapi.testclient import TestClient
    from app.api.main import app
    with TestClient(app) as c:
        r = c.post("/api/goal/parse", json={"text": "нужна печь для пекарни за 3 млн к новому году"}).json()
    assert r["parsed"]["type"] == "equipment" and r["parsed"]["amount"] == 3000000 and r["parsed"]["engine"] == settings.OLLAMA_MODEL
    assert r["props"]["form"]["value"] == "asset", "the six properties still come from the engine's classifier"
