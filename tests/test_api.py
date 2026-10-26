"""End-to-end through the API: client path, bank conveyor, manual review, policy pause, access rules."""
import os
import time

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_redpriority.db")
os.environ["PIPELINE_DELAY_MS"] = "10"
os.environ["AUTO_VERIFY_SECONDS"] = "0"
os.environ.setdefault("SEED_DEMO", "1")
os.environ.setdefault("LLM_REQUIRED", "0")   # the API flows are tested without a model; the model's contract — in test_llm.py

import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from app.api.main import app


@pytest.fixture(scope="module")
def c():
    if os.path.exists("test_redpriority.db"):
        os.remove("test_redpriority.db")
    with TestClient(app) as cl:
        yield cl


def tok(c, inn):
    return {"Authorization": "Bearer " + c.post("/api/auth/client", json={"inn": inn}).json()["token"]}


def staff(c):
    return {"Authorization": "Bearer " + c.post("/api/auth/login", json={"login": "manager", "password": "demo123"}).json()["token"]}


def wait(c, h, app_id, until, bank=False, t=8):
    url = f"/api/{'bank/' if bank else ''}applications/{app_id}"
    for _ in range(int(t / 0.05)):
        a = c.get(url, headers=h).json()
        if a["status"] in until:
            return a
        time.sleep(0.05)
    raise AssertionError(a["status"])


def test_health(c):
    r = c.get("/health").json()
    assert r["status"] == "ok" and r["model_version"].startswith("rp-")


def test_screen_delivery(c):
    h = c.get('/health')
    page = c.get('/')
    import re
    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text(encoding="utf-8")
    tag = re.search(r"image:\s*redpriority:(\S+)", compose).group(1)
    assert h.json()['app_version'] == tag, "the API version is the image tag compose builds — one number, in docker-compose.yml"
    assert h.headers['cache-control'] == 'no-store'
    assert page.headers['cache-control'] == 'no-cache, must-revalidate'
    assert 'id="rp-online-code"' in page.text
    assert f'data-rp-build="{h.json()["ui_build"]}"' in page.text
    assert 'src="assets/online.js' not in page.text
    assert c.get('/assets/online.js').headers['cache-control'] == 'no-cache, must-revalidate'


def test_plan_matches_screen_engine(c):
    h = tok(c, "7700000007")
    r = c.post("/api/plan", headers=h, json={"inn": "7700000007", "goal": {"type": "working", "what": "Плита и фурнитура на сезон", "amount": 20000000, "deadline": 45}}).json()
    assert r["decision"]["op"] == "cycle" and r["decision"]["mode"] == "split" and not r["decision"]["partial"]
    assert set(r["ml"]["steps"]) >= {"od", "ls", "cr"} and 0 < r["ml"]["pd"] < 0.2


def test_client_path_to_money(c):
    h, hb = tok(c, "7700000007"), staff(c)
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "equipment", "what": "Станок ЧПУ", "amount": 3000000, "deadline": 45}}).json()
    assert a["status"] == "draft" and a["number"].startswith("RP-")
    a = c.post(f"/api/applications/{a['id']}/submit", headers=h, json={"state": {"prio": "balance"}}).json()
    assert a["status"] in ("submitted", "completeness", "enrichment", "scoring", "decision", "approved", "route_offered")
    a = wait(c, h, a["id"], {"approved", "route_offered", "manual_review"})
    assert a["status"] == "approved", a["events"][-1]
    for s in a["steps"]:
        a = c.post(f"/api/applications/{a['id']}/steps/{s['step_id']}/complete", headers=h).json()
    waiting = [s for s in a["steps"] if s["status"] == "submitted"]
    assert waiting, "documents wait for the manager when auto-verify is off"
    for s in waiting:
        c.post(f"/api/bank/applications/{a['id']}/steps/{s['step_id']}/verify", headers=hb)
    a = c.get(f"/api/applications/{a['id']}", headers=h).json()
    assert a["status"] == "conditions_confirmed"
    c.post(f"/api/applications/{a['id']}/sign", headers=h)
    a = wait(c, h, a["id"], {"disbursed"})
    kinds = [e["to"] for e in a["events"] if e["kind"] == "status"]
    assert kinds == ["submitted", "completeness", "enrichment", "scoring", "decision", "approved", "in_progress", "conditions_confirmed", "signing", "disbursed"]


def test_manual_review_and_info_request(c):
    h, hb = tok(c, "7700000077"), staff(c)
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "working", "what": "Товар на сезон", "amount": 3000000, "deadline": 45}}).json()
    c.post(f"/api/applications/{a['id']}/submit", headers=h, json={})
    a = wait(c, hb, a["id"], {"manual_review", "policy_stop", "route_offered", "approved"}, bank=True)
    assert a["status"] == "manual_review" and any(ch["source"] == "fns" and ch["result"] == "warn" for ch in a["checks"])
    assert a["scoring"]["shap_pd"] and a["decision"]["trace"]
    r = c.post(f"/api/bank/applications/{a['id']}/actions", headers=hb, json={"action": "request_info", "comment": "Справка об уплате налогов", "version": 1})
    assert r.status_code == 409, "stale version must be rejected"
    r = c.post(f"/api/bank/applications/{a['id']}/actions", headers=hb, json={"action": "request_info", "comment": "Справка об уплате налогов", "version": a["version"]}).json()
    assert r["status"] == "info_requested"
    c.post(f"/api/applications/{a['id']}/info", headers=h, json={"text": "Справка ФНС приложена"})
    a = wait(c, hb, a["id"], {"manual_review"}, bank=True)
    a = c.post(f"/api/bank/applications/{a['id']}/actions", headers=hb, json={"action": "approve", "version": a["version"]}).json()
    assert a["status"] in ("route_offered", "approved")


def test_policy_pause(c):
    h = tok(c, "7700000099")
    # a goal in the client's own words is never planned without the language model — no word classifier stands in for it
    r = c.post("/api/applications", headers=h, json={"goal": {"type": "equipment", "what": "Ноутбуки", "amount": 800000, "deadline": 30}})
    assert r.status_code == 503 and "Языковая модель" in r.json()["detail"]
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "equipment", "what": "Кассы и стеллажи", "amount": 800000, "deadline": 30}}).json()
    c.post(f"/api/applications/{a['id']}/submit", headers=h, json={})
    a = wait(c, h, a["id"], {"policy_stop", "approved", "route_offered", "manual_review"})
    assert a["status"] == "policy_stop" and a["status_title"] == "Маршрут на паузе"


def test_access_rules(c):
    h1, h2 = tok(c, "7700000007"), tok(c, "7703000011")
    a = c.post("/api/applications", headers=h1, json={"goal": {"type": "gap", "what": "Зарплата и налоги", "amount": 500000}}).json()
    assert c.get(f"/api/applications/{a['id']}", headers=h2).status_code == 404
    assert c.get("/api/bank/applications", headers=h1).status_code == 403
    assert c.get("/api/applications").status_code == 401
    assert c.post("/api/auth/login", json={"login": "manager", "password": "x"}).status_code == 401


def test_presign_then_manager_confirms(c):
    """The client signs before the bank has looked at the documents: the money goes the moment the last step is verified."""
    h, hb = tok(c, "7703000011"), staff(c)
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "equipment", "what": "Кассы и стеллажи", "amount": 1200000, "deadline": 30}}).json()
    c.post(f"/api/applications/{a['id']}/submit", headers=h, json={})
    a = wait(c, h, a["id"], {"approved", "route_offered", "manual_review"})
    assert a["status"] in ("approved", "route_offered"), a["events"][-1]
    for s in a["steps"]:
        c.post(f"/api/applications/{a['id']}/steps/{s['step_id']}/complete", headers=h)
    a = c.post(f"/api/applications/{a['id']}/sign", headers=h).json()
    assert a["presigned"] and a["status"] in ("in_progress", "conditions_confirmed", "signing")
    for s in a["steps"]:
        if s["status"] == "submitted":
            c.post(f"/api/bank/applications/{a['id']}/steps/{s['step_id']}/verify", headers=hb)
    a = wait(c, h, a["id"], {"disbursed"})
    assert a["status"] == "disbursed"


def test_steps_during_review_resume_after_approval(c):
    h, hb = tok(c, "7700000077"), staff(c)
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "gap", "what": "Зарплата и налоги", "amount": 400000, "deadline": 10}}).json()
    c.post(f"/api/applications/{a['id']}/submit", headers=h, json={})
    a = wait(c, hb, a["id"], {"manual_review"}, bank=True)
    for s in a["steps"]:
        c.post(f"/api/applications/{a['id']}/steps/{s['step_id']}/complete", headers=h)
    for s in c.get(f"/api/bank/applications/{a['id']}", headers=hb).json()["steps"]:
        if s["status"] == "submitted":
            c.post(f"/api/bank/applications/{a['id']}/steps/{s['step_id']}/verify", headers=hb)
    a = c.get(f"/api/bank/applications/{a['id']}", headers=hb).json()
    assert a["status"] == "manual_review"
    a = c.post(f"/api/bank/applications/{a['id']}/actions", headers=hb, json={"action": "approve", "version": a["version"]}).json()
    assert a["status"] == "conditions_confirmed", [e["to"] for e in a["events"] if e["kind"] == "status"]


def test_company_steps_and_summary(c):
    r = c.get("/api/companies/7700000007/steps").json()
    assert set(r["steps"]) == {"acc", "od", "fk", "ls", "gr", "ob", "cr", "zl", "gg", "bg", "ord"}
    assert all(0.05 <= v["p"] <= 0.99 and v["q10"] <= v["days"] <= v["q90"] for v in r["steps"].values())
    s = c.get("/api/bank/summary", headers=staff(c)).json()
    assert s["total"] >= 4 and "disbursed" in s["by_status"]


def test_partial_goal_is_one_trajectory(c):
    """20 млн, of which the bank opens 15,7 now: stage 1 is paid out with the bank's own sum, stage 2 stays in the same application."""
    h, hb = tok(c, "7700000007"), staff(c)
    a = c.post("/api/applications", headers=h, json={"goal": {"type": "gap", "what": "Зарплата и налоги", "amount": 20000000, "deadline": 45}}).json()
    c.post(f"/api/applications/{a['id']}/submit", headers=h, json={})
    a = wait(c, hb, a["id"], {"manual_review", "route_offered", "approved"}, bank=True)
    assert a["decision"]["mode"] == "split" and a["decision"]["split"]["left"] > 0
    if a["status"] == "manual_review":     # 20 млн > the manual-review threshold
        a = c.post(f"/api/bank/applications/{a['id']}/actions", headers=hb, json={"action": "approve", "version": a["version"]}).json()
    for s in a["steps"]:
        c.post(f"/api/applications/{a['id']}/steps/{s['step_id']}/complete", headers=h)
    for s in c.get(f"/api/bank/applications/{a['id']}", headers=hb).json()["steps"]:
        if s["status"] == "submitted":
            c.post(f"/api/bank/applications/{a['id']}/steps/{s['step_id']}/verify", headers=hb)
    c.post(f"/api/applications/{a['id']}/sign", headers=h)
    a = wait(c, hb, a["id"], {"disbursed"}, bank=True)
    msg = a["events"][-1]["message"]
    assert "20 000 000" not in msg and "этап 2" in msg and "этой же заявке" in msg, msg


def test_custom_business(c, monkeypatch):
    """«Свой бизнес»: the model places a business described in words; it gets an INN, its own models and a plan."""
    from app import llm, settings
    monkeypatch.setattr(settings, "LLM_URL", "http://model.test/v1")
    llm._mem.clear()
    monkeypatch.setattr(llm, "_chat", lambda *a: {"valid": True, "okved": "manufacturing", "name": "винодельня",
                                                   "title": "производство вина", "clarify": ""})
    r = c.post("/api/companies/custom", json={"about": "Винодельня в Крыму", "revenue_month": 1800000})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["inn"].startswith("98") and len(d["inn"]) == 10 and d["okved_key"] == "manufacturing"
    assert d["name"] == "Винодельня" and d["okved_title"] == "производство вина" and d["revenue_month"] == 1800000 and d["tenure_months"] == 12
    m = c.get(f"/api/companies/{d['inn']}/model").json()
    assert m["steps"] and m["appr"] and m["eff"]["peers"]["okved"] == "manufacturing"
    plan = c.post("/api/plan", headers=tok(c, d["inn"]), json={"inn": d["inn"], "goal": {"type": "equipment", "what": "Станок ЧПУ", "amount": 3e6}})
    assert plan.status_code == 200 and plan.json()["decision"]["red"], plan.text
    llm._mem.clear()
    monkeypatch.setattr(llm, "_chat", lambda *a: {"valid": False, "okved": "services", "name": "", "title": "", "clarify": "Чем занимается бизнес?"})
    bad = c.post("/api/companies/custom", json={"about": "ыыыыы ыыы", "revenue_month": 1800000})
    assert bad.status_code == 422 and "Чем занимается" in bad.json()["detail"]
