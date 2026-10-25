"""The API's RedEngine (Python) and the screen's RedEngine (browser) must give the same decision on every case:
the same move, the same RedPriority path, the same timing and success, the same verdict on each of the six moves."""
import json
import math
from pathlib import Path

import pytest

from app.engine.goal_nb import T
from app.engine.redengine import Company, Goal, RedEngine, State

CASES = json.loads((Path(__file__).parent / "golden" / "engine_cases.json").read_text(encoding="utf-8"))


def run(c):
    co = T["COMPANIES"][c["co"]]
    e = RedEngine(Company(c["co"], co["rev"], co["months"], c["client"], c["stmt"], co["noFk"]),
                  Goal(c["type"], c["what"], c["amount"], c["deadline"], c["maxPay"], c["noCol"], c["noLease"], c["why"]),
                  State(prio=c["prio"], op=c.get("forceOp")))
    return e.plan()


def test_grid_size():
    assert len(CASES) > 3000


@pytest.mark.parametrize("i", range(0, len(CASES), 1))
def test_same_decision(i):
    c = CASES[i]
    r = run(c)
    assert r["op"] == c["op"] and r["own"] == c["own"] and r["mode"] == c["mode"] and r["partial"] == c["partial"], (c, r["op"], r["mode"])
    assert (r["red"] or {}).get("key") == c["key"]
    if c["key"]:
        assert math.isclose(r["red"]["days"], c["days"], abs_tol=1e-6)
        assert math.isclose(r["red"]["P"], c["P"], abs_tol=2e-6)
    assert r["trace"] == c["trace"]
