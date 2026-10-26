"""The models RedEngine computes on: the same numbers in the screen, in the tables and from the scorer."""
import math

import pytest

from app.conveyor import companies as C
from app.engine.goal_nb import T
from app.engine.redengine import Company, Goal, RedEngine, pay_floor
from app.ml.features import appr_eval
from app.ml.runtime import scorer
from tools.bake_ml import DEMO_INN


@pytest.mark.parametrize("key", list(DEMO_INN))
def test_baked_equals_scorer(key):
    """The screen works without the server on the baked bundle; with the server it gets the same object."""
    b = scorer().bundle(C.ml_company(DEMO_INN[key]))
    baked = T["ML"][key]
    assert baked["appr"] == b["appr"] and baked["eff"] == b["eff"] and baked["pd"] == b["pd"]
    assert baked["steps"] == {k: {"p": v["p"], "days": v["days"]} for k, v in b["steps"].items()}


def test_engine_formula_is_the_fitted_one():
    """RedEngine's M1 formula equals the scorer's distillation, term by term."""
    co = T["COMPANIES"]["polka"]
    e = RedEngine(Company("polka", co["rev"], co["months"]), Goal("working", "Товар на сезон", 2.5e6, 45))
    for product in ("credit", "lease", "overdraft", "guarantee", "line"):
        for amount in (3e5, 2.5e6, 9e6):
            st = {"rev": co["rev"], "client": 1, "ten": 11, "col": 1, "gr": 0}
            p = e.appr(product, amount, st, 36)
            q = appr_eval(T["ML"]["polka"]["appr"]["working"], product, amount / (12 * co["rev"]), 1, 11, 1, 0, 36)
            assert math.isclose(p, q, abs_tol=1e-12)


def test_m1_fidelity_and_shape():
    b = scorer().bundle(C.ml_company("7700000007"))
    assert all(f["mae"] < 0.04 for f in b["fidelity"].values()), "the formula stays within 4 p.p. of CatBoost on average"
    co = T["COMPANIES"]["ceh"]
    e = RedEngine(Company("ceh", co["rev"], co["months"]), Goal("equipment", "Станок ЧПУ", 3e6, 45))
    st = {"rev": co["rev"], "client": 1, "ten": 8, "col": 0, "gr": 0}
    small, big = e.appr("credit", 5e5, st, 36), e.appr("credit", 2e7, st, 36)
    assert small > big, "a bigger request relative to revenue is approved less often"
    assert e.appr("credit", 3e6, dict(st, col=1), 36) >= e.appr("credit", 3e6, st, 36) - 1e-9, "a pledge never lowers the chance"


def test_m3_effects_diminish_and_band():
    co = T["COMPANIES"]["zerno"]
    e = RedEngine(Company("zerno", co["rev"], co["months"]), Goal("expand", "Вторая точка", 4e6, 60))
    ups = [e.eff_at("bottleneck", a)["up"] for a in (5e4, 2e5, 9e5, 3e6)]
    assert ups == sorted(ups) and ups[-1] < 0.6, "a bigger step grows the revenue more, with diminishing returns"
    x = e.eff_at("demand", 2.4e5)
    assert x["lo"] < x["up"] < x["hi"] and x["days"] >= 1
    pe = T["ML"]["zerno"]["eff"]["peers"]
    assert pe["okved"] == "cafe" and pe["n"] > 100 and pe["n_all"] >= pe["n"]


def test_payment_floor():
    """«Платёж до» is the whole monthly payment; the floor is the payment of the smallest credit step (100 тыс., seven years)."""
    assert pay_floor(3e5) == pay_floor(2e7) == 3000
    co = T["COMPANIES"]["ceh"]
    e = RedEngine(Company("ceh", co["rev"], co["months"]), Goal("equipment", "Станок ЧПУ", 3e6, 45, maxPay=0.0))
    d = e.plan()
    assert e.g.maxPay == 3000, "0 ₽ is lifted to the floor, as the screen does"
    assert d["red"] and d["red"]["pay"] <= 3000 + 1, "the route keeps the whole payment within the cap — a stage, never a refusal"
