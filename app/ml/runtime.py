"""The trained models at work: PD, direct approval, step success and duration, SHAP explanations, robustness spread."""
from __future__ import annotations

import json
import threading
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from .. import settings
from .features import APP_FEATURES, CAT_FEATURES, RU, STEP_CAT, STEP_FEATURES, app_row, step_prior, step_row

STEP_IDS = ["acc", "od", "fk", "ls", "gr", "ob", "cr", "zl", "gg", "bg", "ord"]
_PRIOR_L = np.array([step_prior(s)[0] for s in STEP_IDS])      # the product table: M2 adds the company's correction to it
_PRIOR_D = np.array([step_prior(s)[1] for s in STEP_IDS])
_lock = threading.Lock()


def _jround(x):
    import math
    return math.floor(x + 0.5)


class Scorer:
    def __init__(self, root=settings.ARTIFACTS):
        self.root = root
        load = lambda cls, f: (lambda m: (m.load_model(str(root / f)), m)[1])(cls())
        self.pd = load(CatBoostClassifier, "pd.cbm")
        self.approval = load(CatBoostClassifier, "approval.cbm")
        self.step = load(CatBoostClassifier, "step.cbm")
        self.dur = {q: load(CatBoostRegressor, f"dur_q{q}.cbm") for q in (10, 50, 90)}
        self.ens = [load(CatBoostClassifier, f"pd_ens_{k}.cbm") for k in range(5) if (root / f"pd_ens_{k}.cbm").exists()]
        self.cal = joblib.load(root / "calibrators.joblib")
        self.metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        self.version = self.metrics.get("model_version", "unknown")

    def _shap(self, model, X, top=6):
        sv = model.get_feature_importance(Pool(X, cat_features=CAT_FEATURES), type="ShapValues")[0]
        rows = [(f, float(sv[i]), X.iloc[0][f]) for i, f in enumerate(APP_FEATURES)]
        rows.sort(key=lambda r: -abs(r[1]))
        return [{"feature": f, "name": RU.get(f, f), "value": _fmt(f, v), "contribution": round(c, 4)} for f, c, v in rows[:top]]

    def score(self, company: dict, goal: dict) -> dict:
        with _lock:   # CatBoost models are thread-safe for predict, the calibrators are tiny; the lock keeps SHAP calls ordered
            X = pd.DataFrame([app_row(company, goal)])[APP_FEATURES]
            pd_raw = self.pd.predict_proba(Pool(X, cat_features=CAT_FEATURES))[:, 1]
            pd_ = float(self.cal["pd"](pd_raw)[0])
            appr = float(self.cal["approval"](self.approval.predict_proba(Pool(X, cat_features=CAT_FEATURES))[:, 1])[0])
            X0 = X.copy(); X0["tenure_months"] = 0
            appr0 = float(self.cal["approval"](self.approval.predict_proba(Pool(X0, cat_features=CAT_FEATURES))[:, 1])[0])
            spread = float(np.std([self.cal["pd"](m.predict_proba(Pool(X, cat_features=CAT_FEATURES))[:, 1])[0] for m in self.ens])) if self.ens else 0.0
            S = pd.DataFrame([step_row(company, s) for s in STEP_IDS])[STEP_FEATURES]
            P = Pool(S, cat_features=STEP_CAT)
            raw = self.step.predict(P, prediction_type="RawFormulaVal") + _PRIOR_L
            ps = self.cal["step"](1 / (1 + np.exp(-raw)))
            q = {k: m.predict(P) for k, m in self.dur.items()}
            Q = float(self.cal.get("cqr_q", 0.0))
            steps = {}
            for i, s in enumerate(STEP_IDS):
                dd = lambda v: float(np.exp(v + _PRIOR_D[i]))
                med = max(1, _jround(dd(q[50][i])))
                steps[s] = {"p": round(float(min(0.99, max(0.05, ps[i]))), 4), "days": med,
                            "q10": max(1, _jround(dd(q[10][i] - Q))), "q90": max(med, _jround(dd(q[90][i] + Q)))}
            return {"pd": round(pd_, 5), "pd_band": band(pd_), "pd_spread": round(spread, 5),
                    "approval": round(min(0.95, max(0.05, appr)), 4), "approval_no_tenure": round(min(0.95, max(0.05, appr0)), 4),
                    "steps": steps, "shap_pd": self._shap(self.pd, X), "shap_approval": self._shap(self.approval, X),
                    "model_version": self.version}


def band(p: float) -> str:
    return "A" if p < 0.02 else "B" if p < 0.05 else "C" if p < 0.12 else "D" if p < 0.25 else "E"


def _fmt(f, v):
    if f in ("revenue_month", "amount"):
        return f"{v / 1e6:.1f} млн ₽".replace(".", ",")
    if f in ("revenue_cv", "debt_load", "receivables_share", "amount_to_rev", "revenue_trend"):
        return f"{v * 100:.0f}%"
    if f in ("is_client", "tax_debt", "mass_address", "has_real_estate", "collateral", "guarantor"):
        return "да" if int(v) else "нет"
    if f in ("age_months", "tenure_months", "term_months"):
        return f"{int(v)} мес."
    return str(v) if not isinstance(v, float) else f"{v:g}"


@lru_cache(maxsize=1)
def scorer() -> Scorer:
    return Scorer()
