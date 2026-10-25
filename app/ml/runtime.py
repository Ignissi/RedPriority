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
from .features import (APP_FEATURES, APPR_PRODUCTS, APPR_TERMS, CAT_FEATURES, EFF_CAT, EFF_FEATURES, OKVED, OPS_X, PURPOSES, REV_BANDS, RU,
                       S_GRID, STEP_CAT, STEP_FEATURES, app_row, appr_x, eff_prior, eff_row, rev_band, step_prior, step_row)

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
        self.eff = {(t, q): load(CatBoostRegressor, f"eff_{t}_q{q}.cbm") for t, q in (("uplift", 10), ("uplift", 50), ("uplift", 90), ("days", 50))}
        self.eff_meta = json.loads((root / "effects.json").read_text(encoding="utf-8"))
        self.peers = json.loads((root / "peers.json").read_text(encoding="utf-8"))
        self.metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        self.version = self.metrics.get("model_version", "unknown")

    # ---------------- M1 distilled into a formula both engines evaluate
    def approval_formula(self, company: dict) -> dict:
        """For every purpose: least-squares fit of logit(M1) over a grid of requests (product × amount/revenue × client ×
        tenure × collateral × guarantor × term). Returns the coefficients and how close the formula stays to M1."""
        ratios = [0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.22, 0.32, 0.45, 0.65, 0.9, 1.3, 2.0, 3.0]
        clients = [(0, 0)] + [(1, t) for t in (0, 6, 12, 24, 36)]
        out, fidelity = {}, {}
        with _lock:
            for purpose in PURPOSES:
                rows, xs = [], []
                for prod in APPR_PRODUCTS:
                    for r in ratios:
                        for cl, ten in clients:
                            for col in (0, 1):
                                for gr in (0, 1):
                                    for term in (12, 36, 60):
                                        c = dict(company, is_client=bool(cl), tenure_months=ten)
                                        amount = r * 12 * float(company["revenue_month"])
                                        rows.append(app_row(c, {"type": purpose, "amount": amount}, prod, term, col, gr))
                                        xs.append(appr_x(prod, r, cl, ten, col, gr, term))
                X = pd.DataFrame(rows)[APP_FEATURES]
                p = np.clip(self.cal["approval"](self.approval.predict_proba(Pool(X, cat_features=CAT_FEATURES))[:, 1]), 0.005, 0.995)
                A = np.array(xs, dtype=float); y = np.log(p / (1 - p)); w = np.sqrt(p * (1 - p)) + 0.05
                beta, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
                q = 1 / (1 + np.exp(-(A @ beta)))
                out[purpose] = {k: round(float(v), 5) for k, v in zip(APPR_TERMS, beta)}
                fidelity[purpose] = {"mae": round(float(np.mean(np.abs(q - p))), 4), "p90": round(float(np.quantile(np.abs(q - p), 0.9)), 4)}
        return {"coef": out, "fidelity": fidelity}

    # ---------------- M3 as curves over the size of the step, per kind of step
    def effects(self, company: dict) -> dict:
        rows = [eff_row(company, op, s) for op in OPS_X for s in S_GRID]
        with _lock:
            P = Pool(pd.DataFrame(rows)[EFF_FEATURES], cat_features=EFF_CAT)
            pred = {k: m.predict(P) for k, m in self.eff.items()}
        Q = float(self.eff_meta.get("cqr_q", 0.0)); n = len(S_GRID); ops = {}
        for i, op in enumerate(OPS_X):
            sl = slice(i * n, (i + 1) * n); pri = np.array([eff_prior(op, s) for s in S_GRID])
            ops[op] = {"up": [round(float(v), 4) for v in np.exp(pred[("uplift", 50)][sl] + pri[:, 0])],
                       "lo": [round(float(v), 4) for v in np.exp(pred[("uplift", 10)][sl] - Q + pri[:, 0])],
                       "hi": [round(float(v), 4) for v in np.exp(pred[("uplift", 90)][sl] + Q + pri[:, 0])],
                       "days": [max(1, _jround(float(v))) for v in np.exp(pred[("days", 50)][sl] + pri[:, 1])]}
        b = rev_band(float(company["revenue_month"]))
        lo, hi = REV_BANDS[b], REV_BANDS[b + 1]
        cnt = self.peers["counts"][company["okved"]]
        return {"grid": S_GRID, "ops": ops, "peers": {"n": int(cnt[b]), "n_all": int(sum(cnt)), "okved": company["okved"],
                                                      "band": [lo, None if hi == float("inf") else hi]}, "version": self.eff_meta.get("version")}

    # ---------------- everything RedEngine needs about one company, in one object both engines read
    def bundle(self, company: dict) -> dict:
        """M2 steps + M1 as a formula + M3 curves and peers. The browser bakes it for the demo businesses and fetches it for
        any other INN; the server's RedEngine reads the same object — so both engines compute on the same numbers."""
        f = self.approval_formula(company)
        return {"steps": self.steps(company), "appr": f["coef"], "fidelity": f["fidelity"], "eff": self.effects(company), "pd": self.pd_grid(company),
                "version": self.version}

    PD_RATIOS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.6, 2.5, 4.0]   # the sum relative to the annual revenue

    def pd_grid(self, company: dict) -> dict:
        """M0 for this company on a grid of sums, per purpose — the bank's card reads the PD of any sum from it."""
        rev = float(company["revenue_month"])
        rows = [app_row(company, {"type": t, "amount": r * 12 * rev}) for t in PURPOSES for r in self.PD_RATIOS]
        with _lock:
            p = self.cal["pd"](self.pd.predict_proba(Pool(pd.DataFrame(rows)[APP_FEATURES], cat_features=CAT_FEATURES))[:, 1])
        n = len(self.PD_RATIOS)
        return {"ratios": self.PD_RATIOS, "by_type": {t: [round(float(v), 5) for v in p[i * n:(i + 1) * n]] for i, t in enumerate(PURPOSES)}}

    def steps(self, company: dict) -> dict:
        with _lock:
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
        return steps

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
            shap_pd, shap_ap = self._shap(self.pd, X), self._shap(self.approval, X)
        return {"pd": round(pd_, 5), "pd_band": band(pd_), "pd_spread": round(spread, 5),
                "approval": round(min(0.95, max(0.05, appr)), 4), "approval_no_tenure": round(min(0.95, max(0.05, appr0)), 4),
                "steps": self.steps(company), "shap_pd": shap_pd, "shap_approval": shap_ap, "model_version": self.version}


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
