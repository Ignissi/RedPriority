"""M3 — the effect of a transfer step: how much a step of this kind and size grows the revenue of this business, and when.

Synthetic world: step outcomes with a hidden rule (the kind of step × the industry × the size of the step relative to the
revenue, with diminishing returns, volatility and age of the business). The model learns the company's correction on top of
the prior B·s^0.7/(1+s^0.7) (the same design as M2), three quantiles plus a split-conformal correction give an 80% interval.

python -m app.ml.effects [--n 60000] [--out artifacts]"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from . import world
from .features import EFF_B, EFF_CAT, EFF_D, EFF_FEATURES, OKVED, OPS_X, REV_BANDS, eff_prior, rev_band

ROOT = Path(__file__).resolve().parents[2]

# the hidden rule — the model never sees it
FIT = {  # log-multiplier of the uplift by kind of step × industry
    "manufacturing": {"bottleneck": 0.15, "used": 0.10, "part": 0.0, "rent": -0.05, "demand": -0.15},
    "cafe": {"rent": 0.10, "demand": 0.15, "bottleneck": 0.05, "used": 0.0, "part": -0.05},
    "retail": {"part": 0.10, "demand": 0.10, "rent": 0.0, "used": -0.15, "bottleneck": -0.05},
    "services": {"demand": 0.15, "rent": 0.10, "part": 0.0, "used": -0.10, "bottleneck": 0.0},
    "construction": {"used": 0.15, "rent": 0.15, "part": 0.0, "bottleneck": -0.05, "demand": -0.15},
    "transport": {"used": 0.20, "rent": 0.10, "bottleneck": 0.0, "part": -0.05, "demand": -0.15},
}
LAG = {"manufacturing": 0.10, "cafe": -0.10, "retail": -0.05, "services": -0.05, "construction": 0.20, "transport": 0.05}


def step_effects(comp: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    c = comp.iloc[rng.integers(0, len(comp), n)].reset_index(drop=True)
    op = rng.choice(OPS_X, n)
    s = np.exp(rng.uniform(math.log(0.03), math.log(3.5), n))
    fit = np.array([FIT[o][k] for o, k in zip(c["okved"], op)])
    ten = np.minimum(c["tenure_months"], 36) * c["is_client"]
    log_up = (np.log([EFF_B[o] for o in op]) + 0.65 * np.log(s) - np.log(1 + s ** 0.6) + fit + 0.8 * (c["revenue_trend"] - 0.03)
              - 0.6 * (c["revenue_cv"] - 0.2) + 0.08 * (c["age_months"] < 24) + 0.002 * ten + rng.normal(0, 0.30, n))
    log_d = (np.log([EFF_D[o] for o in op]) + np.log(1 + 0.6 * np.minimum(s, 2)) + c["okved"].map(LAG).to_numpy()
             + 0.15 * (1 - c["is_client"]) + rng.normal(0, 0.30, n))
    return c.assign(op=op, s=s, log_s=np.log(s), uplift=np.clip(np.exp(log_up), 0.002, 1.5), days=np.maximum(1, np.round(np.exp(log_d))))


def peers(comp: pd.DataFrame) -> dict:
    """How many businesses of each industry and revenue band the portfolio holds — the «N похожих бизнесов» on the screen."""
    out = {o: [0] * (len(REV_BANDS) - 1) for o in OKVED}
    for o, r in zip(comp["okved"], comp["revenue_month"]):
        out[o][rev_band(r)] += 1
    return {"bands": [b if b != float("inf") else None for b in REV_BANDS], "counts": out}


def train(n: int, out: Path, seed: int = 2027) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    comp = world.companies(10000, np.random.default_rng(2026))     # the same portfolio the other models were trained on
    d = step_effects(comp, n, rng).sample(frac=1.0, random_state=5).reset_index(drop=True)
    k = len(d); tr, va, te = d.iloc[: int(0.6 * k)], d.iloc[int(0.6 * k): int(0.8 * k)], d.iloc[int(0.8 * k):]
    pr = lambda x: np.array([eff_prior(o, s) for o, s in zip(x.op, x.s)])
    X = lambda x: x[EFF_FEATURES]
    rep = {"data": {"step_outcomes": k, "train": len(tr), "valid": len(va), "test": len(te)}}
    models = {}
    for target, col, j in (("uplift", "uplift", 0), ("days", "days", 1)):
        y = lambda x: np.log(x[col].to_numpy()) - pr(x)[:, j]
        qs = (0.1, 0.5, 0.9) if target == "uplift" else (0.5,)
        for a in qs:
            m = CatBoostRegressor(iterations=700, learning_rate=0.06, depth=5, loss_function=f"Quantile:alpha={a}", random_seed=7,
                                  one_hot_max_size=16, verbose=False, thread_count=-1)
            m.fit(Pool(X(tr), y(tr), cat_features=EFF_CAT), eval_set=Pool(X(va), y(va), cat_features=EFF_CAT), use_best_model=True)
            models[(target, a)] = m
    P = lambda t, a, x: models[(t, a)].predict(Pool(X(x), cat_features=EFF_CAT))
    # split-conformal correction of the uplift interval (log space)
    yv = np.log(va.uplift.to_numpy()) - pr(va)[:, 0]
    E = np.maximum(P("uplift", 0.1, va) - yv, yv - P("uplift", 0.9, va))
    Q = float(np.quantile(E, min(1.0, 0.8 * (1 + 1 / len(E)))))
    pt = pr(te); yt = np.log(te.uplift.to_numpy()) - pt[:, 0]; eps = 1e-4
    up_true = te.uplift.to_numpy(); up_m = np.exp(P("uplift", 0.5, te) + pt[:, 0]); up_p = np.exp(pt[:, 0])
    d_true = te.days.to_numpy(); d_m = np.exp(P("days", 0.5, te) + pt[:, 1]); d_p = np.exp(pt[:, 1])
    rep["M3_uplift"] = {"mape_model": round(float(np.median(np.abs(up_m - up_true) / up_true)), 4),
                        "mape_prior_only": round(float(np.median(np.abs(up_p - up_true) / up_true)), 4),
                        "coverage_q10_q90_raw": round(float(np.mean((yt >= P("uplift", 0.1, te) - eps) & (yt <= P("uplift", 0.9, te) + eps))), 4),
                        "coverage_after_cqr": round(float(np.mean((yt >= P("uplift", 0.1, te) - Q - eps) & (yt <= P("uplift", 0.9, te) + Q + eps))), 4),
                        "cqr_correction_log": round(Q, 5), "target_coverage": 0.8,
                        "design": "log uplift = log(B·s^0.7/(1+s^0.7)) + CatBoost correction by company; quantiles + split-conformal (CQR)"}
    rep["M3_days"] = {"mae_model": round(float(np.mean(np.abs(d_m - d_true))), 3), "mae_prior_only": round(float(np.mean(np.abs(d_p - d_true))), 3)}
    for (t, a), m in models.items():
        m.save_model(str(out / f"eff_{t}_q{int(a * 100)}.cbm"))
    (out / "peers.json").write_text(json.dumps(peers(comp), ensure_ascii=False), encoding="utf-8")
    rep["cqr_q"] = Q; rep["train_seconds"] = round(time.time() - t0, 1); rep["version"] = time.strftime("m3-%Y%m%d-%H%M")
    (out / "effects.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", default=str(ROOT / "artifacts"))
    a = ap.parse_args()
    print(json.dumps(train(a.n, Path(a.out)), ensure_ascii=False, indent=1))
