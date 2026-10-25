"""Training pipeline: PD (M0), direct approval (M1), step success (M2) and step duration with conformal intervals (M2-time).

Every probability that reaches the screen goes through a calibration chosen on the validation period by the Brier score
(raw / Platt / isotonic) — isotonic is never forced. The split is temporal 60/20/20 by application date.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .features import APP_FEATURES, CAT_FEATURES, PD_MONOTONE, STEP_CAT, STEP_FEATURES, step_prior


# ---------------------------------------------------------------- metrics
def ks_stat(y, p) -> float:
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / max(1, y.sum())
    cum_good = np.cumsum(1 - y) / max(1, (1 - y).sum())
    return float(np.max(np.abs(cum_bad - cum_good)))


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of a score between the training period and a later one (< 0.1 — stable)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def classif_metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"roc_auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(ks_stat(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4), "brier": round(brier_score_loss(y, p), 5),
            "logloss": round(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), 5), "ece": round(ece(y, p), 5),
            "base_rate": round(float(np.mean(y)), 4)}


# ---------------------------------------------------------------- calibration
@dataclass
class Calibrator:
    kind: str = "raw"
    model: object = None

    def __call__(self, p):
        p = np.asarray(p, dtype=float)
        if self.kind == "platt":
            z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, None)).reshape(-1, 1)
            return self.model.predict_proba(z)[:, 1]
        if self.kind == "isotonic":
            return self.model.predict(p)
        return p


def choose_calibration(y_val, p_val) -> tuple[Calibrator, dict]:
    """Fit Platt and isotonic on half of the validation period, compare all three on the other half by Brier."""
    n = len(y_val); h = n // 2
    y1, p1, y2, p2 = np.asarray(y_val[:h]), p_val[:h], np.asarray(y_val[h:]), p_val[h:]
    z1 = np.log(np.clip(p1, 1e-6, 1 - 1e-6) / np.clip(1 - p1, 1e-6, None)).reshape(-1, 1)
    cands = {"raw": Calibrator("raw"), "platt": Calibrator("platt", LogisticRegression(C=1e6).fit(z1, y1)),
             "isotonic": Calibrator("isotonic", IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p1, y1))}
    scores = {k: round(brier_score_loss(y2, c(p2)), 6) for k, c in cands.items()}
    best = min(scores, key=scores.get)
    # refit the chosen one on the whole validation period
    if best == "platt":
        z = np.log(np.clip(p_val, 1e-6, 1 - 1e-6) / np.clip(1 - p_val, 1e-6, None)).reshape(-1, 1)
        cands[best] = Calibrator("platt", LogisticRegression(C=1e6).fit(z, y_val))
    elif best == "isotonic":
        cands[best] = Calibrator("isotonic", IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p_val, y_val))
    return cands[best], {"brier_on_holdout_half": scores, "chosen": best, "rule": "min Brier on the second half of the validation period"}


# ---------------------------------------------------------------- models
def _task(device: str) -> dict:
    return {"task_type": "GPU", "devices": "0"} if device == "gpu" else {"task_type": "CPU", "thread_count": -1}


def fit_classifier(Xtr, ytr, Xva, yva, cat, params=None, monotone=None, device="cpu", seed=7) -> CatBoostClassifier:
    p = {"iterations": 1500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0, "loss_function": "Logloss",
         "eval_metric": "Logloss", "od_type": "Iter", "od_wait": 80, "random_seed": seed, "verbose": False}
    p.update(params or {})
    if monotone:   # monotone constraints are a CPU feature in CatBoost — the PD model always trains on CPU
        p["monotone_constraints"] = [monotone.get(f, 0) for f in Xtr.columns]
        device = "cpu"
    try:
        m = CatBoostClassifier(**p, **_task(device))
        m.fit(Pool(Xtr, ytr, cat_features=cat), eval_set=Pool(Xva, yva, cat_features=cat), use_best_model=True)
    except Exception:          # no CUDA build / unsupported card — fall back to CPU, the result is the same model family
        m = CatBoostClassifier(**p, **_task("cpu"))
        m.fit(Pool(Xtr, ytr, cat_features=cat), eval_set=Pool(Xva, yva, cat_features=cat), use_best_model=True)
    return m


def tune_pd(Xtr, ytr, Xva, yva, trials: int, device: str) -> tuple[dict, dict]:
    """Small Optuna search for the PD model; the report keeps the default next to the tuned one."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(t):
        params = {"depth": t.suggest_int("depth", 4, 8), "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                  "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 12.0, log=True),
                  "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 1, 64), "iterations": 1200}
        m = fit_classifier(Xtr, ytr, Xva, yva, CAT_FEATURES, params, PD_MONOTONE, device)
        return log_loss(yva, m.predict_proba(Pool(Xva, cat_features=CAT_FEATURES))[:, 1])

    base = fit_classifier(Xtr, ytr, Xva, yva, CAT_FEATURES, None, PD_MONOTONE, device)
    base_ll = log_loss(yva, base.predict_proba(Pool(Xva, cat_features=CAT_FEATURES))[:, 1])
    if trials <= 0:
        return {}, {"trials": 0, "default_logloss": round(base_ll, 5)}
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=7))
    study.optimize(objective, n_trials=trials)
    best = study.best_params | {"iterations": 1200}
    gain = base_ll - study.best_value
    use = best if gain > 1e-4 else {}
    return use, {"trials": trials, "default_logloss": round(base_ll, 5), "tuned_logloss": round(study.best_value, 5),
                 "gain": round(gain, 5), "used": "tuned" if use else "default (gain within noise)", "best_params": study.best_params}


def temporal_split(df: pd.DataFrame, col: str = "application_date"):
    df = df.sort_values(col).reset_index(drop=True)
    n = len(df); a, b = int(0.6 * n), int(0.8 * n)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


@dataclass
class Trained:
    models: dict = field(default_factory=dict)
    calib: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)


def train_all(apps: pd.DataFrame, steps: pd.DataFrame, out: Path, trials: int = 20, device: str = "cpu", ensemble: int = 5) -> dict:
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True)
    tr, va, te = temporal_split(apps)
    X = lambda d: d[APP_FEATURES]
    report = {"data": {"applications": len(apps), "train": len(tr), "valid": len(va), "test": len(te),
                       "period": [str(apps.application_date.min().date()), str(apps.application_date.max().date())],
                       "default_rate": round(float(apps.default_12m.mean()), 4), "approval_rate": round(float(apps.approved.mean()), 4)},
              "device": device}

    # ---- M0: PD with monotone constraints, small Optuna search, calibration by Brier
    params, report["optuna_pd"] = tune_pd(X(tr), tr.default_12m, X(va), va.default_12m, trials, device)
    pd_m = fit_classifier(X(tr), tr.default_12m, X(va), va.default_12m, CAT_FEATURES, params, PD_MONOTONE, device)
    p_va = pd_m.predict_proba(Pool(X(va), cat_features=CAT_FEATURES))[:, 1]
    p_te_raw = pd_m.predict_proba(Pool(X(te), cat_features=CAT_FEATURES))[:, 1]
    pd_cal, report["calibration_pd"] = choose_calibration(va.default_12m.to_numpy(), p_va)
    p_te = pd_cal(p_te_raw)
    p_tr = pd_cal(pd_m.predict_proba(Pool(X(tr), cat_features=CAT_FEATURES))[:, 1])
    report["M0_pd"] = {"test_raw": classif_metrics(te.default_12m, p_te_raw), "test_calibrated": classif_metrics(te.default_12m, p_te),
                       "psi_train_vs_test": round(psi(p_tr, p_te), 4),
                       # the ceiling: the hidden true PD of the synthetic world, scored the same way (no model can beat it)
                       "oracle_true_pd": classif_metrics(te.default_12m, te.pd_true) if "pd_true" in te else None,
                       "monotone": PD_MONOTONE, "params": params or "default"}
    imp = pd_m.get_feature_importance(type="PredictionValuesChange")
    report["M0_pd"]["top_features"] = [[f, round(float(v), 2)] for f, v in sorted(zip(APP_FEATURES, imp), key=lambda x: -x[1])[:8]]

    # ---- robustness ensemble (ROAR-style): 5 bootstrap PD models — the red path must hold on all of them
    ens = []
    rng = np.random.default_rng(11)
    for k in range(ensemble):
        idx = rng.integers(0, len(tr), len(tr))
        m = fit_classifier(X(tr).iloc[idx], tr.default_12m.iloc[idx], X(va), va.default_12m, CAT_FEATURES,
                           {"iterations": 600}, PD_MONOTONE, device, seed=100 + k)
        m.save_model(str(out / f"pd_ens_{k}.cbm")); ens.append(m)
    spread = np.std([pd_cal(m.predict_proba(Pool(X(te), cat_features=CAT_FEATURES))[:, 1]) for m in ens], axis=0)
    report["robustness"] = {"ensemble": ensemble, "pd_std_mean": round(float(spread.mean()), 5), "pd_std_p95": round(float(np.quantile(spread, 0.95)), 5)}

    # ---- M1: approval of a direct application (the bank's policy, not 1 - PD)
    ap_m = fit_classifier(X(tr), tr.approved, X(va), va.approved, CAT_FEATURES, None, None, device)
    a_va = ap_m.predict_proba(Pool(X(va), cat_features=CAT_FEATURES))[:, 1]
    ap_cal, report["calibration_approval"] = choose_calibration(va.approved.to_numpy(), a_va)
    a_te = ap_cal(ap_m.predict_proba(Pool(X(te), cat_features=CAT_FEATURES))[:, 1])
    report["M1_approval"] = {"test_calibrated": classif_metrics(te.approved, a_te),
                             "oracle_true_policy": classif_metrics(te.approved, te.approve_true) if "approve_true" in te else None}

    # ---- M2: step success and step duration, both as a correction to the product table (prior offset)
    s = steps.sample(frac=1.0, random_state=3).reset_index(drop=True)
    n = len(s); s_tr, s_va, s_te = s.iloc[: int(0.6 * n)], s.iloc[int(0.6 * n): int(0.8 * n)], s.iloc[int(0.8 * n):]
    S = lambda d: d[STEP_FEATURES]
    prior = lambda d: np.array([step_prior(x)[0] for x in d.step]); lprior = lambda d: np.array([step_prior(x)[1] for x in d.step])
    sig = lambda z: 1 / (1 + np.exp(-z))
    sp = {"iterations": 900, "learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 6.0, "one_hot_max_size": 16, "loss_function": "Logloss",
          "eval_metric": "Logloss", "od_type": "Iter", "od_wait": 80, "random_seed": 7, "verbose": False}

    def fit_step(dev):
        m = CatBoostClassifier(**sp, **_task(dev))
        m.fit(Pool(S(s_tr), s_tr.success, cat_features=STEP_CAT, baseline=prior(s_tr)),
              eval_set=Pool(S(s_va), s_va.success, cat_features=STEP_CAT, baseline=prior(s_va)), use_best_model=True)
        return m
    try:
        st_m = fit_step(device)
    except Exception:
        st_m = fit_step("cpu")
    step_p = lambda d: sig(st_m.predict(Pool(S(d), cat_features=STEP_CAT), prediction_type="RawFormulaVal") + prior(d))
    q_va = step_p(s_va)
    st_cal, report["calibration_step"] = choose_calibration(s_va.success.to_numpy(), q_va)
    q_te = st_cal(step_p(s_te))
    report["M2_step_success"] = {"test_calibrated": classif_metrics(s_te.success, q_te),
                                 "product_table_only": classif_metrics(s_te.success, sig(prior(s_te))),
                                 "design": "logit p = logit(product table) + CatBoost correction by company (baseline offset); step one-hot"}

    # durations: quantiles of log(days / table days), then split-conformal correction in the same log space (CQR)
    y = lambda d: np.log(d.days.to_numpy()) - lprior(d)
    qm = {}
    for a in (0.1, 0.5, 0.9):
        r = CatBoostRegressor(iterations=700, learning_rate=0.06, depth=5, loss_function=f"Quantile:alpha={a}", random_seed=7,
                              one_hot_max_size=16, verbose=False, **_task("cpu"))
        r.fit(Pool(S(s_tr), y(s_tr), cat_features=STEP_CAT), eval_set=Pool(S(s_va), y(s_va), cat_features=STEP_CAT), use_best_model=True)
        qm[a] = r
    pred = lambda d, a: qm[a].predict(Pool(S(d), cat_features=STEP_CAT))
    lo, hi = pred(s_va, 0.1), pred(s_va, 0.9)
    E = np.maximum(lo - y(s_va), y(s_va) - hi)
    alpha = 0.2; Q = float(np.quantile(E, min(1.0, (1 - alpha) * (1 + 1 / len(E)))))
    lp = lprior(s_te); d_te = s_te.days.to_numpy(); y_te = y(s_te); eps = 1e-4   # whole days; CatBoost quantile leaves sit within delta=1e-6 of a target value
    lo_t, hi_t, med_t = pred(s_te, 0.1), pred(s_te, 0.9), pred(s_te, 0.5)
    cov_raw = float(np.mean((y_te >= lo_t - eps) & (y_te <= hi_t + eps)))
    cov_cqr = float(np.mean((y_te >= lo_t - Q - eps) & (y_te <= hi_t + Q + eps)))
    report["M2_duration"] = {"target_coverage": 0.8, "coverage_q10_q90_raw": round(cov_raw, 4), "coverage_after_cqr": round(cov_cqr, 4),
                             "cqr_correction_log": round(Q, 6), "space": "log(days / table days)",
                             "mae_median_days": round(float(np.mean(np.abs(np.exp(med_t + lp) - d_te))), 3),
                             "mae_table_days": round(float(np.mean(np.abs(np.exp(lp) - d_te))), 3)}

    # ---- save
    pd_m.save_model(str(out / "pd.cbm")); ap_m.save_model(str(out / "approval.cbm")); st_m.save_model(str(out / "step.cbm"))
    for a, r in qm.items():
        r.save_model(str(out / f"dur_q{int(a * 100)}.cbm"))
    joblib.dump({"pd": pd_cal, "approval": ap_cal, "step": st_cal, "cqr_q": Q, "dur_space": "log_ratio", "step_space": "prior_offset"}, out / "calibrators.joblib")
    report["train_seconds"] = round(time.time() - t0, 1)
    report["model_version"] = time.strftime("rp-%Y%m%d-%H%M")
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
