"""Synthetic world of small businesses and their credit applications.

Every target has its own hidden rule the models never see:
  default_12m  — the true credit risk (PD), with non-linearities and an interaction;
  approved     — the bank's policy on a direct application (capacity, risk, hard rules) — NOT 1 - default;
  step success / step duration — what happens on each action of a route (M2).
Applications span 2023-01 … 2026-09 with a slow drift, so the temporal split and the PSI are meaningful.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import OKVED, PURPOSES, PRODUCTS, STEPS, STEP_BASE

IND_RISK = {"manufacturing": 0.0, "cafe": 0.25, "retail": 0.1, "services": -0.05, "construction": 0.35, "transport": 0.15}
REV_MU = {"manufacturing": 14.6, "cafe": 13.6, "retail": 14.1, "services": 13.9, "construction": 14.7, "transport": 14.3}


def companies(n: int, rng: np.random.Generator) -> pd.DataFrame:
    ok = rng.choice(OKVED, n, p=[0.18, 0.16, 0.24, 0.2, 0.1, 0.12])
    client = rng.random(n) < 0.62
    df = pd.DataFrame({
        "company_id": np.arange(n),
        "okved": ok,
        "legal_form": np.where(rng.random(n) < 0.58, "ООО", "ИП"),
        "age_months": np.clip(rng.gamma(2.2, 18, n), 3, 240).round(),
        "is_client": client.astype(int),
        "tenure_months": np.where(client, np.clip(rng.gamma(1.6, 10, n), 1, 84).round(), 0),
        "employees": np.clip(rng.lognormal(2.0, 0.8, n), 1, 120).round(),
        "revenue_month": np.exp(np.array([REV_MU[o] for o in ok]) + rng.normal(0, 0.55, n)).round(-3),
        "revenue_cv": np.clip(rng.gamma(3, 0.07, n), 0.03, 0.9),
        "revenue_trend": np.clip(rng.normal(0.03, 0.09, n), -0.3, 0.35),
        "debt_load": np.clip(rng.gamma(1.8, 0.13, n), 0, 1.2),
        "bki_score": np.clip(rng.normal(655, 70, n), 350, 850).round(),
        "tax_debt": (rng.random(n) < 0.06).astype(int),
        "mass_address": (rng.random(n) < 0.04).astype(int),
        "has_real_estate": (rng.random(n) < 0.33).astype(int),
        "receivables_share": np.clip(rng.beta(2, 5, n), 0, 0.9),
    })
    df["tenure_months"] = np.minimum(df["tenure_months"], df["age_months"])
    # overdues follow the bureau score
    lam = np.exp(-0.012 * (df["bki_score"] - 650) - 1.4)
    df["overdue_90d"] = np.minimum(rng.poisson(lam), 6)
    return df


def applications(comp: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    c = comp.iloc[rng.integers(0, len(comp), n)].reset_index(drop=True)
    days = rng.integers(0, (pd.Timestamp("2026-09-30") - pd.Timestamp("2023-01-01")).days, n)
    date = pd.Timestamp("2023-01-01") + pd.to_timedelta(days, unit="D")
    drift = days / days.max()                                   # later applications: more revenue, slightly worse bureau
    purpose = rng.choice(PURPOSES, n, p=[0.3, 0.28, 0.17, 0.1, 0.15])
    product = np.where(purpose == "equipment", rng.choice(["credit", "lease"], n, p=[0.5, 0.5]),
              np.where(purpose == "tender", rng.choice(["guarantee", "credit"], n, p=[0.7, 0.3]),
              np.where(purpose == "gap", rng.choice(["overdraft", "credit"], n, p=[0.6, 0.4]),
              np.where(purpose == "working", rng.choice(["line", "credit"], n, p=[0.45, 0.55]), "credit"))))
    rev = c["revenue_month"].to_numpy() * (1 + 0.12 * drift)
    amt = np.clip(rev * np.exp(rng.normal(0.6, 0.8, n)), 1e5, 6e7).round(-5)
    df = c.assign(application_date=date.values, revenue_month=rev.round(-3), bki_score=(c["bki_score"] - 12 * drift).round(),
                  purpose=purpose, product=product, amount=amt,
                  term_months=rng.choice([12, 24, 36, 48, 60], n, p=[0.15, 0.25, 0.35, 0.15, 0.1]),
                  collateral=((rng.random(n) < 0.25) & (c["has_real_estate"] == 1)).astype(int),
                  guarantor=(rng.random(n) < 0.3).astype(int))
    df["amount_to_rev"] = df["amount"] / (12 * df["revenue_month"])
    df["pd_true"], df["approve_true"] = _rules(df)
    df["default_12m"] = (rng.random(n) < df["pd_true"]).astype(int)
    df["approved"] = (rng.random(n) < df["approve_true"]).astype(int)
    return df.sort_values("application_date").reset_index(drop=True)


def _rules(d: pd.DataFrame):
    ten = np.minimum(d["tenure_months"], 36) * d["is_client"]
    z = (-3.55 + 1.4 * (d["debt_load"] - 0.25) + 0.55 * d["overdue_90d"] - 0.006 * (d["bki_score"] - 650)
         + 1.2 * (d["revenue_cv"] - 0.2) - 0.35 * np.log(d["age_months"] / 24) - 0.012 * ten
         + 0.9 * np.minimum(d["amount_to_rev"], 2) + d["okved"].map(IND_RISK) - 0.45 * d["collateral"] - 0.25 * d["guarantor"]
         + 0.8 * d["tax_debt"] + 0.5 * d["mass_address"] - 1.0 * d["revenue_trend"]
         + 2.7 * np.maximum(0, d["revenue_cv"] - 0.35) * d["debt_load"]
         + d["product"].map({"lease": -0.2, "guarantee": -0.3, "overdraft": 0.1, "credit": 0.0, "line": 0.05}))
    pd_true = 1 / (1 + np.exp(-z))
    capk = np.where(d["is_client"] == 1, 2.6 * (1 + np.minimum(0.15, 0.011 * d["tenure_months"])), 1.5)
    cap_ratio = d["amount"] / (capk * d["revenue_month"]) / d["product"].map({"lease": 1.5, "guarantee": 2.0, "overdraft": 1, "credit": 1, "line": 1})
    a = (0.35 - 0.55 * (z + 3.0) - 2.2 * np.maximum(0, cap_ratio - 0.55) - 3.0 * np.maximum(0, cap_ratio - 1.0)
         + 0.3 * d["is_client"] + 0.004 * ten + 0.3 * d["collateral"] + 0.2 * d["guarantor"]
         + d["product"].map({"lease": 0.45, "guarantee": 0.5, "overdraft": 0.3, "credit": 0.0, "line": 0.1}))
    p = 1 / (1 + np.exp(-a))
    p = np.where(d["age_months"] < 6, 0.0, p)                  # hard policy rules
    p = p * np.where(d["tax_debt"] == 1, 0.3, 1) * np.where(d["overdue_90d"] >= 3, 0.2, 1)
    return pd_true, p


def step_attempts(comp: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    c = comp.iloc[rng.integers(0, len(comp), n)].reset_index(drop=True)
    step = rng.choice(STEPS, n)
    base_p = np.array([STEP_BASE[s][0] for s in step]); base_d = np.array([STEP_BASE[s][1] for s in step])
    ten = np.minimum(c["tenure_months"], 36) * c["is_client"]
    z = (np.log(base_p / (1 - base_p)) + 0.012 * ten - 0.25 * c["overdue_90d"] + 0.003 * (c["bki_score"] - 655)
         - 0.6 * (c["revenue_cv"] - 0.2) - 0.08 * (c["is_client"] - 0.62)
         + np.where(step == "fk", 1.2 * (c["receivables_share"] - 0.28), 0)
         + np.where(step == "zl", 0.9 * (c["has_real_estate"] - 0.33), 0)
         + np.where(step == "gg", -0.4 * c["tax_debt"], 0)
         + np.where(step == "acc", -1.2 * c["tax_debt"], 0)
         + np.where((step == "od") & (c["is_client"] == 0), -0.6, 0)
         + np.where((step == "ls") & c["okved"].isin(["manufacturing", "transport"]), 0.2, 0))
    ok = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    days = base_d * np.exp(rng.normal(0, 0.35, n)) * (1 + 0.25 * (1 - c["is_client"])) * (1 + 0.1 * c["overdue_90d"])
    return c.assign(step=step, success=ok, days=np.maximum(1, days.round()))
