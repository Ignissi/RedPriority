"""Shared feature definitions: the synthetic world, the training pipeline and the live API build rows the same way."""
from __future__ import annotations

import math

OKVED = ["manufacturing", "cafe", "retail", "services", "construction", "transport"]
PURPOSES = ["equipment", "working", "expand", "tender", "gap"]
PRODUCTS = ["credit", "lease", "overdraft", "guarantee", "line"]
STEPS = ["acc", "od", "fk", "ls", "gr", "ob", "cr", "zl", "gg", "bg", "ord"]

# base success and median duration of every route step — the UI's product table, now learned per company by M2
STEP_BASE = {
    "acc": (0.97, 1), "od": (0.96, 1), "fk": (0.80, 3), "ls": (0.84, 7), "gr": (0.85, 5), "ob": (0.86, 14),
    "cr": (0.88, 5), "zl": (0.62, 14), "gg": (0.72, 21), "bg": (0.90, 3), "ord": (0.92, 3),
}

# company + application features (order matters for CatBoost)
APP_FEATURES = [
    "okved", "legal_form", "age_months", "is_client", "tenure_months", "employees", "revenue_month", "revenue_cv",
    "revenue_trend", "debt_load", "overdue_90d", "bki_score", "tax_debt", "mass_address", "has_real_estate",
    "receivables_share", "purpose", "product", "amount", "amount_to_rev", "term_months", "collateral", "guarantor",
]
CAT_FEATURES = ["okved", "legal_form", "purpose", "product"]
STEP_FEATURES = [
    "step", "okved", "is_client", "tenure_months", "age_months", "revenue_cv", "overdue_90d", "bki_score",
    "tax_debt", "has_real_estate", "receivables_share", "employees",
]
STEP_CAT = ["step", "okved"]

# monotone constraints for the PD model: risk may never fall when the debt load or the overdue count grows
PD_MONOTONE = {"debt_load": 1, "overdue_90d": 1, "bki_score": -1, "tenure_months": -1, "tax_debt": 1, "amount_to_rev": 1}

RU = {
    "okved": "Отрасль", "legal_form": "Форма (ООО/ИП)", "age_months": "Возраст бизнеса", "is_client": "Клиент Альфы",
    "tenure_months": "Месяцев с Альфой", "employees": "Сотрудники", "revenue_month": "Выручка в месяц",
    "revenue_cv": "Колебания выручки", "revenue_trend": "Тренд выручки", "debt_load": "Долговая нагрузка",
    "overdue_90d": "Просрочки за 90 дней (БКИ)", "bki_score": "Скоринговый балл БКИ", "tax_debt": "Долг по налогам (ФНС)",
    "mass_address": "Адрес массовой регистрации", "has_real_estate": "Есть недвижимость", "receivables_share": "Доля дебиторки",
    "purpose": "Цель", "product": "Продукт", "amount": "Сумма", "amount_to_rev": "Сумма к годовой выручке",
    "term_months": "Срок", "collateral": "Залог", "guarantor": "Поручитель",
}


def app_row(company: dict, goal: dict, product: str = "credit", term: int = 36, collateral: int = 0, guarantor: int = 0) -> dict:
    """One application row: what the bank knows about the company plus what it asks for."""
    rev = float(company["revenue_month"])
    amount = float(goal["amount"])
    return {
        "okved": company["okved"], "legal_form": company["legal_form"], "age_months": company["age_months"],
        "is_client": int(company["is_client"]), "tenure_months": company["tenure_months"] if company["is_client"] else 0,
        "employees": company["employees"], "revenue_month": rev, "revenue_cv": company["revenue_cv"],
        "revenue_trend": company["revenue_trend"], "debt_load": company["debt_load"], "overdue_90d": company["overdue_90d"],
        "bki_score": company["bki_score"], "tax_debt": int(company["tax_debt"]), "mass_address": int(company["mass_address"]),
        "has_real_estate": int(company["has_real_estate"]), "receivables_share": company["receivables_share"],
        "purpose": goal["type"], "product": product, "amount": amount, "amount_to_rev": amount / (12 * rev),
        "term_months": term, "collateral": collateral, "guarantor": guarantor,
    }


def step_row(company: dict, step: str) -> dict:
    return {
        "step": step, "okved": company["okved"], "is_client": int(company["is_client"]),
        "tenure_months": company["tenure_months"] if company["is_client"] else 0, "age_months": company["age_months"],
        "revenue_cv": company["revenue_cv"], "overdue_90d": company["overdue_90d"], "bki_score": company["bki_score"],
        "tax_debt": int(company["tax_debt"]), "has_real_estate": int(company["has_real_estate"]),
        "receivables_share": company["receivables_share"], "employees": company["employees"],
    }


def step_prior(step: str) -> tuple[float, float]:
    """The bank's product table as a prior: logit of the base success rate and log of the base duration.
    M2 learns only the company's correction on top of it, so a step the model has seen little of still falls back to the table."""
    p, d = STEP_BASE[step]
    return math.log(p / (1 - p)), math.log(d)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    return math.log(p / (1 - p))


# ------------------------------------------------------------------ M3: the effect of a transfer step
# A transfer is a smaller first step toward the client's own goal that grows the revenue, so the bank's limit grows to the
# goal. Five ways to make a goal smaller, the same for a golf course and a manicure table:
#   part       — the first part of the goal itself (a first zone, one unit, the first point)
#   rent       — use it before buying it: rent, subcontract, outsourcing
#   used       — a cheaper entry: second-hand, refurbished, a basic configuration
#   demand     — the clients first: pre-orders, subscriptions, prepayments
#   bottleneck — the smallest purchase that removes today's constraint in the running business
OPS_X = ["part", "rent", "used", "demand", "bottleneck"]
# the prior: revenue uplift = B · s^0.7 and days to the effect = D · (1 + 0.6·min(s, 2)), where s = step / monthly revenue.
# M3 learns only the company's correction on top of it (the same design as M2 over the product table).
EFF_B = {"part": 0.47, "rent": 0.40, "used": 0.50, "demand": 0.38, "bottleneck": 0.55}
EFF_D = {"part": 18, "rent": 6, "used": 12, "demand": 12, "bottleneck": 9}
EFF_FEATURES = ["op", "okved", "log_s", "revenue_cv", "revenue_trend", "age_months", "is_client", "tenure_months", "employees"]
EFF_CAT = ["op", "okved"]
S_GRID = [0.03, 0.06, 0.1, 0.15, 0.22, 0.32, 0.45, 0.65, 0.9, 1.25, 1.75, 2.5, 3.5]   # step / monthly revenue
REV_BANDS = [0, 0.5e6, 1e6, 2e6, 4e6, 8e6, float("inf")]


def eff_prior(op: str, s: float) -> tuple[float, float]:
    """log uplift and log days the bank expects from a step of this kind and size, before it knows the company.
    Diminishing returns: B·s^0.7 / (1 + s^0.7) — small steps grow almost as s^0.7, no step grows the revenue by more than B."""
    return math.log(EFF_B[op]) + 0.7 * math.log(s) - math.log(1 + s ** 0.7), math.log(EFF_D[op] * (1 + 0.6 * min(s, 2)))


def eff_row(company: dict, op: str, s: float) -> dict:
    return {"op": op, "okved": company["okved"], "log_s": math.log(s), "revenue_cv": company["revenue_cv"],
            "revenue_trend": company["revenue_trend"], "age_months": company["age_months"], "is_client": int(company["is_client"]),
            "tenure_months": company["tenure_months"] if company["is_client"] else 0, "employees": company["employees"]}


def rev_band(rev: float) -> int:
    for i in range(len(REV_BANDS) - 1):
        if REV_BANDS[i] <= rev < REV_BANDS[i + 1]:
            return i
    return len(REV_BANDS) - 2


# ------------------------------------------------------------------ M1 distilled: approval of one financing request
# The screen and the server both price every financing step of every path by M1. CatBoost does not run in the browser,
# so for each company the server fits a small logistic formula to M1 over a grid of requests and sends its coefficients;
# both engines evaluate the same formula, so the route on the screen and in the bank stays identical.
APPR_PRODUCTS = ["credit", "lease", "overdraft", "guarantee", "line"]
APPR_KNOTS = [-3.0, -2.3, -1.7, -1.2, -0.7, -0.2, 0.3]            # hinges in log(amount / annual revenue): where the bank's capacity bites
APPR_TERMS = (["b0", "lease", "overdraft", "guarantee", "line", "lr"] + [f"h{i}" for i in range(len(APPR_KNOTS))]
              + ["lease_lr", "guar_lr", "lease_h", "guar_h", "cl_lr", "col_lr", "gr_lr", "client", "ten", "col", "gr", "term"])


def appr_x(product: str, ratio: float, client: int, tenure: float, col: int, gr: int, term: float) -> list[float]:
    """Design row of the distilled formula; ratio = amount / annual revenue (M1's amount_to_rev). The browser's appr() is the same."""
    lr = math.log(max(1e-4, ratio))
    ls, gu = float(product == "lease"), float(product == "guarantee")
    return ([1.0, ls, float(product == "overdraft"), gu, float(product == "line"), lr] + [max(0.0, lr - k) for k in APPR_KNOTS]
            + [ls * lr, gu * lr, ls * max(0.0, lr + 0.7), gu * max(0.0, lr + 0.7), client * lr, col * lr, gr * lr]
            + [float(client), (min(36.0, tenure) / 12.0) if client else 0.0, float(col), float(gr), term / 12.0])


def appr_eval(coef: dict, product: str, ratio: float, client: int, tenure: float, col: int, gr: int, term: float) -> float:
    z = sum(coef[k] * x for k, x in zip(APPR_TERMS, appr_x(product, ratio, client, tenure, col, gr, term)))
    return min(0.98, max(0.02, 1.0 / (1.0 + math.exp(-z))))
