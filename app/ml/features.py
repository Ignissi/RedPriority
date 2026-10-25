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
