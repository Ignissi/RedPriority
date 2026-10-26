"""Synthetic companies and the simulated external sources (ЕГРЮЛ, credit bureau, ФНС «Прозрачный бизнес»).

The three demo businesses mirror the screen; two more INNs exist for the test scenarios (a manual review and a policy
stop). Any other valid INN gets a deterministic synthetic company — a new client of the bank."""
from __future__ import annotations

import hashlib
import random

from ..engine.goal_nb import T

OKVED_TITLE = {"manufacturing": "Производство мебели", "cafe": "Кофейня · общепит", "retail": "Розничная торговля", "services": "Услуги",
               "construction": "Строительство", "transport": "Грузоперевозки"}
OKVED_CODE = {"manufacturing": "10.89", "cafe": "56.10", "retail": "47.19", "services": "96.09", "construction": "41.20", "transport": "49.41"}

# «Свой бизнес»: a business the jury describes in its own words. The language model places it in one of the industries the
# models were trained on (app.llm.classify_business); the rest is the same synthetic profile any new INN gets, with the
# revenue and the months with the bank the jury typed. Kept in memory and in the answers store, under INNs 98xxxxxxxx.
CUSTOM: dict[str, dict] = {}


def custom_inn(about: str, revenue: float, months: int) -> str:
    h = hashlib.sha256(f"{' '.join(about.lower().split())}|{round(revenue, -4)}|{months}".encode()).hexdigest()
    return "98" + str(int(h[:12], 16) % 10**8).zfill(8)


def register_custom(inn: str, fields: dict) -> None:
    CUSTOM[inn] = fields
    from .. import llm
    if llm.STORE:
        llm.STORE.put("custom-company|" + inn, "company", "-", fields)


def _custom(inn: str) -> dict | None:
    if not inn.startswith("98") or len(inn) != 10:
        return None
    if inn not in CUSTOM:
        from .. import llm
        got = llm.STORE.get("custom-company|" + inn) if llm.STORE else None
        if got:
            CUSTOM[inn] = got
    return CUSTOM.get(inn)

DEMO = {
    "7700000007": {"demo_key": "ceh", "name": "ООО «Цех № 7»", "short": "Цех № 7", "legal_form": "ООО", "okved": "manufacturing", "okved_code": "31.01",
                   "region": "Москва", "age_months": 26, "is_client": True, "employees": 18, "revenue_cv": 0.18, "revenue_trend": 0.05,
                   "debt_load": 0.22, "receivables_share": 0.35, "has_real_estate": True, "director": "Ковалёв Андрей Петрович"},
    "772900000014": {"demo_key": "zerno", "name": "Кофейня «Зерно»", "short": "Зерно", "legal_form": "ИП", "okved": "cafe", "okved_code": "56.10",
                     "region": "Москва", "age_months": 30, "is_client": True, "employees": 6, "revenue_cv": 0.22, "revenue_trend": 0.08,
                     "debt_load": 0.15, "receivables_share": 0.02, "has_real_estate": False, "director": "Морозова Елена Игоревна"},
    "7703000011": {"demo_key": "polka", "name": "Магазин «Полка»", "short": "Полка", "legal_form": "ООО", "okved": "retail", "okved_code": "47.65",
                   "region": "Московская область", "age_months": 28, "is_client": True, "employees": 9, "revenue_cv": 0.3, "revenue_trend": 0.03,
                   "debt_load": 0.2, "receivables_share": 0.05, "has_real_estate": False, "director": "Лебедева Ольга Сергеевна"},
}
# bureau and tax data of the demo businesses: clean profiles
BKI_DEMO = {"7700000007": (702, 0), "772900000014": (715, 0), "7703000011": (668, 1)}
# test scenarios
SPECIAL = {
    "7700000077": {"name": "ООО «Склад-М»", "short": "Склад-М", "okved": "retail", "okved_code": "52.10", "tax_debt": True, "bki": (612, 2), "egrul": "active"},
    "7700000099": {"name": "ООО «Ветер»", "short": "Ветер", "okved": "services", "okved_code": "70.22", "tax_debt": False, "bki": (640, 0), "egrul": "liquidating"},
}


def valid_inn(inn: str) -> bool:
    return inn.isdigit() and len(inn) in (10, 12)


def _rng(inn: str) -> random.Random:
    return random.Random(int(hashlib.sha256(inn.encode()).hexdigest()[:12], 16))


def company_profile(inn: str) -> dict:
    """What the bank knows about a business before any external call: its own data for clients, little for others."""
    if inn in DEMO:
        d = dict(DEMO[inn]); co = T["COMPANIES"][d["demo_key"]]
        return d | {"inn": inn, "revenue_month": co["rev"], "tenure_months": co["months"], "no_fk": co["noFk"]}
    r = _rng(inn)
    sp = SPECIAL.get(inn, {})
    cu = _custom(inn)
    if cu:   # a business the jury described: its industry (by the language model), revenue and months with the bank are given
        sp = {"name": cu["name"], "short": cu["short"], "okved": cu["okved"], "okved_code": OKVED_CODE[cu["okved"]]}
    ok = sp.get("okved") or r.choice(list(OKVED_TITLE))
    return {"inn": inn, "demo_key": None, "name": sp.get("name") or f"ООО «Компания {inn[-4:]}»", "short": sp.get("short") or f"Компания {inn[-4:]}",
            "legal_form": "ИП" if len(inn) == 12 else "ООО", "okved": ok, "okved_code": sp.get("okved_code") or "47.19", "region": r.choice(["Москва", "Казань", "Екатеринбург", "Новосибирск"]),
            "age_months": r.randint(14, 90), "is_client": False, "tenure_months": 0, "employees": r.randint(3, 40),
            "revenue_month": round(r.uniform(0.6, 3.5) * 1e6, -4), "revenue_cv": round(r.uniform(0.1, 0.35), 3), "revenue_trend": round(r.uniform(-0.05, 0.1), 3),
            "debt_load": round(r.uniform(0.1, 0.45), 3), "receivables_share": round(r.uniform(0.02, 0.4), 3), "has_real_estate": r.random() < 0.3,
            "no_fk": False, "director": r.choice(["Иванов Сергей Олегович", "Ахмедова Лейла Рустамовна", "Ким Дмитрий Викторович"])} | ({
            "custom": True, "okved_title": cu["title"], "revenue_month": float(cu["revenue_month"]), "is_client": cu["tenure_months"] > 0,
            "tenure_months": int(cu["tenure_months"]), "age_months": max(r.randint(14, 90), int(cu["tenure_months"]))} if cu else {})


def egrul(inn: str) -> dict:
    p = company_profile(inn); sp = SPECIAL.get(inn, {})
    status = sp.get("egrul", "active")
    return {"source": "ЕГРЮЛ/ЕГРИП (симулятор)", "inn": inn, "name": p["name"], "status": status,
            "status_title": {"active": "Действующее", "liquidating": "В стадии ликвидации"}[status],
            "registered_months_ago": p["age_months"], "okved": p["okved_code"], "okved_title": p.get("okved_title") or OKVED_TITLE[p["okved"]], "director": p["director"],
            "region": p["region"], "mass_address": False}


def bki(inn: str) -> dict:
    r = _rng(inn + "bki")
    score, overdue = BKI_DEMO.get(inn) or SPECIAL.get(inn, {}).get("bki") or (r.randint(560, 760), r.choice([0, 0, 0, 1, 2]))
    return {"source": "Бюро кредитных историй (симулятор)", "inn": inn, "score": score, "overdue_90d": overdue,
            "active_loans": r.randint(0, 3), "worst_status": "просрочка 30+" if overdue >= 2 else "в срок"}


def fns(inn: str) -> dict:
    p = company_profile(inn); r = _rng(inn + "fns")
    tax_debt = SPECIAL.get(inn, {}).get("tax_debt", False)
    return {"source": "ФНС «Прозрачный бизнес» (симулятор)", "inn": inn, "tax_debt": tax_debt, "tax_debt_rub": 184000 if tax_debt else 0,
            "employees": p["employees"], "revenue_last_year": round(p["revenue_month"] * 12 * (1 - p["revenue_trend"]), -5),
            "mass_address": False, "special_tax_regime": "УСН" if p["revenue_month"] < 1.5e6 else "ОСН"}


def ml_company(inn: str, checks: dict | None = None) -> dict:
    """The feature view of a company the models consume (app.ml.features.app_row)."""
    p = company_profile(inn)
    b = (checks or {}).get("bki") or bki(inn); f = (checks or {}).get("fns") or fns(inn)
    return {"okved": p["okved"], "legal_form": p["legal_form"], "age_months": p["age_months"], "is_client": p["is_client"],
            "tenure_months": p["tenure_months"], "employees": p["employees"], "revenue_month": p["revenue_month"], "revenue_cv": p["revenue_cv"],
            "revenue_trend": p["revenue_trend"], "debt_load": p["debt_load"], "overdue_90d": b["overdue_90d"], "bki_score": b["score"],
            "tax_debt": f["tax_debt"], "mass_address": f["mass_address"], "has_real_estate": p["has_real_estate"], "receivables_share": p["receivables_share"]}
