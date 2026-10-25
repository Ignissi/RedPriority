"""The language model's one job in RedPriority: words.

It never produces a number. RedEngine decides which moves fit, how much, when and with what odds; the models give the
odds and the days; the language model only (1) reads a goal written in free text into the engine's fields and (2) writes
the wording of the transfer stations — the smaller steps — for a company and a goal the hand-written tables do not know.
Every amount, share, uplift and day of a station comes from the engine's template; digits in the model's text are dropped.

Open weights only: Ollama with qwen2.5:7b-instruct (Apache-2.0). Without OLLAMA_URL every function returns None and the
caller falls back to the template wording — the product works the same, the words are just more generic."""
from __future__ import annotations

import json
import re
import threading
import time

from . import settings

TTL = 3600
_cache: dict[tuple, tuple[float, object]] = {}
_lock = threading.Lock()
TYPE_RU = {"equipment": "оборудование", "working": "оборотные средства, товар", "expand": "расширение, новая точка", "tender": "тендер, контракт", "gap": "кассовый разрыв"}
WHY_RU = {"speed": "не хватает мощности", "orders": "заказы ждут", "replace": "замена старого", "new": "новое направление", "season": "сезон",
          "bulk": "опт дешевле", "bigorder": "крупный заказ", "assort": "ассортимент", "queue": "очередь", "seats": "мест не хватает", "area": "площадь",
          "delivery": "доставка", "next": "следующий контракт", "bid": "заявка на тендер", "adv": "аванс", "noadv": "без аванса", "supplier": "поставщик",
          "wait": "ждём оплату", "salary": "зарплата", "tax": "налоги"}


def available() -> bool:
    return bool(settings.OLLAMA_URL)


def _ask(prompt: str, timeout: float = 30) -> dict | None:
    if not available():
        return None
    try:
        import httpx
        r = httpx.post(settings.OLLAMA_URL.rstrip("/") + "/api/generate", timeout=timeout,
                       json={"model": settings.OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.3}})
        r.raise_for_status()
        return json.loads(r.json()["response"])
    except Exception:
        return None


def _cached(key: tuple, fn):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    val = fn()
    with _lock:
        _cache[key] = (now + TTL, val)
    return val


def words_only(s: object, n: int) -> str:
    """Text the model wrote, with every digit, currency sign and percent removed: numbers are the engine's."""
    t = re.sub(r"[\d₽$€%]+", "", str(s or ""))
    t = re.sub(r"\s+", " ", t).strip(" ,.;:—-–")
    return t[:n].strip()


def _fmt_mln(v: float) -> str:
    return (f"{v / 1e6:.1f}".replace(".", ",").replace(",0", "") + " млн ₽") if v >= 1e6 else f"{round(v / 1e3)} тыс. ₽"


# ------------------------------------------------------------------ 1. a goal in free text → the engine's fields
def parse_goal(text: str) -> dict | None:
    """type, what, amount, deadline_days from a sentence like «нужен станок за 3 млн к декабрю». The sum and the days the
    model only *reads* from the client's words; whether they are sane is checked by the API schema afterwards."""
    prompt = ("Ты читаешь цель предпринимателя и возвращаешь JSON вида "
              '{"type": "equipment|working|expand|tender|gap", "what": "коротко что нужно, до 40 знаков", "amount": число в рублях или null, "deadline_days": число или null}. '
              "type: equipment — техника, оборудование, транспорт; working — товар, сырьё, сезонная закупка; expand — новая точка, ремонт, площадь; "
              "tender — тендер, контракт, гарантия; gap — зарплата, налоги, аренда, кассовый разрыв. Только JSON. Цель: " + text.strip()[:300])
    return _cached(("parse", text.strip()[:300]), lambda: _ask(prompt))


# ------------------------------------------------------------------ 2. the wording of the transfer stations
def station_wording(company: dict, goal: dict, slots: list[dict]) -> list[dict] | None:
    """Three smaller steps for this company and goal, written for the template slots. The slots' numbers are fixed by the
    engine (share of the sum, uplift, days); the model writes what / short / why / peer for each, in Russian, without digits."""
    key = ("stations", company["inn"], goal["type"], (goal.get("what") or "").strip().lower(), goal.get("why") or "")

    def ask():
        amount = float(goal["amount"])
        lines = []
        for i, t in enumerate(slots):
            lines.append(f"Слот {i + 1}: шаг примерно на {_fmt_mln(max(150000, amount * t['frac']))} (≈{round(t['frac'] * 100)}% цели), "
                         f"поднимает выручку бизнеса примерно на {round(t['up'] * 100)}% за {t['eff']} дн. Роль по шаблону: «{t['what']}» — {t['why']}")
        prompt = ("Ты пишешь формулировки для кредитного кабинета предпринимателя. Отвечай только JSON по-русски. "
                  f"Компания: «{company['name']}», {company.get('okved_title', 'малый бизнес')}, выручка около {_fmt_mln(company['revenue_month'])} в месяц. "
                  f"Цель клиента: «{goal.get('what') or TYPE_RU[goal['type']]}» ({TYPE_RU[goal['type']]}), сумма {_fmt_mln(amount)}"
                  + (f", причина: {WHY_RU.get(goal['why'], goal['why'])}" if goal.get("why") else "") + ". "
                  "Банк не даёт всю сумму сразу, поэтому предлагает «пересадку»: меньший шаг для этого же бизнеса, который растит выручку и приближает к цели. "
                  "Для каждого слота напиши конкретный шаг, уместный именно для этой компании и этой цели: "
                  "what — название шага до 40 знаков; short — то же в двух словах до 18 знаков; why — одна фраза до 90 знаков, почему шаг растит выручку; "
                  "peer — до 60 знаков, как это работает у похожих бизнесов, без процентов. Никаких цифр, сумм и процентов в тексте — их считает банк. "
                  'Формат: {"stations": [{"what": "", "short": "", "why": "", "peer": ""}, ...]} ровно ' + str(len(slots)) + " элементов.\n" + "\n".join(lines))
        d = _ask(prompt, timeout=45)
        rows = d.get("stations") if isinstance(d, dict) else None
        if not isinstance(rows, list) or len(rows) < len(slots):
            return None
        out = []
        for i, r in enumerate(rows[: len(slots)]):
            if not isinstance(r, dict):
                return None
            w = {"what": words_only(r.get("what"), 40), "short": words_only(r.get("short"), 18), "why": words_only(r.get("why"), 90), "peer": words_only(r.get("peer"), 60)}
            if len(w["what"]) < 4 or len(w["short"]) < 3 or not re.search(r"[а-яА-ЯёЁ]", w["what"]):
                return None
            out.append({k: v for k, v in w.items() if v})
        return out

    return _cached(key, ask)
