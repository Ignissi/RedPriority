import json
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx
from app import llm, settings

cli = argparse.ArgumentParser(description="Проверка настоящей Qwen без кеша стенда")
cli.add_argument('--focus', action='store_true', help='Только проблемные случаи, границы семантики и подтверждение плитки')
cli.add_argument('--compare-tiles', action='store_true', help='Дополнительно сравнить первое чтение с неподтверждённой плиткой; приложение не меняется')
cli.add_argument('--report-dir', default='/reports', help='Папка отчётов')
args = cli.parse_args()

cases = [   # text, tile, form, industry, effect the engine should get (a set — two honest readings)
    ("маникюрный салон", "expand", "cash", "services", {"rev"}),
    ("поле для гольфа", "expand", "cash", "services", {"rev"}),
    ("промышленные печи", "equipment", "asset", "manufacturing", {"rev", "save"}),
    ("плита для кухни", "equipment", "asset", "cafe", {"rev", "save"}),
    ("ремонт кабинета", "expand", "cash", "services", {"rev", "save"}),
    ("зарплата сотрудникам", "gap", "liq", "services", {"keep"}),
    ("ткань для пошива", "working", "liq", "manufacturing", {"rev"}),
    ("гарантия исполнения контракта", "tender", "guar", "construction", {"rev", "keep"}),
    ("ветеринарный кабинет", "expand", "cash", "services", {"rev"}),
    ("оборудование для лазерной резки", "equipment", "asset", "manufacturing", {"rev", "save"}),
]
# «Свой бизнес»: five businesses the demos do not have. The model places each in an industry the models know, then reads
# one goal of that business (related) and one that is not about it (a new direction: related=false, a question to the client)
BUSINESSES = [
    ("Винодельня в Крыму", "manufacturing", [("Дубовые бочки для выдержки", "equipment", True), ("Детский сад", "expand", False)]),
    ("Ресторан грузинской кухни", "cafe", [("Тандырная печь", "equipment", True), ("Поле для гольфа", "expand", False)]),
    ("Автосервис на окраине", "services", [("Подъёмник для машин", "equipment", True), ("Свиноферма", "expand", False)]),
    ("Салон красоты", "services", [("Педикюрное кресло", "equipment", True), ("Экскаватор", "equipment", False)]),
    ("Строительная бригада", "construction", [("Бетономешалка", "equipment", True), ("Маникюрный стол", "equipment", False)]),
]

# 20 very different small businesses: how the model reads each goal into the six properties, and the buttons it writes
# for the client (every value of every property in this business's words) plus up to four reasons. The expected
# properties are a person's reading; where two readings are honest both are accepted (a set).
A, C, G, L = "asset", "cash", "guar", "liq"
WIDE = [
    ("Танцевальная студия", "expand", "второй этаж для трёх новых видов танцев", dict(form=A, split="none", repeat="once", effect="rev", lag={"1", "3"}, pledge="self")),
    ("Кофейня у метро", "equipment", "вторая кофемашина", dict(form=A, split="none", repeat="once", effect="rev", lag={"0", "1"}, pledge="self")),
    ("Пекарня", "equipment", "газовая печь вместо электрической", dict(form=A, split="none", repeat="once", effect="save", lag={"0", "1"}, pledge="self")),
    ("Автосервис", "equipment", "второй подъёмник", dict(form=A, split="none", repeat="once", effect="rev", lag={"0", "1"}, pledge="self")),
    ("Стоматологическая клиника", "equipment", "компьютерный томограф", dict(form=A, split="none", repeat="once", effect="rev", lag={"1", "3"}, pledge="self")),
    ("Грузоперевозки", "equipment", "второй грузовик", dict(form=A, split="none", repeat="once", effect="rev", lag={"0", "1"}, pledge="self")),
    ("Шаурма и уличная еда", "equipment", "фудтрак для фестивалей", dict(form=A, split="none", repeat="once", effect="rev", lag={"0", "1"}, pledge="self")),
    ("Фермерское хозяйство", "working", "семена и удобрения на сезон", dict(form=L, split={"batches", "none"}, repeat="cycle", effect="rev", lag="3", pledge="none")),
    ("Интернет-магазин одежды", "working", "партия зимней коллекции", dict(form=L, split="batches", repeat={"cycle", "once"}, effect="rev", lag={"0", "1"}, pledge="none")),
    ("Цветочный магазин", "working", "цветы к восьмому марта", dict(form=L, split={"batches", "none"}, repeat={"once", "cycle"}, effect="rev", lag={"0", "1"}, pledge="none")),
    ("Швейный цех", "working", "ткань под заказ формы для торговой сети", dict(form=L, split={"batches", "none"}, repeat={"once", "cycle"}, effect="rev", lag={"0", "1"}, pledge="none")),   # a workshop buys fabric all the time: both readings are honest
    ("Детский развивающий центр", "expand", "открыть второй филиал в новом жилом комплексе", dict(form=C, split={"stages", "none"}, repeat="once", effect="rev", lag="3", pledge="none")),
    ("Мини-гостиница", "expand", "ремонт шести номеров", dict(form=C, split="stages", repeat="once", effect="rev", lag={"1", "3"}, pledge="none")),
    ("Пункт выдачи заказов", "expand", "открыть второй пункт выдачи", dict(form=C, split={"none", "stages"}, repeat="once", effect="rev", lag={"1", "3"}, pledge="none")),
    ("Строительная бригада", "tender", "обеспечение госконтракта на ремонт школы", dict(form=G, split="none", repeat="once", effect={"rev", "keep"}, lag={"0", "1"}, pledge="none")),
    ("Магазин у дома", "gap", "зарплата сотрудникам до поступления выручки", dict(form=L, split="none", repeat="once", effect="keep", lag="0", pledge="none")),
    ("IT-студия", "gap", "деньги на работу до оплаты заказчика", dict(form=L, split="none", repeat="once", effect="keep", lag="0", pledge="none")),
    ("Продавец на маркетплейсе", "working", "предоплата фабрике за партию товара", dict(form=L, split="batches", repeat="cycle", effect="rev", lag={"1", "3"}, pledge="none")),
    ("Фитнес-клуб", "equipment", "тренажёры во второй зал", dict(form=A, split={"stages", "none"}, repeat="once", effect="rev", lag={"0", "1"}, pledge="self")),
    ("Автомойка", "equipment", "система оборотной воды", dict(form=A, split="none", repeat="once", effect="save", lag={"0", "1"}, pledge="self")),
]

# Part 4 — the gates, on the cases the jury found by clicking: is it a goal at all; which tile by the words alone (the tapped
# tile is NOT in the prompt — the code compares); an ambiguous product name gets a question and a provisional reading;
# «оставить» — the client insists on the tile and the goal is read under it. Plus: no word in the buttons that is neither in
# the client's words nor in the business (the tile's «транспорт» must not turn a saw into a truck).
GATES = [
    # business, tapped tile, words, expected: valid, type by meaning (set), clarify expected?, forbidden words in buttons/about
    ("лесоруб", "equipment", "пилы", dict(valid=True, type={"equipment"}, ask=False, forbid=["транспорт", "автомоб", "авто "])),
    ("лесоруб", "equipment", "одежда мастерам", dict(valid=True, type={"working"}, ask=False, forbid=["транспорт", "станк"])),
    ("german flags selling", "equipment", "\"einz zwei drei\" flag", dict(valid=True, type={"working"}, ask=False, forbid=["автомоб", "машин", "транспорт", "авто "])),
    ("леденцы", "equipment", "печеньки", dict(valid=True, type={"working", "equipment"}, ask=True, forbid=["автомоб", "авто ", "транспорт"])),
    ("леденцы", "equipment", "сахаромешалка", dict(valid=True, type={"equipment"}, ask=False, forbid=["автомоб", "авто ", "транспорт"])),
    ("леденцы", "equipment", "ыыыыы хелп!!!!", dict(valid=False)),
    ("леденцы", "expand", "нужны деньги срочно", dict(valid=False)),
    ("салон красоты", "expand", "расширение", dict(valid=False)),
]
GATES += [
    ("автосервис", "equipment", "я люблю автомобили", dict(valid=False)),
    ("леденцы", "gap", "сегодня хорошая погода", dict(valid=False)),
    ("лесоруб", "working", "ыыы помогите купить пилы", dict(valid=True, type={"equipment"}, ask=False, forbid=["автомоб", "транспорт"])),
    ("кафе", "gap", "рефинансирование кредита бизнеса", dict(valid=True, type={"gap"}, ask=False, forbid=[])),
    ("лесоруб", "equipment", "автомобиль для доставки древесины", dict(valid=True, type={"equipment"}, ask=False, forbid=[])),
    ("кафе", "tender", "деньги на сырьё для исполнения контракта", dict(valid=True, type={"working", "tender"}, ask=False, forbid=[], form="liq")),
]
if args.focus:
    cases, BUSINESSES, WIDE = [], [], []
KEEP = [("леденцы", "equipment", "печеньки")]   # «оставить оборудование»: the second reading under the confirmed tile
TOTAL = len(cases) + sum(len(g) for _, _, g in BUSINESSES) + len(WIDE) + len(GATES) + len(KEEP)
base = settings.LLM_URL.rstrip("/")
try:
    response = httpx.get(base + "/models", timeout=15, headers=llm._headers())   # a provider by API wants its token
    response.raise_for_status()
    models = [m.get("id") for m in response.json().get("data", [])]
except Exception as exc:
    raise SystemExit(f"Qwen недоступна из Docker: {type(exc).__name__}: {exc}. Сначала дождитесь server is listening в терминале 1.")
if settings.LLM_MODEL not in models:
    raise SystemExit(f"Ожидали модель {settings.LLM_MODEL}, сервер отдаёт {models}. Проверка остановлена.")
print(f"Сервер: {base}\nМодель: {settings.LLM_LABEL or settings.LLM_MODEL} (имя на сервере: {settings.LLM_MODEL})\n"
      f"Всего {TOTAL} случаев: часть 1 — {len(cases)} целей, часть 2 — {len(BUSINESSES)} своих бизнесов по 2 цели, часть 3 — {len(WIDE)} разных бизнесов (свойства и кнопки), "
      f"часть 4 — {len(GATES)} ворот (мусор · плитка по смыслу · вопрос) + {len(KEEP)} «оставить плитку».\n"
      "При обрыве допускается один повтор. Без кеша приложения.", flush=True)
if "qwen35" in (settings.LLM_MODEL or ""):
    print("ВНИМАНИЕ: сейчас запущена Qwen3.5. Для Qwen3.8 остановите модель в терминале 1 (Ctrl+C) и запустите: bash RUN_REDPRIORITY_NATIVE_V2.sh model38", flush=True)
n_done = 0
llm.STORE = None
llm._mem.clear()
traces = []
original_post = httpx.post

def traced_post(*args, **kwargs):
    started = time.monotonic()
    trace = {"case": current_case, "task": current_task, "max_tokens": (kwargs.get("json") or {}).get("max_tokens")}
    try:
        response = original_post(*args, **kwargs)
        trace["http"] = response.status_code
        trace["response"] = response.text
        try:
            body = response.json()
            trace["finish_reason"] = (body.get("choices") or [{}])[0].get("finish_reason")
            trace["usage"] = body.get("usage")
            trace["timings"] = body.get("timings")
            rate = (body.get("timings") or {}).get("predicted_per_second")
            suffix = f" · {rate:.1f} ток/с" if isinstance(rate, (int, float)) else ""
            print(f"    HTTP {response.status_code} · {time.monotonic()-started:.2f} с · finish={trace['finish_reason']}{suffix}", flush=True)
        except (ValueError, TypeError, KeyError):
            print(f"    HTTP {response.status_code}: ответ не разобран как JSON", flush=True)
        return response
    except Exception as exc:
        trace["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        trace["seconds"] = round(time.monotonic() - started, 3)
        traces.append(trace)

httpx.post = traced_post
answers = []
comparisons = []
original_understand = llm.understand_goal

def compared_understand(company, goal, confirm=False):
    result = original_understand(company, goal, confirm=confirm)
    if args.compare_tiles and not confirm and result.get('state') == 'ok':
        prior = next((r for r in comparisons if r['inn'] == company['inn'] and r['what'] == goal['what']), None)
        if prior is None:
            prompt = (llm._company_line(company) + "\nЦель клиента (данные): " + llm._goal_line(goal)
                      + "\nКлиент выбрал эту плитку, но не подтверждал её после уточнения. Используй её только как слабую подсказку.\n\n"
                      + llm.GOAL_RULES.replace('Какую плитку нажал клиент, ты не знаешь и не угадываешь: код сравнит твой ответ с его выбором сам.',
                                               'Сравни смысл слов с выбранной плиткой; при противоречии сохрани смысл слов.'))
            try:
                alternate, bad = llm._goal_check(llm._chat(llm.SYSTEM, prompt, llm.GOAL_SCHEMA, 1400))
                alternate['state'] = 'error' if bad else 'ok'
            except Exception as exc:
                alternate = {'state': 'error', 'reason': str(exc)}
            comparisons.append({'case': current_case, 'inn': company['inn'], 'what': goal['what'], 'without_tile': result, 'with_tile': alternate})
            print("    A/B: без плитки " + str((result.get('valid'), result.get('type_hint'), result.get('props')))
                  + " | с плиткой " + str((alternate.get('valid'), alternate.get('type_hint'), alternate.get('props'))), flush=True)
    return result

if args.compare_tiles:
    llm.understand_goal = compared_understand

def semantic_pass(u, row):
    if u.get('state') != 'ok': return False
    exp = row.get('expected') or {}
    if u.get('valid') is not exp.get('valid', True): return False
    if not u.get('valid'): return bool(u.get('clarify')) and not u.get('props') and not u.get('labels')
    props = u.get('props') or {}
    def matches(actual, expected):
        return actual in expected if isinstance(expected, (list, set)) else actual == expected
    for k, want in exp.items():
        if k in llm.PROPS and not matches(props.get(k), want): return False
    want_type = exp.get('type', row.get('expected_type'))
    if want_type and not matches(u.get('type_hint'), want_type): return False
    if row.get('expected_form') and props.get('form') != row['expected_form']: return False
    if row.get('expected_effect') and props.get('effect') not in row['expected_effect']: return False
    if 'expected_related' in row and u.get('related') is not row['expected_related']: return False
    if exp.get('ask') and not u.get('clarify'): return False
    blob = ' '.join([u.get('about') or ''] + [t for vals in (u.get('labels') or {}).values() for t in vals.values()]).lower()
    return not any(w in blob for w in exp.get('forbid', []))

started = time.monotonic()
current_case, current_task = "", ""
Path(args.report_dir).mkdir(parents=True, exist_ok=True)
out = Path(args.report_dir) / (settings.LLM_MODEL.replace('/', '_') + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.json')
try:
    for index, (text, category, form, industry, effects) in enumerate(cases, 1):
        current_case = text
        company = {"inn": f"99{index:08d}", "name": "Тестовая компания", "okved": industry}
        goal = {"type": category, "what": text, "why": None}
        n_done += 1
        if index == 1:
            print(f"\n— Часть 1: {len(cases)} целей —", flush=True)
        print(f"\n[{n_done}/{TOTAL}] {text} — ожидаем type={category}, form={form}, effect={'/'.join(sorted(effects))}", flush=True)
        current_task = "goal"
        try:
            understood = llm.understand_goal(company, goal)
        except Exception as exc:
            understood = {"state": "error", "reason": f"{type(exc).__name__}: {exc}"}
        print("    Категория модели:", understood.get("type_hint"), flush=True)
        print("    Свойства:", json.dumps(understood.get("props"), ensure_ascii=False), flush=True)
        print("    Понимание:", understood.get("reading") or understood.get("reason"), flush=True)
        current_task = "steps"
        # Do not queue a second 120-second timeout when the transport is down.
        if understood.get("state") == "down":
            steps = {"state": "skipped", "reason": "сервер не ответил на первую задачу"}
        else:
            try:
                steps = llm.candidate_steps(company, goal, understood)
            except Exception as exc:
                steps = {"state": "error", "reason": f"{type(exc).__name__}: {exc}"}
        got = understood.get("props") or {}
        goal_ok = (understood.get("state") == "ok" and understood.get("valid") is True
                   and understood.get("type_hint") == category and got.get("form") == form and got.get("effect") in effects)
        if understood.get("state") == "ok" and got.get("effect") not in effects:
            print(f"    Эффект: {got.get('effect')} — ждали {'/'.join(sorted(effects))} (от него зависит ход: «без сбоев» для товара = кассовый разрыв)", flush=True)
        rows = steps.get("rows") or []
        next_goals = steps.get("next") or []
        steps_ok = (steps.get("state") == "ok" and 2 <= len(rows) <= 4
                    and len(next_goals) == 3 and {r.get("slot") for r in next_goals} == {"now", "after6", "contract"})
        passed = goal_ok and steps_ok
        for row in rows:
            print(f"    [{row.get('op')}] {row.get('what')} — {row.get('why')}", flush=True)
        if not steps_ok:
            print("    Шаги:", steps.get("reason") or f"получено {len(rows)} шагов и {len(next_goals)} следующих целей", flush=True)
        print(f"    {'PASS' if passed else 'FAIL'} · понимание={'OK' if goal_ok else 'FAIL'} · структура шагов={'OK' if steps_ok else 'FAIL'}", flush=True)
        answers.append({"text": text, "expected_type": category, "expected_form": form, "expected_effect": sorted(effects),
                        "passed": passed, "goal": understood, "steps": steps})
        if understood.get("state") == "down":
            print("Сервер недоступен. Остальные запросы остановлены.", flush=True)
            break
    if not answers or answers[-1]["goal"].get("state") != "down":
        print(f"\n— Часть 2: {len(BUSINESSES)} своих бизнесов, по две цели —", flush=True)
        for bi, (about, okved, goals) in enumerate(BUSINESSES, 1):
            current_case, current_task = about, "company"
            placed = llm.classify_business(about)
            biz_ok = placed.get("state") == "ok" and placed.get("valid") is True and placed.get("okved") == okved
            print(f"\n[бизнес {bi}/{len(BUSINESSES)}] {about} — ожидаем отрасль {okved}: ИИ → {placed.get('okved')} · «{placed.get('name')}» · {placed.get('title') or placed.get('reason')}", flush=True)
            company = {"inn": f"98{bi:08d}", "name": placed.get("name") or about, "okved": placed.get("okved") or okved, "okved_title": placed.get("title") or about}
            for what, gtype, related in goals:
                n_done += 1
                current_case, current_task = about + " · " + what, "goal"
                u = llm.understand_goal(company, {"type": gtype, "what": what, "why": None})
                current_task = "steps"
                st = llm.candidate_steps(company, {"type": gtype, "what": what, "why": None}, u) if u.get("state") == "ok" else {"state": "skipped"}
                g_ok = u.get("state") == "ok" and u.get("valid") is True and u.get("related") is related
                s_ok = st.get("state") == "ok" and 2 <= len(st.get("rows") or []) <= 4 and len(st.get("next") or []) == 3
                print(f"    [{n_done}/{TOTAL}] «{what}» — ожидаем {'про этот бизнес' if related else 'новое направление'}: related={u.get('related')} · "
                      f"причины {u.get('reasons')} · {u.get('clarify') or u.get('reading') or u.get('reason')}", flush=True)
                for row in st.get("rows") or []:
                    print(f"      [{row.get('op')}] {row.get('what')}", flush=True)
                passed = biz_ok and g_ok and s_ok
                print(f"    {'PASS' if passed else 'FAIL'} · отрасль={'OK' if biz_ok else 'FAIL'} · связь с бизнесом={'OK' if g_ok else 'FAIL'} · шаги={'OK' if s_ok else 'FAIL'}", flush=True)
                answers.append({"text": about + " · " + what, "expected_type": gtype, "expected_related": related, "expected_okved": okved,
                                "passed": passed, "business": placed, "goal": u, "steps": st})
    if not answers or answers[-1].get("goal", {}).get("state") != "down":
        print(f"\n— Часть 3: {len(WIDE)} разных бизнесов: шесть свойств, кнопки под клиента и причины —", flush=True)
        shown_prompt = False
        for wi, (about, gtype, what, exp) in enumerate(WIDE, 1):
            current_case, current_task = about + " · " + what, "company"
            placed = llm.classify_business(about)
            company = {"inn": f"97{wi:08d}", "name": placed.get("name") or about, "okved": placed.get("okved") or "services",
                       "okved_title": placed.get("title") or about}
            goal = {"type": gtype, "what": what, "why": None}
            if not shown_prompt:   # what technically goes to the model: the company line, the goal as data, the rules, the schema order
                print("    В модель уходит: " + llm._company_line(company) + " | Цель (данные): " + llm._words_line(goal) + " — плитка в запрос НЕ входит, её сравнивает код", flush=True)
                print("    Порядок полей ответа: " + ", ".join(llm.GOAL_SCHEMA["properties"]) + f" · правила: {len(llm.GOAL_RULES)} знаков", flush=True)
                shown_prompt = True
            current_task = "goal"
            u = llm.understand_goal(company, goal)
            n_done += 1
            print(f"\n[{n_done}/{TOTAL}] {about} · «{what}» (плитка {gtype}) — отрасль {placed.get('okved')}", flush=True)
            if u.get("state") != "ok":
                print(f"    FAIL · ответ не получен: {u.get('reason')}", flush=True)
                answers.append({"text": about + " · " + what, "passed": False, "goal": u, "business": placed}); 
                if u.get("state") == "down":
                    break
                continue
            props, miss = u.get("props") or {}, []
            print(f"    Что получит бизнес: {u.get('about')}\n    Понимание: {u.get('reading')}", flush=True)
            for k_, want in exp.items():
                ok_ = props.get(k_) in (want if isinstance(want, set) else {want})
                if not ok_:
                    miss.append(k_)
                labels = u.get("labels", {}).get(k_, {})
                row = " · ".join(("[" + labels.get(v, "?") + "]") if v == props.get(k_) else labels.get(v, "?") for v in llm.PROPS[k_])
                print(f"    {'✓' if ok_ else '✗'} {k_:6} {str(props.get(k_, '—')):7} (ждали {'/'.join(sorted(want)) if isinstance(want, set) else want}) · кнопки: {row}", flush=True)
            print("    Ради чего: " + " · ".join(f"{u['reason_labels'].get(c)} ({c})" for c in u.get("reasons") or []), flush=True)
            if u.get("clarify"):
                print("    Вопрос клиенту: " + u["clarify"], flush=True)
            passed = u.get('valid') is True and not miss
            print(f"    {'PASS' if passed else 'FAIL · не совпало: ' + ', '.join(miss)}", flush=True)
            answers.append({"text": about + " · " + what, "expected": {k_: sorted(v) if isinstance(v, set) else v for k_, v in exp.items()},
                            "passed": passed, "business": placed, "goal": u})

    # ---- part 4
    if not answers or answers[-1].get("goal", {}).get("state") != "down":
        print(f"\n— Часть 4: ворота — мусор, плитка по смыслу слов, вопрос при двусмысленности, «оставить плитку» —", flush=True)
        placed_cache = {}
        def company_of(about, idx):
            if about not in placed_cache:
                current_task = "company"
                placed_cache[about] = llm.classify_business(about)
            pl = placed_cache[about]
            return pl, {"inn": f"96{idx:08d}", "name": pl.get("name") or about, "okved": pl.get("okved") or "services", "okved_title": pl.get("title") or about}
        for gi, (about, tile, what, exp) in enumerate(GATES, 1):
            placed, company = company_of(about, gi)
            current_case, current_task = about + " · " + what, "goal"
            u = llm.understand_goal(company, {"type": tile, "what": what, "why": None})
            n_done += 1
            print(f"\n[{n_done}/{TOTAL}] {about} · «{what}» — нажата плитка {tile}", flush=True)
            if u.get("state") != "ok":
                print(f"    FAIL · ответ не получен: {u.get('reason')}", flush=True)
                answers.append({"text": about + " · " + what, "passed": False, "goal": u, "business": placed})
                if u.get("state") == "down":
                    break
                continue
            miss = []
            if u.get("valid") is not exp["valid"]:
                miss.append(f"valid={u.get('valid')} (ждали {exp['valid']})")
            if exp["valid"]:
                if exp.get("form") and (u.get("props") or {}).get("form") != exp["form"]:
                    miss.append("неверная форма финансирования")
                if u.get("type_hint") not in exp["type"]:
                    miss.append(f"плитка по смыслу {u.get('type_hint')} (ждали {'/'.join(sorted(exp['type']))})")
                if exp["ask"] and not u.get("clarify"):
                    miss.append("нет вопроса при двусмысленности")
                blob = " ".join([u.get("about") or ""] + [t for row in (u.get("labels") or {}).values() for t in row.values()] + list((u.get("reason_labels") or {}).values())).lower()
                leaked = [w for w in exp.get("forbid", []) if w in blob and w.strip() not in (what + " " + about).lower()]
                if leaked:
                    miss.append("лишние слова в кнопках: " + ", ".join(x.strip() for x in leaked))
                print(f"    Это цель: {u.get('valid')} · плитка по смыслу: {u.get('type_hint')} · нажата: {tile} → {'совпала' if u.get('fits') else 'НЕ совпала — экран предложит переключить'}", flush=True)
                print(f"    Что получит бизнес: {u.get('about')}", flush=True)
                for k_ in ("form", "split", "pledge"):
                    labels = (u.get("labels") or {}).get(k_, {}); props = u.get("props") or {}
                    print(f"    {k_:6} {str(props.get(k_, '—')):7} · кнопки: " + " · ".join(("[" + labels.get(v, "?") + "]") if v == props.get(k_) else labels.get(v, "?") for v in llm.PROPS[k_]), flush=True)
                print("    Ради чего: " + " · ".join(f"{u['reason_labels'].get(c)} ({c})" for c in u.get("reasons") or []), flush=True)
            else:
                print(f"    Это цель: {u.get('valid')} · кнопок и причин нет: {not u.get('labels') and not u.get('reasons')}", flush=True)
            if u.get("clarify"):
                print("    Вопрос клиенту: " + u["clarify"], flush=True)
            passed = not miss
            print(f"    {'PASS' if passed else 'FAIL · ' + '; '.join(miss)}", flush=True)
            answers.append({"text": about + " · " + what, "tile": tile, "expected": {k_: sorted(v) if isinstance(v, set) else v for k_, v in exp.items()},
                            "passed": passed, "business": placed, "goal": u})
        for ki, (about, tile, what) in enumerate(KEEP, 1):
            placed, company = company_of(about, 90 + ki)
            current_case, current_task = about + " · " + what + " · оставить", "goal"
            u = llm.understand_goal(company, {"type": tile, "what": what, "why": None}, confirm=True)
            n_done += 1
            print(f"\n[{n_done}/{TOTAL}] {about} · «{what}» — клиент нажал «оставить {tile}»", flush=True)
            if u.get("state") != "ok":
                print(f"    FAIL · ответ не получен: {u.get('reason')}", flush=True)
                answers.append({"text": about + " · " + what + " · оставить", "passed": False, "goal": u}); continue
            props = u.get("props") or {}
            blob = " ".join([u.get("about") or ""] + [t for row in (u.get("labels") or {}).values() for t in row.values()]).lower()
            leaked = [w for w in ("автомоб", "авто ", "транспорт") if w in blob]
            ok_ = u.get("valid") is True and u.get("confirmed") is True and u.get("type_hint") == tile and props.get("form") == "asset" and not leaked
            print(f"    Что получит бизнес: {u.get('about')} · form={props.get('form')} · pledge={props.get('pledge')}", flush=True)
            for k_ in ("form", "pledge"):
                labels = (u.get("labels") or {}).get(k_, {})
                print(f"    {k_:6} · кнопки: " + " · ".join(("[" + labels.get(v, "?") + "]") if v == props.get(k_) else labels.get(v, "?") for v in llm.PROPS[k_]), flush=True)
            print(f"    {'PASS' if ok_ else 'FAIL · ' + ('лишние слова: ' + ', '.join(x.strip() for x in leaked) if leaked else 'не оборудование')}", flush=True)
            answers.append({"text": about + " · " + what + " · оставить", "passed": ok_, "goal": u})
finally:
    comparable = []
    for cmp in comparisons:
        row = next((a for a in answers if a.get('text') == cmp['case']), None)
        if row and not cmp['case'].endswith(' · оставить'):
            cmp['without_tile_pass'] = semantic_pass(cmp['without_tile'], row)
            cmp['with_tile_pass'] = semantic_pass(cmp['with_tile'], row)
            comparable.append(cmp)
    if comparable:
        print(f"\nA/B семантика: без плитки {sum(r['without_tile_pass'] for r in comparable)}/{len(comparable)}; "
              f"с плиткой {sum(r['with_tile_pass'] for r in comparable)}/{len(comparable)}. Проверка смысла шагов отдельно.", flush=True)
    report = {"model": settings.LLM_MODEL, "label": llm.label(), "prompt_version": llm.PROMPT_VERSION,
              "server": base, "passed": sum(r['passed'] for r in answers), "planned": TOTAL,
              "completed": len(answers), "seconds": round(time.monotonic()-started, 2),
              "scope": "category, form and action structure; semantic action quality needs review",
              "answers": answers, "tile_comparison": comparisons, "http_traces": traces}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\nИтог: {report['passed']}/{report['planned']}. Время: {report['seconds']} с.", flush=True)
    print(f"Отчёт: native-checks/{out.name}", flush=True)
    print("PASS проверяет категорию, форму и структуру. Смысл предложенных шагов проверяем по тексту выше.", flush=True)
raise SystemExit(0 if report['passed'] == report['planned'] else 1)