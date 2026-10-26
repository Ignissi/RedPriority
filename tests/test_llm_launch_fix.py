"""Regression checks for the observed native-run failures (no model-quality claims)."""
import copy
import json

import httpx
import pytest

from app import llm, settings

CO = {"inn": "9900000001", "name": "Компания", "okved": "services"}
GOAL = {"type": "expand", "what": "Новая мастерская"}
LABELS = {"form": {"cash": "Ремонт и запуск", "asset": "Своё помещение", "guar": "Гарантия банка", "liq": "Деньги на оборот"},
          "split": {"none": "Только целиком", "stages": "По очереди", "batches": "Партиями"},
          "repeat": {"once": "Один раз", "cycle": "Каждый сезон"},
          "effect": {"rev": "Новые клиенты", "save": "Меньше расходов", "keep": "Без сбоев"},
          "lag": {"0": "С первого дня", "1": "Через месяц", "3": "Через три месяца"},
          "pledge": {"self": "Станет залогом", "none": "Залогом не станет"}}
VALID = {"about": "Новая мастерская под ключ", "labels": LABELS, "valid": True, "related": True, "type": "expand", "category": "Новая точка", "reading": "Запуск бизнеса",
         "reasons": [{"code": "area", "label": "Мастерская в новом районе"}, {"code": "queue", "label": "Без очереди на ремонт"}], "clarify": "", "props": {"form": "cash", "split": "stages", "repeat": "once", "effect": "rev", "lag": "1", "pledge": "none"}}
STEPS = {"actions": [
    {"op": op, "what": what, "short": what, "why": "Подтверждает спрос", "cond": "Есть заказ", "unknown": "Условия заказа", "fit": []}
    for op, what in [("demand", "Подтвердить спрос"), ("part", "Выделить первую очередь")]],
    "next": [{"slot": s, "type": "working", "what": "Материалы для заказов", "why": "Продолжить работу"}
             for s in llm.SLOTS]}


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(settings, "LLM_URL", "http://model.test/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "test-qwen35")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(llm, "STORE", None)
    llm._mem.clear()


@pytest.mark.parametrize('provider', ['openai', 'ollama'])
def test_truncation_retries_complete_request_once(monkeypatch, provider):
    calls = []
    monkeypatch.setattr(settings, 'LLM_PROVIDER', provider)
    def post(url, **kwargs):
        calls.append(kwargs['json'])
        finish = 'length' if len(calls) == 1 else 'stop'
        # Even syntactically valid JSON must not hide a server-reported truncation.
        message = {'content': json.dumps(STEPS)}
        body = {'choices': [{'finish_reason': finish, 'message': message}]} if provider == 'openai' else {
            'done_reason': finish, 'message': message}
        return httpx.Response(200, request=httpx.Request('POST', url), json=body)
    monkeypatch.setattr(httpx, 'post', post)
    answer = llm.candidate_steps(CO, GOAL)
    assert answer['state'] == 'ok' and len(answer['next']) == 3
    budgets = [p['max_tokens'] if provider == 'openai' else p['options']['num_predict'] for p in calls]
    assert budgets == [2400, 3600]


def test_repeated_truncation_is_error_and_not_cached(monkeypatch):
    calls = []
    def post(url, **kwargs):
        calls.append(kwargs)
        return httpx.Response(200, request=httpx.Request('POST', url), json={
            'choices': [{'finish_reason': 'length', 'message': {'content': '{"actions":['}}]})
    monkeypatch.setattr(httpx, 'post', post)
    answer = llm.candidate_steps(CO, GOAL)
    assert len(calls) == 2 and answer['state'] == 'error'
    assert 'лимиту токенов' in answer['reason']
    assert not llm._mem


@pytest.mark.parametrize('field', ['about', 'valid', 'related', 'type', 'props', 'labels', 'reasons', 'reading', 'category', 'clarify'])
def test_missing_goal_field_is_not_success(monkeypatch, field):
    answer = copy.deepcopy(VALID); del answer[field]
    monkeypatch.setattr(llm, '_chat', lambda *args: answer)
    assert llm.understand_goal(CO, GOAL)['state'] == 'error'


@pytest.mark.parametrize('field,value', [('valid', 'true'), ('related', 'yes'), ('type', 'invented'), ('props', []), ('reasons', ['invented'])])
def test_invalid_goal_field_is_not_success(monkeypatch, field, value):
    answer = copy.deepcopy(VALID); answer[field] = value
    monkeypatch.setattr(llm, '_chat', lambda *args: answer)
    assert llm.understand_goal(CO, GOAL)['state'] == 'error'


@pytest.mark.parametrize('damage', ['missing_next', 'missing_slot', 'duplicate_slot', 'single_action', 'bad_action_type', 'bad_next_type'])
def test_incomplete_steps_rejected(monkeypatch, damage):
    answer = copy.deepcopy(STEPS)
    if damage == 'missing_next': del answer['next']
    elif damage == 'missing_slot': answer['next'].pop()
    elif damage == 'duplicate_slot': answer['next'][2]['slot'] = 'now'
    elif damage == 'single_action': answer['actions'].pop()
    elif damage == 'bad_action_type': answer['actions'][0]['unknown'] = {}
    elif damage == 'bad_next_type': answer['next'][0]['why'] = []
    monkeypatch.setattr(llm, '_chat', lambda *args: answer)
    assert llm.candidate_steps(CO, GOAL)['state'] == 'error'


def test_complete_goal_is_returned_without_overriding_model(monkeypatch):
    # A wrong form remains wrong for the live checker; expected answers are never injected.
    answer = copy.deepcopy(VALID); answer['props']['form'] = 'asset'
    monkeypatch.setattr(llm, '_chat', lambda *args: answer)
    assert llm.understand_goal(CO, GOAL)['props']['form'] == 'asset'


def test_cache_distinguishes_suffix_reason_and_model(monkeypatch):
    prefix = 'Длинное описание ' * 10
    a = llm.key_of('parse', '-', '-', prefix + 'сумма 500000')
    assert a != llm.key_of('parse', '-', '-', prefix + 'сумма 900000')
    b = llm.key_of('goal', CO['inn'], 'expand', GOAL['what'], 'new')
    assert b != llm.key_of('goal', CO['inn'], 'expand', GOAL['what'], 'replace')
    monkeypatch.setattr(settings, 'LLM_MODEL', 'test-qwen38')
    assert b != llm.key_of('goal', CO['inn'], 'expand', GOAL['what'], 'new')


def test_cache_still_reuses_same_goal(monkeypatch):
    """One goal — one reading, whichever reason chip is tapped: the screen and the server read the same answer
    (a reason-dependent key let the server ask again and plan on another reading than the screen's)."""
    calls = []
    def chat(*args): calls.append(args); return copy.deepcopy(VALID)
    monkeypatch.setattr(llm, '_chat', chat)
    first = llm.understand_goal(CO, dict(GOAL, why='new'))
    assert llm.understand_goal(CO, dict(GOAL, why='replace')) == first
    assert dict(llm.cached('goal', CO['inn'], '-', GOAL['what']), fits=True) == first   # keyed by the words: the tile is compared per request
    assert len(calls) == 1 and first['related'] is True and first['reasons'] == ['area', 'queue']


def test_bad_buttons_get_one_named_correction(monkeypatch):
    """A button the model left empty or wrote in digits is asked again by name — once; the second answer is used as is."""
    bad = copy.deepcopy(VALID); bad['labels']['lag']['3'] = '3'; bad['reasons'][0]['label'] = ''; bad['labels']['form']['liq'] = 'Деньги на оборот (не подходит)'
    calls = []
    def chat(system, user, schema, n): calls.append(user); return copy.deepcopy(bad if len(calls) == 1 else VALID)
    monkeypatch.setattr(llm, '_chat', chat)
    a = llm.understand_goal(CO, GOAL)
    assert a['state'] == 'ok' and len(calls) == 2 and 'labels.lag.3' in calls[1] and 'reasons.area.label' in calls[1] and 'labels.form.liq' in calls[1]
    assert a['labels']['form']['asset'] == 'Своё помещение' and a['reason_labels']['area'] == 'Мастерская в новом районе'


def test_bad_buttons_twice_is_an_error_not_a_stock_phrase(monkeypatch):
    bad = copy.deepcopy(VALID); bad['labels']['form']['asset'] = bad['labels']['form']['cash']
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(bad))
    a = llm.understand_goal(CO, GOAL)
    assert a['state'] == 'error' and not llm._mem


def test_goal_schema_asks_what_first():
    """The model writes what the business gets before it decides the properties (the grammar follows this order)."""
    order = list(llm.GOAL_SCHEMA['properties'])
    assert order.index('about') < order.index('reading') < order.index('props')


def test_inconsistent_props_get_one_named_correction(monkeypatch):
    """Oak barrels read as «batches, every turnover» (an asset the engine would put on a revolving line) are sent back
    with the rule named; the second, consistent answer is used. Nothing is patched silently."""
    bad = copy.deepcopy(VALID); bad['props'].update(form='asset', split='batches', repeat='cycle', pledge='self')
    calls = []
    def chat(system, user, schema, n): calls.append(user); return copy.deepcopy(bad if len(calls) == 1 else VALID)
    monkeypatch.setattr(llm, '_chat', chat)
    a = llm.understand_goal(CO, GOAL)
    assert a['state'] == 'ok' and len(calls) == 2 and 'split=batches' in calls[1] and 'repeat=cycle' in calls[1]
    assert a['props'] == VALID['props']
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(bad))
    llm._mem.clear()
    assert llm.understand_goal(CO, GOAL)['state'] == 'error'


def test_tile_is_compared_in_code_not_by_the_model(monkeypatch):
    """The first reading never sees the tapped tile: the same words give one reading, and «fits» is the code's comparison of
    the model's tile with the tapped one — the model cannot bend a goal to a tile and then approve its own bending."""
    calls = []
    def chat(system, user, schema, n): calls.append(user); return copy.deepcopy(VALID)
    monkeypatch.setattr(llm, '_chat', chat)
    a = llm.understand_goal(CO, dict(GOAL, type='equipment'))
    b = llm.understand_goal(CO, dict(GOAL, type='expand'))
    assert len(calls) == 1 and 'плитка' not in calls[0].split('КАК ЧИТАТЬ ЦЕЛЬ')[0], 'one reading for the words, no tile in the data'
    assert a['type_hint'] == 'expand' and a['fits'] is False and b['fits'] is True
    assert a['props'] == b['props'] and a['labels'] == b['labels']


def test_confirmed_tile_is_a_second_reading(monkeypatch):
    """«Оставить» — the client insists on the tile: a second reading under it, keyed apart from the first."""
    calls = []
    def chat(system, user, schema, n):
        calls.append(user)
        return copy.deepcopy(dict(VALID, type='equipment' if len(calls) == 2 else 'expand'))
    monkeypatch.setattr(llm, '_chat', chat)
    first = llm.understand_goal(CO, dict(GOAL, type='equipment'))
    kept = llm.understand_goal(CO, dict(GOAL, type='equipment'), confirm=True)
    assert len(calls) == 2 and 'подтвердил' in calls[1] and 'оборудование' in calls[1]
    assert first['fits'] is False and kept['fits'] is True and kept['type_hint'] == 'equipment' and kept['confirmed'] is True


def test_invalid_goal_carries_nothing_invented(monkeypatch):
    """Not a goal («ыыыыы хелп»): valid=false comes first, and no buttons or reasons stand behind it — only the question."""
    bad = copy.deepcopy(VALID); bad.update(valid=False, clarify='', about='станки и машины')
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(bad))
    a = llm.understand_goal(CO, GOAL)
    assert a['state'] == 'ok' and a['valid'] is False and a['labels'] == {} and a['reasons'] == [] and a['clarify']
    order = list(llm.GOAL_SCHEMA['properties'])
    assert order.index('valid') < order.index('type') < order.index('about') < order.index('props')
