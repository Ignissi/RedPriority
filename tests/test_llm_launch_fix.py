"""Regression checks for the observed native-run failures (no model-quality claims)."""
import copy
import json

import httpx
import pytest

from app import llm, settings

CO = {"inn": "9900000001", "name": "Компания", "okved": "services"}
GOAL = {"type": "expand", "what": "Новая мастерская"}
VALID = {"valid": True, "related": True, "fits": True, "type": "expand", "category": "Новая точка", "reading": "Запуск бизнеса",
         "reasons": ["area", "queue"], "clarify": "", "props": {"form": "cash", "split": "stages", "repeat": "once", "effect": "rev", "lag": "1", "pledge": "none"}}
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


@pytest.mark.parametrize('field', ['valid', 'related', 'fits', 'type', 'props', 'reasons', 'reading', 'category', 'clarify'])
def test_missing_goal_field_is_not_success(monkeypatch, field):
    answer = copy.deepcopy(VALID); del answer[field]
    monkeypatch.setattr(llm, '_chat', lambda *args: answer)
    assert llm.understand_goal(CO, GOAL)['state'] == 'error'


@pytest.mark.parametrize('field,value', [('valid', 'true'), ('related', 'yes'), ('fits', 1), ('type', 'invented'), ('props', []), ('reasons', ['invented'])])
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
    assert llm.cached('goal', CO['inn'], GOAL['type'], GOAL['what']) == first
    assert len(calls) == 1 and first['related'] is True and first['reasons'] == ['area', 'queue']
