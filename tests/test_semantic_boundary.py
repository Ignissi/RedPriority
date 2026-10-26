"""The category selector cannot bypass or replace the semantic interpretation."""
import copy

import pytest
from fastapi import HTTPException

from app import llm, settings
from app.conveyor import service as svc
from test_llm_launch_fix import VALID, STEPS, CO, GOAL


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(settings, 'LLM_URL', 'http://model.test/v1')
    monkeypatch.setattr(llm, 'STORE', None)
    llm._mem.clear()


def test_confirmation_cannot_overwrite_a_disagreeing_model(monkeypatch):
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(VALID))
    a = llm.understand_goal(CO, dict(GOAL, type='equipment'), confirm=True)
    assert a['valid'] is False and a['confirmed'] is False
    assert a['type_hint'] == 'expand' and a['clarify'] and not a['props']


def test_invalid_answer_does_not_require_invented_properties(monkeypatch):
    bad = dict(VALID, valid=False, props={}, labels={}, reasons=[], about='станки')
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(bad))
    a = llm.understand_goal(CO, GOAL)
    assert a['state'] == 'ok' and a['valid'] is False
    assert a['props'] == {} and a['about'] == '' and a['labels'] == {} and a['reasons'] == []


def test_invalid_goal_cannot_reach_steps_even_with_confirm(monkeypatch):
    bad = dict(VALID, valid=False)
    calls = []
    def chat(system, user, schema, n):
        calls.append(schema)
        return copy.deepcopy(STEPS if schema is llm.STEPS_SCHEMA else bad)
    monkeypatch.setattr(llm, '_chat', chat)
    a = svc.ai_steps('7700000007', dict(GOAL, amount=1e6, confirm=True))
    assert a['state'] == 'ok' and a['rows'] == [] and a['next'] == []
    assert calls == [llm.GOAL_SCHEMA]


def test_route_uses_meaning_not_accidental_tile(monkeypatch):
    reading = dict(VALID, type='expand', props=dict(VALID['props'], form='asset', pledge='self'))
    monkeypatch.setattr(llm, '_chat', lambda *args: copy.deepcopy(reading))
    goal = dict(GOAL, what='Второй этаж', amount=3e6)
    a = svc.plan('7700000007', dict(goal, type='equipment'))
    b = svc.plan('7700000007', dict(goal, type='expand'))
    assert a['red']['key'] == b['red']['key'] and a['red']['P'] == b['red']['P']
    assert 'ls' not in a['red']['all']


def test_unavailable_gate_cannot_be_bypassed_by_manual_properties(monkeypatch):
    monkeypatch.setattr(svc, 'goal_reading', lambda *args: {'state': 'down'})
    with pytest.raises(HTTPException) as e:
        svc.plan('7700000007', dict(GOAL, amount=1e6, over=VALID['props']))
    assert e.value.status_code == 503


def test_steps_reuse_semantic_reading_across_selected_tiles(monkeypatch):
    prompts = []
    def chat(system, user, schema, n):
        prompts.append((schema, user))
        return copy.deepcopy(STEPS if schema is llm.STEPS_SCHEMA else VALID)
    monkeypatch.setattr(llm, '_chat', chat)
    goal = dict(GOAL, amount=1e6)
    a = svc.ai_steps('7700000007', dict(goal, type='equipment'))
    b = svc.ai_steps('7700000007', dict(goal, type='working'))
    assert a == b and len(prompts) == 2
    step_prompt = prompts[1][1]
    assert 'Принятое чтение цели' in step_prompt and VALID['about'] in step_prompt
    assert '"плитка цели"' not in step_prompt


def test_confirmed_steps_have_a_separate_interpretation_cache(monkeypatch):
    calls = []
    def chat(system, user, schema, n):
        calls.append(schema)
        if schema is llm.GOAL_SCHEMA:
            return copy.deepcopy(dict(VALID, type='equipment' if 'Клиент подтвердил' in user else 'expand'))
        return copy.deepcopy(STEPS)
    monkeypatch.setattr(llm, '_chat', chat)
    g = dict(GOAL, type='equipment', amount=1e6)
    svc.ai_steps('7700000007', g)
    svc.ai_steps('7700000007', dict(g, confirm=True))
    assert calls == [llm.GOAL_SCHEMA, llm.STEPS_SCHEMA, llm.GOAL_SCHEMA, llm.STEPS_SCHEMA]
