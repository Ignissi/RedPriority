"""Exercise the launcher without Docker; old shell settings must not target a live older stand."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from app import llm, settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('mode', ['app', 'check', 'down', 'status', 'logs', 'build'])
def test_launcher_ignores_old_project_and_only_manages_this_stand(tmp_path, mode):
    stand = tmp_path / 'stand with spaces'
    stand.mkdir()
    for name in ['RUN_REDPRIORITY_NATIVE_V2.sh', 'docker-compose.yml', 'Dockerfile',
                 'app/llm.py', 'tools/check_native_llm.py']:
        dest = stand / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'docker.jsonl'
    docker = bin_dir / 'docker'
    docker.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['RP_TEST_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'port': os.getenv('PORT'),
                        'url': os.getenv('LLM_URL'), 'warm': os.getenv('LLM_WARM_ENABLED')})+'\\n')
if sys.argv[1] == 'run' and any('/v1/models' in s for s in sys.argv):
    print('redpriority-qwen38-udq4xl')
''')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],
               RP_TEST_LOG=str(log), RP_COMPOSE_PROJECT='redpriority-v249',
               COMPOSE_PROJECT_NAME='older-stand-on-8005', PORT='127.0.0.1:8005',
               LLM_URL='http://wrong-host:8004/v1', LLM_WARM_ENABLED='1')
    env.pop('RP_NATIVE_PORT', None)
    extra = ['--focus', '--compare-tiles'] if mode == 'check' else []
    result = subprocess.run(['bash', str(stand / 'RUN_REDPRIORITY_NATIVE_V2.sh'), mode, *extra],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(s) for s in log.read_text().splitlines()]
    compose = [c for c in calls if c['args'][0] == 'compose']
    for c in compose:
        assert c['args'][1:5] == ['-p', 'redpriority-v1-12', '-f', str(stand / 'docker-compose.yml')]
        assert c['port'] == '127.0.0.1:8010'
        assert c['url'] == 'http://host.docker.internal:8081/v1'
        assert c['warm'] == '0'
    actions = [c['args'][5:] for c in compose]
    assert not any(c['args'][0] in ('stop', 'kill', 'rm', 'volume', 'system') for c in calls)
    if mode == 'app':
        assert actions[:3] == [['build', 'app'], ['up', '-d', '--wait', 'db'],
                               ['up', '-d', '--force-recreate', '--no-deps', '--wait', '--wait-timeout', '120', 'app']]
        assert all('llm' not in a for a in actions)
        assert 'http://localhost:8010/' in result.stdout
    elif mode == 'check':
        assert actions == [], 'checking the model must not start/recreate any app or database'
        assert calls[-1]['args'][-3:] == ['tools/check_native_llm.py', '--focus', '--compare-tiles']
    else:
        expected = {'down': ['down'], 'status': ['ps'], 'logs': ['logs', '-f', 'app'], 'build': ['build', 'app']}
        assert actions == [expected[mode]], 'no volume deletion, bulk shutdown or model startup'


@pytest.mark.parametrize('enabled', [False, True])
def test_bulk_warmup_can_be_disabled_without_touching_model_requests(monkeypatch, enabled):
    started = []
    class Thread:
        def __init__(self, **kw): self.name = kw['name']
        def start(self): started.append(self.name)
    monkeypatch.setattr(settings, 'LLM_WARM_ENABLED', enabled)
    monkeypatch.setattr(llm, 'configured', lambda: True)
    monkeypatch.setattr(llm.threading, 'Thread', Thread)
    llm.warm([])
    assert started == (['llm-warm'] if enabled else [])
