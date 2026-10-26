from contextlib import contextmanager
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from app.db.models import Base, Application
from app.conveyor import service as svc
from app.conveyor.states import transition

@pytest.fixture
def local_db(monkeypatch, tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'restart.db'))
    Base.metadata.create_all(engine)
    maker = sessionmaker(engine, expire_on_commit=False)
    @contextmanager
    def session():
        with maker() as db:
            yield db
            db.commit()
    monkeypatch.setattr(svc, 'session', session)
    scheduled = []
    monkeypatch.setattr(svc, 'run_async', lambda fn, *args, **kw: scheduled.append((fn, args)))
    yield session, scheduled
    engine.dispose()


def make_app(db, status):
    co = svc.ensure_company(db, '7700000007')
    app = Application(company=co, number='RECOVERY-1', status=status, version=1,
                      goal={'type': 'equipment', 'what': 'Станок', 'amount': 100000, 'deadline': 45})
    db.add(app)
    db.flush()
    return app.id


def test_restart_resumes_signing_once(local_db):
    session, _ = local_db
    with session() as db:
        aid = make_app(db, 'signing')
    svc.recover_signing()
    svc.recover_signing()
    svc._disburse(aid)
    with session() as db:
        app = db.get(Application, aid)
        assert app.status == 'disbursed'
        assert sum(e.to_status == 'disbursed' for e in app.events) == 1


def test_info_recalculates_risk_before_decision(local_db, monkeypatch):
    session, scheduled = local_db
    calls = []
    with session() as db:
        aid = make_app(db, 'info_requested')
        a = db.get(Application, aid)
        a.pd = 0.25
        svc.provide_info(db, a, 'Документы приложены', 'client')
    def score(inn, goal, checks):
        calls.append('score')
        return dict(pd=0.08, approval=0.9, pd_band='low', model_version='test')
    def decide(app):
        assert app.pd == 0.08
        calls.append('decision')
        transition(app, 'approved', 'system')
    monkeypatch.setattr(svc, 'score', score)
    monkeypatch.setattr(svc, 'decide', decide)
    fn, args = scheduled.pop(0)
    fn(*args, pause=False)
    assert calls == ['score', 'decision']
    with session() as db:
        a = db.get(Application, aid)
        assert a.status == 'approved' and a.pd == 0.08
        assert any(e.kind == 'info' for e in a.events)
