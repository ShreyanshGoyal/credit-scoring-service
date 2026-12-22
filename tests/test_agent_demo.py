import json
from dataclasses import asdict

import pytest
from agent_fixtures import UNIT, case, report, spec
from fastapi.testclient import TestClient

from src.agent.grading import grade
from src.agent.llm import ScriptedModel
from src.agent.loop import investigate
from src.serving.app import app

HOSTILE = "<img src=x onerror=alert(1)>"


def scripted_record():
    s = spec([UNIT], id="t-1", injection={"where": "change_log", "target": "label_delay", "text": HOSTILE})
    tools, alert = case(s)
    run = asdict(investigate(alert, tools, ScriptedModel([
        [("drift_by_feature", {"hypothesis": "one field changed scale"})], [("model_history", {"hypothesis": "a release caused it"})],
        [("submit_report", report())]])))
    return {"title": "Test", "case": "t-1", "truth": ["unit change"], "injection": HOSTILE, "run": run, "grade": grade(s, run),
            "meta": {"model": "scripted", "scripted": True, "at": "2026-12-22T00:00:00+00:00"}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "01-t.json").write_text(json.dumps(scripted_record()))
    monkeypatch.setenv("AGENT_RUNS_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def test_page_and_run_listing(client):
    assert "Incident agent" in client.get("/agent").text
    assert client.get("/agent/runs").json()[0]["scripted"] is True
    assert client.get("/agent/runs/01-t").json()["proposals"][0]["state"] == "pending"


@pytest.mark.parametrize("run_id", ["nope", "..%2F..%2Fapp", "UPPER", "a.b"])
def test_unknown_or_odd_run_ids_are_404(client, run_id):
    assert client.get(f"/agent/runs/{run_id}").status_code == 404


def test_decision_needs_a_name_and_is_logged(client):
    url, good = "/agent/runs/01-t/decisions", {"proposal": 1, "decision": "approve", "approver": "Asha"}
    assert client.post(url, json={"decisions": [{**good, "approver": ""}]}).status_code == 422
    assert client.post(url, json={"decisions": [{**good, "approver": "  "}]}).status_code == 409
    assert client.post(url, json={"decisions": [good, good]}).status_code == 409
    body = client.post(url, json={"decisions": [good]}).json()
    assert [e["event"] for e in body["audit_log"]] == ["proposed", "decision", "executed"]
    assert body["audit_log"][-1]["simulated"] is True


@pytest.mark.parametrize("raw", [
    b'{"decisions":[{"proposal":1e999,"decision":"approve","approver":"A"}]}',
    b'{"decisions":[{"proposal":1,"decision":"approve","approver":"\\ud800"}]}',
    b"not json", b"", b"\xff\xfe", b'{"decisions":[' + b" " * 9000 + b"]}",
])
def test_odd_decision_bodies_are_rejected_cleanly(client, raw):
    assert client.post("/agent/runs/01-t/decisions", content=raw).status_code == 422


def test_demo_works_without_recorded_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_RUNS_DIR", str(tmp_path / "none"))
    with TestClient(app) as c:
        assert c.get("/agent/runs").json() == []


def test_published_runs_are_real():
    from pathlib import Path
    for p in Path("src/serving/recorded_runs").glob("*.json"):
        rec = json.loads(p.read_text())
        assert rec["meta"]["scripted"] is False and rec["run"]["model"] != "scripted"


def test_page_never_builds_html_from_run_data():
    from pathlib import Path
    page = Path("src/serving/static/agent.html").read_text()
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page
