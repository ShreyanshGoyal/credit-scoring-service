import json
import subprocess
import threading

import pytest
from agent_fixtures import UNIT, report, spec, world

from src.agent import desk, evaluate


@pytest.fixture
def running(tmp_path, monkeypatch):
    """A desk serving one small case, with every output under tmp_path."""
    case = spec([UNIT], id="secret-case-1") | {"split": "dev"}
    monkeypatch.setattr("src.agent.data.load_clients", lambda: world()[0])
    monkeypatch.setattr("src.agent.cardmodel.build_versions", lambda _: world()[1])
    for module in (desk, evaluate):
        monkeypatch.setattr(module, "RUN_DIR", tmp_path / "runs")
        monkeypatch.setattr(module, "load_specs", lambda split: [case])
    monkeypatch.setattr(desk, "PRIVATE", tmp_path / "desk")
    monkeypatch.setattr(desk, "SESSIONS", tmp_path / "desk/sessions.jsonl")
    client = tmp_path / "client"
    server = desk.Desk(0, str(client))
    client.write_text(desk.CLIENT.replace("%PORT%", str(server.server_port)))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def use(*args, stdin=""):
        return subprocess.run(["python3", str(client), *args], input=stdin, capture_output=True, text=True, check=True).stdout
    yield tmp_path, str(client), use, server
    server.shutdown()


def test_a_run_through_the_shell_client_uses_the_same_loop(running):
    tmp, _, use, _ = running
    token = desk.open_sessions("dev", "agent", "x", None, 1)[0]["token"]
    first = use(token, "start")
    assert "submit_report" in first and "ALERT-" in first and "secret-case-1" not in first and "thousands" not in first
    assert "not one JSON object" in use(token, "call", "golden_check", stdin="{oops")
    assert json.loads(use(token, "call", "drift_by_feature", stdin='{"hypothesis": "scale"}'))["step"] == 1
    bad = report(evidence=[{"claim": "PSI of credit_limit is 99.9", "step": 1}])
    assert "unsupported claims" in use(token, "call", "submit_report", stdin=json.dumps(bad))
    assert "session is over" in use(token, "call", "submit_report", stdin=json.dumps(report()))
    rec = json.loads((tmp / "runs/dev/x/secret-case-1.json").read_text())
    assert rec["grade"]["correct"] and rec["grade"]["first_unsupported"] == 1 and not rec["meta"]["audited"]
    assert desk.open_sessions("dev", "agent", "x", None, 1) == []
    assert use("nonsense", "start").strip() == "Unknown token."


def test_closing_a_deserted_session_scores_the_last_draft(running):
    tmp, _client, use, _ = running
    token = desk.open_sessions("dev", "agent", "x", None, 1)[0]["token"]
    use(token, "start")
    use(token, "call", "golden_check", stdin='{"hypothesis": "h"}')
    out = json.loads(use(token, "call", "submit_report", stdin=json.dumps(report(evidence=[{"claim": "AUC is 0.123", "step": 1}]))))
    assert out["submissions_left"] == 2
    s = running[3].session(token)
    assert s.handle({"op": "close"}) == "Closed."
    rec = json.loads((tmp / "runs/dev/x/secret-case-1.json").read_text())
    assert rec["run"]["status"] == "completed" and rec["grade"]["unsupported"] == 1
    assert "stopped without" in rec["run"]["stop_reason"]


def test_single_prompt_may_fix_a_malformed_report_but_not_its_claims(running):
    _, _, use, _ = running
    token = desk.open_sessions("dev", "single_snapshot", "y", None, 1)[0]["token"]
    use(token, "start")
    assert "at least 1" in use(token, "call", "submit_report", stdin=json.dumps(report(evidence=[])))
    bad = report(evidence=[{"claim": "AUC is 0.123", "step": 1}])
    assert "session is over" in use(token, "call", "submit_report", stdin=json.dumps(bad))


@pytest.mark.parametrize(("command", "ok"), [
    ("/d/desk abc start", True),
    ("/d/desk abc call run_sql <<'EOF'\n{\"query\": \"select 'a'; | && x\"}\nEOF", True),
    ("/d/desk abc call run_sql <<'EOF'\n{}\nEOF\nls", False),
    ("/d/desk abc call run_sql <<'EOF'\n{}\nEOF\nls <<'EOF'\n{}\nEOF", False),
    ("/d/desk abc call run_sql <<EOF\n$(ls)\nEOF", False),
    ("/d/desk abc start | cat", False),
    ("/d/desk other start", False),
    ("cat evals/cases/dev.json", False),
])
def test_only_the_desk_command_is_allowed(command, ok):
    assert desk.allowed(command, "abc", "/d/desk") is ok


@pytest.mark.parametrize(("extra", "kept"), [([], True), (["cat evals/cases/dev.json"], False)])
def test_audit_discards_runs_that_left_the_desk(running, extra, kept):
    tmp, client, use, _ = running
    token = desk.open_sessions("dev", "agent", "x", None, 1)[0]["token"]
    use(token, "start")
    use(token, "call", "golden_check", stdin='{"hypothesis": "h"}')
    use(token, "call", "submit_report", stdin=json.dumps(report(evidence=[{"claim": "nothing", "step": 1}])))
    rows = [{"type": "user", "message": {"content": f"Run {client} {token} start"}}]
    for i, c in enumerate([f"{client} {token} start", *extra]):
        rows.append({"type": "assistant", "timestamp": f"2026-12-22T00:00:0{i}Z", "message": {
            "id": f"m{i}", "model": "claude-x", "usage": {"input_tokens": 1, "output_tokens": 2},
            "content": [{"type": "tool_use", "name": "Bash", "input": {"command": c}}]}})
    (tmp / "agent-1.jsonl").write_text("\n".join(map(json.dumps, rows)))
    out = desk.audit(tmp, client)
    path = tmp / "runs/dev/x/secret-case-1.json"
    assert path.exists() is kept and out["clean"] == int(kept) and len(out["discarded"]) == int(not kept)
    if kept:
        rec = json.loads(path.read_text())
        assert rec["meta"]["model"] == "claude-x via Claude Code subagent" and rec["session"]["tokens"]["output"] == 2
