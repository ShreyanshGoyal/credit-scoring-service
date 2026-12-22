import json

import pytest
from agent_fixtures import UNIT, case, report, spec

from src.agent.gate import ApprovalGate, AuditLog, GateError
from src.agent.llm import GeminiModel, ScriptedModel
from src.agent.loop import Limits, investigate

DRIFT = ("drift_by_feature", {"hypothesis": "a field changed scale"})


def play(turns, limits=None):
    tools, alert = case(spec([UNIT]))
    model = ScriptedModel(turns)
    return investigate(alert, tools, model, limits), model


def test_runs_tools_then_accepts_a_supported_report():
    run, _ = play([[DRIFT], [("submit_report", report())]])
    assert run.status == "completed" and run.stop_reason is None
    assert run.trace[0]["hypothesis"] == "a field changed scale"
    assert run.unsupported == [] and run.submissions == 1


def test_unsupported_claim_is_sent_back_once_and_the_first_draft_is_counted():
    bad = report(evidence=[{"claim": "PSI of credit_limit is 99.9", "step": 1}])
    run, _ = play([[DRIFT], [("submit_report", bad)], [("submit_report", report())]])
    assert len(run.first_unsupported) == 1 and run.unsupported == [] and run.submissions == 2


def test_stubborn_unsupported_claims_stay_flagged():
    bad = report(evidence=[{"claim": "PSI of credit_limit is 99.9", "step": 1}])
    run, _ = play([[DRIFT], [("submit_report", bad)]])
    assert run.submissions == 3 and len(run.unsupported) == 1


def test_step_limit_forces_a_report():
    def query(history):
        return [("run_sql", {"hypothesis": "loop", "query": f"select {len(history)}"})]
    run, model = play([query], Limits(max_tool_calls=4))
    assert len(run.trace) == 4 and run.stop_reason == "tool calls limit"
    assert model.forced[-1] == "submit_report" and run.status == "inconclusive"


def test_cost_limit_stops_the_run(monkeypatch):
    monkeypatch.setattr("src.agent.loop.cost_usd", lambda *_: 1.0)
    run, _ = play([[DRIFT]])
    assert run.model_calls == 1 and run.stop_reason == "cost limit"


def test_repeated_call_is_not_run_twice():
    run, _ = play([[DRIFT], [DRIFT], [("submit_report", report())]])
    assert "identical to step 1" in run.trace[1]["result"]["error"]


def test_invalid_report_is_rejected():
    run, _ = play([[DRIFT], [("submit_report", report(causes=[]))]])
    assert run.report is None and run.status == "inconclusive"


REG = [{"version": "1.0.0", "status": "retired"}, {"version": "1.1.0", "status": "live"}]


def gate(kind, registry=REG):
    return ApprovalGate(report(recommended_actions=[{"type": kind, "target": "x", "rationale": "y"}]), registry)


def test_nothing_runs_without_approval():
    g = gate("rollback_model")
    assert g.proposals[1]["state"] == "pending"
    assert [e["event"] for e in g.log.events] == ["proposed"]
    g.decide(1, "reject", "Asha", "need more evidence")
    assert "executed" not in [e["event"] for e in g.log.events]


def test_approval_simulates_logs_and_cannot_be_replayed():
    g = gate("rollback_model")
    assert "SIMULATED" in g.decide(1, "approve", "Asha")["outcome"] and "1.0.0" in g.proposals[1]["outcome"]
    with pytest.raises(GateError):
        g.decide(1, "approve", "Asha")
    with pytest.raises(GateError):
        gate("retrain_model").decide(1, "approve", "  ")


def test_rollback_without_an_earlier_version_is_blocked():
    g = gate("rollback_model", [{"version": "1.0.0", "status": "live"}])
    assert g.proposals[1]["state"] == "blocked"
    with pytest.raises(GateError):
        g.decide(1, "approve", "Asha")


def test_edited_audit_log_is_detected():
    g = gate("retrain_model")
    g.decide(1, "approve", "Asha")
    assert AuditLog.intact(g.log.events)
    g.log.events[1]["approver"] = "someone else"
    assert not AuditLog.intact(g.log.events)


def test_gemini_client_speaks_the_interactions_api():
    """The real SDK against a local HTTP server: request shape, history round trip, usage and forced tool."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    genai = pytest.importorskip("google.genai")
    seen = []
    thought = {"type": "thought", "signature": "c2ln"}
    call = {"type": "function_call", "id": "a1", "name": "golden_check", "arguments": {"hypothesis": "h"}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"id": "i1", "status": "requires_action", "model": "gemini-3.8-flash", "steps": [thought, call],
                               "created": "2026-12-22T00:00:00Z", "updated": "2026-12-22T00:00:00Z",
                               "usage": {"total_input_tokens": 1000, "total_output_tokens": 20, "total_thought_tokens": 30}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = genai.Client(api_key="test", http_options={"base_url": f"http://127.0.0.1:{server.server_port}"})
        m = GeminiModel(client=client, attempts=1)
        history = [{"type": "user_input", "content": [{"type": "text", "text": "hi"}]}]
        tool = [{"type": "function", "name": "golden_check", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        t = m.turn("sys", history, tool)
        assert t.calls == [{"id": "a1", "name": "golden_check", "arguments": {"hypothesis": "h"}}]
        assert t.usage == {"input": 1000, "cached": 0, "output": 20, "thought": 30}
        history += [*t.steps, {"type": "function_result", "call_id": "a1", "name": "golden_check", "result": [{"type": "text", "text": "{}"}]}]
        m.turn("sys", history, tool, only="submit_report")
    finally:
        server.shutdown()
    first, second = seen
    assert first["store"] is False and first["system_instruction"] == "sys"
    assert second["input"][1]["signature"] == "c2ln" and second["input"][2]["id"] == "a1"
    assert second["generation_config"]["tool_choice"]["allowed_tools"]["tools"] == ["submit_report"]
