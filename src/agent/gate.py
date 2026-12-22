"""
Human approval gate. The agent can only propose. Nothing runs without a named
person's decision, execution is simulated, and every event joins a hash chain so
that a later edit to the log is detectable.
"""
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

DISRUPTIVE = {"rollback_model", "retrain_model", "fix_upstream_feed"}
SIMULATED = {"rollback_model": "SIMULATED: traffic would return to version {version}",
             "retrain_model": "SIMULATED: a retraining job would be queued for review",
             "fix_upstream_feed": "SIMULATED: a ticket would be opened with the owner of the feed ({target})",
             "wait_for_labels": "SIMULATED: performance alerts would be paused until outcomes arrive",
             "escalate": "SIMULATED: the case would be passed to a person with the report ({target})",
             "no_action": "SIMULATED: the alert would be closed"}


class GateError(ValueError):
    pass


class AuditLog:
    def __init__(self, path: Path | None = None):
        self.path, self.events = path, []

    def add(self, event: str, **data) -> dict:
        prev = self.events[-1]["hash"] if self.events else "0" * 16
        body = {"n": len(self.events) + 1, "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "event": event, **data, "prev": prev}
        body["hash"] = self._digest(body)
        self.events.append(body)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(body) + "\n")
        return body

    @staticmethod
    def _digest(body: dict) -> str:
        clean = {k: v for k, v in body.items() if k != "hash"}
        return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def intact(cls, events: list[dict]) -> bool:
        prev = "0" * 16
        for e in events:
            if e["prev"] != prev or cls._digest(e) != e["hash"]:
                return False
            prev = e["hash"]
        return True


class ApprovalGate:
    """Proposals from one report. `registry` is the model registry the run saw."""

    def __init__(self, report: dict, registry: list[dict], log: AuditLog | None = None):
        self.log = log or AuditLog()
        self.registry = registry
        self.proposals = {}
        for i, action in enumerate(report["recommended_actions"], 1):
            p = {"id": i, **action, "state": "pending"}
            blocked = self._blocked(action)
            if blocked:
                p |= {"state": "blocked", "blocked_reason": blocked}
            self.proposals[i] = p
            self.log.add("proposed", proposal=i, action=action["type"], target=action["target"], state=p["state"])

    def _previous_version(self):
        old = [r for r in self.registry if r["status"] == "retired"]
        return old[-1]["version"] if old else None

    def _blocked(self, action) -> str | None:
        if action["type"] not in SIMULATED:
            return "unknown action"
        if action["type"] == "rollback_model" and self._previous_version() is None:
            return "there is no earlier version to return to"
        return None

    def decide(self, proposal_id: int, decision: str, approver: str, reason: str = "") -> dict:
        p = self.proposals.get(proposal_id)
        if p is None:
            raise GateError("unknown proposal")
        if p["state"] != "pending":
            raise GateError(f"proposal is already {p['state']}")
        if decision not in ("approve", "reject"):
            raise GateError("decision must be approve or reject")
        if not approver.strip():
            raise GateError("a named approver is required")
        p["state"] = "approved" if decision == "approve" else "rejected"
        self.log.add("decision", proposal=proposal_id, decision=p["state"], approver=approver.strip()[:80], reason=reason[:300])
        if p["state"] == "approved":
            p["outcome"] = SIMULATED[p["type"]].format(version=self._previous_version(), target=p["target"])
            self.log.add("executed", proposal=proposal_id, simulated=True, outcome=p["outcome"])
        return p
