"""
Read-only demo of the incident agent. It replays saved runs and never calls a
model, so it needs no API key and visitors cannot spend anything. The approval
step runs the real gate code on the recorded report; its result is returned to
the caller and not stored.
"""
import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.agent.gate import ApprovalGate, GateError

HERE = Path(__file__).parent
MAX_BODY = 8000
router = APIRouter()


def runs_dir() -> Path:
    return Path(os.getenv("AGENT_RUNS_DIR", HERE / "recorded_runs"))


def _load(run_id: str) -> dict:
    if not re.fullmatch(r"[a-z0-9-]{1,40}", run_id):
        raise HTTPException(404, "unknown run")
    path = runs_dir() / f"{run_id}.json"
    if not path.is_file():
        raise HTTPException(404, "unknown run")
    return json.loads(path.read_text())


def _registry(record: dict) -> list[dict]:
    for step in record["run"]["trace"]:
        if step["tool"] == "model_history" and "registry" in step["result"]:
            return step["result"]["registry"]
    return record.get("registry", [])


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal: int = Field(ge=1, le=3)
    decision: str = Field(pattern="^(approve|reject)$")
    approver: str = Field(min_length=1, max_length=80)
    reason: str = Field("", max_length=300)


class Decisions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decisions: list[Decision] = Field(max_length=3)


@router.get("/agent", include_in_schema=False)
def agent_page():
    return FileResponse(HERE / "static" / "agent.html")


@router.get("/agent/runs")
def list_runs():
    """Recorded investigations available for replay."""
    out = []
    for path in sorted(runs_dir().glob("*.json")) if runs_dir().is_dir() else []:
        rec = json.loads(path.read_text())
        if "run" in rec:
            out.append({"id": path.stem, "title": rec["title"], "alert": rec["run"]["alert"], "scripted": rec["meta"]["scripted"],
                        "model": rec["meta"]["model"], "recorded": rec["meta"]["at"][:10]})
    return out


@router.get("/agent/runs/{run_id}")
def get_run(run_id: str):
    rec = _load(run_id)
    gate = ApprovalGate(rec["run"]["report"], _registry(rec)) if rec["run"]["report"] else None
    return {**rec, "proposals": list(gate.proposals.values()) if gate else []}


@router.post("/agent/runs/{run_id}/decisions")
async def decide(run_id: str, request: Request):
    """Apply a person's decisions to a recorded report. Actions are simulated and nothing is stored."""
    # Parsed here because the default error reply echoes the input, and fails on values JSON cannot write, such as 1e999.
    raw = await request.body()
    try:
        body = Decisions.model_validate_json(raw if len(raw) <= MAX_BODY else b"")
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['type']}" for x in e.errors()[:3])) from e
    rec = _load(run_id)
    if not rec["run"]["report"]:
        raise HTTPException(409, "this run has no report")
    gate = ApprovalGate(rec["run"]["report"], _registry(rec))
    try:
        for d in body.decisions:
            gate.decide(d.proposal, d.decision, d.approver, d.reason)
    except GateError as e:
        raise HTTPException(409, str(e)) from e
    return {"proposals": list(gate.proposals.values()), "audit_log": gate.log.events}
