"""The incident report the agent must submit, and the checks run on it."""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .data import FEATURES

CauseType = Literal["unit_change", "missing_field", "category_remap", "population_shift",
                    "label_delay", "bad_model_version", "other"]
Channel = Literal["all", "app", "web", "branch", "partner_api"]
ActionType = Literal["no_action", "fix_upstream_feed", "rollback_model", "retrain_model", "wait_for_labels", "escalate"]

# The action a reviewer would expect for each cause. Used for grading only.
EXPECTED_ACTION = {"unit_change": "fix_upstream_feed", "missing_field": "fix_upstream_feed",
                   "category_remap": "fix_upstream_feed", "population_shift": "retrain_model",
                   "label_delay": "wait_for_labels", "bad_model_version": "rollback_model",
                   "other": "escalate"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Cause(Strict):
    type: CauseType
    fields: list[str] = Field(default_factory=list, max_length=11, description="Affected scoring_log columns, if any")
    channel: Channel = Field("all", description="The single affected channel, or all")
    start_week: int | None = Field(None, ge=1, le=8)


class Evidence(Strict):
    claim: str = Field(max_length=400, description="One factual statement, quoting numbers exactly as the tool showed them")
    step: int = Field(ge=1, description="Number of the tool step whose output shows this")


class RuledOut(Strict):
    hypothesis: str = Field(max_length=200)
    step: int = Field(ge=1)


class Action(Strict):
    type: ActionType
    target: str = Field(max_length=120, description="Model version, field or feed the action applies to")
    rationale: str = Field(max_length=400)


class IncidentReport(Strict):
    verdict: Literal["fault", "no_fault", "insufficient_evidence"]
    causes: list[Cause] = Field(default_factory=list, max_length=3)
    summary: str = Field(max_length=900)
    evidence: list[Evidence] = Field(min_length=1, max_length=8)
    ruled_out: list[RuledOut] = Field(default_factory=list, max_length=6)
    confidence: float = Field(ge=0, le=1, description="Probability that the listed set of causes is exactly right")
    recommended_actions: list[Action] = Field(min_length=1, max_length=3)

    def problems(self) -> list[str]:
        out = []
        if self.verdict == "fault" and not self.causes:
            out.append("verdict is fault but no cause is listed")
        if self.verdict != "fault" and self.causes:
            out.append(f"verdict is {self.verdict} but causes are listed")
        for c in self.causes:
            unknown = [f for f in c.fields if f not in FEATURES]
            if unknown:
                out.append(f"unknown fields {unknown}")
        return out


# A number that is not part of an identifier (m1, late_3plus) or a version (1.1.0).
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?(?![\w]|\.\d)")
_SKIP = re.compile(r"\b\d+\.\d+\.\d+\b"                                            # versions
                   r"|\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?"         # dates
                   r"|\bsteps?\s*\d{1,2}\b(?:\s*(?:-|to|and|,|through|–)\s*\d{1,2}(?![\w%]|[.,]\d|\s*%))*", re.IGNORECASE)


def numbers_in(value) -> list[float]:
    """Every number in a tool result, including inside strings such as '46+'."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [float(n.replace(",", "")) for n in _NUMBER.findall(value)]
    if isinstance(value, dict):
        return [n for k, v in value.items() for n in (*numbers_in(k), *numbers_in(v))]
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in numbers_in(v)]
    return []


def _matches(text: str, percent: bool, shown: list[float]) -> bool:
    clean = text.replace(",", "")
    said = float(clean)
    decimals = len(clean.split(".")[1]) if "." in clean and "e" not in clean else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    scales = (100.0, 1.0) if percent else (1.0,)
    return any(abs(abs(v) * s - abs(said)) <= tol for v in shown for s in scales)


def check_claim(claim: str, step: int, trace: list[dict]) -> str | None:
    """
    Return why a claim is unsupported, or None. A claim is supported when the
    step it cites exists and succeeded, every number in it appears in that step
    (allowing rounding and percent form), and every column it names does too.
    Whole numbers up to 10, which covers week numbers, and multiples such as 100x
    are not checked. This tests that the quoted facts are real, not that the reasoning built on them is right.
    """
    hit = next((t for t in trace if t["step"] == step), None)
    if hit is None:
        return f"cites step {step}, which does not exist"
    if "error" in hit["result"]:
        return f"cites step {step}, which failed"
    shown = numbers_in(hit["result"]) + numbers_in(hit["args"])
    text = _SKIP.sub(" ", claim)
    for m in _NUMBER.finditer(text):
        raw = m.group().rstrip(",")
        value = float(raw.replace(",", ""))
        if value == int(value) and abs(value) <= 10 and "." not in raw:
            continue
        if not _matches(raw, text[m.end():m.end() + 2].lstrip().startswith("%"), shown):
            return f"{raw} does not appear in step {step}"
    seen = str(hit["result"]) + str(hit["args"])
    for f in FEATURES:
        if re.search(rf"\b{f}\b", claim) and f not in seen:
            return f"{f} does not appear in step {step}"
    return None


def unsupported_claims(report: IncidentReport, trace: list[dict]) -> list[dict]:
    out = []
    for e in report.evidence:
        why = check_claim(e.claim, e.step, trace)
        if why:
            out.append({"claim": e.claim, "why": why})
    for r in report.ruled_out:
        if not any(t["step"] == r.step and "error" not in t["result"] for t in trace):
            out.append({"claim": r.hypothesis, "why": f"cites step {r.step}, which does not exist or failed"})
    return out
