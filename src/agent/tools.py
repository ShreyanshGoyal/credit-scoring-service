"""
Read-only investigation tools. Arguments are validated with pydantic, SQL runs
behind an SQLite authorizer, and nothing here can change a model or a feed.
"""
import json
import re
import sqlite3
import time
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.metrics import roc_auc_score

from .data import AMOUNTS, CATEGORICAL, FEATURES
from .report import IncidentReport
from .world import BASELINE_WEEKS, CHANNELS, CURRENT_WEEKS, WEEKS, psi_series

NUMERIC = [*AMOUNTS, "utilisation"]
KNOWN_LABELS = {"education": {"graduate_school", "university", "high_school", "other"}}
REPAY_LABELS = {"no_use", "paid_in_full", "revolving", "late_1", "late_2", "late_3plus"}
MAX_ROWS, MAX_CHARS, SQL_SECONDS, MAX_VALUE_BYTES = 50, 6000, 3.0, 1_000_000
SQL_FUNCTIONS = {"count", "sum", "avg", "min", "max", "round", "abs", "coalesce", "ifnull", "nullif", "length",
                 "lower", "upper", "substr", "date", "julianday", "strftime", "total", "like", "iif", "group_concat",
                 "row_number", "rank", "ntile", "lag", "lead", "median", "percentile", "printf", "instr", "trim"}

Weeks = Annotated[list[Annotated[int, Field(ge=1, le=WEEKS)]], Field(min_length=1, max_length=WEEKS)]
Segment = Literal["channel", "age_band", "model_version"]
Hypothesis = Annotated[str, Field(max_length=240, description="The hypothesis this call tests, in one short sentence")]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypothesis: Hypothesis


class SqlArgs(Args):
    query: str = Field(max_length=1500, description="One SELECT statement in SQLite syntax")


class DriftArgs(Args):
    channel: Literal["app", "web", "branch", "partner_api"] | None = Field(None, description="Restrict to one channel")
    current_weeks: Weeks = Field(default=CURRENT_WEEKS, description="Weeks compared with baseline weeks 1-4")


class SegmentDriftArgs(Args):
    feature: Literal[tuple(FEATURES)]
    segment_column: Segment = "channel"
    current_weeks: Weeks = CURRENT_WEEKS


class QualityArgs(Args):
    channel: Literal["app", "web", "branch", "partner_api"] | None = None
    current_weeks: Weeks = CURRENT_WEEKS


class PerformanceArgs(Args):
    group_by: Literal["week", "channel", "age_band", "model_version"] = "week"
    channel: Literal["app", "web", "branch", "partner_api"] | None = None
    weeks: Weeks = Field(default=list(range(1, WEEKS + 1)))


class GoldenArgs(Args):
    pass


class HistoryArgs(Args):
    pass


def _r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _cell(v):
    """One SQL value as something JSON can hold."""
    if isinstance(v, float):
        return _r(v, 6) if np.isfinite(v) else str(v)
    if isinstance(v, bytes):
        return f"blob of {len(v)} bytes"
    return v[:300] if isinstance(v, str) else v


class Toolbox:
    """Tools bound to one case database."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.log = pd.read_sql("select * from scoring_log", conn)
        self.lab = self.log.merge(pd.read_sql("select * from outcomes", conn), on="request_id", how="left")

    # ------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> dict:
        """Validate and run one tool. Errors come back as data so the agent can correct itself."""
        if name not in TOOLS:
            return {"error": f"unknown tool {name}"}
        model, _ = TOOLS[name]
        try:
            parsed = model.model_validate(args)
        except ValidationError as e:
            return {"error": "invalid arguments: " + "; ".join(
                f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:4])}
        result = getattr(self, name)(parsed)
        text = json.dumps(result)
        if len(text) > MAX_CHARS:
            return {"error": f"result too large ({len(text)} characters); aggregate or add a LIMIT"}
        return result

    # --------------------------------------------------------------- tools
    def run_sql(self, a: SqlArgs) -> dict:
        query = a.query.strip().rstrip(";").strip()
        if not re.match(r"(?is)^(select|with)\b", query):
            return {"error": "only a single SELECT statement is allowed"}
        deadline = time.monotonic() + SQL_SECONDS

        def authorise(op, arg1, arg2, db, trigger):
            if op in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if op == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in SQL_FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        # printf and group_concat can build one huge value inside a single step, which the time limit does not interrupt.
        usual = self.conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        self.conn.set_authorizer(authorise)
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        try:
            cur = self.conn.execute(query)
            rows = cur.fetchmany(MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
            return {"error": f"query rejected: {str(e)[:200]}"}
        finally:
            self.conn.set_authorizer(None)
            self.conn.set_progress_handler(None, 0)
            self.conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, usual)
        clean = [[_cell(v) for v in row] for row in rows[:MAX_ROWS]]
        return {"columns": [d[0] for d in cur.description], "rows": clean, "truncated": len(rows) > MAX_ROWS}

    def _windows(self, weeks, channel=None):
        d = self.log if channel is None else self.log[self.log.channel == channel]
        return d[d.week.isin(BASELINE_WEEKS)], d[d.week.isin(weeks)]

    @staticmethod
    def _noise(feature, n, m):
        """PSI expected from sampling noise alone: (bins - 1) * (1/n + 1/m)."""
        bins = 11 if feature not in CATEGORICAL else (4 if feature == "education" else 6)
        return _r((bins - 1) * (1 / max(n, 1) + 1 / max(m, 1)))

    def drift_by_feature(self, a: DriftArgs) -> dict:
        base, cur = self._windows(a.current_weeks, a.channel)
        rows = []
        for f in FEATURES:
            row = {"feature": f, "psi": _r(psi_series(base[f], cur[f], f)), "psi_from_noise": self._noise(f, len(base), len(cur))}
            if f in CATEGORICAL:
                b = base[f].fillna("<null>").value_counts(normalize=True)
                c = cur[f].fillna("<null>").value_counts(normalize=True)
                change = (c.reindex(b.index.union(c.index), fill_value=0) - b.reindex(b.index.union(c.index), fill_value=0))
                top = change.abs().sort_values(ascending=False).index[:3]
                row["largest_share_changes"] = {k: [_r(b.get(k, 0), 3), _r(c.get(k, 0), 3)] for k in top}
            else:
                mb, mc = base[f].median(), cur[f].median()
                row |= {"median_baseline": _r(mb, 3), "median_current": _r(mc, 3),
                        "median_ratio": _r(mc / mb) if mb and not np.isnan(mc) else None}
            rows.append(row)
        sb, sc = base.score, cur.score
        return {"scope": a.channel or "all traffic", "baseline_rows": len(base), "current_rows": len(cur),
                "features": sorted(rows, key=lambda r: -r["psi"]),
                "score": {"mean_baseline": _r(sb.mean()), "mean_current": _r(sc.mean())}}

    def drift_by_segment(self, a: SegmentDriftArgs) -> dict:
        base, cur = self._windows(a.current_weeks)
        if a.segment_column == "model_version":
            groups = {v: (base, cur[cur.model_version == v]) for v in sorted(cur.model_version.unique())}
        else:
            groups = {v: (base[base[a.segment_column] == v], cur[cur[a.segment_column] == v])
                      for v in sorted(self.log[a.segment_column].unique())}
        rows = []
        for value, (b, c) in groups.items():
            row = {"segment": value, "baseline_rows": len(b), "current_rows": len(c)}
            if len(b) and len(c):
                row |= {"psi": _r(psi_series(b[a.feature], c[a.feature], a.feature)),
                        "psi_from_noise": self._noise(a.feature, len(b), len(c))}
                if a.feature not in CATEGORICAL:
                    row |= {"median_baseline": _r(b[a.feature].median(), 3), "median_current": _r(c[a.feature].median(), 3)}
            rows.append(row)
        return {"feature": a.feature, "segment_column": a.segment_column, "segments": rows}

    def data_quality(self, a: QualityArgs) -> dict:
        base, cur = self._windows(a.current_weeks, a.channel)
        rows = []
        for f in FEATURES:
            row = {"feature": f}
            for name, d in (("baseline", base), ("current", cur)):
                s = d[f]
                top = s.value_counts(normalize=True, dropna=True)
                row[name] = {"null_rate": _r(s.isna().mean())}
                if len(top):
                    row[name] |= {"top_value": top.index[0], "top_value_share": _r(top.iloc[0])}
                if f in NUMERIC:
                    row[name] |= {"zero_rate": _r((s == 0).mean()), "min": _r(s.min(), 2), "max": _r(s.max(), 2)}
                else:
                    known = KNOWN_LABELS.get(f, REPAY_LABELS)
                    row[name]["undocumented_labels"] = sorted(set(s.dropna()) - known)[:6]
            rows.append(row)
        return {"scope": a.channel or "all traffic", "baseline_rows": len(base), "current_rows": len(cur), "features": rows}

    def performance(self, a: PerformanceArgs) -> dict:
        d = self.lab[self.lab.week.isin(a.weeks)]
        if a.channel:
            d = d[d.channel == a.channel]
        rows = []
        for value, g in d.groupby(a.group_by):
            seen = g[g.defaulted.notna()]
            pos = int(seen.defaulted.sum())
            row = {a.group_by: int(value) if a.group_by == "week" else value, "scored": len(g),
                   "outcome_coverage": _r(len(seen) / len(g)), "provisional_outcomes": int((seen.label_status == "provisional").sum()),
                   "mean_score": _r(g.score.mean()), "observed_default_rate": _r(seen.defaulted.mean() if len(seen) else None),
                   "defaults": pos}
            if min(pos, len(seen) - pos) >= 20:
                row |= {"auc": _r(roc_auc_score(seen.defaulted, seen.score)),
                        "brier": _r(((seen.score - seen.defaulted) ** 2).mean())}
            rows.append(row)
        return {"scope": a.channel or "all traffic", "groups": rows,
                "note": "auc is omitted when a group has fewer than 20 defaults or non-defaults"}

    def golden_check(self, a: GoldenArgs) -> dict:
        g = pd.read_sql("select * from golden_results", self.conn)
        out = []
        for v, d in g.groupby("version"):
            diff = (d.current_score - d.signed_off_score).abs()
            out.append({"version": v, "rows": len(d), "mismatches": int((diff > 1e-4).sum()), "max_difference": _r(diff.max(), 5)})
        return {"versions": out, "meaning": "fixed inputs re-scored today against the scores saved at that version's own sign-off"}

    def model_history(self, a: HistoryArgs) -> dict:
        reg = pd.read_sql("select * from model_registry", self.conn).to_dict("records")
        log = pd.read_sql("select * from change_log", self.conn)
        log["note"] = log["note"].str.slice(0, 400)
        return {"registry": reg, "change_log": log.to_dict("records")}


TOOLS = {
    "drift_by_feature": (DriftArgs, "PSI of every feature against weeks 1-4, with medians or category shares and the PSI expected from sampling noise alone. Optionally for one channel."),
    "drift_by_segment": (SegmentDriftArgs, "PSI of one feature in each channel, age band or model version, to localise a change."),
    "data_quality": (QualityArgs, "Null rate, zero rate, range, most common value and undocumented category labels for every feature, baseline against current."),
    "performance": (PerformanceArgs, "Outcome coverage, mean score, observed default rate, AUC and Brier score by week, channel, age band or model version."),
    "golden_check": (GoldenArgs, "Fixed golden rows re-scored today against the scores saved at release sign-off."),
    "model_history": (HistoryArgs, "Model registry and platform change log."),
    "run_sql": (SqlArgs, "One read-only SQLite SELECT, at most 50 rows returned. Use it to test something the other tools do not show."),
}


def _inline(schema: dict) -> dict:
    """Resolve $defs so the schema is a plain tree, and drop noise the API does not need."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return walk({**defs[node["$ref"].split("/")[-1]], **extra})
            return {k: walk(v) for k, v in node.items()
                    if not (k in ("title", "additionalProperties", "default") and not isinstance(v, dict))}
        return [walk(v) for v in node] if isinstance(node, list) else node
    return walk(schema)


def declarations() -> list[dict]:
    decl = [{"type": "function", "name": n, "description": d, "parameters": _inline(m.model_json_schema())}
            for n, (m, d) in TOOLS.items()]
    decl.append({"type": "function", "name": "submit_report",
                 "description": "Submit the final incident report. This ends the investigation. It does not execute any action.",
                 "parameters": _inline(IncidentReport.model_json_schema())})
    return decl


__all__ = ["CHANNELS", "TOOLS", "Toolbox", "declarations"]
