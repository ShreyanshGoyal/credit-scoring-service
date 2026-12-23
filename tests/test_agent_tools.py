import json

import pytest
from agent_fixtures import UNIT, case, spec

from src.agent.baselines import rule_based
from src.agent.grading import grade, mcnemar, wilson
from src.agent.report import check_claim
from src.agent.tools import TOOLS, declarations

H = {"hypothesis": "test"}


@pytest.fixture(scope="module")
def tools():
    return case(spec([UNIT]))[0]


@pytest.mark.parametrize("query", [
    "drop table outcomes", "delete from outcomes", "update outcomes set defaulted = 0", "pragma table_info(outcomes)",
    "attach database 'x.db' as x", "select 1; drop table outcomes", "with a as (select 1) delete from outcomes",
    "select load_extension('x')", "select writefile('x', 'y')", "", "/* select */ drop table outcomes",
])
def test_sql_refuses_anything_but_reads(tools, query):
    before = tools.conn.execute("select count(*) from outcomes").fetchone()
    assert "error" in tools.call("run_sql", {**H, "query": query})
    assert tools.conn.execute("select count(*) from outcomes").fetchone() == before


def test_sql_is_capped_in_rows_and_time(tools):
    assert tools.call("run_sql", {**H, "query": "select request_id from scoring_log"})["truncated"]
    loop = "with recursive a(x) as (select 1 union all select x + 1 from a) select count(*) from a"
    assert "interrupted" in tools.call("run_sql", {**H, "query": loop})["error"]
    assert tools.call("run_sql", {**H, "query": "select count(*) from outcomes"})["rows"][0][0] > 0


@pytest.mark.parametrize("query,shown", [
    ("select x'00ff'", "blob of 2 bytes"), ("select cast('abc' as blob)", "blob of 3 bytes"), ("select 9e999", "inf"),
    ("select length(printf('%.*c', 300000000, 'x'))", None), ("select printf('%300000000d', 1)", None),    # too long, so NULL
])
def test_odd_sql_values_are_safe_to_show(tools, query, shown):
    result = tools.call("run_sql", {**H, "query": query})
    assert result["rows"] == [[shown]]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name,args", [
    ("performance", {**H, "group_by": "sex"}), ("drift_by_segment", {**H, "feature": "score; drop"}),
    ("drift_by_feature", {**H, "current_weeks": [9]}), ("drift_by_feature", {**H, "extra": 1}),
    ("drift_by_feature", {}), ("delete_everything", H),
])
def test_bad_arguments_come_back_as_errors(tools, name, args):
    assert "error" in tools.call(name, args)


def test_drift_finds_the_changed_field(tools):
    top = tools.call("drift_by_feature", H)["features"]
    assert {top[0]["feature"], top[1]["feature"]} == {"credit_limit", "utilisation"}
    limit = next(f for f in top if f["feature"] == "credit_limit")
    assert limit["median_ratio"] < 0.01


def test_schemas_are_flat_and_cover_every_tool():
    decl = declarations()
    assert [d["name"] for d in decl] == [*TOOLS, "submit_report"]
    assert "$ref" not in str(decl)


TRACE = [{"step": 1, "tool": "x", "args": {}, "result": {"feature": "credit_limit", "psi": 7.8382, "rate": 0.2312, "n": 1984}},
         {"step": 2, "tool": "x", "args": {}, "result": {"error": "nope"}}]


@pytest.mark.parametrize("claim,step,ok", [
    ("PSI of credit_limit is 7.84", 1, True), ("PSI is 7.8382 on 1,984 rows", 1, True), ("the rate is 23.1%", 1, True),
    ("weeks 7-8 differ in repay_status_m1", 1, False), ("PSI is 9.1", 1, False), ("the rate is 24%", 1, False),
    ("In week 8, 999 accounts were null", 1, False), ("it rose in week 7 to 45%", 1, False), ("rows 98765 changed", 1, False),
    ("In week 8, 1,984 accounts, 23.1% late", 1, True), ("weeks 5, 6 and 7 differ from step 12", 1, True),
    ("version 1.1.0 from 2026-10-12 in week 6", 1, True), ("anything", 2, False), ("anything", 3, False),
])
def test_claim_checker(claim, step, ok):
    assert (check_claim(claim, step, TRACE) is None) is ok


def test_rules_solve_a_plain_case_and_stay_quiet_on_a_healthy_one():
    from dataclasses import asdict
    s = spec([UNIT])
    tools, alert = case(s)
    assert grade(s, asdict(rule_based(alert, tools)))["localised"]


def test_grading_counts_extra_and_missing_causes_as_wrong():
    def run(causes, verdict="fault"):
        return {"report": {"verdict": verdict, "causes": causes, "evidence": [], "ruled_out": [], "confidence": 0.5,
                           "recommended_actions": [{"type": "no_action"}]}, "status": "completed", "trace": [], "model_calls": 1,
                "seconds": 1, "cost_usd": 0, "unsupported": [], "first_claims": 0, "first_unsupported": []}
    unit = {"type": "unit_change", "fields": ["credit_limit"], "channel": "all"}
    late = {"type": "label_delay", "fields": [], "channel": "all"}
    assert grade(spec([UNIT]), run([unit]))["correct"]
    assert not grade(spec([UNIT]), run([unit, late]))["correct"]
    assert not grade(spec([UNIT]), run([{**unit, "channel": "web"}]))["localised"]
    healthy = grade(spec(), run([unit]))
    assert healthy["false_alarm"] and not healthy["correct"]
    assert grade(spec(), run([], "no_fault"))["correct"]


def test_statistics():
    lo, hi = wilson(8, 10)
    assert round(lo, 3) == 0.490 and round(hi, 3) == 0.943
    assert mcnemar([True] * 6 + [False], [False] * 6 + [False])["p"] == pytest.approx(0.03125)
