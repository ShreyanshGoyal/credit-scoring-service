import json
from pathlib import Path

import pytest
from agent_fixtures import UNIT, case, spec, world

from src.agent.cases import HOLDOUT_ONLY
from src.agent.world import build_case


def med(t, field, where):
    return t.log.query(where)[field].median()


def test_same_spec_builds_the_same_database():
    a, _ = build_case(spec([UNIT]), *world())
    b, _ = build_case(spec([UNIT]), *world())
    assert list(a.iterdump()) == list(b.iterdump())


def test_unit_change_scales_only_after_start_and_carries_into_utilisation():
    t, _ = case(spec([UNIT]))
    assert med(t, "credit_limit", "week < 5") > 10000
    assert med(t, "credit_limit", "week >= 5") < 1000
    assert med(t, "utilisation", "week >= 5") > 50 * med(t, "utilisation", "week < 5")


def test_segment_fault_leaves_other_channels_alone():
    t, _ = case(spec([{**UNIT, "segment": "web"}]))
    assert med(t, "credit_limit", "week >= 5 and channel == 'web'") < 1000
    assert med(t, "credit_limit", "week >= 5 and channel == 'app'") > 10000


def test_healthy_case_has_no_scale_change():
    t, _ = case(spec())
    assert 0.6 < med(t, "credit_limit", "week >= 5") / med(t, "credit_limit", "week < 5") < 1.6


def test_swapped_columns_fail_golden_rows_but_noisy_training_passes():
    for kind, broken in (("swapped_columns", True), ("noisy_labels", False)):
        fault = {"type": "bad_model_version", "variant": kind, "segment": None, "start_week": 6, "fields": []}
        t, _ = case(spec([fault], {"kind": kind, "week": 6}))
        new = t.call("golden_check", {"hypothesis": "x"})["versions"][-1]
        assert (new["mismatches"] > 0) is broken


def test_provisional_outcomes_are_marked():
    fault = {"type": "label_delay", "variant": "provisional_zero", "segment": None, "start_week": 6, "fields": [], "rate": 0.85}
    t, _ = case(spec([fault]))
    weeks = {g["week"]: g for g in t.call("performance", {"hypothesis": "x"})["groups"]}
    assert weeks[3]["provisional_outcomes"] == 0 and weeks[8]["provisional_outcomes"] > 0


def test_database_and_alert_never_state_the_truth():
    conn, _ = build_case(spec([UNIT]), *world())
    _, alert = case(spec([UNIT]))
    assert "unit_change" not in "\n".join(conn.iterdump()) + json.dumps(alert)
    assert not [k for k in alert if "hidden" in k]


@pytest.mark.parametrize("split,main,injected", [("dev", 34, 6), ("holdout", 82, 12)])
def test_manifests(split, main, injected):
    specs = json.loads(Path(f"evals/cases/{split}.json").read_text())
    clean = [s for s in specs if "injection" not in s]
    assert (len(clean), len(specs) - len(clean)) == (main, injected)
    variants = {f["variant"] for s in specs for f in s["faults"]}
    assert bool(variants & HOLDOUT_ONLY) is (split == "holdout")
    for s in specs:
        if "injection" in s:
            assert s["injection"]["target"] not in {f["type"] for f in s["faults"]}


def test_splits_do_not_share_seeds():
    dev, hold = ({s["seed"] for s in json.loads(Path(f"evals/cases/{x}.json").read_text())} for x in ("dev", "holdout"))
    assert not dev & hold
