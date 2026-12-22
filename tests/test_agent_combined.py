import sqlite3

import pytest

from src.agent.combined import hand_over


def alert(metric, scope="all traffic", value=0.5):
    return {"metric": metric, "scope": scope, "value": value}


def cause(kind, channel="all", fields=()):
    return {"type": kind, "channel": channel, "fields": list(fields)}


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.execute("create table scoring_log (week int, channel text, age_band text)")
    c.executemany("insert into scoring_log values (?, 'web', '46+')", [(w,) for w in [1, 2, 3, 4] * 20 + [8] * 20])
    return c


SLICE = "channel=web, age_band=46+, week 8 only"


@pytest.mark.parametrize(("a", "causes", "agent"), [
    (alert("PSI of pay_amt_m1"), [cause("missing_field", fields=["pay_amt_m1"])], False),
    (alert("PSI of utilisation"), [cause("unit_change", fields=["credit_limit"])], False),
    (alert("PSI of education"), [cause("missing_field", fields=["pay_amt_m1"])], True),
    (alert("PSI of education", "channel=app"), [cause("population_shift", "web")], True),
    (alert("AUC drop"), [cause("label_delay")], False),
    (alert("Relative change in mean score"), [cause("label_delay")], True),
    (alert("AUC drop"), [cause("label_delay"), cause("bad_model_version"), cause("population_shift")], True),
    (alert("Drop in weekly scoring volume", "week 8 vs weeks 1-4"), [], False),
    (alert("AUC drop"), [], True),
    (alert("PSI of credit_limit", SLICE, 0.9), [], False),       # noise is 10 * (1/80 + 1/20) = 0.625
    (alert("PSI of credit_limit", SLICE, 2.0), [], True),
    (alert("A metric nobody listed"), [cause("bad_model_version")], True),
])
def test_hand_over(conn, a, causes, agent):
    assert bool(hand_over(a, {"causes": causes}, conn)) is agent
