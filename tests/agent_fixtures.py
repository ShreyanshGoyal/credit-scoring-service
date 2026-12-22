"""Shared builders for the agent tests. Everything is offline and uses the scripted model."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.agent.cardmodel import build_versions
from src.agent.tools import Toolbox
from src.agent.world import build_case, public_alert

SAMPLE = Path(__file__).parent / "data/uci_sample.csv.gz"


@lru_cache
def world():
    clients = pd.read_csv(SAMPLE)
    return clients, build_versions(clients)


def spec(faults=(), release=None, **extra):
    return {"id": "t", "split": "test", "group": "test", "seed": 11, "faults": list(faults), "release": release,
            "unseen_variant": False, **extra}


UNIT = {"type": "unit_change", "variant": "thousands", "segment": None, "start_week": 5, "fields": ["credit_limit"], "factor": 0.001}


def case(s):
    conn, alert = build_case(s, *world())
    return Toolbox(conn), public_alert(alert)


def report(**over):
    base = {"verdict": "fault", "summary": "Credit limit arrives in thousands.", "confidence": 0.9,
            "causes": [{"type": "unit_change", "fields": ["credit_limit"], "channel": "all", "start_week": 5}],
            "evidence": [{"claim": "credit_limit has drifted", "step": 1}], "ruled_out": [],
            "recommended_actions": [{"type": "fix_upstream_feed", "target": "credit_limit", "rationale": "Scale changed."}]}
    return {**base, **over}
