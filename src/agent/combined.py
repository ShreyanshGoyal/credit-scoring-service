"""
Rules first, agent second. The rules' answer is kept only when it explains the
alert that fired. Otherwise the agent's answer is used as it stands.

The hand-over rule was written from dev cases and general reasoning, after the
holdout and the harder set had been seen, so scores on those two are exploratory.
It is tested once on a set written later (split "fresh").

Hand over to the agent when any of these holds:
1. The rules name more causes than an incident is expected to have (two).
2. The rules name causes, but none of them could move the alerted metric in the
   alerted scope (table MOVES).
3. The rules name nothing, and the alert is neither a total-volume alert (volume
   alone is not a fault) nor a small-slice PSI within three times its sampling noise.
An alert on a metric the table does not know always goes to the agent.
"""
import re

from .data import FEATURES

FIELD_FAULTS = {"unit_change", "missing_field", "category_remap"}
SCORING = FIELD_FAULTS | {"population_shift", "bad_model_version"}
# Which causes can move each alerted metric. PSI is handled separately because it depends on the field.
MOVES = {
    "Relative change in mean score": SCORING,
    "AUC drop": SCORING | {"label_delay"},
    "Gap between observed default rate and mean score": SCORING | {"label_delay"},
    "Drop in share of accounts with an outcome": {"label_delay"},
}
VOLUME = "Drop in weekly scoring volume"
DERIVED_FROM = {"credit_limit", "bill_amt_m1"}        # utilisation is computed from these
MAX_CAUSES = 2
# PSI under no change is about chi-square with 10 degrees of freedom. The alert is the largest of 24 such slices, and the 95% point
# of that maximum is 2.8 times the expected noise. Rounded up because counts are small.
NOISE_MULTIPLE = 3.0


def _scope(alert: dict) -> dict:
    return dict(re.findall(r"(channel|age_band)=([^,]+)", alert["scope"]))


def _could_move(cause: dict, alert: dict) -> bool:
    channel = _scope(alert).get("channel")
    if channel and cause["channel"] not in ("all", channel):
        return False
    psi = re.fullmatch(r"PSI of (\w+)", alert["metric"])
    if not psi:
        return cause["type"] in MOVES.get(alert["metric"], set())
    field = psi.group(1)
    if cause["type"] == "population_shift":
        return True
    named = set(cause["fields"])
    return cause["type"] in FIELD_FAULTS and (field in named or field == "utilisation" and bool(named & DERIVED_FROM))


def _slice_is_noise(alert: dict, conn) -> bool:
    """A PSI on one age band of one channel in week 8, no larger than small counts alone would give."""
    scope = _scope(alert)
    psi = re.fullmatch(r"PSI of (\w+)", alert["metric"])
    if not psi or psi.group(1) not in FEATURES or set(scope) != {"channel", "age_band"}:
        return False
    base, now = conn.execute("select sum(week <= 4), sum(week = 8) from scoring_log where channel = ? and age_band = ?",
                             (scope["channel"], scope["age_band"])).fetchone()
    bins = 11                                         # ten deciles and one bin for missing values
    return alert["value"] <= NOISE_MULTIPLE * (bins - 1) * (1 / max(base or 0, 1) + 1 / max(now or 0, 1))


def hand_over(alert: dict, rules_report: dict, conn) -> str | None:
    """Why the agent should take this alert, or None when the rules' answer stands."""
    causes = rules_report["causes"]
    if len(causes) > MAX_CAUSES:
        return "the rules name more than two causes"
    if causes:
        return None if any(_could_move(c, alert) for c in causes) else "no cause from the rules explains the alerted metric"
    if alert["metric"] == VOLUME or _slice_is_noise(alert, conn):
        return None
    return "the rules find nothing, and the alert is not explained by volume or small counts"
