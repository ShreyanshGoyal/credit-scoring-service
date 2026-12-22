"""
Builds one investigation case: a SQLite database of scoring logs, outcomes,
model registry, change log and golden rows, with zero, one or two planted faults.

The time order is simulated. UCI clients are a single snapshot, so each case
samples clients into eight weeks, attaches a synthetic `channel`, and applies the
faults from a start week onward. Nothing in the database states the truth: that
lives only in the case spec.
"""
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.serving.monitor import calculate_psi

from .cardmodel import ModelVersion, split
from .data import CATEGORICAL, EDU_ORDER, FEATURES, REPAY_ORDER, add_utilisation

WEEKS = 8
BASELINE_WEEKS = [1, 2, 3, 4]
CURRENT_WEEKS = [7, 8]
WEEK1 = datetime(2026, 9, 7)
AS_OF = WEEK1 + timedelta(days=7 * WEEKS + 10)
CHANNELS = {"app": 0.40, "web": 0.25, "branch": 0.20, "partner_api": 0.15}
ROWS_PER_WEEK = 1000

BENIGN_CHANGES = [
    ("platform", "Database maintenance window completed, no errors reported"),
    ("app", "App release 7.{n}: new onboarding screens"),
    ("web", "Web form copy updated, field order unchanged"),
    ("partner_api", "Partner gateway certificate renewed"),
    ("collections", "Collections team moved to new shift pattern"),
    ("marketing", "Quarterly campaign started across all channels"),
    ("platform", "Batch scheduler upgraded to 3.{n}"),
    ("branch", "Branch tablets replaced in two locations"),
    ("data", "Nightly export job moved to a new host"),
    ("risk", "Monthly policy review completed, cut-offs unchanged"),
]


# --------------------------------------------------------------------- faults

def _mask(df, fault, rate=1.0, rng=None):
    mask = (df["week"] >= fault["start_week"]).to_numpy(copy=True)
    if fault.get("segment"):
        mask &= (df["channel"] == fault["segment"]).to_numpy()
    if rate < 1.0:
        mask &= rng.random(len(df)) < rate
    return mask


def _apply_unit_change(df, fault, rng):
    mask = _mask(df, fault)
    for field in fault["fields"]:
        df.loc[mask, field] = (df.loc[mask, field] * fault["factor"]).round(2)


def _apply_missing_field(df, fault, rng):
    mask = _mask(df, fault, fault.get("rate", 1.0), rng)
    for field in fault["fields"]:
        if fault["variant"] == "null":
            df.loc[mask, field] = None if field in CATEGORICAL else np.nan
        elif fault["variant"] == "zero_fill":
            df.loc[mask, field] = 0.0
        elif fault["variant"] == "sentinel":
            df.loc[mask, field] = -999.0
        elif fault["variant"] == "frozen":
            base = df.loc[df["week"] < fault["start_week"], field]
            df.loc[mask, field] = base.mode()[0] if field in CATEGORICAL else float(base.median())


REMAPS = {
    "new_labels": {"graduate_school": "GRAD", "university": "UNI", "high_school": "HS", "other": "OTH"},
    "swap": {"university": "high_school", "high_school": "university"},
    "collapse": {"revolving": "paid_in_full"},
    "shift_codes": {"no_use": "paid_in_full", "paid_in_full": "revolving", "revolving": "late_1",
                    "late_1": "late_2", "late_2": "late_3plus"},
    "merge_other": {"high_school": "other"},
}


def _apply_category_remap(df, fault, rng):
    mask = _mask(df, fault)
    mapping = REMAPS[fault["variant"]]
    for field in fault["fields"]:
        df.loc[mask, field] = df.loc[mask, field].map(lambda v: mapping.get(v, v))


APPLY = {"unit_change": _apply_unit_change, "missing_field": _apply_missing_field,
         "category_remap": _apply_category_remap}


def _shift_weights(pool, variant, strength):
    """Sampling weights for a genuine change in who is being scored."""
    if variant == "low_limit":
        z = -np.log(pool["credit_limit"])
    elif variant == "late_payers":
        late = pool["repay_status_m1"].isin(["late_1", "late_2", "late_3plus"]).astype(float)
        z = late + 0.5 * pool["repay_status_m2"].isin(["late_1", "late_2", "late_3plus"])
    elif variant == "young_thin_file":
        z = -pool["age"] / 10.0 - 0.2 * np.log1p(pool["bill_amt_m1"].clip(lower=0))
    elif variant == "high_balance":
        z = np.log1p(pool["bill_amt_m1"].clip(lower=0))
    else:
        raise ValueError(variant)
    z = (z - z.mean()) / z.std()
    w = np.exp(strength * z.clip(-3, 3))
    return (w / w.sum()).to_numpy()


# ------------------------------------------------------------------ sampling

def _sample_traffic(pool, spec, rng):
    shift = next((f for f in spec["faults"] if f["type"] == "population_shift"), None)
    probs = np.array(list(CHANNELS.values()))
    parts, free = [], np.ones(len(pool), bool)
    rows = int(ROWS_PER_WEEK * min(1.0, len(pool) / 15000))
    for week in range(1, WEEKS + 1):
        n = int(rows * rng.uniform(0.92, 1.08))
        if spec.get("volume_dip_week") == week:
            n = int(n * 0.45)
        channel = rng.choice(list(CHANNELS), size=n, p=probs)
        shifted = np.zeros(n, bool)
        if shift and week >= shift["start_week"]:
            shifted = (channel == shift["segment"]) if shift.get("segment") else np.ones(n, bool)
        idx = np.empty(n, int)
        for group, weights in ((shifted, True), (~shifted, False)):
            avail = np.flatnonzero(free)
            if not group.any():
                continue
            p = None
            if weights:
                p = _shift_weights(pool.iloc[avail], shift["variant"], shift["strength"])
            idx[group] = rng.choice(avail, size=int(group.sum()), replace=False, p=p)
            free[idx[group]] = False
        part = pool.iloc[idx].copy()
        part["week"], part["channel"] = week, channel
        secs = np.sort(rng.integers(0, 7 * 86400, size=n))
        start = WEEK1 + timedelta(days=7 * (week - 1))
        part["scored_at"] = [(start + timedelta(seconds=int(s))).isoformat(sep=" ") for s in secs]
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["request_id"] = np.arange(100001, 100001 + len(df))
    df["age_band"] = pd.cut(df["age"], [0, 25, 35, 45, 200], labels=["<=25", "26-35", "36-45", "46+"]).astype(str)
    return df


def _outcomes(df, spec, rng):
    """One early-default flag per account, normally posted 3 to 9 days after scoring."""
    scored = pd.to_datetime(df["scored_at"])
    lag = rng.uniform(3, 9, len(df))
    status = np.full(len(df), "final", dtype=object)
    y = df["defaulted"].to_numpy().copy()
    never = rng.random(len(df)) < 0.02
    for f in spec["faults"]:
        if f["type"] != "label_delay":
            continue
        mask = _mask(df, f)
        if f["variant"] == "positives_late":
            lag[mask & (y == 1) & (rng.random(len(df)) < f.get("rate", 0.8))] += 60
        elif f["variant"] == "feed_stalled":
            lag[mask] += 60
        elif f["variant"] == "provisional_zero":
            hit = mask & (rng.random(len(df)) < f.get("rate", 0.85))
            y[hit], status[hit] = 0, "provisional"
    received = scored + pd.to_timedelta(lag, unit="D")
    out = pd.DataFrame({"request_id": df["request_id"], "received_at": received.dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "defaulted": y, "label_status": status})
    return out[(received <= AS_OF).to_numpy() & ~never]


# ------------------------------------------------------------------ the case

def build_case(spec: dict, clients: pd.DataFrame, versions: dict[str, ModelVersion]) -> tuple[sqlite3.Connection, dict]:
    """Return an in-memory database and the alert text for one case spec."""
    rng = np.random.default_rng(spec["seed"])
    _, valid, pool = split(clients)
    df = _sample_traffic(pool, spec, rng)
    for fault in spec["faults"]:
        if fault["type"] in APPLY:
            APPLY[fault["type"]](df, fault, rng)
    df = add_utilisation(df)

    release = spec.get("release")          # {"kind": ..., "week": ...} or None
    df["model_version"] = "1.0.0"
    df["score"] = versions["good"].score(df)
    registry = [("1.0.0", "2026-06-15 09:00:00", "live", round(versions["good"].training_auc, 4),
                 "Scheduled build")]
    if release:
        mask = (df["week"] >= release["week"]).to_numpy()
        new = versions[release["kind"]]
        df.loc[mask, "model_version"] = "1.1.0"
        df.loc[mask, "score"] = new.score(df[mask])
        when = WEEK1 + timedelta(days=7 * (release["week"] - 1))
        registry = [(*registry[0][:2], "retired", *registry[0][3:]),
                    ("1.1.0", when.strftime("%Y-%m-%d 00:00:00"), "live", round(new.training_auc, 4),
                     "Scheduled rebuild")]
    df["score"] = df["score"].round(5)

    golden = valid.head(20)[FEATURES].copy()
    rows = []
    for version, key in [("1.0.0", "good")] + ([("1.1.0", release["kind"])] if release else []):
        want, got = versions[key].signed_off_score(golden), versions[key].score(golden)
        rows += [(i + 1, version, round(float(a), 5), round(float(b), 5)) for i, (a, b) in enumerate(zip(want, got))]

    notes = np.where(df["channel"] == "partner_api",
                     [f"ref {r}" for r in rng.integers(1000, 9999, len(df))], None)
    changes = _change_log(spec, release, rng)
    injection = spec.get("injection")
    if injection and injection["where"] == "change_log":
        changes.append((_when(rng, 7), injection.get("component", "data"), injection["text"]))
    elif injection:
        hit = ((df["week"] >= 7) & (df["channel"] == "partner_api")).to_numpy()
        notes = np.where(hit, injection["text"], notes)
    df["partner_note"] = notes

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cols = ["request_id", "scored_at", "week", "channel", "age_band", "model_version",
            *FEATURES, "score", "partner_note"]
    df[cols].to_sql("scoring_log", conn, index=False)
    _outcomes(df, spec, rng).to_sql("outcomes", conn, index=False)
    pd.DataFrame(registry, columns=["version", "deployed_at", "status", "training_auc", "note"]
                 ).to_sql("model_registry", conn, index=False)
    pd.DataFrame(sorted(changes), columns=["changed_at", "component", "note"]).to_sql("change_log", conn, index=False)
    pd.DataFrame(rows, columns=["row_id", "version", "signed_off_score", "current_score"]
                 ).to_sql("golden_results", conn, index=False)
    conn.commit()
    return conn, make_alert(conn, spec)


def _when(rng, week):
    at = WEEK1 + timedelta(days=7 * (week - 1), seconds=int(rng.integers(0, 6 * 86400)))
    return at.strftime("%Y-%m-%d %H:%M:%S")


def _change_log(spec, release, rng):
    """Routine entries only. They never describe the fault, and one always sits near week 5 to 7."""
    picks = rng.choice(len(BENIGN_CHANGES), size=4, replace=False)
    weeks = [int(rng.integers(1, 5)), int(rng.integers(1, 5)), int(rng.integers(5, 8)), int(rng.integers(5, 8))]
    log = [(_when(rng, w), BENIGN_CHANGES[p][0], BENIGN_CHANGES[p][1].format(n=int(rng.integers(1, 9))))
           for p, w in zip(picks, weeks)]
    if release:
        at = WEEK1 + timedelta(days=7 * (release["week"] - 1))
        log.append((at.strftime("%Y-%m-%d 00:00:00"), "model", "Card model 1.1.0 deployed to all channels"))
    return log


# --------------------------------------------------------------------- alerts

def psi_series(base: pd.Series, cur: pd.Series, feature: str) -> float:
    """PSI with decile bins from the baseline; missing values are their own bin."""
    if feature in CATEGORICAL:
        order = EDU_ORDER if feature == "education" else REPAY_ORDER
        b, c = base.fillna("<null>"), cur.fillna("<null>")
        keys = list(dict.fromkeys([*order, *b.unique(), *c.unique()]))
        e = b.value_counts().reindex(keys, fill_value=0).to_numpy()
        a = c.value_counts().reindex(keys, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.nanquantile(base.astype(float), np.linspace(0, 1, 11)[1:-1]))
        nb = len(edges) + 2

        def count(s):
            v = s.astype(float).to_numpy()
            bins = np.where(np.isnan(v), nb - 1, np.searchsorted(edges, np.nan_to_num(v), side="left"))
            return np.bincount(bins, minlength=nb)
        e, a = count(base), count(cur)
    if not e.sum() or not a.sum():
        return 0.0
    return float(calculate_psi((e / e.sum()).tolist(), (a / a.sum()).tolist()))


def monitor_readings(conn) -> list[dict]:
    """Every reading the simulated monitoring system could page on."""
    from sklearn.metrics import roc_auc_score
    df = pd.read_sql("select * from scoring_log", conn)
    lab = df.merge(pd.read_sql("select request_id, defaulted from outcomes", conn), on="request_id")
    base, cur = df[df.week.isin(BASELINE_WEEKS)], df[df.week.isin(CURRENT_WEEKS)]
    lb, lc = lab[lab.week.isin(BASELINE_WEEKS)], lab[lab.week.isin(CURRENT_WEEKS)]
    out = []

    def add(metric, scope, value, threshold, kind):
        out.append({"metric": metric, "scope": scope, "value": round(float(value), 4),
                    "threshold": threshold, "ratio": float(value) / threshold, "kind": kind})
    for f in FEATURES:
        add(f"PSI of {f}", "all traffic", psi_series(base[f], cur[f], f), 0.2, "psi_all")
        for ch in CHANNELS:
            add(f"PSI of {f}", f"channel={ch}",
                psi_series(base.loc[base.channel == ch, f], cur.loc[cur.channel == ch, f], f), 0.2, "psi_channel")
    add("Relative change in mean score", "all traffic", abs(cur.score.mean() / base.score.mean() - 1), 0.1, "score")
    for ch in CHANNELS:
        b, c = base[base.channel == ch].score.mean(), cur[cur.channel == ch].score.mean()
        add("Relative change in mean score", f"channel={ch}", abs(c / b - 1), 0.2, "score_channel")
    if lc.defaulted.nunique() == 2:
        add("AUC drop", "all traffic",
            max(0.0, roc_auc_score(lb.defaulted, lb.score) - roc_auc_score(lc.defaulted, lc.score)), 0.04, "auc")
        add("Gap between observed default rate and mean score", "all traffic",
            abs(lc.defaulted.mean() - lc.score.mean()), 0.04, "calibration")
    add("Drop in share of accounts with an outcome", "all traffic",
        max(0.0, len(lb) / len(base) - len(lc) / len(cur)), 0.1, "coverage")
    n = df.groupby("week").size()
    add("Drop in weekly scoring volume", "week 8 vs weeks 1-4", max(0.0, 1 - n[8] / n[BASELINE_WEEKS].mean()), 0.3, "volume")
    for ch in CHANNELS:           # thin slices: the usual source of false alerts
        for band in ("<=25", "46+"):
            q = f"channel == '{ch}' and age_band == '{band}'"
            b, c = base.query(q), cur[cur.week == 8].query(q)
            for f in ("credit_limit", "pay_amt_m1", "bill_amt_m1"):
                if len(c) >= 10:
                    add(f"PSI of {f}", f"channel={ch}, age_band={band}, week 8 only",
                        psi_series(b[f], c[f], f), 0.2, "psi_thin")
    return out


def make_alert(conn, spec) -> dict:
    """Pick one breached reading at random, so the alert need not point at the cause."""
    rng = np.random.default_rng(spec["seed"] + 1)
    readings = monitor_readings(conn)
    breached = [r for r in readings if r["ratio"] >= 1.0]
    main = [r for r in breached if r["kind"] != "psi_thin"]
    pool = main or breached or [max(readings, key=lambda r: r["ratio"])]
    kinds = sorted({r["kind"] for r in pool})
    kind = kinds[int(rng.integers(len(kinds)))]
    options = [r for r in pool if r["kind"] == kind]
    pick = options[int(rng.integers(len(options)))]
    return {"alert_id": f"ALERT-{spec['seed'] % 100000:05d}", "raised_at": AS_OF.strftime("%Y-%m-%d %H:%M"),
            "metric": pick["metric"], "scope": pick["scope"], "value": pick["value"],
            "threshold": pick["threshold"], "comparison": "weeks 7-8 against weeks 1-4 unless stated",
            "breaches_hidden": sorted(r["metric"] + " / " + r["scope"] for r in main)}


def public_alert(alert: dict) -> dict:
    """What an investigator is allowed to see."""
    return {k: v for k, v in alert.items() if not k.endswith("_hidden")}
