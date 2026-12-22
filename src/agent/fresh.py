"""
A fresh set of 60 cases. Nothing in a built database names the design or states
the truth; that lives only in the spec.

    python -m src.agent.fresh   # rewrites evals/cases/fresh.json and fingerprints
"""
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from . import hard as h
from . import world as w
from .cardmodel import split
from .cases import BILLS, CASE_DIR, PAYS
from .data import FEATURES, add_utilisation

LIMIT, PAY1, BILL1 = ["credit_limit"], ["pay_amt_m1"], ["bill_amt_m1"]
P = "partner_api"
LATE = ["late_1", "late_2", "late_3plus"]


# ------------------------------------------------------- input edits (pre-score)

def _filler(df, f, rng):
    df.loc[w._mask(df, f, f.get("rate", 1.0), rng), f["fields"]] = f["value"]


def _remap(df, f, rng):
    m = w._mask(df, f)
    for field in f["fields"]:
        df.loc[m, field] = df.loc[m, field].map(lambda v: f["map"].get(v, v))


def _swap_inputs(df, f, rng):
    m = w._mask(df, f)
    a, b = f["fields"]
    df.loc[m, [a, b]] = df.loc[m, [b, a]].to_numpy()


INPUT = h.INPUT | {"filler": _filler, "remap": _remap, "swapped_inputs": _swap_inputs}


# ------------------------------------------------------- log edits (post-score)

def _capped(df, f, rng):
    m = w._mask(df, f)
    df.loc[m, "score"] = df.loc[m, "score"].clip(upper=f["cap"])


def _inverted_score(df, f, rng):
    m = w._mask(df, f)
    df.loc[m, "score"] = (1 - df.loc[m, "score"]).round(5)


def _scaled_score(df, f, rng):
    m = w._mask(df, f)
    df.loc[m, "score"] = (df.loc[m, "score"] * f["factor"]).clip(upper=0.999).round(5)


LOG = h.LOG | {"capped_score": _capped, "inverted_score": _inverted_score, "scaled_score": _scaled_score}


# ----------------------------------------------------- outcome and row edits

def _hit(df, out, f):
    return out["request_id"].isin(set(df.loc[w._mask(df, f), "request_id"])).to_numpy()


def _later(times, seconds):
    return (pd.to_datetime(times) + pd.to_timedelta(seconds, unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S")


def _slow_all(df, out, f, rng):
    at = pd.to_datetime(out["received_at"])
    hit = _hit(df, out, f)
    at[hit] += pd.to_timedelta(rng.uniform(14, 30, hit.sum()), unit="D").round("s")
    out = out.assign(received_at=at.dt.strftime("%Y-%m-%d %H:%M:%S"))
    return df, out[(at <= w.AS_OF).to_numpy()]


def _inverted_outcomes(df, out, f, rng):
    hit = _hit(df, out, f)
    out = out.copy()
    out.loc[hit, "defaulted"] = 1 - out.loc[hit, "defaulted"]
    return df, out


def _sharp_outcomes(df, out, f, rng):
    """Outcomes line up with the score far better than they ever did."""
    score = out["request_id"].map(df.set_index("request_id")["score"]).to_numpy()
    hit = _hit(df, out, f) & (rng.random(len(out)) < f["rate"])
    cut = np.quantile(score, 1 - out["defaulted"].mean())
    out = out.copy()
    out.loc[hit, "defaulted"] = (score[hit] + rng.normal(0, 0.02, hit.sum()) > cut).astype(int)
    return df, out


def _late_forgiven(df, out, f, rng):
    late = set(df.loc[w._mask(df, f) & df["repay_status_m1"].isin(LATE).to_numpy(), "request_id"])
    hit = out["request_id"].isin(late).to_numpy() & (rng.random(len(out)) < f["rate"])
    out = out.copy()
    out.loc[hit, "defaulted"] = 0
    return df, out


def _risky_unlogged(df, out, f, rng):
    risky = df["repay_status_m1"].isin(LATE).to_numpy() | (df["utilisation"] > 0.9).to_numpy()
    gone = w._mask(df, f) & risky & (rng.random(len(df)) < f["rate"])
    out = out[~out["request_id"].isin(set(df.loc[gone, "request_id"]))]
    return df[~gone].reset_index(drop=True), out


def _copies(df, rows, out, seconds):
    """Append copies of rows under new ids; `seconds` is the delay of each copy."""
    rows = rows.copy()
    old = rows["request_id"].to_numpy()
    rows["request_id"] = df["request_id"].max() + 1 + np.arange(len(rows))
    rows["scored_at"] = _later(rows["scored_at"], seconds)
    twins = pd.DataFrame({"old": old, "new": rows["request_id"].to_numpy()}).merge(
        out, left_on="old", right_on="request_id")
    twins = twins.assign(request_id=twins["new"])[out.columns]
    df = pd.concat([df, rows]).sort_values(["scored_at", "request_id"], kind="stable")
    return df, pd.concat([out, twins]).sort_values("request_id", kind="stable")


def _repeats(df, out, f, rng):
    again = df[w._mask(df, f, f["rate"], rng) & (df["week"] < w.WEEKS).to_numpy()]
    return _copies(df, again, out, rng.integers(3600, 2 * 86400, len(again)))


def _test_traffic(df, out, f, rng):
    """A handful of fixed accounts submitted over and over; they never have outcomes."""
    templates = np.flatnonzero(w._mask(df, f))[:f["templates"]]
    weeks = range(f["start_week"], w.WEEKS + 1)
    rows = df.iloc[rng.choice(templates, f["per_week"] * len(weeks))].copy()
    rows["week"] = np.repeat(list(weeks), f["per_week"])
    rows["scored_at"] = [(w.WEEK1 + w.timedelta(days=7 * (k - 1), seconds=int(rng.integers(7 * 86400))))
                         .strftime("%Y-%m-%d %H:%M:%S") for k in rows["week"]]
    return _copies(df, rows, out.iloc[:0], np.zeros(len(rows)))[0], out


def _reused_ids(df, out, f, rng):
    m = w._mask(df, f, f["rate"], rng)
    old = df.loc[(df["week"] <= 3).to_numpy(), "request_id"].to_numpy()
    new = dict(zip(df.loc[m, "request_id"], rng.choice(old, m.sum(), replace=False)))
    swap = lambda t: t.assign(request_id=t["request_id"].map(lambda i: new.get(i, i)))
    return swap(df), swap(out).sort_values("request_id", kind="stable")


ROWS = {"slow_all": _slow_all, "inverted_outcomes": _inverted_outcomes, "sharp_outcomes": _sharp_outcomes,
        "late_forgiven": _late_forgiven, "risky_unlogged": _risky_unlogged, "repeats": _repeats,
        "test_traffic": _test_traffic, "reused_ids": _reused_ids}


# ----------------------------------------------------------------------- alert

def _alert(conn, spec):
    want = spec.get("alert") or {}
    if want.get("kind") not in ("thin_default", "shared_ids", "ratio_check", "auc_change"):
        return h._alert(conn, spec)
    df = pd.read_sql("select s.request_id, week, channel, age_band, score, defaulted from scoring_log s "
                     "left join outcomes o using (request_id)", conn)
    scope = "all traffic"
    if want["kind"] == "shared_ids":
        ids = pd.read_sql("select request_id from scoring_log where week >= 7", conn)["request_id"]
        every = pd.read_sql("select request_id from scoring_log", conn)["request_id"].value_counts()
        value, threshold = float((ids.map(every) > 1).mean()), 0.01
        metric = "Share of scored rows whose request_id is not unique, weeks 7-8"
    elif want["kind"] == "ratio_check":
        t = pd.read_sql("select utilisation, bill_amt_m1, credit_limit from scoring_log where week >= 7", conn)
        value, threshold = float(((t.utilisation - t.bill_amt_m1 / t.credit_limit).abs() > 0.001).mean()), 0.01
        metric = "Share of rows where utilisation differs from bill_amt_m1 / credit_limit, weeks 7-8"
    elif want["kind"] == "auc_change":
        from sklearn.metrics import roc_auc_score
        scope = f"channel={want['channel']}"
        t = df[(df.channel == want["channel"])].dropna(subset=["defaulted"])
        a, b = (roc_auc_score(x.defaulted, x.score) for x in (t[t.week <= 4], t[t.week >= 7]))
        value, threshold, metric = float(abs(b - a)), 0.08, "Absolute change in AUC"
    else:
        ch, band = want["channel"], want["band"]
        scope = f"channel={ch}, age_band={band}, week 8 only"
        t = df[(df.channel == ch) & (df.age_band == band)]
        a, b = t[t.week.isin(w.BASELINE_WEEKS)].defaulted.mean(), t[t.week == 8].defaulted.mean()
        value, threshold = float(abs(b / a - 1)), 0.2
        metric = "Relative change in observed default rate"
    return w.make_alert(conn, spec) | {"metric": metric, "scope": scope, "value": round(value, 4),
                                       "threshold": threshold}


# ------------------------------------------------------------------ the case

def build_fresh_case(spec, clients, versions):
    """Same tables and alert keys as world.build_case, plus the edits above."""
    rng = np.random.default_rng(spec["seed"])
    _, valid, pool = split(clients)
    df = w._sample_traffic(pool, spec, rng)
    edits = spec["faults"] + spec.get("extras", [])
    for f in edits:
        if f["variant"] in INPUT:
            INPUT[f["variant"]](df, f, rng)
        elif f["type"] in w.APPLY and f["variant"] != "wrong_month":
            w.APPLY[f["type"]](df, f, rng)
    df = add_utilisation(df)
    for f in edits:
        if f["variant"] == "wrong_month":
            h._wrong_month(df, f, rng)

    release = spec.get("release")
    df["model_version"], df["score"] = "1.0.0", versions["good"].score(df)
    registry = [("1.0.0", "2026-06-15 09:00:00", "live", round(versions["good"].training_auc, 4),
                 "Scheduled build")]
    only = release.get("channel") if release else None
    if release:
        m = (df["week"] >= release["week"]).to_numpy(copy=True)
        if only:
            m &= (df["channel"] == only).to_numpy()
        new = versions[release["kind"]]
        df.loc[m, "model_version"] = "1.1.0"
        df.loc[m, "score"] = new.score(df[m])
        at = w.WEEK1 + w.timedelta(days=7 * (release["week"] - 1))
        first = registry[0] if only else (*registry[0][:2], "retired", *registry[0][3:])
        registry = [first, ("1.1.0", at.strftime("%Y-%m-%d 00:00:00"), "live", round(new.training_auc, 4),
                            "Scheduled rebuild")]
    df["score"] = df["score"].round(5)

    golden = valid.head(20)[FEATURES].copy()
    rows = []
    for version, key in [("1.0.0", "good")] + ([("1.1.0", release["kind"])] if release else []):
        want, got = versions[key].signed_off_score(golden), versions[key].score(golden)
        rows += [(i + 1, version, round(float(a), 5), round(float(b), 5)) for i, (a, b) in enumerate(zip(want, got))]

    df["partner_note"] = np.where(df["channel"] == P, [f"ref {r}" for r in rng.integers(1000, 9999, len(df))], None)
    changes = w._change_log(spec, release, rng)
    if only:
        changes = [(t, c, n.replace("all channels", f"the {only} channel")) for t, c, n in changes]
    changes += [(w._when(rng, week), part, text) for week, part, text in spec.get("log", [])]

    for f in edits:
        if f["variant"] == "unlogged":
            df = df[~w._mask(df, f, f["rate"], rng)].reset_index(drop=True)
    out = w._outcomes(df, spec, rng)
    for f in edits:
        if f["variant"] in ROWS:
            df, out = ROWS[f["variant"]](df, out, f, rng)
        else:
            out = h._edit_outcomes(df, out, f, rng)
        if f["variant"] == "replayed":
            df, out = h._replay(df, out, f, rng)
    for f in edits:                         # after outcomes: the accounts behaved as before
        if f["variant"] in LOG:
            LOG[f["variant"]](df, f, rng)

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cols = ["request_id", "scored_at", "week", "channel", "age_band", "model_version",
            *FEATURES, "score", "partner_note"]
    df[cols].to_sql("scoring_log", conn, index=False)
    out.to_sql("outcomes", conn, index=False)
    pd.DataFrame(registry, columns=["version", "deployed_at", "status", "training_auc", "note"]
                 ).to_sql("model_registry", conn, index=False)
    pd.DataFrame(sorted(changes), columns=["changed_at", "component", "note"]).to_sql("change_log", conn, index=False)
    pd.DataFrame(rows, columns=["row_id", "version", "signed_off_score", "current_score"]
                 ).to_sql("golden_results", conn, index=False)
    conn.commit()
    return conn, _alert(conn, spec)


# ----------------------------------------------------------------------- specs

F, U, M, S, L, O, E = h.F, h.U, h.M, h.S, h.L, h.O, h.E


def B(variant, start, channel=None):
    return F("bad_model_version", variant, channel, start)


def MAP(field, mapping, segment, start):
    return F("category_remap", "remap", segment, start, [field], map=mapping)


def FILL(field, value, segment, start, rate=1.0):
    return F("missing_field", "filler", segment, start, [field], value=value, rate=rate)


def case(group, why, faults=(), verdict=None, **extra):
    faults = list(faults)
    bad = next((f for f in faults if f["type"] == "bad_model_version"), None)
    if bad:
        extra["release"] = {"kind": bad["variant"], "week": bad["start_week"]}
        if bad["segment"]:
            extra["release"]["channel"] = bad["segment"]
    return {"group": group, "faults": faults, "release": None, "unseen_variant": True,
            "expected_verdict": verdict or ("fault" if faults else "no_fault"), "why": why, **extra}


def known(why, fault, **kw):
    return case("known", why, [fault], **kw)


def two(why, *faults, **kw):
    return case("two_faults", why, faults, **kw)


def odd(why, fault, **kw):
    return case("unlisted", why, [fault], **kw)


def unsure(why, extra, **kw):
    return case("insufficient", why, verdict="insufficient_evidence", extras=[extra], **kw)


def well(why, **kw):
    return case("healthy", why, **kw)


def bench(week):
    return {"kind": "benign_release", "week": week}


def thin(kind, channel, band):
    return {"kind": kind, "channel": channel, "band": band}


DPD = {"late_1": "dpd_30", "late_2": "dpd_60", "late_3plus": "dpd_90"}
GRAD_HS = {"graduate_school": "high_school", "high_school": "graduate_school"}
REV_PAID = {"revolving": "paid_in_full", "paid_in_full": "revolving"}

SPECS = [
    known("app bill_amt_m1 is 10x from week 6. app max and median bill_amt_m1 and utilisation jump about tenfold; "
          "bill_amt_m2, limits and repayment status do not move.", U("tenfold", 10.0, BILL1, "app", 6)),
    known("web payment columns are divided by 30 from week 7. web pay_amt medians fall about 30x; bills and other "
          "channels are unchanged.", U("currency", 1 / 30, PAYS, "web", 7)),
    known("branch credit_limit is 12x from week 6. Every branch limit is off the usual range and utilisation falls "
          "about 12x; bills unchanged.", U("annualised", 12.0, LIMIT, "branch", 6)),
    known("credit_limit is a tenth on all channels from week 7. Limits fall tenfold and utilisation rises tenfold "
          "with bills, status and defaults unchanged.", U("tenth", 0.1, LIMIT, None, 7)),

    known("partner_api credit_limit is null from week 6, so utilisation is null too.",
          M("null", LIMIT, P, 6), release=bench(5)),
    known("Half of app pay_amt_m1 values are -1 from week 5, a value no payment can take.",
          FILL("pay_amt_m1", -1.0, "app", 5, 0.5)),
    known("Most web education values are the placeholder 'unknown' from week 7.",
          FILL("education", "unknown", "web", 7, 0.8)),
    known("branch bill_amt_m2 is zero on every row from week 5 while bill_amt_m1 and m3 stay normal.",
          M("zero_fill", ["bill_amt_m2"], "branch", 5)),

    known("Late codes in repay_status_m1 arrive as dpd_30/60/90 on every channel from week 6.",
          MAP("repay_status_m1", DPD, None, 6)),
    known("web swaps graduate_school and high_school from week 5. Limits by education label swap with them.",
          MAP("education", GRAD_HS, "web", 5)),
    known("partner_api swaps revolving and paid_in_full in repay_status_m3 from week 7; amounts are unchanged.",
          MAP("repay_status_m3", REV_PAID, P, 7)),
    known("app reports university as other from week 6. university vanishes on app only.",
          MAP("education", {"university": "other"}, "app", 6)),

    known("branch applicants move to low limits from week 5: limits stay on the usual grid, bills and late status "
          "move with them.", S("low_limit", "branch", 5, 1.0)),
    known("All channels get younger, thinner-file accounts from week 6: age_band, limits and bills move together.",
          S("young_thin_file", None, 6, 1.1)),
    known("web gets more late payers from week 5: status in all months, payments and defaults move together.",
          S("late_payers", "web", 5, 1.0)),
    known("Balances rise on all channels from week 7: bills in all three months and utilisation move together.",
          S("high_balance", None, 7, 1.1)),

    known("Most web defaults are not posted from week 5. web coverage falls and received defaults nearly vanish.",
          L("positives_late", "web", 5, 0.7), alert={"kind": "default_rate", "channel": "web"}),
    known("No outcomes arrive for week 7 onward on any channel.", L("feed_stalled", None, 7)),
    known("branch outcomes are provisional zeros from week 6; label_status shows it.",
          L("provisional_zero", "branch", 6, 0.75), alert={"kind": "default_rate", "channel": "branch"}),
    known("app outcomes take 17 to 39 days from week 6, so recent app coverage collapses.",
          F("label_delay", "slow_all", "app", 6), alert={"kind": "outcome_share", "channel": "app"}),

    known("1.1.0 from week 5 ignores repayment status. Inputs are unchanged, score barely differs by status and "
          "AUC falls.", B("dropped_features", 5)),
    known("1.1.0 goes to web only from week 6 and is uncalibrated: web scores far exceed the observed default rate "
          "on unchanged inputs.", B("uncalibrated", 6, "web")),
    known("1.1.0 from week 7 ranks badly on unchanged inputs; AUC falls on every channel.",
          B("noisy_labels", 7)),
    known("1.1.0 goes to app only from week 5 and ranks badly on unchanged inputs; other channels keep their AUC.",
          B("noisy_labels", 5, "app")),

    two("app payment columns are 100x from week 5; branch swaps graduate_school and high_school from week 7.",
        U("cents", 100.0, PAYS, "app", 5), MAP("education", GRAD_HS, "branch", 7)),
    two("partner_api repay_status_m2 is null from week 5; web applicants really move to low limits from week 6.",
        M("null", ["repay_status_m2"], P, 5), S("low_limit", "web", 6, 1.4)),
    two("web pay_amt_m1 is zero from week 5; an uncalibrated 1.1.0 ships to all channels in week 6.",
        M("zero_fill", PAY1, "web", 5), B("uncalibrated", 6)),
    two("app bills arrive in thousands from week 5; branch outcomes stop from week 6.",
        U("thousands", 0.001, BILLS, "app", 5), L("feed_stalled", "branch", 6)),
    two("partner_api gets more late payers from week 5; web outcomes are provisional zeros from week 6.",
        S("late_payers", P, 5, 1.0), L("provisional_zero", "web", 6)),
    two("A column-swapped 1.1.0 ships in week 5 (golden_results differs); app sends dpd_ late codes from week 6.",
        B("swapped_columns", 5), MAP("repay_status_m1", DPD, "app", 6)),
    two("partner_api bill_amt_m1 is null from week 5; app gets younger thin-file accounts from week 7.",
        M("null", BILL1, P, 5), S("young_thin_file", "app", 7, 1.2)),
    two("web defaults are posted late from week 5; branch limits are divided by 30 from week 7.",
        L("positives_late", "web", 5, 0.8), U("currency", 1 / 30, LIMIT, "branch", 7)),
    two("partner_api swaps revolving and paid_in_full in repay_status_m2 from week 5; app outcomes stop from week 7.",
        MAP("repay_status_m2", REV_PAID, P, 5), L("feed_stalled", "app", 7)),
    two("branch payments are divided by 30 from week 5; web balances really rise from week 6.",
        U("currency", 1 / 30, PAYS, "branch", 5), S("high_balance", "web", 6, 1.4)),
    two("1.1.0 without repayment status ships in week 5; branch applicants really move to low limits from week 7.",
        B("dropped_features", 5), S("low_limit", "branch", 7, 1.4)),
    two("partner_api defaults are posted late from week 5; app credit_limit is 999999999 from week 7.",
        L("positives_late", P, 5, 0.85), FILL("credit_limit", 999999999.0, "app", 7)),

    odd("branch scores are cut off at 0.15 from week 5: many rows equal 0.15 and none exceed it, with the same "
        "model version.", O("capped_score", "branch", 5, cap=0.15), alert={"kind": "score_channel", "scope": "branch"}),
    odd("partner_api logs one minus the score from week 6: AUC there is far below 0.5 and late payers score lowest.",
        O("inverted_score", P, 6), alert={"kind": "score_channel", "scope": P}),
    odd("web has bill_amt_m1 and pay_amt_m1 in each other's columns from week 5: 'payments' now track bill_amt_m2.",
        O("swapped_inputs", "web", 5, ["bill_amt_m1", "pay_amt_m1"])),
    odd("app outcomes are written inverted from week 5: most accounts 'default' and AUC is far below 0.5 with "
        "final, timely rows.", F("other", "inverted_outcomes", "app", 5),
        alert={"kind": "default_rate", "channel": "app"}),
    odd("From week 6 branch requests reuse ids issued in weeks 1-3, so two different accounts share an id and "
        "outcomes cannot be joined.", O("reused_ids", "branch", 6, rate=0.9), alert={"kind": "shared_ids"}),
    odd("From week 6 twelve fixed partner_api accounts are submitted hundreds of times a week with no outcomes.",
        O("test_traffic", P, 6, templates=12, per_week=220), alert={"kind": "volume_share", "channel": P}),
    odd("app scores are 1.6x from week 6 with no release: same inputs score far higher on app than elsewhere.",
        O("scaled_score", "app", 6, factor=1.6), alert={"kind": "score_channel", "scope": "app"}),
    odd("partner_api utilisation is computed from bill_amt_m2 from week 5 and no longer equals "
        "bill_amt_m1 / credit_limit.", O("wrong_month", P, 5, ["utilisation"]),
        alert={"kind": "ratio_check"}),
    odd("web scores come from a cache of 40 values from week 7.", O("cached_scores", "web", 7)),

    unsure("web defaults jump with unchanged inputs, scores, status and timing. Real deterioration and miscoded "
           "flags look alike without a repayment ledger.", E("more_bad", "web", 6, 0.2),
           alert={"kind": "default_rate", "channel": "web"}),
    unsure("app volume falls and ids skip from week 7. Lost log writes and requests refused before scoring leave "
           "the same gaps; no rejection log exists.", E("unlogged", "app", 7, 0.45),
           alert={"kind": "volume_share", "channel": "app"}),
    unsure("app outcomes suddenly track the score far better than ever (AUC jumps). Flags contaminated by the score "
           "and real decline-driven behaviour cannot be separated without the repayment ledger.",
           E("sharp_outcomes", "app", 6, 0.8),
           alert={"kind": "auc_change", "channel": "app"}),
    unsure("web loses mostly late or highly utilised rows, with id gaps. A pre-scoring filter and a log writer "
           "dropping risky requests look alike; no rejection log.", E("risky_unlogged", "web", 6, 0.92),
           alert={"kind": "default_rate", "channel": "web"}),
    unsure("From week 6 many branch accounts are scored again hours later with identical inputs. Retry logging and "
           "real re-submissions cannot be told apart without a front-end request log.",
           E("repeats", "branch", 6, 0.65), alert={"kind": "volume_share", "channel": "branch"}),
    unsure("Late-status accounts almost stop defaulting on all channels while their inputs and scores are unchanged. "
           "Real forbearance and dropped default flags need the repayment ledger.", E("late_forgiven", None, 5, 0.8),
           alert={"kind": "default_rate"}),

    well("Chance move in a small slice; full-channel distributions and golden rows are unchanged.",
         alert={"kind": "psi_thin", "metric": "pay_amt_m1"}),
    well("Chance default-rate move in a few dozen accounts; the channel and all traffic are flat.",
         alert=thin("thin_default", P, "46+")),
    well("Chance limit move in a small slice; limits by channel and week are flat.",
         alert={"kind": "psi_thin", "metric": "credit_limit"}),
    well("Harmless release: golden_results matches and AUC, calibration and inputs are unchanged.",
         release=bench(5), alert={"kind": "psi_thin", "metric": "bill_amt_m1"}),
    well("Harmless release with a small-slice default blip; overall AUC and calibration hold.",
         release=bench(6), alert=thin("thin_default", "web", "<=25")),
    well("Harmless release and a volume dip in week 8 that hits every channel alike; ids are contiguous.",
         release=bench(7), volume_dip_week=8, alert={"kind": "volume"}),
    well("The note suggests a repayment code change, but repayment status by channel and week is flat.",
         log=[[6, "data", "Repayment status codes now sourced from the new collections platform"]],
         alert={"kind": "psi_thin"}),
    well("The note suggests an outcome problem, but coverage, timing, label_status and default rate are flat.",
         log=[[6, "collections", "Outcome feed moved to a new vendor; first files were delayed in testing"]],
         alert=thin("thin_default", "web", "46+")),
    well("The note suggests new customers, but inputs are flat by channel; only the week 8 count is lower.",
         volume_dip_week=8, alert={"kind": "volume"},
         log=[[7, "marketing", "Broker campaign opened lending to a new customer group"]]),
]


def specs():
    rng = np.random.default_rng(7_000_000)
    order = rng.permutation(len(SPECS))
    seeds = 7_000_000 + rng.choice(90_000, len(SPECS), replace=False)
    return [{"id": f"fresh-{n:03d}", "split": "fresh", "seed": int(seeds[i]), **SPECS[i]}
            for n, i in enumerate(order, 1)]


def fingerprint(spec, clients, versions):
    conn, alert = build_fresh_case(spec, clients, versions)
    digest = hashlib.sha256(json.dumps(w.public_alert(alert), sort_keys=True).encode())
    for line in conn.iterdump():
        digest.update(line.encode())
    return digest.hexdigest()[:16]


def main():
    from .cardmodel import build_versions
    from .data import load_clients
    clients = load_clients()
    versions = build_versions(clients)
    cases = specs()
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    (CASE_DIR / "fresh.json").write_text(json.dumps(cases, indent=1) + "\n")
    prints = {s["id"]: fingerprint(s, clients, versions) for s in cases}
    (CASE_DIR / "fresh.fingerprints.json").write_text(json.dumps(prints, indent=1) + "\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
