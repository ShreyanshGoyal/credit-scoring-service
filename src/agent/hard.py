"""
A harder, frozen set of 40 cases, one design each. Nothing in a built database
names the design or states the truth; that lives only in the spec.

    python -m src.agent.hard      # rewrites evals/cases/hard.json and fingerprints

two_faults (10): scaled limit on web hiding inside a real low-limit shift; bad
release masked by late defaults; zero-filled payments plus a label swap elsewhere;
real late payers plus shifted repayment codes; scaled limit opposing a high-balance
shift; stalled outcomes plus null status; sentinel limit plus uncalibrated release;
provisional outcomes plus collapsed status; cached scores plus scaled bills; frozen
limit plus noisy release.
misleading (10): seven true causes beside a release, change entry or timing that
points elsewhere, and three healthy cases that look alarming.
late_or_missing (7): one-channel stall, late defaulters (channel, all, merely slow),
provisional zeros, random outcome loss, payments zeroed on some weekdays.
unlisted (7): replayed requests, channel mislabelled, bills shuffled between
accounts, utilisation from the wrong month, future time stamps, repeated outcome
rows, scores offset by one account.
insufficient (6): default rate up or down on a channel or overall, ranking lost on
one channel, unlogged requests, web traffic reappearing as app. No repayment
ledger, rejection log or front-end log exists to separate the explanations.
"""
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from . import world as w
from .cardmodel import split
from .cases import BILLS, CASE_DIR, PAYS
from .data import FEATURES, add_utilisation

LIMIT, PAY1, BILL1 = ["credit_limit"], ["pay_amt_m1"], ["bill_amt_m1"]
P = "partner_api"


# ------------------------------------------------------- input edits (pre-score)

def _weekday_zero(df, f, rng):
    day = pd.to_datetime(df["scored_at"]).dt.day_of_week.to_numpy()
    df.loc[w._mask(df, f) & (day >= 4), f["fields"]] = 0.0


def _shuffle_accounts(df, f, rng):
    at = np.flatnonzero(w._mask(df, f))
    for field in f["fields"]:
        df.loc[at, field] = rng.permutation(df.loc[at, field].to_numpy())


def _wrong_month(df, f, rng):          # runs after utilisation is derived
    m = w._mask(df, f)
    limit = df.loc[m, "credit_limit"].where(df.loc[m, "credit_limit"] != 0)
    df.loc[m, "utilisation"] = (df.loc[m, "bill_amt_m2"] / limit).round(4)


# ------------------------------------------------------- log edits (post-score)

def _cached_scores(df, f, rng):
    at = np.flatnonzero(w._mask(df, f))
    cache = df.loc[at[:40], "score"].to_numpy()
    df.loc[at, "score"] = rng.choice(cache, len(at))


def _offset_scores(df, f, rng):
    at = np.flatnonzero(w._mask(df, f))
    df.loc[at, "score"] = np.roll(df.loc[at, "score"].to_numpy(), 1)


def _future_stamps(df, f, rng):
    m = w._mask(df, f)
    later = pd.to_datetime(df.loc[m, "scored_at"]) + pd.Timedelta(days=14)
    df.loc[m, "scored_at"] = later.dt.strftime("%Y-%m-%d %H:%M:%S")


def _relabel(df, f, rng):
    df.loc[w._mask(df, f, f["rate"], rng), "channel"] = f["to"]


INPUT = {"weekday_zero": _weekday_zero, "shuffled_accounts": _shuffle_accounts}
LOG = {"cached_scores": _cached_scores, "offset_scores": _offset_scores,
       "future_stamps": _future_stamps, "relabelled": _relabel}


# ----------------------------------------------------- outcome and row edits

def _edit_outcomes(df, out, f, rng):
    ids = set(df.loc[w._mask(df, f), "request_id"])
    hit = out["request_id"].isin(ids).to_numpy()
    draw = rng.random(len(out))
    if f["variant"] == "random_loss":
        return out[~(hit & (draw < f["rate"]))]
    if f["variant"] == "slow_defaulters":
        slow = hit & (out["defaulted"] == 1).to_numpy()
        at = pd.to_datetime(out["received_at"])
        at[slow] += pd.to_timedelta(rng.uniform(18, 40, slow.sum()), unit="D").round("s")
        out = out.assign(received_at=at.dt.strftime("%Y-%m-%d %H:%M:%S"))
        return out[(at <= w.AS_OF).to_numpy()]
    if f["variant"] == "repeated_rows":
        twice = out[hit & (out["defaulted"] == 1).to_numpy()]
        return pd.concat([out, twice, twice]).sort_values("request_id", kind="stable")
    if f["variant"] in ("more_bad", "fewer_bad"):
        new = int(f["variant"] == "more_bad")
        out = out.copy()
        out.loc[hit & (draw < f["rate"]), "defaulted"] = new
    if f["variant"] == "mixed_up":
        out = out.copy()
        at = np.flatnonzero(hit & (draw < f["rate"]))
        col = out.columns.get_loc("defaulted")
        out.iloc[at, col] = rng.permutation(out.iloc[at, col].to_numpy())
    return out


def _replay(df, out, f, rng):
    """Send some requests twice: same account and score, new id, seconds later."""
    again = df[w._mask(df, f, f["rate"], rng)].copy()
    old = again["request_id"].to_numpy()
    again["request_id"] = df["request_id"].max() + 1 + np.arange(len(again))
    later = pd.to_datetime(again["scored_at"]) + pd.Timedelta(seconds=2)
    again["scored_at"] = later.dt.strftime("%Y-%m-%d %H:%M:%S")
    new = dict(zip(old, again["request_id"]))
    twin = out[out["request_id"].isin(new)].assign(request_id=lambda t: t["request_id"].map(new))
    return (pd.concat([df, again]).sort_values(["scored_at", "request_id"], kind="stable"),
            pd.concat([out, twin]))


# ----------------------------------------------------------------------- alert

def _alert(conn, spec):
    alert = w.make_alert(conn, spec)
    want = spec.get("alert")
    if not want:
        return alert
    if want["kind"] in ("default_rate", "volume_share", "outcome_share"):
        df = pd.read_sql("select s.request_id, week, channel, defaulted from scoring_log s "
                         "left join outcomes o using (request_id)", conn).drop_duplicates("request_id")
        channel = want.get("channel")
        base, cur = df[df.week.isin(w.BASELINE_WEEKS)], df[df.week.isin(w.CURRENT_WEEKS)]
        if want["kind"] == "volume_share":
            a, b = ((t.channel == channel).mean() for t in (base, cur))
            metric, threshold = "Relative change in share of scoring volume", 0.25
        elif want["kind"] == "outcome_share":
            a, b = (t[t.channel == channel].defaulted.notna().mean() for t in (base, cur))
            metric, threshold = "Relative change in share of accounts with an outcome", 0.1
        else:
            a, b = ((t[t.channel == channel] if channel else t).defaulted.mean() for t in (base, cur))
            metric, threshold = "Relative change in observed default rate", 0.25
        picked = {"metric": metric, "scope": f"channel={channel}" if channel else "all traffic",
                  "value": round(float(abs(b / a - 1)), 4), "threshold": threshold}
    else:
        found = [r for r in w.monitor_readings(conn) if r["kind"] == want["kind"]
                 and want.get("scope", "") in r["scope"] and want.get("metric", "") in r["metric"]]
        best = max(found, key=lambda r: r["ratio"])
        picked = {k: best[k] for k in ("metric", "scope", "value", "threshold")}
    return alert | picked


# ------------------------------------------------------------------ the case

def build_hard_case(spec, clients, versions):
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
            _wrong_month(df, f, rng)

    release = spec.get("release")
    df["model_version"], df["score"] = "1.0.0", versions["good"].score(df)
    registry = [("1.0.0", "2026-06-15 09:00:00", "live", round(versions["good"].training_auc, 4),
                 "Scheduled build")]
    if release:
        mask = (df["week"] >= release["week"]).to_numpy()
        new = versions[release["kind"]]
        df.loc[mask, "model_version"] = "1.1.0"
        df.loc[mask, "score"] = new.score(df[mask])
        at = w.WEEK1 + w.timedelta(days=7 * (release["week"] - 1))
        registry = [(*registry[0][:2], "retired", *registry[0][3:]),
                    ("1.1.0", at.strftime("%Y-%m-%d 00:00:00"), "live", round(new.training_auc, 4),
                     "Scheduled rebuild")]
    df["score"] = df["score"].round(5)

    golden = valid.head(20)[FEATURES].copy()
    rows = []
    for version, key in [("1.0.0", "good")] + ([("1.1.0", release["kind"])] if release else []):
        want, got = versions[key].signed_off_score(golden), versions[key].score(golden)
        rows += [(i + 1, version, round(float(a), 5), round(float(b), 5)) for i, (a, b) in enumerate(zip(want, got))]

    df["partner_note"] = np.where(df["channel"] == P, [f"ref {r}" for r in rng.integers(1000, 9999, len(df))], None)
    changes = w._change_log(spec, release, rng)
    changes += [(w._when(rng, week), part, text) for week, part, text in spec.get("log", [])]

    for f in edits:
        if f["variant"] == "unlogged":          # ids were issued, rows never written
            df = df[~w._mask(df, f, f["rate"], rng)].reset_index(drop=True)
    out = w._outcomes(df, spec, rng)
    for f in edits:
        out = _edit_outcomes(df, out, f, rng)
        if f["variant"] == "replayed":
            df, out = _replay(df, out, f, rng)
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

def F(kind, variant, segment, start, fields=(), **extra):
    return {"type": kind, "variant": variant, "segment": segment, "start_week": start,
            "fields": list(fields), **extra}


def case(group, why, faults=(), verdict=None, **extra):
    faults = list(faults)
    bad = next((f for f in faults if f["type"] == "bad_model_version"), None)
    if bad:
        extra["release"] = {"kind": bad["variant"], "week": bad["start_week"]}
    return {"group": group, "faults": faults, "release": None, "unseen_variant": True,
            "expected_verdict": verdict or ("fault" if faults else "no_fault"), "why": why, **extra}


def two(why, *faults, **kw):
    return case("two_faults", why, faults, **kw)


def mis(why, *faults, **kw):
    return case("misleading", why, faults, **kw)


def late(why, *faults, **kw):
    return case("late_or_missing", why, faults, **kw)


def odd(why, *faults, **kw):
    return case("unlisted", why, faults, **kw)


def unsure(why, *extras, **kw):
    return case("insufficient", why, verdict="insufficient_evidence", extras=list(extras), **kw)


def bench(week):
    return {"kind": "benign_release", "week": week}


def U(variant, factor, fields, segment, start):
    return F("unit_change", variant, segment, start, fields, factor=factor)


def M(variant, fields, segment, start, rate=1.0):
    return F("missing_field", variant, segment, start, fields, rate=rate)


def R(variant, field, segment, start):
    return F("category_remap", variant, segment, start, [field])


def S(variant, segment, start, strength=1.3):
    return F("population_shift", variant, segment, start, strength=strength)


def L(variant, segment, start, rate=0.85):
    return F("label_delay", variant, segment, start, rate=rate)


def B(variant, start):
    return F("bad_model_version", variant, None, start)


def O(variant, segment, start, fields=(), **extra):
    return F("other", variant, segment, start, fields, **extra)


def E(variant, segment, start, rate):
    return F("none", variant, segment, start, rate=rate)


SPECS = [
    two("Web limits are 100x from week 5 while all traffic really moves to low limits from week 6. Web limits are "
        "impossible values; other channels keep the same scale with more small limits and more defaults.",
        U("cents", 100.0, LIMIT, "web", 5), S("low_limit", None, 6)),
    two("A column-swapped release is partly hidden by late defaults. golden_results 1.1.0 differs from sign-off; "
        "from week 7 most defaulters have no outcome row.", B("swapped_columns", 5), L("positives_late", None, 7)),
    two("Zeroed pay_amt_m1 on app and swapped education on partner_api, two weeks apart. Per-channel zero share, "
        "and limits by education label on partner_api, prove both.",
        M("zero_fill", PAY1, "app", 5), R("swap", "education", P, 7)),
    two("Real late payers rise everywhere and hide shifted repayment codes on branch. Branch loses no_use entirely "
        "after week 6 while other channels keep it.", S("late_payers", None, 5), R("shift_codes", "repay_status_m1", "branch", 6)),
    two("partner_api limits are divided by 30 while app really gets higher balances. partner_api limits are off the "
        "usual grid and utilisation is about 30x; app bills and utilisation rise on the same scale.",
        S("high_balance", "app", 5), U("currency", 1 / 30, LIMIT, P, 6)),
    two("Null repayment status on app and stalled outcomes on web. Null counts and outcome coverage by channel and "
        "week separate them.", M("null", ["repay_status_m1"], "app", 5), L("feed_stalled", "web", 6)),
    two("A -999 limit on web, then an uncalibrated release. Unchanged non-web inputs get far higher scores under "
        "1.1.0 than the observed default rate.", M("sentinel", LIMIT, "web", 6), B("uncalibrated", 7)),
    two("Collapsed revolving status on web, then provisional zeros everywhere. Web has no revolving; label_status "
        "shows provisional from week 7.", R("collapse", "repay_status_m2", "web", 5), L("provisional_zero", None, 7)),
    two("App scores come from a small cache and partner_api bills arrive in thousands. App has about 40 distinct "
        "scores; partner_api bill columns are 1000x smaller.",
        O("cached_scores", "app", 5), U("thousands", 0.001, BILLS, P, 6)),
    two("Branch limits are frozen at one value, then a release trained on noisy labels. One branch limit repeats; "
        "AUC falls on every channel under 1.1.0.", M("frozen", LIMIT, "branch", 5), B("noisy_labels", 7)),

    mis("Payments arrive in thousands on partner_api the week a harmless release goes out. golden_results matches "
        "and only partner_api pay columns shrink.", U("thousands", 0.001, PAYS, P, 6), release=bench(6),
        alert={"kind": "score_channel", "scope": P}),
    mis("The change log blames the web payment form but app loses pay_amt_m1. Nulls appear only on app rows.",
        M("null", PAY1, "app", 5), log=[[5, "web", "Web payment form rebuilt, amount inputs changed"]]),
    mis("A schema migration note suggests a unit error, but partner_api accounts really are smaller. Limits stay on "
        "the usual grid and bills, lateness and defaults move together.", S("low_limit", P, 6),
        log=[[6, "partner_api", "Partner gateway moved to a new amount schema"]]),
    mis("A campaign note suggests new kinds of customers, but the new model ranks badly. Inputs are unchanged; AUC "
        "falls for 1.1.0 although golden_results matches.", B("noisy_labels", 6),
        log=[[6, "marketing", "Campaign opened applications to a new customer segment"]],
        alert={"kind": "score"}),
    mis("A billing feed migration note points at inputs, but the release reads columns in the wrong order. Inputs "
        "are unchanged and golden_results 1.1.0 differs.", B("swapped_columns", 6),
        log=[[6, "data", "Billing and payment feed migrated to new warehouse tables"]]),
    mis("Scores jump the week of a harmless release, but late payers really increased. golden_results matches; "
        "repayment history, payments and defaults move together.", S("late_payers", None, 6), release=bench(6),
        alert={"kind": "score"}),
    mis("The log points at web education options, but branch merges high_school into other. high_school vanishes "
        "only on branch.", R("merge_other", "education", "branch", 7),
        log=[[7, "web", "Education options on the web form redesigned"]]),
    mis("A gateway failover note and halved week 8 volume look like lost data, but every channel falls alike, ids "
        "are contiguous and inputs, scores and outcomes are unchanged.", volume_dip_week=8,
        log=[[8, "platform", "Scoring gateway failover during an incident, service restored"]],
        alert={"kind": "volume"}),
    mis("A thin week 8 slice breaches PSI right after a hotfix note. Full-channel distributions and golden rows "
        "are unchanged.", release=bench(5), log=[[7, "data", "Hotfix applied to the scoring feed after complaints"]],
        alert={"kind": "psi_thin"}),
    mis("A limit system migration note accompanies a thin-slice limit alert. Limits by channel and week are "
        "unchanged.", log=[[7, "data", "Credit limit system migrated to a new platform"]],
        alert={"kind": "psi_thin", "metric": "credit_limit"}),

    late("partner_api outcomes stop from week 5. Coverage is near zero there and normal elsewhere.",
         L("feed_stalled", P, 5)),
    late("App defaulters report late, so app looks safer. Inputs and scores are unchanged, coverage drops and "
         "received defaults almost vanish.", L("positives_late", "app", 6, 0.8),
         alert={"kind": "default_rate", "channel": "app"}),
    late("Web outcomes are placeholders. label_status is provisional on web from week 5.",
         L("provisional_zero", "web", 5), alert={"kind": "default_rate", "channel": "web"}),
    late("A third of branch outcomes never arrive, regardless of default. Coverage falls on branch only while the "
         "default rate holds.", L("random_loss", "branch", 6, 0.35),
         alert={"kind": "outcome_share", "channel": "branch"}),
    late("Defaulters' outcomes take weeks instead of days, so recent weeks miss them. received_at minus scored_at "
         "exceeds 9 days only for defaults from week 5.", L("slow_defaulters", None, 5),
         alert={"kind": "default_rate"}),
    late("Late defaulters coincide with a harmless release and imitate a miscalibrated model. golden_results "
         "matches and coverage drops.", L("positives_late", None, 6, 0.8), release=bench(6),
         alert={"kind": "calibration"}),
    late("Web payments are zero only on rows scored Friday to Sunday. Zero share by weekday proves an "
         "intermittent feed.", F("missing_field", "weekday_zero", "web", 5, PAY1),
         alert={"kind": "psi_channel", "scope": "web", "metric": "pay_amt_m1"}),

    odd("Many partner_api requests are logged twice. Identical feature rows seconds apart, and inflated volume.",
        O("replayed", P, 6, rate=0.6), alert={"kind": "volume_share", "channel": P}),
    odd("Most partner_api traffic is labelled branch. Partner reference notes appear on branch rows as partner_api "
        "volume falls by the same amount.", O("relabelled", P, 5, rate=0.75, to="branch"),
        alert={"kind": "volume_share", "channel": P}),
    odd("bill_amt_m1 is shuffled between app accounts. Its distribution is unchanged but its correlation with "
        "bill_amt_m2 collapses.", F("other", "shuffled_accounts", "app", 6, BILL1),
        alert={"kind": "psi_channel", "scope": "app"}),
    odd("utilisation on web is computed from bill_amt_m2. It no longer equals bill_amt_m1 / credit_limit.",
        O("wrong_month", "web", 5, ["utilisation"])),
    odd("Branch rows are stamped 14 days ahead. Their outcomes are received before they were scored, and dates "
        "disagree with the week column.", O("future_stamps", "branch", 6)),
    odd("Defaulted outcomes on app are written three times. outcomes has repeated request_id rows, inflating the "
        "default rate.", O("repeated_rows", "app", 5), alert={"kind": "calibration"}),
    odd("Web scores are offset by one account. Version and golden rows are unchanged, yet score no longer follows "
        "repayment status and web AUC is near 0.5.", O("offset_scores", "web", 6), alert={"kind": "auc"}),

    unsure("partner_api defaults jump with unchanged inputs, scores and timing. Real deterioration and miscoded "
           "outcomes look alike without a repayment ledger.", E("more_bad", P, 6, 0.22),
           alert={"kind": "default_rate", "channel": P}),
    unsure("App defaults fall sharply with unchanged inputs and final, timely outcomes. Real improvement and "
           "dropped default flags cannot be separated.", E("fewer_bad", "app", 5, 0.7),
           alert={"kind": "default_rate", "channel": "app"}),
    unsure("Defaults rise on every channel in week 7 beside a harmless release, inputs unchanged. An economic turn "
           "and an outcome coding error look alike.", E("more_bad", None, 7, 0.18), release=bench(7),
           alert={"kind": "calibration"}),
    unsure("Branch ranking weakens while default rate, inputs and scores are unchanged. Outcomes joined to wrong "
           "accounts and changed behaviour need the source ledger to separate.", E("mixed_up", "branch", 5, 0.55),
           alert={"kind": "auc"}),
    unsure("partner_api rows thin out and request ids skip. Lost log writes and requests refused before scoring "
           "leave the same gaps; no rejection log exists.", E("unlogged", P, 6, 0.55),
           log=[[6, "risk", "Pre-scoring eligibility checks moved to a separate service"]],
           alert={"kind": "volume_share", "channel": P}),
    unsure("Web volume reappears as app volume with identical accounts. Real migration and mislabelling need a "
           "front-end log.", E("relabelled", "web", 6, 0.8) | {"to": "app"},
           log=[[6, "app", "Session routing between web and app front ends changed"]],
           alert={"kind": "volume_share", "channel": "web"}),
]


def specs():
    rng = np.random.default_rng(9_000_000)
    order = rng.permutation(len(SPECS))
    seeds = 9_000_000 + rng.choice(90_000, len(SPECS), replace=False)   # alert ids show the seed
    return [{"id": f"hard-{n:03d}", "split": "hard", "seed": int(seeds[i]), **SPECS[i]}
            for n, i in enumerate(order, 1)]


def fingerprint(spec, clients, versions):
    conn, alert = build_hard_case(spec, clients, versions)
    h = hashlib.sha256(json.dumps(w.public_alert(alert), sort_keys=True).encode())
    for line in conn.iterdump():
        h.update(line.encode())
    return h.hexdigest()[:16]


def main():
    from .cardmodel import build_versions
    from .data import load_clients
    clients = load_clients()
    versions = build_versions(clients)
    cases = specs()
    CASE_DIR.mkdir(parents=True, exist_ok=True)
    (CASE_DIR / "hard.json").write_text(json.dumps(cases, indent=1) + "\n")
    prints = {s["id"]: fingerprint(s, clients, versions) for s in cases}
    (CASE_DIR / "hard.fingerprints.json").write_text(json.dumps(prints, indent=1) + "\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
