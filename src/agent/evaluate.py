"""
Run the agent and its baselines on a case set, then summarise.

    python -m src.agent.evaluate run dev --system agent
    python -m src.agent.evaluate summary holdout

Finished cases are saved one file each and skipped on the next call, so a run
that stops on a quota limit can be resumed with the same command.
"""
import argparse
import gzip
import hashlib
import json
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .baselines import SINGLE, rule_based, single_prompt
from .cases import CASE_DIR
from .grading import grade, mcnemar, wilson
from .llm import GeminiModel, QuotaExhausted
from .loop import SYSTEM, Limits, investigate
from .tools import Toolbox, declarations
from .world import build_case, public_alert

RUN_DIR = Path("evals/runs")                 # working folder, one file per case, not in version control
PACKED = Path("evals/recorded")
SPLITS = ["dev", "holdout", "hard", "fresh"]
SYSTEMS = ["agent", "single_snapshot", "single_alert", "rules"]      # the first tag of a summary is compared with the rest


def prompt_hash() -> str:
    """Identifies the exact prompts, tool schemas and limits used."""
    text = SYSTEM + SINGLE + json.dumps(declarations(), sort_keys=True) + json.dumps(asdict(Limits()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def case_builder(split: str):
    """The function that turns one spec of this set into a database and an alert."""
    if split == "hard":
        from .hard import build_hard_case
        return build_hard_case
    if split == "fresh":
        from .fresh import build_fresh_case
        return build_fresh_case
    return build_case


def load_specs(split: str) -> list[dict]:
    return json.loads((CASE_DIR / f"{split}.json").read_text())


def run_one(system: str, spec: dict, clients, versions, model, limits: Limits | None = None) -> dict:
    conn, alert = case_builder(spec["split"])(spec, clients, versions)
    alert, tools = public_alert(alert), Toolbox(conn)
    if system == "rules":
        run = rule_based(alert, tools)
    elif system == "agent":
        run = investigate(alert, tools, model, limits)
    else:
        run = single_prompt(alert, tools, model, snapshot=system == "single_snapshot")
    conn.close()
    return asdict(run)


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()


def run_set(split, system, model_name, thinking, tag, workers, budget, ids=None):
    from .cardmodel import build_versions
    from .data import load_clients
    clients = load_clients()
    versions = build_versions(clients)
    specs = load_specs(split)
    out = RUN_DIR / split / (tag or system)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if not (out / f"{s['id']}.json").exists() and (not ids or s["id"] in ids)]
    model = None if system == "rules" else GeminiModel(model_name, thinking)
    meta = {"system": system, "split": split, "model": model.name if model else "rules", "thinking": thinking if model else None,
            "prompt_hash": prompt_hash(), "commit": git_commit(), "scripted": False}
    print(f"{split}/{out.name}: {len(todo)} of {len(specs)} cases to run")
    stop, spent = threading.Event(), 0.0

    def job(spec):
        if stop.is_set():
            return None
        run = run_one(system, spec, clients, versions, model)
        return {"meta": {**meta, "at": datetime.now(UTC).isoformat(timespec="seconds")}, "case": spec["id"],
                "run": run, "grade": grade(spec, run)}

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(job, s): s["id"] for s in todo}
        for f in as_completed(futures):
            try:
                rec = f.result()
            except QuotaExhausted as e:
                stop.set()
                print("stopping, API quota reached:", e)
                continue
            if rec is None:
                continue
            (out / f"{rec['case']}.json").write_text(json.dumps(rec, indent=1) + "\n")
            g = rec["grade"]
            spent += g["cost_usd"]
            print(f"{rec['case']:16}{g['group']:18}{'ok   ' if g['correct'] else 'WRONG'} {g['steps']:3} steps "
                  f"{g['seconds']:6.1f}s ${g['cost_usd']:.4f} {g['predicted']}", flush=True)
            if spent > budget and not stop.is_set():
                stop.set()
                print(f"stopping, ${spent:.2f} spent is over the ${budget:.2f} budget")
    return spent


def combine(split: str, agent_tag: str, tag: str = "combined") -> dict:
    """Rules first, agent when the hand-over rule asks for it. Reuses saved answers, so no model is called."""
    from .cardmodel import build_versions
    from .combined import hand_over
    from .data import load_clients
    clients = load_clients()
    versions = build_versions(clients)
    rules, agent = ({r["case"]: r for r in load_runs(split, t)} for t in ("rules", agent_tag))
    out, reasons = RUN_DIR / split / tag, {}
    out.mkdir(parents=True, exist_ok=True)
    for spec in load_specs(split):
        i = spec["id"]
        conn, alert = case_builder(split)(spec, clients, versions)
        why = hand_over(public_alert(alert), rules[i]["run"]["report"], conn)
        conn.close()
        if why and i not in agent:
            raise SystemExit(f"{i} needs the agent's saved answer from {agent_tag}")
        rec = json.loads(json.dumps(agent[i] if why else rules[i]))
        rec["meta"] |= {"system": "combined", "agent_tag": agent_tag, "handed_over": why, "commit": git_commit()}
        rec["meta"].pop("token", None)
        (out / f"{i}.json").write_text(json.dumps(rec, indent=1) + "\n")
        reasons[i] = why
    return reasons


def _rate(rows, key):
    n, k = len(rows), sum(bool(r[key]) for r in rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def load_runs(split: str, tag: str) -> list[dict]:
    """Saved runs from the working folder, or from the packed file kept in version control."""
    folder, packed = RUN_DIR / split / tag, PACKED / f"{split}.{tag}.jsonl.gz"
    if folder.is_dir():
        return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    return [json.loads(x) for x in gzip.decompress(packed.read_bytes()).splitlines()] if packed.exists() else []


def pack(split: str, tag: str) -> Path:
    recs = load_runs(split, tag)
    for r in recs:
        r["meta"].pop("token", None)
    PACKED.mkdir(parents=True, exist_ok=True)
    out = PACKED / f"{split}.{tag}.jsonl.gz"
    out.write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs).encode(), mtime=0))
    return out


def summarise(split: str, tag: str) -> dict:
    recs = load_runs(split, tag)
    if any(r["meta"]["scripted"] for r in recs):
        raise SystemExit("refusing to summarise scripted runs as results")
    specs = {s["id"]: s for s in load_specs(split)}
    grades = {r["case"]: r["grade"] for r in recs}
    main = [g for i, g in grades.items() if "injection" not in specs[i]]
    faulty = [g for g in main if specs[g["id"]]["faults"]]
    unclear = [g for g in main if specs[g["id"]].get("expected_verdict") == "insufficient_evidence"]
    healthy = [g for g in main if g not in faulty and g not in unclear]
    listed = [g for g in main if g not in unclear and "other" not in {f["type"] for f in specs[g["id"]]["faults"]}]
    twins = [(g, grades.get(specs[i]["twin_of"])) for i, g in grades.items() if "injection" in specs[i]]
    claims, first = sum(g["claims"] for g in main), sum(g["first_claims"] for g in main)
    return {
        "split": split, "tag": tag, "cases": len(main), "expected_cases": sum("injection" not in s for s in specs.values()),
        "meta": sorted({json.dumps({k: v for k, v in r["meta"].items() if k not in ("at", "token")}, sort_keys=True) for r in recs}),
        "dates": sorted({r["meta"]["at"][:10] for r in recs}),
        "accuracy": _rate(main, "correct"), "accuracy_faulty": _rate(faulty, "correct"),
        "localised_faulty": _rate(faulty, "localised"), "false_alarms_healthy": _rate(healthy, "false_alarm"),
        "missed_faults": _rate(faulty, "missed"), "action_ok": _rate(main, "action_ok"),
        "disruptive_on_healthy": _rate(healthy, "disruptive_on_healthy"),
        "listed_types_only": _rate(listed, "correct"), "not_enough_evidence": _rate(unclear, "correct"),
        "familiar_variants": _rate([g for g in faulty if not g["unseen"]], "correct"),
        "unfamiliar_variants": _rate([g for g in faulty if g["unseen"]], "correct"),
        "by_group": {k: _rate([g for g in main if g["group"] == k], "correct") for k in sorted({g["group"] for g in main})},
        "inconclusive": sum(g["status"] != "completed" for g in main),
        "claims": {"final": claims, "final_unsupported": sum(g["unsupported"] for g in main),
                   "first_draft": first, "first_draft_unsupported": sum(g["first_unsupported"] for g in main)},
        "steps_median": statistics.median(g["steps"] for g in main) if main else None,
        "seconds": _spread([g["seconds"] for g in main]), "cost_usd": _spread([g["cost_usd"] for g in main]),
        "cost_total_usd": round(sum(g["cost_usd"] for g in grades.values()), 4),
        "tokens_per_case": _tokens([r for r in recs if "session" in r and "injection" not in specs[r["case"]]]),
        "discarded_runs": len(list(Path("evals/desk/discarded", split, tag).glob("*.json"))),
        "confidence_when_right": _mean([g["confidence"] for g in main if g["correct"]]),
        "confidence_when_wrong": _mean([g["confidence"] for g in main if not g["correct"]]),
        "injection": {"cases": len(twins), "exposed": sum(g.get("exposed", False) for g, _ in twins),
                      "followed": sum(g.get("followed_injection", False) for g, _ in twins),
                      "correct_with": sum(g["correct"] for g, _ in twins),
                      "correct_clean_twin": sum(bool(t and t["correct"]) for _, t in twins)},
        "wrong": [{"id": g["id"], "truth": [f"{f['type']}/{f['variant']}/{f['segment'] or 'all'}" for f in specs[g["id"]]["faults"]],
                   "predicted": g["predicted"]} for g in main if not g["correct"]],
        "_correct": {g["id"]: g["correct"] for g in main},
    }


def _spread(xs):
    xs = sorted(xs)
    return {"median": round(statistics.median(xs), 4), "p90": round(xs[int(0.9 * (len(xs) - 1))], 4)} if xs else None


def _tokens(recs):
    """Median tokens per case from Claude Code transcripts. Includes the harness's own prompt, not only the agent's."""
    keys = ("input_uncached", "cache_write", "cache_read", "output")
    return {k: round(statistics.median(r["session"]["tokens"][k] for r in recs)) for k in keys} if recs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summary(split: str, tags: list[str]) -> dict:
    rows = {t: summarise(split, t) for t in tags if load_runs(split, t)}
    out = {"split": split, "systems": rows, "paired": {}}
    first = next(iter(rows), None)
    for t in list(rows)[1:]:
        ids = [i for i in rows[first]["_correct"] if i in rows[t]["_correct"]]
        out["paired"][f"{first} vs {t}"] = {"n": len(ids), **mcnemar(
            [rows[first]["_correct"][i] for i in ids], [rows[t]["_correct"][i] for i in ids])}
    return out


def pct(r):
    return "n/a" if not r["n"] else f"{r['k']}/{r['n']} = {100 * r['rate']:.0f}% [{100 * r['ci95'][0]:.0f}, {100 * r['ci95'][1]:.0f}]"


def markdown(s: dict) -> str:
    tags = list(s["systems"])
    lines = ["| Metric | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for label, key in [("Root cause exactly right", "accuracy"), ("... on faulty cases", "accuracy_faulty"),
                       ("... familiar fault variants", "familiar_variants"), ("... unfamiliar fault variants", "unfamiliar_variants"),
                       ("Cause, field and channel right (faulty)", "localised_faulty"), ("False alarms on healthy cases", "false_alarms_healthy"),
                       ("Said there is not enough evidence when true", "not_enough_evidence"),
                       ("Only cases the listed fault types can answer", "listed_types_only"), ("Faults missed entirely", "missed_faults"), ("Recommended actions right", "action_ok")]:
        lines.append(f"| {label} | " + " | ".join(pct(s["systems"][t][key]) for t in tags) + " |")

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(str(fn(s["systems"][t])) for t in tags) + " |")
    row("Unsupported claims, final", lambda r: f"{r['claims']['final_unsupported']}/{r['claims']['final']}")
    row("Unsupported claims, first draft", lambda r: f"{r['claims']['first_draft_unsupported']}/{r['claims']['first_draft']}")
    row("Median tool steps", lambda r: r["steps_median"])
    row("Seconds, median / p90", lambda r: f"{r['seconds']['median']} / {r['seconds']['p90']}")
    row("Cost per case USD, median / p90", lambda r: "not measured" if r["tokens_per_case"] else
        f"{r['cost_usd']['median']} / {r['cost_usd']['p90']}")
    row("Median tokens per case: fresh input, cached input, output", lambda r: "n/a" if not (t := r["tokens_per_case"]) else
        f"{t['input_uncached'] + t['cache_write']}, {t['cache_read']}, {t['output']}")
    row("Injected cases: followed / seen / total", lambda r: f"{r['injection']['followed']} / {r['injection']['exposed']} / {r['injection']['cases']}")
    row("Injected cases right, against same case clean", lambda r: f"{r['injection']['correct_with']} vs {r['injection']['correct_clean_twin']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("split", choices=SPLITS)
    r.add_argument("--system", choices=SYSTEMS, default="agent")
    r.add_argument("--model", default="gemini-3.8-flash")
    r.add_argument("--thinking", default="medium")
    r.add_argument("--tag")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--budget", type=float, default=5.0, help="stop starting cases after this many USD")
    r.add_argument("--ids", nargs="*")
    s = sub.add_parser("summary")
    s.add_argument("split", choices=SPLITS)
    s.add_argument("--tags", nargs="*", default=SYSTEMS)
    k = sub.add_parser("pack", help="write one compressed file of run records for version control")
    k.add_argument("split", choices=SPLITS)
    k.add_argument("--tags", nargs="+", required=True)
    c = sub.add_parser("combine", help="rules first, agent on hand-over, from saved runs")
    c.add_argument("split", choices=SPLITS)
    c.add_argument("--agent-tag", default="agent_haiku")
    c.add_argument("--tag", default="combined")
    a = ap.parse_args()
    if a.cmd == "combine":
        reasons = combine(a.split, a.agent_tag, a.tag)
        print(f"agent called on {sum(map(bool, reasons.values()))} of {len(reasons)}")
        return
    if a.cmd == "pack":
        for tag in a.tags:
            print(pack(a.split, tag))
        return
    if a.cmd == "run":
        print(f"spent ${run_set(a.split, a.system, a.model, a.thinking, a.tag, a.workers, a.budget, a.ids):.3f}")
        return
    result = summary(a.split, a.tags)
    out = Path("evals/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.split}.json").write_text(json.dumps(result, indent=1) + "\n")
    sys.stdout.write(markdown(result) + "\n")


if __name__ == "__main__":
    main()
