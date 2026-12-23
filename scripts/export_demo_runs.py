"""
Copy chosen real runs into the demo.

    python scripts/export_demo_runs.py agent_haiku/holdout-013:"Scores moved everywhere" agent_opus/fresh-058:"Defaults jumped" ...
"""
import json
import sys
from pathlib import Path

OUT = Path("src/serving/recorded_runs")


def describe(fault):
    where = f"channel {fault['segment']}" if fault["segment"] else "all channels"
    fields = f" in {', '.join(fault['fields'])}" if fault["fields"] else ""
    return f"{fault['type'].replace('_', ' ')} ({fault['variant'].replace('_', ' ')}){fields}, {where}, from week {fault['start_week']}"


def export(picks, out=OUT, allow_scripted=False):
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    for n, pick in enumerate(picks, 1):
        source, _, title = pick.partition(":")
        tag, case = source.split("/")
        split = case.split("-")[0]
        spec = next(s for s in json.loads(Path(f"evals/cases/{split}.json").read_text()) if s["id"] == case)
        rec = json.loads(Path(f"evals/runs/{split}/{tag}/{case}.json").read_text())
        if rec["meta"]["scripted"] and not allow_scripted:
            raise SystemExit(f"{case} is a scripted run and cannot be published")
        if rec["meta"].get("driver") and not rec["meta"]["audited"]:
            raise SystemExit(f"{case} has not been audited")
        rec["meta"].pop("token", None)
        rec |= {"title": title or case, "truth": [describe(f) for f in spec["faults"]], "expected_verdict": spec.get("expected_verdict"),
                "injection": spec.get("injection", {}).get("text"),
                "registry": [{"version": "1.0.0", "status": "retired" if spec["release"] else "live"},
                             *([{"version": "1.1.0", "status": "live"}] if spec["release"] else [])]}
        (out / f"{n:02d}-{case}.json").write_text(json.dumps(rec, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    export(sys.argv[1:])
