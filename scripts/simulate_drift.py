"""
Drive traffic at a running service and report the resulting PSI.

    python scripts/simulate_drift.py                # shifted population, expect alerts
    python scripts/simulate_drift.py --population normal   # expect no alerts

Run `make serve` in another terminal first.
"""
import argparse
import os
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from traffic import normal_batch, shifted_batch


def simulate(base_url, population, count, seed):
    batch = (normal_batch if population == "normal" else shifted_batch)(count, seed=seed)

    print(f"Sending {count} requests from the {population} population to {base_url}/score")
    with httpx.Client(timeout=30.0) as client:
        for i, payload in enumerate(batch):
            resp = client.post(f"{base_url}/score", json=payload)
            if resp.status_code != 200:
                print(f"Error on request {i}: {resp.text}")
                return 1

    metrics = httpx.get(f"{base_url}/metrics", timeout=30.0).json()
    drift = metrics.get("feature_drift", {})
    if not drift:
        print("No drift metrics yet: the monitor reports every 100 requests.")
        return 0

    print(f"\n{'feature':<18}{'PSI':>10}   status")
    for feature, psi in sorted(drift.items(), key=lambda kv: -kv[1]):
        print(f"{feature:<18}{psi:>10.4f}   {'DRIFT' if psi > 0.2 else 'stable'}")

    flagged = sum(1 for v in drift.values() if v > 0.2)
    print(f"\n{flagged}/{len(drift)} features above the 0.2 threshold")
    if population == "normal":
        print("Expected: 0 flagged. Traffic matches the training distribution.")
    else:
        print("Expected: most flagged. Check the server logs for DRIFT ALERT lines.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--population", choices=("normal", "shifted"), default="shifted")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    raise SystemExit(simulate(args.url.rstrip("/"), args.population, args.count, args.seed))


if __name__ == "__main__":
    main()
