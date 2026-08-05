"""
Hugging Face Space entrypoint (Gradio SDK).

Docker Spaces are the natural fit for this service, but they are not available
on every account tier. The Gradio SDK is free, and HF simply runs `app.py` and
proxies whatever listens on the Space port, so this file serves the *same*
FastAPI application, with a Gradio UI mounted alongside it.

Nothing about the service changes. Routes are identical to running locally:

    /          interactive demo page (the HTML in src/serving/static)
    /ui        Gradio interface (present so the Gradio SDK has something to run)
    /docs      OpenAPI documentation
    /score     POST scoring endpoint
    /health    liveness probe
    /metrics   request count, latency percentiles, per-feature PSI

Model artifacts are not committed, so they are built on first boot.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

ARTIFACTS = os.path.join(ROOT, "artifacts")
PORT = int(os.getenv("PORT", "7860"))


def ensure_artifacts():
    """Generate data and train the model if this Space has not done so yet."""
    if os.path.exists(os.path.join(ARTIFACTS, "model.txt")):
        print("[space] artifacts present, skipping training")
        return
    print("[space] no artifacts found, running the training pipeline")
    for script in ("scripts/generate_data.py", "src/training/train.py"):
        subprocess.run([sys.executable, os.path.join(ROOT, script)],
                       cwd=ROOT, check=True)
    print("[space] training complete")


ensure_artifacts()

import gradio as gr
import uvicorn

from src.serving.app import app as api
from src.serving.app import load_artifacts
from src.serving.schemas import CreditScoreRequest

# gr.mount_gradio_app can replace the FastAPI lifespan, which would leave the
# model unloaded. load_artifacts is idempotent, so calling it here guarantees a
# ready service whether or not the lifespan runs.
os.environ.setdefault("ARTIFACTS_DIR", ARTIFACTS)
load_artifacts(ARTIFACTS)

CHECKING = ["<0", "0<=X<200", ">=200", "no checking"]
HISTORY = ["all paid", "existing paid", "delayed previously",
           "critical/other existing credit"]
PURPOSE = ["car (new)", "car (used)", "furniture/equipment", "radio/tv",
           "domestic appliances", "repairs", "education", "vacation",
           "retraining", "business", "other"]
SAVINGS = ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
EMPLOYMENT = ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]


def score(age, duration, credit_amount, checking_status, credit_history,
          purpose, savings_status, employment):
    """Call the same endpoint function the HTTP API uses. No duplicated logic."""
    from src.serving.app import score as score_endpoint
    request = CreditScoreRequest(
        age=int(age), duration=int(duration), credit_amount=int(credit_amount),
        checking_status=checking_status, credit_history=credit_history,
        purpose=purpose, savings_status=savings_status, employment=employment,
    )
    result = score_endpoint(request)
    return f"{result.probability:.4f}", result.risk_tier, result.model_version


def run_population(kind):
    """Score 100 sampled requests from one population and report the PSI table."""
    from scripts.traffic import normal_batch, shifted_batch
    from src.serving.app import monitor
    from src.serving.app import score as score_endpoint

    batch = (normal_batch if kind == "normal" else shifted_batch)(100)
    for payload in batch:
        score_endpoint(CreditScoreRequest(**payload))

    drift = monitor.get_drift_metrics() if monitor else {}
    if not drift:
        return [["window not full yet, press again", "", ""]]
    return [[feature, f"{psi:.4f}", "DRIFT" if psi > 0.2 else "stable"]
            for feature, psi in sorted(drift.items(), key=lambda kv: -kv[1])]


with gr.Blocks(title="Credit Scoring Service") as demo:
    gr.Markdown(
        "## Credit Scoring Service\n"
        "FastAPI + LightGBM scoring with PSI drift monitoring. "
        "The richer demo page is at [`/`](/), the API docs at [`/docs`](/docs)."
    )
    with gr.Row():
        with gr.Column():
            age = gr.Number(label="Age", value=35, precision=0)
            duration = gr.Number(label="Duration (months)", value=24, precision=0)
            amount = gr.Number(label="Credit amount (DM)", value=3000, precision=0)
            checking = gr.Dropdown(CHECKING, value="<0", label="Checking status")
            history = gr.Dropdown(HISTORY, value="existing paid", label="Credit history")
            purpose = gr.Dropdown(PURPOSE, value="car (new)", label="Purpose")
            savings = gr.Dropdown(SAVINGS, value="<100", label="Savings status")
            employment = gr.Dropdown(EMPLOYMENT, value="1<=X<4", label="Employment")
            go = gr.Button("Score applicant", variant="primary")
        with gr.Column():
            out_prob = gr.Textbox(label="Default probability")
            out_tier = gr.Textbox(label="Risk tier")
            out_ver = gr.Textbox(label="Model version")

    go.click(score,
             [age, duration, amount, checking, history, purpose, savings, employment],
             [out_prob, out_tier, out_ver])

    gr.Markdown(
        "### Drift monitoring\n"
        "Each button scores 100 requests **sampled** from a population and reports "
        "the Population Stability Index against the training distribution. Normal "
        "traffic should stay under the 0.2 threshold; the shifted population "
        "(older, unemployed, much larger loans) should blow through it.\n\n"
        "Sampling matters: a window of 100 *identical* requests has zero variance "
        "and scores a large PSI even for an ordinary applicant, so repeating one "
        "payload would prove nothing."
    )
    with gr.Row():
        normal_btn = gr.Button("Send 100 normal requests")
        drift_btn = gr.Button("Simulate demographic shift", variant="primary")
    drift_table = gr.Dataframe(headers=["Feature", "PSI", "Status"],
                               label="Population Stability Index", wrap=True)
    normal_btn.click(lambda: run_population("normal"), None, drift_table)
    drift_btn.click(lambda: run_population("shifted"), None, drift_table)

app = gr.mount_gradio_app(api, demo, path="/ui")

if __name__ == "__main__":
    print(f"[space] serving on 0.0.0.0:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
