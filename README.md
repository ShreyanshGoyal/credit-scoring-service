# Credit Scoring Service

Reference implementation of the serving and monitoring patterns I use in production credit-risk work.
The model is trained on **synthetic data**, so its scores show the pipeline working, not real lending performance.

### ▶ [Live demo](https://credit-scoring-service-1042616833497.asia-southeast1.run.app/)

Running on Cloud Run (Singapore). Score an applicant, then send normal vs.
shifted traffic and watch the drift monitor react.

> The service scales to zero, so the first request after an idle period takes
> about 10 to 15 seconds to wake. Subsequent requests are fast.

[API docs](https://credit-scoring-service-1042616833497.asia-southeast1.run.app/docs)
· [/health](https://credit-scoring-service-1042616833497.asia-southeast1.run.app/health)
· [/metrics](https://credit-scoring-service-1042616833497.asia-southeast1.run.app/metrics)

## Try it locally

The service ships with an interactive demo page at `/`: fill in an applicant and
get a default probability and risk tier, then send 100 sampled requests from
either a normal or a deliberately shifted population and watch the PSI drift
monitor stay quiet for one and alert on the other.

One command, no local Python or model files needed. The image trains its own
model during the build:

```bash
docker build -t credit-scoring-service . && docker run --rm -p 8000:8000 credit-scoring-service
```

Then open <http://127.0.0.1:8000>.

| Route | What it is |
|---|---|
| `/` | Interactive demo page |
| `/agent` | Recorded investigations by the incident agent, with the approval step |
| `/docs` | Auto-generated OpenAPI documentation |
| `/score` | `POST` scoring endpoint |
| `/health` | Liveness probe, also used by the container healthcheck |
| `/metrics` | Request count, p50/p95 latency, per-feature PSI |

### Hosting

The container is `PORT`-aware and self-contained, so it deploys as-is to any
platform that builds a Dockerfile from a git repo. The live demo above runs on
**Google Cloud Run**, built from this repo by Cloud Build on every push to
`main`, scaling to zero between requests.

**Hugging Face Spaces** is also supported via
[deploy/huggingface](deploy/huggingface), which handles both the Docker and
Gradio SDKs in one command:

```bash
HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh <hf-username> credit-scoring-service gradio
```

Note that Hugging Face now requires a PRO subscription to host Gradio or Docker
Spaces; only Static Spaces are free, and those cannot run a Python backend.

## Architecture

```mermaid
flowchart LR
    Client[Client] -->|POST /score| API[FastAPI Server]
    API -->|Validate| Pydantic[Schemas]
    API -->|Transform| Preprocessor[Scikit-learn Pipeline]
    Preprocessor -->|Predict| Model[LightGBM]
    API -->|Log Features| Monitor[Drift Monitor]
    Monitor -->|Check PSI| Logs[Alert Logs]
```

## Quickstart

Build and run the container in one step:

```bash
make demo
```

Or work locally without Docker:

```bash
pip install -r requirements-dev.txt
make train     # generate synthetic data and fit the model
make serve     # uvicorn on 127.0.0.1:8000
make test      # pytest
make lint      # ruff
```

Test the prediction endpoint:

```bash
curl -s -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
    "age": 35,
    "duration": 24,
    "credit_amount": 3000,
    "checking_status": "<0",
    "credit_history": "existing paid",
    "purpose": "car (new)",
    "savings_status": "<100",
    "employment": "1<=X<4"
}'
```

**Output:**
```json
{"probability":0.33185282549709955,"risk_tier":"MEDIUM","model_version":"1.0.0"}
```

## Evaluation

The model is a LightGBM classifier trained on 1,000 synthetic rows that mimic the German Credit dataset. Metrics are on a 200-row held-out split, which is also used for early stopping, so treat them as slightly optimistic.

| Metric | Value |
|--------|-------|
| Test AUC | 0.8189 |
| Test Gini | 0.6378 |
| Test Brier Score | 0.1957 |

Reproduce these results using:
```bash
make train
```

## Drift Demo

The service scores drift over a 100-request tumbling window: each batch of 100
scored requests is compared against the training distribution using Population Stability Index, alerting
above `0.2`.

Both populations are **sampled** from a distribution rather than replayed from a
single payload, which is what makes the comparison meaningful (see the note
below). With the service running:

```bash
python scripts/simulate_drift.py --population normal    # expect no alerts
python scripts/simulate_drift.py --population shifted   # expect alerts
```

100 requests each, seed 7 (the script default), so these are reproducible:

| Feature | Normal traffic | Shifted population |
|---|---|---|
| `employment` | 0.0144 | **8.5276** |
| `credit_amount` | 0.0093 | **6.9054** |
| `purpose` | 0.0732 | **6.3426** |
| `age` | 0.0988 | **6.2387** |
| `credit_history` | 0.0327 | **5.6269** |
| `checking_status` | 0.0755 | **5.5144** |
| `duration` | 0.0461 | **3.5834** |
| `savings_status` | 0.0343 | **1.2593** |
| **Features flagged** | **0 / 8** | **8 / 8** |

Server logs during the shifted run:

```text
WARNING:src.serving.monitor:DRIFT ALERT: Feature employment PSI is 8.5276 (> 0.2)
WARNING:src.serving.monitor:DRIFT ALERT: Feature credit_amount PSI is 6.9054 (> 0.2)
WARNING:src.serving.monitor:DRIFT ALERT: Feature age PSI is 6.2387 (> 0.2)
```

> **Why sampled and not repeated.** PSI compares distributions, so a window of
> 100 *identical* requests has zero variance and scores a PSI around 7 even for a
> completely ordinary applicant. Replaying one payload would light up every
> feature and prove nothing about drift detection. Sampling shows the real
> behaviour: matched traffic stays quiet, shifted traffic does not.

## Incident agent

An LLM agent that investigates why a credit model is misbehaving. It gets an alert, tests explanations with seven read-only tools
(SQL, drift, data quality, performance, golden rows, model history), and writes a short report. Code checks the numbers
in each evidence claim against the tool output it cites. It cannot act: a person approves each recommendation, and actions are simulated and logged.

It works on a separate model trained on the public UCI credit-card default data. Tests use planted faults with known answers.

The best design tested runs hand-written rules first and calls the agent only when they cannot explain the alert:

| Exactly right, 95% interval | Hand-written rules | Rules, then agent | Agent alone | Single prompt, no tools |
|---|---|---|---|---|
| Pre-registered test, 60 cases, Claude Opus 5.6 | 72% [59, 81] | **87%** [76, 93] | 90% [80, 95] | 78% [66, 87] |
| First holdout, 82 cases, Claude Haiku 5.5 | **93%** [85, 97] | not pre-registered | 79% [69, 87] | 51% [41, 62] |

- In the pre-registered test the combination gained 9 cases and lost none (p = 0.004). 8 of the 9 are fault types the rules have no name for, and
  those were 9 of the 60 cases by design.
- The smaller model lost to the rules on the first holdout.
- Opus got 0 of 6 cases where the right answer was "not enough evidence". It gave a firm answer instead.

The faults are simulated, and Claude helped write them, so this is not an independent test. The models ran through Claude Code, not this
deployed service. The `/agent` page replays saved runs, including wrong ones, and never calls a model.
[Method, failures and limits](docs/agent.md).

## Design Decisions

- **PSI for Drift**: Population Stability Index is symmetric and highly interpretable for categorical and binned numerical features, making it the industry standard in credit risk.
- **Golden-row Regression Tests**: Pinning predictions on 20 fixed synthetic rows catches unintended behavioral changes during refactors that aggregate metrics (like AUC) might mask.
- **Strict Schema Validation**: Pydantic ensures malformed or adversarial inputs are rejected at the edge before hitting the ML pipeline, preventing silent inference errors.
- **Decoupled Training**: The training script outputs versioned artifacts (`model.txt`, `preprocessor.joblib`, `reference_stats.json`) ensuring the serving layer is entirely stateless regarding the training process.
- **No-Root Docker**: The container runs as an unprivileged user (`appuser`) fulfilling essential security requirements for production deployment.
- **Self-Contained Image**: The model is trained during the Docker build rather than copied in, so `data/` and `artifacts/` stay out of version control and any clean checkout produces a runnable, reproducible container.

## Limitations

- **Toy Dataset**: Relies on a synthetic generator mimicking the German Credit dataset to avoid licensing issues and network flakiness.
- **Single Node State**: The drift monitor keeps its tumbling window in memory. In a multi-worker production environment, this would require a shared data store like Redis.
- **No Auth**: Endpoints are unprotected. A real deployment would enforce OAuth2 or API key authentication.
