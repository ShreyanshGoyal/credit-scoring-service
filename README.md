# Credit Scoring Service

Reference implementation of the serving and monitoring patterns I use in production credit-risk work.

## Try it

The service ships with an interactive demo page at `/`: fill in an applicant,
get a default probability and risk tier, then press **Simulate demographic
shift** to push 100 requests from a deliberately skewed population and watch the
PSI drift alerts fire live.

One command, no local Python or model files needed. The image trains its own
model during the build:

```bash
docker build -t credit-scoring-service . && docker run --rm -p 8000:8000 credit-scoring-service
```

Then open <http://127.0.0.1:8000>.

| Route | What it is |
|---|---|
| `/` | Interactive demo page |
| `/docs` | Auto-generated OpenAPI documentation |
| `/score` | `POST` scoring endpoint |
| `/health` | Liveness probe, also used by the container healthcheck |
| `/metrics` | Request count, p50/p95 latency, per-feature PSI |

### Hosted demo

Deploy a public Space in one command:

```bash
HF_TOKEN=hf_xxx ./deploy/huggingface/deploy.sh <hf-username> credit-scoring-service gradio
```

Two SDKs are supported. `docker` uses the Dockerfile above. `gradio` is always
available on the free tier and runs the identical FastAPI app via
[`deploy/huggingface/app.py`](deploy/huggingface/app.py), with a Gradio UI
mounted at `/ui`. Either way the routes, the model and the drift monitor are
the same. See [deploy/huggingface](deploy/huggingface).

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

The model is a LightGBM classifier trained on synthetic data mimicking the German Credit risk distribution. 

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

The service tracks rolling feature distributions and triggers a warning if the Population Stability Index (PSI) exceeds `0.2`. 

To simulate a sudden shift in applicant demographics (e.g., highly skewed age and requested amounts), run:

```bash
python scripts/simulate_drift.py
```

**Output (Server Logs):**
```text
WARNING:src.serving.monitor:DRIFT ALERT: Feature age PSI is 7.8256 (> 0.2)
WARNING:src.serving.monitor:DRIFT ALERT: Feature duration PSI is 6.5573 (> 0.2)
WARNING:src.serving.monitor:DRIFT ALERT: Feature credit_amount PSI is 6.9054 (> 0.2)
```

## Design Decisions

- **PSI for Drift**: Population Stability Index is symmetric and highly interpretable for categorical and binned numerical features, making it the industry standard in credit risk.
- **Golden-row Regression Tests**: Pinning predictions on 20 historical rows catches unintended behavioral changes during refactors that aggregate metrics (like AUC) might mask.
- **Strict Schema Validation**: Pydantic ensures malformed or adversarial inputs are rejected at the edge before hitting the ML pipeline, preventing silent inference errors.
- **Decoupled Training**: The training script outputs versioned artifacts (`model.txt`, `preprocessor.joblib`, `reference_stats.json`) ensuring the serving layer is entirely stateless regarding the training process.
- **No-Root Docker**: The container runs as an unprivileged user (`appuser`) fulfilling essential security requirements for production deployment.
- **Self-Contained Image**: The model is trained during the Docker build rather than copied in, so `data/` and `artifacts/` stay out of version control and any clean checkout produces a runnable, reproducible container.

## Limitations

- **Toy Dataset**: Relies on a synthetic generator mimicking the German Credit dataset to avoid licensing issues and network flakiness.
- **Single Node State**: The drift monitor maintains its sliding window in memory. In a multi-worker production environment, this would require a shared data store like Redis.
- **No Auth**: Endpoints are unprotected. A real deployment would enforce OAuth2 or API key authentication.
