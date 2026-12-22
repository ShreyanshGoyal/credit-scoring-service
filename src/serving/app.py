import json
import logging
import os
import time
from contextlib import asynccontextmanager

import joblib
import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .agent_demo import router as agent_router
from .monitor import DriftMonitor
from .schemas import CreditScoreRequest, CreditScoreResponse

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state
app_state = {}
monitor = None

def load_artifacts(artifacts_dir: str | None = None) -> None:
    """
    Populate app_state and the drift monitor from artifacts on disk.

    Normally called by the lifespan handler on startup. It is exposed as a
    plain function, and is idempotent, so an embedding host that does not run
    FastAPI lifespans (for example a Gradio Space mounting this app) can call
    it directly instead of serving an uninitialised model.
    """
    if app_state.get('model') is not None:
        return

    artifacts_dir = artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts/")
    try:
        app_state['preprocessor'] = joblib.load(os.path.join(artifacts_dir, 'preprocessor.joblib'))

        model = lgb.Booster(model_file=os.path.join(artifacts_dir, 'model.txt'))
        app_state['model'] = model

        with open(os.path.join(artifacts_dir, 'metadata.json')) as f:
            app_state['metadata'] = json.load(f)

        with open(os.path.join(artifacts_dir, 'schema.json')) as f:
            app_state['schema'] = json.load(f)

        global monitor
        monitor = DriftMonitor(os.path.join(artifacts_dir, 'reference_stats.json'))

        logger.info("Successfully loaded ML artifacts.")
    except Exception as e:
        logger.error(f"Failed to load artifacts: {e}")
        raise RuntimeError("Could not initialize ML service") from e

    # Metrics
    app_state['request_count'] = 0
    app_state['latencies'] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    # Cleanup
    app_state.clear()

app = FastAPI(title="Credit Scoring Service", lifespan=lifespan)
app.include_router(agent_router)

@app.get("/", include_in_schema=False)
def demo_page():
    """Interactive demo page. The API itself is documented at /docs."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_version": app_state['metadata']['model_version']}

@app.post("/score", response_model=CreditScoreResponse)
def score(request: CreditScoreRequest):
    start_time = time.time()
    
    # 1. Validate & Parse
    features_dict = request.model_dump()
    
    # 2. Monitor Drift
    monitor.log_request(features_dict)
    
    # 3. Preprocess
    # We need to construct a DataFrame with the exact column order expected by the preprocessor
    df = pd.DataFrame([features_dict])
    # The preprocessor expects columns defined in schema
    try:
        # Preprocessor returns a numpy array
        X_processed = app_state['preprocessor'].transform(df)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Preprocessing error: {e}")
        raise HTTPException(status_code=400, detail="Error preprocessing input features")
        
    # 4. Predict
    # LightGBM booster predict returns probabilities for the positive class (or array if multiclass)
    # Since we saved booster natively and trained on binary classification, it returns proba for class 1
    proba = float(app_state['model'].predict(X_processed)[0])
    
    # 5. Business Logic (Risk Tier)
    if proba < 0.2:
        tier = 'LOW'
    elif proba < 0.6:
        tier = 'MEDIUM'
    else:
        tier = 'HIGH'
        
    # Track latency
    latency_ms = (time.time() - start_time) * 1000
    app_state['latencies'].append(latency_ms)
    # Keep last 1000 latencies for metrics
    if len(app_state['latencies']) > 1000:
        app_state['latencies'] = app_state['latencies'][-1000:]
    app_state['request_count'] += 1
    
    return CreditScoreResponse(
        probability=proba,
        risk_tier=tier,
        model_version=app_state['metadata']['model_version']
    )

@app.get("/metrics")
def metrics():
    import numpy as np
    lats = app_state['latencies']
    p50 = float(np.percentile(lats, 50)) if lats else 0.0
    p95 = float(np.percentile(lats, 95)) if lats else 0.0
    
    return {
        "request_count": app_state['request_count'],
        "latency_ms_p50": p50,
        "latency_ms_p95": p95,
        "feature_drift": monitor.get_drift_metrics() if monitor else {}
    }
