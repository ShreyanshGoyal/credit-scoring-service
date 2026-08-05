---
title: Credit Scoring Service
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Credit Scoring Service

Live demo of a production-style credit-risk scoring service: FastAPI, LightGBM,
Pydantic schema validation at the edge, and Population Stability Index drift
monitoring over a rolling request window.

This Space runs the real FastAPI application. The Gradio interface is mounted
alongside it, not in place of it.

- **Demo page:** [`/`](/) &nbsp;|&nbsp; **Gradio UI:** [`/ui`](/ui)
- **OpenAPI docs:** [`/docs`](/docs)
- **Health:** [`/health`](/health) &nbsp;|&nbsp; **Metrics:** [`/metrics`](/metrics)
- **Source:** https://github.com/ShreyanshGoyal/credit-scoring-service

The model is a LightGBM classifier trained on synthetic data mimicking the
German Credit distribution (test AUC 0.8189, Gini 0.6378, Brier 0.1957). It is
trained on first boot, so this Space runs entirely from source with no
committed model artifacts.

Nothing here is real lending advice, and no real applicant data is involved.
