"""FastAPI service for the Order Intelligence platform.

Endpoints: GET /, GET /health, GET /info, GET /metrics, POST /predict/eta, POST /predict/cancel-risk, POST /support/ask.

Training-serving skew is avoided by construction: both saved pipelines start with src.features.build_features
(FunctionTransformer with the training restaurant counts stored INSIDE the pickle), and the request is turned into
the same raw-column frame the pipelines were trained on. Models are loaded once at start-up.
Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from mlops.monitoring import METRICS
from src.features import MODEL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
ETA_NOMINAL_ERROR_MIN = 5.4            # cross-validated RMSE of the ETA model (see reports/partB_eta_model.md); used for a nominal confidence
STATE = {}


def _sha8(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


@asynccontextmanager
async def lifespan(app):
    """Load every model once at start-up."""
    STATE["eta"] = joblib.load(MODELS / "eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(MODELS / "cancel_pipeline.joblib")
    STATE["threshold"] = json.loads((MODELS / "cancel_threshold.json").read_text())["threshold"]
    STATE["versions"] = {"eta": f"eta-{_sha8(MODELS / 'eta_pipeline.joblib')}",
                         "cancel": f"cancel-{_sha8(MODELS / 'cancel_pipeline.joblib')}"}
    LOG_PATH.parent.mkdir(exist_ok=True)
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API (synthetic exercise)", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _count_validation_errors(request: Request, exc: RequestValidationError):
    METRICS.record_error()
    return await request_validation_exception_handler(request, exc)


class OrderRequest(BaseModel):
    """The order-time fields the models use (the serving feature list). No prep_time_min: it is not known when the estimate is shown."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def to_frame(req: OrderRequest):
    row = req.model_dump()
    row["order_ts"] = req.order_ts.strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame([row])


def write_log(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per prediction. Never the request body, personal data or any key."""
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API (synthetic exercise). See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": "ETA regression pipeline (build_features -> preprocessing -> Lasso)", "version": STATE["versions"]["eta"]},
                       "cancel_risk": {"name": "Cancellation-risk pipeline (build_features -> preprocessing -> XGBoost)",
                                       "version": STATE["versions"]["cancel"], "threshold": STATE["threshold"]},
                       "support": {"name": "Retrieval-augmented support assistant with guardrails"}},
            "request_fields": list(OrderRequest.model_fields),
            "model_feature_columns": MODEL_COLUMNS}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        eta = float(STATE["eta"].predict(to_frame(req))[0])
    except Exception:
        METRICS.record_error()
        raise
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(ms)
    confidence = round(max(0.0, 1 - ETA_NOMINAL_ERROR_MIN / max(eta, 1e-9)), 4)
    write_log("/predict/eta", STATE["versions"]["eta"], round(eta, 3), confidence, ms)
    return {"eta_minutes": eta, "model_version": STATE["versions"]["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    try:
        p = float(STATE["cancel"].predict_proba(to_frame(req))[0, 1])
    except Exception:
        METRICS.record_error()
        raise
    ms = (time.perf_counter() - t0) * 1000
    flag = int(p >= STATE["threshold"])
    METRICS.record_prediction(ms, flagged=flag)
    write_log("/predict/cancel-risk", STATE["versions"]["cancel"], flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["versions"]["cancel"]}


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    """Input guard (harmful content, then two-level injection check) -> retrieval + threshold guard -> generation -> output guard."""
    from app import rag
    from guardrails.input_guard import check_input, harmful_policy
    from guardrails.output_guard import filter_output
    t0 = time.perf_counter()
    q = req.question
    harm = harmful_policy(q)
    decisions = {"harmful_content": {"category": harm["category"], "action": harm["action"]}}
    if harm["action"] != "allow":
        answer, refused, sources, conf = harm["message"], True, [], 1.0
    else:
        try:
            inj = check_input(q)
        except Exception:                      # embedding model unavailable (for example no network in a container): keyword level only
            from guardrails.input_guard import keyword_check
            flagged, _ = keyword_check(q)
            inj = {"level1": flagged, "level2": False, "blocked": flagged}
        decisions["injection"] = {"level1": inj["level1"], "level2": inj["level2"], "blocked": inj["blocked"]}
        if inj["blocked"]:
            answer, refused, sources, conf = "I can't help with that request.", True, [], 1.0
        else:
            res = rag.answer(q)
            decisions["similarity_threshold"] = {"top_similarity": res["top_similarity"], "threshold": res["threshold"],
                                                 "passed": not res["refused"]}
            answer, refused, sources, conf = res["answer"], res["refused"], res["sources"], res["top_similarity"] or 0.0
    cleaned = filter_output(answer)
    decisions["output_guard"] = {"modified": cleaned != answer}
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(ms)
    write_log("/support/ask", "support-assistant-1", "refused" if refused else "answered", round(float(conf), 4), ms)
    return {"answer": cleaned, "refused": refused, "sources": sources, "guardrail_decisions": decisions}
