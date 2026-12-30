import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("bus-delay-api")

app = FastAPI(title="Bus Delay Predictor")

# Allow browser frontends from any origin to call the API (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model.pkl")
meta_path = Path("model_meta.json")
model_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

# Lightweight in-memory prediction counters for basic monitoring
stats = {
    "total_predictions": 0,
    "delayed_predictions": 0,
    "prob_sum": 0.0,
    "last_latency_ms": 0.0,
}


class TripRequest(BaseModel):
    num__distance_km: float
    num__scheduled_mins: float
    num__dep_hour: float
    num__day_of_week: float
    num__rain_mm: float
    num__hist_speed_kmph: float
    cat__bus_type_express: float
    cat__bus_type_sleeper: float
    cat__bus_type_standard: float
    cat__route_id_CHN_CBE: float = 0.0
    cat__route_id_MDU_CBE: float = 0.0
    cat__route_id_VPM_CBE: float = 0.0


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": type(model).__name__,
        "model_name": model_meta.get("model_name"),
        "trained_at": model_meta.get("trained_at"),
    }


@app.get("/metrics")
def metrics():
    total = stats["total_predictions"]
    return {
        "total_predictions": total,
        "delayed_rate": round(stats["delayed_predictions"] / total, 4) if total else 0.0,
        "avg_delayed_prob": round(stats["prob_sum"] / total, 4) if total else 0.0,
        "last_latency_ms": round(stats["last_latency_ms"], 2),
        "training_metrics": model_meta.get("metrics", {}),
    }


@app.post("/predict")
def predict(req: TripRequest):
    start = time.perf_counter()
    data = {
        "num__distance_km": req.num__distance_km,
        "num__scheduled_mins": req.num__scheduled_mins,
        "num__dep_hour": req.num__dep_hour,
        "num__day_of_week": req.num__day_of_week,
        "num__rain_mm": req.num__rain_mm,
        "num__hist_speed_kmph": req.num__hist_speed_kmph,
        "cat__bus_type_express": req.cat__bus_type_express,
        "cat__bus_type_sleeper": req.cat__bus_type_sleeper,
        "cat__bus_type_standard": req.cat__bus_type_standard,
        "cat__route_id_CHN-CBE": req.cat__route_id_CHN_CBE,
        "cat__route_id_MDU-CBE": req.cat__route_id_MDU_CBE,
        "cat__route_id_VPM-CBE": req.cat__route_id_VPM_CBE,
    }
    df = pd.DataFrame([data])
    prob = float(model.predict_proba(df)[0, 1])
    pred = int(prob >= 0.5)
    latency_ms = (time.perf_counter() - start) * 1000

    stats["total_predictions"] += 1
    stats["delayed_predictions"] += pred
    stats["prob_sum"] += prob
    stats["last_latency_ms"] = latency_ms

    logger.info("predict prob=%.3f pred=%d latency_ms=%.2f", prob, pred, latency_ms)
    return {"delayed_prob": round(prob, 3), "prediction": pred}
