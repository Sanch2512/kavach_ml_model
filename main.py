"""
KAVACH — ml-service/main.py
FastAPI inference server using pre-trained CIC-IDS-2017 Isolation Forest
"""

import numpy as np
import joblib
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

app = FastAPI(
    title="KAVACH Anomaly Detection API",
    description="Isolation Forest trained on CIC-IDS-2017 for Indian government portal threat detection",
    version="1.0.0"
)

# Allow all origins (restrict this in production to your frontend domain)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load model & scaler on startup ───────────────────────────────────────────
MODEL_PATH  = os.environ.get("MODEL_PATH",  "kavach_iforest_cicids.pkl")
SCALER_PATH = os.environ.get("SCALER_PATH", "kavach_scaler_cicids.pkl")

try:
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Model loaded from  {MODEL_PATH}")
    print(f"✅ Scaler loaded from {SCALER_PATH}")
except FileNotFoundError as e:
    raise RuntimeError(
        f"Model files not found: {e}\n"
        "Place kavach_iforest_cicids.pkl and kavach_scaler_cicids.pkl "
        "in the same directory as main.py"
    )

# ─── Civic context mapping ─────────────────────────────────────────────────────
CIVIC_CONTEXT = {
    "voter-auth-api":          "Potential voter suppression or election manipulation",
    "aadhaar-verify-service":  "Aadhaar enumeration — 1.4B citizen identities at risk",
    "election-commission-api": "Nation-state threat actor probing democratic infrastructure",
    "rti-portal":              "Activist/journalist identity extraction attempt",
    "municipal-portal":        "Civic service disruption affecting daily citizen access",
}

# ─── Schemas ──────────────────────────────────────────────────────────────────
class LogFeatures(BaseModel):
    req_per_min:        float
    auth_failure_rate:  float   # 0.0 – 1.0
    unique_endpoints:   int
    bytes_sent_avg:     float
    error_rate:         float   # 0.0 – 1.0
    session_age_sec:    float
    user_agent_entropy: float
    service:            str = "unknown-portal"

class DetectionResult(BaseModel):
    anomaly_score: float
    is_anomaly:    bool
    confidence:    float
    civic_context: str

# ─── Feature conversion ────────────────────────────────────────────────────────
def kavach_to_cicids_scaled(log: LogFeatures) -> np.ndarray:
    """Convert KAVACH log features → CICIDS feature space → scaled."""
    duration_sec = max(log.session_age_sec, 1)
    duration_min = duration_sec / 60

    dest_port        = min(log.unique_endpoints / 20 * 65535, 65535)
    flow_duration_us = duration_sec * 1_000_000
    total_fwd_pkts   = log.req_per_min * duration_min
    total_bwd_pkts   = total_fwd_pkts * log.error_rate / max(1 - log.error_rate, 0.01)
    fwd_len_total    = total_fwd_pkts * log.bytes_sent_avg
    bwd_len_total    = total_bwd_pkts * log.bytes_sent_avg * 0.3
    fwd_pkt_max      = log.bytes_sent_avg * 2
    fwd_pkt_min      = log.bytes_sent_avg * log.auth_failure_rate * 40
    fwd_pkt_mean     = log.bytes_sent_avg
    fwd_pkt_std      = log.user_agent_entropy / 3 * 500

    raw = np.array([[
        dest_port, flow_duration_us, total_fwd_pkts, total_bwd_pkts,
        fwd_len_total, bwd_len_total, fwd_pkt_max, fwd_pkt_min,
        fwd_pkt_mean, fwd_pkt_std,
    ]])
    raw = np.clip(raw, 0, None)
    return scaler.transform(raw)

# ─── Core inference ────────────────────────────────────────────────────────────
def run_inference(log: LogFeatures) -> DetectionResult:
    X         = kavach_to_cicids_scaled(log)
    raw_score = model.score_samples(X)[0]
    score     = float(np.clip((raw_score * -1 + 0.1) / 0.8, 0, 1))
    is_anomaly = model.predict(X)[0] == -1
    confidence = float(min(0.97, 0.5 + score * 0.6))
    civic = (
        CIVIC_CONTEXT.get(log.service, "Government portal anomaly detected")
        if is_anomaly else "Normal civic traffic pattern"
    )
    return DetectionResult(
        anomaly_score=round(score, 4),
        is_anomaly=is_anomaly,
        confidence=round(confidence, 4),
        civic_context=civic,
    )

# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "KAVACH ML API",
        "status": "online",
        "docs": "/docs",
        "endpoints": ["/detect", "/batch-detect", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "scaler": SCALER_PATH}

@app.post("/detect", response_model=DetectionResult)
def detect(log: LogFeatures):
    try:
        return run_inference(log)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-detect", response_model=List[DetectionResult])
def batch_detect(logs: List[LogFeatures]):
    try:
        return [run_inference(log) for log in logs]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
