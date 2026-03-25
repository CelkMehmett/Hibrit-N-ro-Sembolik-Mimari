from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import ABWinnerWeights
from .feature_mapper import TransactionInput
from .model_registry import ModelRegistry
from .predictor import OnnxPredictor


class PredictRequest(BaseModel):
    amount_try: float = Field(ge=0)
    timestamp_iso: str
    is_new_device: bool
    geo_distance_km: float = Field(ge=0)
    recipient_blacklisted_signal: bool
    velocity_last_hour: int = Field(ge=0)


class PredictResponse(BaseModel):
    prediction: Dict[str, Any]
    model_version: str
    served_at: str
    quality_gate: str


class BatchPredictRequest(BaseModel):
    items: List[PredictRequest]


class BatchPredictResponse(BaseModel):
    predictions: List[Dict[str, Any]]
    model_version: str
    served_at: str


class RegisterModelRequest(BaseModel):
    version: str
    source_dir: str = "artifacts"
    notes: str = ""
    set_active: bool = True


class ActivateModelRequest(BaseModel):
    version: str


class ABCompareRequest(BaseModel):
    version_a: str
    version_b: str
    input: PredictRequest


ONNX_PATH = os.getenv("ONNX_PATH", "artifacts/perception.onnx")
META_PATH = os.getenv("META_PATH", "artifacts/label_meta.json")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
REGISTRY_DIR = os.getenv("REGISTRY_DIR", "artifacts/registry")

app = FastAPI(title="Perception API", version=MODEL_VERSION)
predictor = OnnxPredictor(onnx_path=ONNX_PATH, meta_path=META_PATH)
registry = ModelRegistry(REGISTRY_DIR)
_predictor_cache: Dict[str, OnnxPredictor] = {}
ab_weights = ABWinnerWeights.from_env()


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "Perception API is running",
        "health": "/health",
        "predict": "/predict",
        "predict_batch": "/predict/batch",
        "registry_models": "/registry/models",
        "ab_compare": "/ab/compare",
        "docs": "/docs",
    }


def _get_predictor_for_version(version: str) -> OnnxPredictor:
    if version in _predictor_cache:
        return _predictor_cache[version]
    paths = registry.get_paths(version)
    p = OnnxPredictor(onnx_path=paths["onnx"], meta_path=paths["meta"])
    _predictor_cache[version] = p
    return p


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    return {
        "model_version": MODEL_VERSION,
        "risk_temperature": predictor.risk_temperature,
        "suspicious_threshold": predictor.suspicious_threshold,
        "low_confidence_threshold": predictor.thresholds.low_confidence_threshold,
        "ood_threshold": predictor.thresholds.ood_threshold,
        "active_registry_version": registry.get_active_version(),
        "ab_winner_weights": {
            "risk_weight": ab_weights.risk_weight,
            "confidence_weight": ab_weights.confidence_weight,
            "suspicious_weight": ab_weights.suspicious_weight,
            "tie_threshold": ab_weights.tie_threshold,
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    txn = TransactionInput(
        amount_try=req.amount_try,
        timestamp_iso=req.timestamp_iso,
        is_new_device=req.is_new_device,
        geo_distance_km=req.geo_distance_km,
        recipient_blacklisted_signal=req.recipient_blacklisted_signal,
        velocity_last_hour=req.velocity_last_hour,
    )
    active_version = registry.get_active_version()
    run_predictor = _get_predictor_for_version(active_version) if active_version else predictor
    pred = run_predictor.predict(txn)
    quality_gate = "manual_review_recommended" if pred["kalite_bayraklari"]["dusuk_guven"] else "auto_decision_allowed"
    return PredictResponse(
        prediction=pred,
        model_version=active_version or MODEL_VERSION,
        served_at=datetime.now(timezone.utc).isoformat(),
        quality_gate=quality_gate,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    txns = [
        TransactionInput(
            amount_try=i.amount_try,
            timestamp_iso=i.timestamp_iso,
            is_new_device=i.is_new_device,
            geo_distance_km=i.geo_distance_km,
            recipient_blacklisted_signal=i.recipient_blacklisted_signal,
            velocity_last_hour=i.velocity_last_hour,
        )
        for i in req.items
    ]
    active_version = registry.get_active_version()
    run_predictor = _get_predictor_for_version(active_version) if active_version else predictor
    preds = run_predictor.predict_batch(txns)
    return BatchPredictResponse(
        predictions=preds,
        model_version=active_version or MODEL_VERSION,
        served_at=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/registry/models")
def list_models() -> Dict[str, Any]:
    return {
        "active_version": registry.get_active_version(),
        "models": registry.list_versions(),
    }


@app.post("/registry/register")
def register_model(req: RegisterModelRequest) -> Dict[str, Any]:
    out = registry.register(version=req.version, source_dir=req.source_dir, notes=req.notes)
    if req.set_active:
        registry.set_active_version(req.version)
    return {"registered": out["version"], "set_active": req.set_active}


@app.post("/registry/activate")
def activate_model(req: ActivateModelRequest) -> Dict[str, str]:
    registry.set_active_version(req.version)
    return {"active_version": req.version}


@app.post("/ab/compare")
def ab_compare(req: ABCompareRequest) -> Dict[str, Any]:
    txn = TransactionInput(
        amount_try=req.input.amount_try,
        timestamp_iso=req.input.timestamp_iso,
        is_new_device=req.input.is_new_device,
        geo_distance_km=req.input.geo_distance_km,
        recipient_blacklisted_signal=req.input.recipient_blacklisted_signal,
        velocity_last_hour=req.input.velocity_last_hour,
    )
    pa = _get_predictor_for_version(req.version_a).predict(txn)
    pb = _get_predictor_for_version(req.version_b).predict(txn)
    risk_a = float(pa["risk_seviyesi"])
    risk_b = float(pb["risk_seviyesi"])
    conf_a = float(pa["guven_skoru"])
    conf_b = float(pb["guven_skoru"])
    susp_a = 1.0 if pa["supheli_aktivite"] else 0.0
    susp_b = 1.0 if pb["supheli_aktivite"] else 0.0

    risk_delta = round(risk_b - risk_a, 4)
    conf_delta = round(conf_b - conf_a, 4)

    # Lower is better for conservative score.
    score_a = (
        ab_weights.risk_weight * risk_a
        - ab_weights.confidence_weight * conf_a
        + ab_weights.suspicious_weight * susp_a
    )
    score_b = (
        ab_weights.risk_weight * risk_b
        - ab_weights.confidence_weight * conf_b
        + ab_weights.suspicious_weight * susp_b
    )
    score_delta = round(score_b - score_a, 4)

    if abs(score_delta) <= ab_weights.tie_threshold:
        winner = "tie"
        summary = "Iki model konservatiflik skorunda benzer."
    elif score_b < score_a:
        winner = req.version_b
        summary = f"{req.version_b} daha konservatif ve guvenli gorunuyor."
    else:
        winner = req.version_a
        summary = f"{req.version_a} daha konservatif ve guvenli gorunuyor."

    return {
        "version_a": req.version_a,
        "version_b": req.version_b,
        "prediction_a": pa,
        "prediction_b": pb,
        "delta": {
            "risk_seviyesi": risk_delta,
            "guven_skoru": conf_delta,
            "supheli_degisimi": pb["supheli_aktivite"] != pa["supheli_aktivite"],
            "islem_turu_degisimi": pb["islem_turu"] != pa["islem_turu"],
            "konservatiflik_skoru": score_delta,
        },
        "conservative_score": {
            "version_a": round(score_a, 4),
            "version_b": round(score_b, 4),
            "weights": {
                "risk_weight": ab_weights.risk_weight,
                "confidence_weight": ab_weights.confidence_weight,
                "suspicious_weight": ab_weights.suspicious_weight,
            },
        },
        "winner": winner,
        "winner_summary": summary,
        "served_at": datetime.now(timezone.utc).isoformat(),
    }

