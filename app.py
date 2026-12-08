"""FastAPI REST service exposing predict() and retrain() (Atelier 4 + Atelier 6)."""

import logging
import os
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from model_pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fastapi-mlops")

MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
DATA_PATH = os.getenv("DATA_PATH", DEFAULT_DATA_PATH)
INDEX_HTML = Path(__file__).parent / "static" / "index.html"

app = FastAPI(
    title="Iris MLOps Prediction API",
    description="API REST exposant predict() et retrain() avec FastAPI & MLflow",
    version="1.0.0",
)

_cached_model = None


def get_or_load_model():
    """Return cached model or load it from MODEL_PATH."""
    global _cached_model
    if _cached_model is None:
        logger.info("Loading model from %s", MODEL_PATH)
        _cached_model = load_model(MODEL_PATH)
    return _cached_model


class PredictRequest(BaseModel):
    """Input features for Iris classification."""

    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)


class PredictResponse(BaseModel):
    """Prediction output schema."""

    prediction: int
    class_name: str
    probabilities: Dict[str, float]


class RetrainRequest(BaseModel):
    """Hyperparameters for retraining the model."""

    n_estimators: int = Field(100, ge=10, le=500)
    max_depth: Optional[int] = Field(None, ge=1, le=50)
    test_size: float = Field(0.2, gt=0.05, lt=0.5)


class RetrainResponse(BaseModel):
    """Retraining output schema."""

    message: str
    model_path: str
    metrics: Dict[str, float]


@app.get("/", include_in_schema=False)
def serve_web_ui():
    """Serve ergonomic Web UI (Atelier 6 Excellence)."""
    if INDEX_HTML.exists():
        return FileResponse(INDEX_HTML)
    return {"message": "Iris MLOps API is running. Visit /docs for Swagger UI."}


@app.get("/health")
def health_check():
    """Verify API and model availability."""
    model_exists = Path(MODEL_PATH).exists()
    return {"status": "ok", "model_path": MODEL_PATH, "model_loaded": model_exists}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(payload: PredictRequest):
    """Predict iris species from 4 numeric features."""
    try:
        model = get_or_load_model()
        features = [
            payload.sepal_length,
            payload.sepal_width,
            payload.petal_length,
            payload.petal_width,
        ]
        result = predict(features, model_path=MODEL_PATH, model=model)
        return PredictResponse(**result)
    except FileNotFoundError as exc:
        logger.error("Model not found at %s: %s", MODEL_PATH, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Modèle introuvable à {MODEL_PATH}. Entraînez le modèle d'abord.",
        ) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/retrain", response_model=RetrainResponse)
def retrain_endpoint(payload: RetrainRequest):
    """Retrain the model with new hyperparameters and reload it (Atelier 4)."""
    global _cached_model
    try:
        X_train, X_test, y_train, y_test = prepare_data(
            data_path=DATA_PATH,
            test_size=payload.test_size,
        )
        new_model = train_model(
            X_train,
            y_train,
            n_estimators=payload.n_estimators,
            max_depth=payload.max_depth,
        )
        saved = save_model(new_model, model_path=MODEL_PATH)
        metrics = evaluate_model(new_model, X_test, y_test)
        _cached_model = new_model
        return RetrainResponse(
            message="Modèle réentraîné et rechargé avec succès.",
            model_path=saved,
            metrics=metrics,
        )
    except Exception as exc:
        logger.exception("Retraining failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
