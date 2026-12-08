"""Modular ML pipeline for data preparation, training, evaluation, and inference."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = "data/dataset.csv"
DEFAULT_MODEL_PATH = "models/model.joblib"
FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def ensure_dataset(data_path: str = DEFAULT_DATA_PATH) -> str:
    """Create the Iris CSV dataset if it does not already exist."""
    path = Path(data_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=FEATURE_COLUMNS)
        df["target"] = iris.target
        df.to_csv(path, index=False)
    return str(path)


def prepare_data(
    data_path: str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset from CSV and split into train and test sets."""
    resolved_path = ensure_dataset(data_path)
    df = pd.read_csv(resolved_path)
    df = df.dropna()
    X = df[FEATURE_COLUMNS]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def _configure_mlflow() -> None:
    """Configure MLflow tracking URI from environment or local SQLite database."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "iris-mlops"))


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    log_mlflow: bool = True,
) -> RandomForestClassifier:
    """Train a RandomForestClassifier and optionally log parameters to MLflow."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    if log_mlflow:
        try:
            _configure_mlflow()
            with mlflow.start_run(run_name="train_model"):
                mlflow.log_param("n_estimators", n_estimators)
                mlflow.log_param("max_depth", max_depth)
                mlflow.log_param("random_state", random_state)
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
        except Exception as exc:
            print(f"[MLflow warning] Could not log training run: {exc}")

    return model


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    log_mlflow: bool = True,
) -> Dict[str, float]:
    """Evaluate a trained model and return classification metrics."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
    }

    if log_mlflow:
        try:
            _configure_mlflow()
            with mlflow.start_run(run_name="evaluate_model"):
                for name, value in metrics.items():
                    mlflow.log_metric(name, value)
        except Exception as exc:
            print(f"[MLflow warning] Could not log evaluation metrics: {exc}")

    return metrics


def save_model(model: Any, model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Save a trained model to disk with joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return str(path)


def load_model(model_path: str = DEFAULT_MODEL_PATH) -> Any:
    """Load a trained model from disk using joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return joblib.load(path)


def predict(
    features: List[float],
    model_path: str = DEFAULT_MODEL_PATH,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run inference on a single 4-feature sample and return prediction + probs."""
    if len(features) != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Expected {len(FEATURE_COLUMNS)} features {FEATURE_COLUMNS}, "
            f"got {len(features)}"
        )

    loaded_model = model if model is not None else load_model(model_path)
    input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    pred_idx = int(loaded_model.predict(input_df)[0])

    probabilities: Dict[str, float] = {}
    if hasattr(loaded_model, "predict_proba"):
        probs = np.asarray(loaded_model.predict_proba(input_df)[0], dtype=float)
        probabilities = {
            CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))
        }

    return {
        "prediction": pred_idx,
        "class_name": CLASS_NAMES[pred_idx],
        "probabilities": probabilities,
    }
