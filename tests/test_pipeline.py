"""Unit tests for the modular ML pipeline (Atelier 3)."""

from pathlib import Path

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def test_prepare_data(tmp_path: Path) -> None:
    """Verify data preparation returns non-empty train/test splits."""
    csv_path = str(tmp_path / "dataset.csv")
    X_train, X_test, y_train, y_test = prepare_data(data_path=csv_path)
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_train_save_load_evaluate_predict(tmp_path: Path) -> None:
    """Verify full train -> save -> load -> evaluate -> predict cycle."""
    csv_path = str(tmp_path / "dataset.csv")
    model_path = str(tmp_path / "model.joblib")

    X_train, X_test, y_train, y_test = prepare_data(data_path=csv_path)
    model = train_model(X_train, y_train, n_estimators=10, log_mlflow=False)
    saved = save_model(model, model_path=model_path)
    assert Path(saved).exists()

    loaded = load_model(model_path=model_path)
    metrics = evaluate_model(loaded, X_test, y_test, log_mlflow=False)
    assert metrics["accuracy"] >= 0.8

    result = predict([5.1, 3.5, 1.4, 0.2], model=loaded)
    assert result["class_name"] in {"setosa", "versicolor", "virginica"}
    assert "probabilities" in result
