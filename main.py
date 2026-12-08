"""CLI entrypoint for executing the modular ML pipeline steps (Atelier 2)."""

import argparse
from typing import Optional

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


def run_prepare(data_path: str = DEFAULT_DATA_PATH):
    """Run data preparation step."""
    X_train, X_test, y_train, y_test = prepare_data(data_path=data_path)
    print(f"Data prepared: train={len(X_train)} rows, test={len(X_test)} rows")
    return X_train, X_test, y_train, y_test


def run_train(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
):
    """Run data preparation, training, and model saving."""
    X_train, _, y_train, _ = prepare_data(data_path=data_path)
    model = train_model(
        X_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )
    saved_path = save_model(model, model_path=model_path)
    print(f"Model trained and saved to {saved_path}")
    return model


def run_evaluate(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
):
    """Load saved model and evaluate on test set."""
    _, X_test, _, y_test = prepare_data(data_path=data_path)
    model = load_model(model_path=model_path)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Evaluation metrics: {metrics}")
    return metrics


def run_all(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
):
    """Execute full ML pipeline: prepare -> train -> save -> evaluate."""
    X_train, X_test, y_train, y_test = prepare_data(data_path=data_path)
    model = train_model(
        X_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )
    saved_path = save_model(model, model_path=model_path)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Model saved to {saved_path}")
    print(f"Evaluation metrics: {metrics}")
    return metrics


def main() -> None:
    """Parse CLI arguments and run the requested pipeline step."""
    parser = argparse.ArgumentParser(description="ML Pipeline CLI (Atelier 2)")
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["prepare", "train", "evaluate", "predict", "all"],
        help="Pipeline step to execute",
    )
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument(
        "--features",
        type=float,
        nargs=4,
        default=[5.1, 3.5, 1.4, 0.2],
        help="Four iris features for prediction",
    )
    args = parser.parse_args()

    if args.step == "prepare":
        run_prepare(data_path=args.data_path)
    elif args.step == "train":
        run_train(
            data_path=args.data_path,
            model_path=args.model_path,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
        )
    elif args.step == "evaluate":
        run_evaluate(data_path=args.data_path, model_path=args.model_path)
    elif args.step == "predict":
        result = predict(args.features, model_path=args.model_path)
        print(f"Prediction result: {result}")
    elif args.step == "all":
        run_all(
            data_path=args.data_path,
            model_path=args.model_path,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
        )


if __name__ == "__main__":
    main()
