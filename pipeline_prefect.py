"""Prefect orchestration pipeline covering Ateliers 3, 4, and 6."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

from prefect import flow, task

from main import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)
from model_pipeline import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH

PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
]
DEFAULT_IMAGE_NAME = os.getenv("DOCKER_IMAGE_NAME", "youssef_jaouani_dasi3_mlops")
DEFAULT_REPO_URL = os.getenv(
    "GIT_REPO_URL", "https://github.com/Youssef4doll/youssef_jaouani_mlops.git"
)


@task(name="git-sync")
def git_sync_task(repo_url: str = DEFAULT_REPO_URL, branch: str = "main") -> None:
    """Fetch the latest project version from the remote Git repo (Atelier 3 Ét. 06)."""
    if not Path(".git").exists():
        subprocess.run(["git", "init", "-b", branch], check=True)
        subprocess.run(["git", "remote", "add", "origin", repo_url], check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", branch], check=False)


@task(name="install-dependencies")
def install_dependencies_task(requirements_file: str = "requirements.txt") -> None:
    """Install Python dependencies from requirements.txt."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", requirements_file],
        check=True,
    )


@task(name="format-code")
def format_code_task() -> None:
    """Format project Python files using black."""
    subprocess.run([sys.executable, "-m", "black", *PROJECT_FILES], check=True)


@task(name="code-quality")
def code_quality_task() -> None:
    """Run flake8 linting on project files only."""
    subprocess.run([sys.executable, "-m", "flake8", *PROJECT_FILES], check=True)


@task(name="code-security")
def code_security_task() -> None:
    """Run bandit security checks on project files only."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-s",
            "B104,B404,B603,B607",
            *PROJECT_FILES,
        ],
        check=True,
    )


@task(name="unit-tests")
def unit_tests_task() -> None:
    """Run pytest unit tests."""
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_pipeline.py"], check=True
    )


@task(name="prepare-data")
def prepare_data_task(data_path: str = DEFAULT_DATA_PATH):
    """Prepare train/test datasets."""
    return prepare_data(data_path=data_path)


@task(name="train-model")
def train_model_task(X_train, y_train, n_estimators: int = 100):
    """Train ML model."""
    return train_model(X_train, y_train, n_estimators=n_estimators)


@task(name="save-model")
def save_model_task(model, model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Save trained model to disk."""
    return save_model(model, model_path=model_path)


@task(name="load-model")
def load_model_task(model_path: str = DEFAULT_MODEL_PATH):
    """Load saved model from disk."""
    return load_model(model_path=model_path)


@task(name="evaluate-model")
def evaluate_model_task(model, X_test, y_test) -> Dict[str, float]:
    """Evaluate model performance."""
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Evaluation metrics: {metrics}")
    return metrics


@task(name="start-api")
def start_api_task(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Launch FastAPI application via Uvicorn (Atelier 4)."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        check=True,
    )


@task(name="docker-build")
def docker_build_task(image_name: str = DEFAULT_IMAGE_NAME) -> str:
    """Build Docker image for the FastAPI application (Atelier 6)."""
    subprocess.run(["docker", "build", "-t", image_name, "."], check=True)
    return image_name


@task(name="docker-push")
def docker_push_task(image_name: str, dockerhub_user: str) -> str:
    """Tag and push Docker image to Docker Hub (Atelier 6)."""
    remote_tag = f"{dockerhub_user}/{image_name}:latest"
    subprocess.run(["docker", "tag", image_name, remote_tag], check=True)
    subprocess.run(["docker", "push", remote_tag], check=True)
    return remote_tag


@task(name="docker-run")
def docker_run_task(
    image_name: str = DEFAULT_IMAGE_NAME,
    container_name: str = "mlops-fastapi-container",
    port: int = 8000,
) -> None:
    """Run Docker container locally on the specified port (Atelier 6)."""
    subprocess.run(["docker", "rm", "-f", container_name], check=False)
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"{port}:8000",
            image_name,
        ],
        check=True,
    )


@flow(name="code")
def code_flow() -> None:
    """Run code formatting, quality, security, and unit test tasks."""
    format_code_task()
    code_quality_task()
    code_security_task()
    unit_tests_task()


@flow(name="train")
def train_flow(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
) -> str:
    """Prepare data, train model, and save it."""
    X_train, _, y_train, _ = prepare_data_task(data_path=data_path)
    model = train_model_task(X_train, y_train, n_estimators=n_estimators)
    return save_model_task(model, model_path=model_path)


@flow(name="evaluate")
def evaluate_flow(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Dict[str, float]:
    """Load saved model and evaluate on test split."""
    _, X_test, _, y_test = prepare_data_task(data_path=data_path)
    model = load_model_task(model_path=model_path)
    return evaluate_model_task(model, X_test, y_test)


@flow(name="git")
def git_flow(repo_url: str = DEFAULT_REPO_URL, branch: str = "main") -> None:
    """Retrieve the latest version of the project from GitHub."""
    git_sync_task(repo_url=repo_url, branch=branch)


@flow(name="all")
def all_flow(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
) -> Dict[str, float]:
    """Sync from Git, run CI code checks, then full ML training and evaluation."""
    git_sync_task()
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task(data_path=data_path)
    model = train_model_task(X_train, y_train, n_estimators=n_estimators)
    save_model_task(model, model_path=model_path)
    return evaluate_model_task(model, X_test, y_test)


@flow(name="api")
def api_flow(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start the FastAPI service."""
    start_api_task(host=host, port=port)


@flow(name="cd")
def cd_flow(
    image_name: str = DEFAULT_IMAGE_NAME,
    dockerhub_user: Optional[str] = None,
    push: bool = False,
    port: int = 8000,
) -> None:
    """Build Docker image, optionally push to Docker Hub, and run container."""
    built = docker_build_task(image_name=image_name)
    if push and dockerhub_user:
        docker_push_task(image_name=built, dockerhub_user=dockerhub_user)
    docker_run_task(image_name=built, port=port)


def main() -> None:
    """CLI entrypoint for running Prefect flows."""
    parser = argparse.ArgumentParser(description="Prefect MLOps Pipeline")
    parser.add_argument(
        "--flow",
        type=str,
        required=True,
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "api",
            "cd",
            "git",
        ],
        help="Flow to execute",
    )
    parser.add_argument("--image-name", type=str, default=DEFAULT_IMAGE_NAME)
    parser.add_argument("--dockerhub-user", type=str, default=None)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "git":
        git_flow()
    elif args.flow in {"train", "entrainement"}:
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow(port=args.port)
    elif args.flow == "cd":
        cd_flow(
            image_name=args.image_name,
            dockerhub_user=args.dockerhub_user,
            push=args.push,
            port=args.port,
        )


if __name__ == "__main__":
    main()
