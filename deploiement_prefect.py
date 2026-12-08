"""Scheduled Prefect deployment serving daily ML pipeline flows (Atelier 3 Étape 05)."""

from datetime import timedelta

from prefect import serve

from pipeline_prefect import all_flow, train_flow


def main() -> None:
    """Serve daily scheduled deployments for 'all' and 'train' flows."""
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        interval=timedelta(days=1),
    )
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        interval=timedelta(days=1),
    )
    serve(all_deployment, train_deployment)


if __name__ == "__main__":
    main()
