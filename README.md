# MLOps Project — Youssef Jaouani

Iris classification project covering Ateliers 1 → 6 (environment, modular code, Prefect, FastAPI, MLflow, Docker).

## Structure

| File | Role |
|------|------|
| `model_pipeline.py` | `prepare_data`, `train_model`, `evaluate_model`, `save_model`, `load_model`, `predict` (+ MLflow logging) |
| `main.py` | CLI: `python main.py --step {prepare,train,evaluate,predict,all}` |
| `pipeline_prefect.py` | Prefect tasks & flows: `code`, `train`, `evaluate`, `all`, `api`, `cd` |
| `deploiement_prefect.py` | Daily scheduled deployments (`ml-pipeline-all`, `ml-pipeline-train`) |
| `app.py` | FastAPI: `POST /predict`, `POST /retrain`, `GET /health`, Web UI on `/` |
| `static/index.html` | Ergonomic web interface (Excellence) |
| `Dockerfile` / `requirements-docker.txt` / `.dockerignore` | Optimized API image |
| `Dockerfile.mlflow` / `docker-compose.yml` | MLflow server container + full stack (Excellence) |
| `tests/test_pipeline.py` | Unit tests (pytest) |

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python test_environment.py

python main.py --step all                     # Atelier 2
python pipeline_prefect.py --flow all         # Atelier 3 (code checks + ML)
python pipeline_prefect.py --flow api         # Atelier 4 -> http://127.0.0.1:8000/docs
python pipeline_prefect.py --flow cd \
  --image-name youssef_jaouani_dasi3_mlops --dockerhub-user youssefjaouani --push   # Atelier 6
```

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

### Scheduled pipeline (3 terminals)

```bash
prefect server start                                          # T1 (UI :4200)
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py                                 # T2
prefect deployment run 'all/ml-pipeline-all'                  # T3
```

## Docker

```bash
docker pull youssefjaouani/youssef_jaouani_dasi3_mlops:latest
docker run -d -p 8000:8000 youssefjaouani/youssef_jaouani_dasi3_mlops:latest
# Full stack (API :8000 + MLflow :5000)
docker compose up -d
```
