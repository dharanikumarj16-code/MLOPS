# Bus Delay Predictor (MLOps)

End-to-end MLOps pipeline using **scikit-learn**, **MLflow**, **FastAPI**, **Docker**, and **GitHub Actions**.

## Architecture

```mermaid
flowchart LR
    Data["trips_100_clean.csv"] --> Train["train.py"]
    Train --> MLflow["MLflow Tracking (mlflow.db)"]
    Train --> Model["model.pkl + model_meta.json"]
    Model --> API["FastAPI (app.py)"]
    API --> Docker["Docker Image"]
    Docker --> GHCR["GHCR (via GitHub Actions)"]
```

## Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded model name, and training timestamp |
| `GET` | `/metrics` | Request count, predicted delay rate, avg probability, latency, training metrics |
| `POST` | `/predict` | Returns `{"delayed_prob": float, "prediction": 0 \| 1}` |
| `GET` | `/docs` | Interactive Swagger UI |

## Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
uvicorn app:app --reload
```

Optional MLflow UI:
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Docker

```bash
docker build -t bus-delay-predictor .
docker run --rm -p 8000:8000 --name bus-api bus-delay-predictor
# or with Compose:
docker compose up --build
```

## CI/CD

On every push to `main`, `.github/workflows/ci.yml`:
1. Installs dependencies from `requirements.txt`.
2. Runs `train.py` (trains models, logs to MLflow, writes `model.pkl` and `model_meta.json`).
3. Runs `tests/test_api.py`.
4. Builds and pushes the Docker image to GitHub Container Registry (`ghcr.io/<owner>/bus-delay-predictor:latest`).
