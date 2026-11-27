from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml.churn_worker import ChurnWorker
from schemas import TrainingConfigChurn


@pytest.fixture
def client(tmp_path, monkeypatch):
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "churn_dataset.csv"
    data = pd.read_csv(dataset_path)
    sample = pd.concat([
        data[data["churn"] == 0].head(20),
        data[data["churn"] == 1].head(20),
    ])

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    data_dir = work_dir / "data"
    data_dir.mkdir()
    sample.to_csv(data_dir / "churn_dataset.csv", index=False)
    monkeypatch.chdir(work_dir)

    import main

    api_router = import_module("api.router")
    monkeypatch.setattr(api_router, "churn_worker", ChurnWorker())
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def client_data():
    return {
        "monthly_fee": 29.99,
        "usage_hours": 45.5,
        "support_requests": 1,
        "account_age_months": 24,
        "failed_payments": 0,
        "region": "europe",
        "device_type": "mobile",
        "payment_method": "card",
        "autopay_enabled": 1,
    }


def test_predict_without_trained_model(client, client_data):
    response = client.post("/predict", json=client_data)

    assert response.status_code == 400
    assert response.json()["message"] == "Model not learned"


def test_predict_with_invalid_data_returns_validation_error(client, client_data):
    del client_data["region"]

    response = client.post("/predict", json=client_data)

    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"
    assert any("region" in error["field"] for error in response.json()["details"])


def test_train_status_and_predict(client, client_data):
    config = {"model_type": "logreg", "hyperparameters": {}}
    training = client.post("/model/train", json=config)

    assert training.status_code == 200
    assert 0 <= training.json()["accuracy"] <= 1
    assert 0 <= training.json()["f1"] <= 1

    model_status = client.get("/model/status")
    assert model_status.status_code == 200
    assert model_status.json()["model_type"] == "logreg"
    assert model_status.json()["metrics"] == training.json()

    prediction = client.post("/predict", json=client_data)
    assert prediction.status_code == 200
    result = prediction.json()
    assert result["churn"] in (0, 1)
    assert 0 <= result["probability_stay"] <= 1
    assert 0 <= result["probability_churn"] <= 1
    assert result["probability_stay"] + result["probability_churn"] == pytest.approx(1)

def test_churn_worker(tmp_path, monkeypatch):
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "churn_dataset.csv"
    data = pd.read_csv(dataset_path)
    sample = pd.concat([
        data[data["churn"] == 0].head(20),
        data[data["churn"] == 1].head(20),
    ])
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    data_dir = work_dir / "data"
    data_dir.mkdir()
    sample.to_csv(data_dir / "churn_dataset.csv", index=False)
    monkeypatch.chdir(work_dir)
    from ml.churn_worker import ChurnWorker
    churn_worker = ChurnWorker()
    churn_worker.prepare_data_for_training()

    assert len(churn_worker.X_train) == 32
    assert len(churn_worker.X_test) == 8
    assert "churn" not in churn_worker.X_train.columns

    config = TrainingConfigChurn(
        model_type="logreg",
        hyperparameters={},
    )

    model = churn_worker.train_churn_model(config)
    predictions = model.predict(churn_worker.X_test)

    assert len(predictions) == len(churn_worker.Y_test)


def test_model_and_history_are_saved_in_work_directory(client):
    response = client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})

    assert response.status_code == 200
    assert Path("models/churn_model.joblib").is_file()
    assert Path("models/churn_model.json").is_file()
    assert ChurnWorker().model is not None
    assert len(client.get("/model/metrics").json()) == 1


def test_retraining_uses_the_requested_dataset(client):
    config = {"model_type": "logreg", "hyperparameters": {}}
    assert client.post("/model/train", json=config).status_code == 200

    data = pd.read_csv("data/churn_dataset.csv")
    smaller = pd.concat([data[data["churn"] == 0].head(10), data[data["churn"] == 1].head(10)])
    smaller.to_csv("smaller.csv", index=False)
    response = client.post("/model/train", json=config, params={"data_path": "smaller.csv"})

    assert response.status_code == 200
    worker = import_module("api.router").churn_worker
    assert len(worker.X_train) == 16
    assert len(worker.X_test) == 4


def test_dataset_errors_return_json(client, monkeypatch):
    config = {"model_type": "logreg", "hyperparameters": {}}
    Path("empty.csv").touch()
    empty = client.post("/model/train", json=config, params={"data_path": "empty.csv"})
    assert empty.status_code == 400
    assert empty.json()["message"] == "Data is empty"

    pd.read_csv("data/churn_dataset.csv").head(1).to_csv("small.csv", index=False)
    small = client.post("/model/train", json=config, params={"data_path": "small.csv"})
    assert small.status_code == 400
    assert small.json()["code"] == "HTTP_400"

    worker = ChurnWorker("missing.csv")
    monkeypatch.setattr(import_module("api.router"), "churn_worker", worker)
    assert client.get("/health").json()["dataset_loaded"] is False
    missing = client.post("/model/train", json=config)
    assert missing.status_code == 400
    assert missing.json()["message"] == "Dataset not loaded"


def test_preview_supports_query_and_existing_path(client):
    query = client.get("/dataset/preview", params={"n": 2})
    path = client.get("/dataset/preview/2")

    assert query.status_code == 200
    assert len(query.json()) == 2
    assert path.status_code == 200
    assert path.json() == query.json()


def test_failed_retraining_preserves_the_previous_model(client, client_data):
    config = {"model_type": "logreg", "hyperparameters": {}}
    assert client.post("/model/train", json=config).status_code == 200
    prediction = client.post("/predict", json=client_data).json()
    status = client.get("/model/status").json()
    worker = import_module("api.router").churn_worker
    previous_test_index = worker.X_test.index.copy()

    data = pd.read_csv("data/churn_dataset.csv")
    smaller = pd.concat([data[data["churn"] == 0].head(10), data[data["churn"] == 1].head(10)])
    smaller.to_csv("smaller.csv", index=False)
    invalid_config = {"model_type": "logreg", "hyperparameters": {"C": -1}}
    failed = client.post("/model/train", json=invalid_config, params={"data_path": "smaller.csv"})

    assert failed.status_code == 400
    assert client.get("/model/status").json() == status
    assert client.post("/predict", json=client_data).json() == prediction
    assert worker.X_test.index.equals(previous_test_index)


def test_prediction_errors_return_json(client, client_data, monkeypatch):
    config = {"model_type": "logreg", "hyperparameters": {}}
    assert client.post("/model/train", json=config).status_code == 200
    worker = import_module("api.router").churn_worker

    def fail_prediction(data):
        raise ValueError("Invalid feature values")

    monkeypatch.setattr(worker.model, "predict", fail_prediction)
    response = client.post("/predict", json=client_data)

    assert response.status_code == 400
    assert response.json()["message"] == "Prediction error: Invalid feature values"


@pytest.mark.parametrize("dataset", ["missing", "empty", "headers"])
def test_app_starts_without_usable_dataset(tmp_path, dataset):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset_path = data_dir / "churn_dataset.csv"
    if dataset == "empty":
        dataset_path.touch()
    elif dataset == "headers":
        source = Path(__file__).resolve().parents[1] / "data" / "churn_dataset.csv"
        dataset_path.write_text(source.read_text().splitlines()[0] + "\n")

    project_path = Path(__file__).resolve().parents[1]
    script = """
from fastapi.testclient import TestClient
from main import app

with TestClient(app) as client:
    assert client.get('/health').json()['dataset_loaded'] is False
    response = client.post('/model/train', json={'model_type': 'logreg', 'hyperparameters': {}})
    assert response.status_code == 400
    assert response.json()['code'] == 'HTTP_400'
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(project_path), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
