from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn_worker import ChurnWorker
from schemas import TrainingConfigChurn


@pytest.fixture
def client(tmp_path, monkeypatch):
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "churn_dataset.csv"
    data = pd.read_csv(dataset_path)
    sample = pd.concat([
        data[data["churn"] == 0].head(20),
        data[data["churn"] == 1].head(20),
    ])

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sample.to_csv(data_dir / "churn_dataset.csv", index=False)
    monkeypatch.chdir(tmp_path)

    import main

    monkeypatch.setattr(main, "churn_worker", ChurnWorker())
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
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sample.to_csv(data_dir / "churn_dataset.csv", index=False)
    monkeypatch.chdir(tmp_path)
    from churn_worker import ChurnWorker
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
