from fastapi import Body, FastAPI

from schemas import DatasetRowChurn, FeatureVectorChurn, PredictionResponseChurn, TrainingConfigChurn
from churn_worker import ChurnWorker

churn_worker = ChurnWorker()
app = FastAPI()


@app.get("/")
async def check():
    return {"message": "ml churn service is running"}


@app.post(
    "/predict",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "churn": 0,
                        "probability_stay": 0.78,
                        "probability_churn": 0.22,
                    }
                }
            }
        }
    },
)
async def predict(
        data: FeatureVectorChurn | list[FeatureVectorChurn] = Body(
        openapi_examples={
            "one_client": {
                "summary": "Один клиент",
                "value": {
                    "monthly_fee": 29.99,
                    "usage_hours": 45.5,
                    "support_requests": 1,
                    "account_age_months": 24,
                    "failed_payments": 0,
                    "region": "europe",
                    "device_type": "mobile",
                    "payment_method": "card",
                    "autopay_enabled": 1,
                },
            },
            "multiple_clients": {
                "summary": "Список клиентов",
                "value": [
                    {
                        "monthly_fee": 19.99,
                        "usage_hours": 38.0,
                        "support_requests": 0,
                        "account_age_months": 18,
                        "failed_payments": 0,
                        "region": "asia",
                        "device_type": "desktop",
                        "payment_method": "card",
                        "autopay_enabled": 1,
                    },
                    {
                        "monthly_fee": 49.99,
                        "usage_hours": 3.5,
                        "support_requests": 5,
                        "account_age_months": 2,
                        "failed_payments": 3,
                        "region": "america",
                        "device_type": "mobile",
                        "payment_method": "paypal",
                        "autopay_enabled": 0,
                    },
                ],
            },
        }
    ),
    )-> PredictionResponseChurn | list[PredictionResponseChurn]:
    return churn_worker.predict(data)


@app.get("/dataset/preview/{n}")
async def preview(n: int = 10):
    return churn_worker.preview(n)


@app.get("/dataset/info")
async def info():
    return churn_worker.info()


@app.get("/dataset/split-info")
async def churn():
    return churn_worker.split_info()


@app.post("/model/train")
async def train_churn_model(config: TrainingConfigChurn, data_path: str = None):
    churn_worker.train_churn_model(config, data_path)
    return churn_worker.get_metrics()

@app.get("/model/status")
async def status():
    return churn_worker.model_status()

@app.get("/model/schema")
async def info():
    return churn_worker.model_schema()