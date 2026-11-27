import logging

from fastapi import Body, FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from schemas import DatasetRowChurn, FeatureVectorChurn, PredictionResponseChurn, TrainingConfigChurn
from churn_worker import ChurnWorker
from starlette.exceptions import HTTPException as StarletteHTTPException


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

churn_worker = ChurnWorker()
app = FastAPI()

@app.get("/health")
async def health():
    return {
        "model_loaded": churn_worker.model is not None,
        "dataset_loaded": churn_worker.data is not None,
    }

@app.exception_handler(StarletteHTTPException)
async def handle_http_error(request: Request, exc: StarletteHTTPException):
    logger.warning("Request %s %s failed: %s", request.method, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": f"HTTP_{exc.status_code}",
            "message": str(exc.detail),
            "details": None,
        },
        headers=exc.headers,
    )

@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    logger.warning("Request %s %s failed validation", request.method, request.url.path)
    errors = []

    for error in exc.errors():
        errors.append({
            "field": list(error["loc"]),
            "message": error["msg"],
        })

    return JSONResponse(
        status_code=422,
        content={
            "code": "VALIDATION_ERROR",
            "message": "Ошибка в данных запроса",
            "details": errors,
        },
    )

error_responses = {
    400: {
        "description": "Ошибка при обработке запроса",
        "content": {
            "application/json": {
                "example": {
                    "code": "HTTP_400",
                    "message": "Model not learned",
                    "details": None,
                }
            }
        },
    },
    422: {
        "description": "Ошибка в данных запроса",
        "content": {
            "application/json": {
                "example": {
                    "code": "VALIDATION_ERROR",
                    "message": "Ошибка в данных запроса",
                    "details": [
                        {
                            "field": ["body", "region"],
                            "message": "Field required",
                        }
                    ],
                }
            }
        },
    },
}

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
        }, **error_responses
    }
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


@app.post("/model/train", responses=error_responses)
async def train_churn_model(config: TrainingConfigChurn, data_path: str = None):
    churn_worker.train_churn_model(config, data_path)
    return churn_worker.get_metrics()

@app.get("/model/status")
async def status():
    return churn_worker.model_status()

@app.get("/model/schema")
async def info():
    return churn_worker.model_schema()

@app.get("/model/metrics")
async def get_metrics():
    return churn_worker.read_json()
