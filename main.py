from fastapi import FastAPI

from schemas import DatasetRowChurn, FeatureVectorChurn
from churn_worker import ChurnWorker

churn_worker = ChurnWorker()
app = FastAPI()


@app.get("/")
async def check():
    return {"message": "ml churn service is running"}


@app.post("/predict/{churn}")
async def predict(churn: int, data: FeatureVectorChurn):
    data = DatasetRowChurn(
        **data.model_dump(exclude_unset=True),
        churn=churn,
    )
    return data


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
async def train_churn_model(data_path: str = None):
    churn_worker.train_churn_model(data_path)
    return churn_worker.get_metrics()

@app.get("/model/status")
async def status():
    return churn_worker.model_status()
