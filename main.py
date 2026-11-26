from fastapi import FastAPI

from schemas import DatasetRowChurn, FeatureVectorChurn
from parse_csv import ChurnReader

churn_reader = ChurnReader()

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
    return churn_reader.preview(n)


@app.get("/dataset/info")
async def info():
    return churn_reader.info()
