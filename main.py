from fastapi import FastAPI

from schemas import DatasetRowChurn, FeatureVectorChurn

app = FastAPI()

@app.get("/")
async def check():
    return {"message": "ml churn service is running"}


@app.post("/predict/{churn}")
async def predict(churn: int, data: FeatureVectorChurn):
    data = DatasetRowChurn(
        **data.dict(exclude_unset=True),
        churn=churn,
    )
    return data
