from pydantic import BaseModel


class PredictionResponseChurn(BaseModel):
    churn: int
    probability_stay: float
    probability_churn: float