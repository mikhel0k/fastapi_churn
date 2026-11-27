from pydantic import BaseModel


class TrainingConfigChurn(BaseModel):
    model_type: str
    hyperparameters: dict
