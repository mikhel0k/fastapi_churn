import json
import os
from datetime import datetime, timezone
from logging import getLogger

import joblib
import pandas as pd
from fastapi import HTTPException, status
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from schemas import DatasetRowChurn, FeatureVectorChurn

logger = getLogger(__name__)


class ChurnWorker:
    def __init__(self, data_path: str = "data/churn_dataset.csv"):
        try:
            self.load_churn_model()
            logger.info("Loaded churn model")
        except FileNotFoundError:
            logger.info("No trained churn model found")
            self.model = None
            self.model_type = None
            self.hyperparameters = None
        try:
            logger.info("Loading churn dataset from %s", data_path)
            self.data = pd.read_csv(data_path)
            logger.info("Loaded churn dataset from %s: %d rows", data_path, len(self.data))
        except pd.errors.EmptyDataError:
            logger.error("Churn dataset is empty: %s", data_path)
            self.data = None
        except FileNotFoundError:
            logger.error("Churn dataset not found: %s", data_path)
            self.data = None
        self.X_train = None
        self.X_test = None
        self.Y_train = None
        self.Y_test = None

        self.numeric_columns = [
            "monthly_fee",
            "usage_hours",
            "support_requests",
            "account_age_months",
            "failed_payments",
        ]

        self.categorical_columns = [
            "region",
            "device_type",
            "payment_method",
            "autopay_enabled",
        ]

    def preview(self, n, data: pd.DataFrame = None):
        if data is None:
            data = self.data
        if data is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Dataset not loaded")
        return [DatasetRowChurn(**churn) for churn in (data.head(n).to_dict(orient="records"))]

    def info(self, data: pd.DataFrame = None):
        if data is None:
            data = self.data
        if data is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Dataset not loaded")
        data_info = {
            "number_of_rows": len(data),
            "number_of_columns": len(data.columns.to_list()),
            "list_of_feature_names": data.columns.to_list(),
            "churn_distribution": (data["churn"].value_counts(normalize=True).sort_index()*100).to_dict(),
        }
        return data_info

    def prepare_data_for_training(self, data: pd.DataFrame = None):
        if data is None:
            data = self.data

        prepared = self._prepare_data(data)
        self.X_train, self.X_test, self.Y_train, self.Y_test, self.preprocessor = prepared

    def _prepare_data(self, data):
        if data is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Dataset not loaded")
        if data.empty:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Data is empty")

        try:
            X = data.drop(columns="churn")
            Y = data["churn"]
            X_train, X_test, Y_train, Y_test = train_test_split(
                X, Y, test_size=0.2, random_state=42, stratify=Y
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Dataset error: {exc}") from exc

        numeric_imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler(copy=False)
        numeric_pipeline = Pipeline([
            ("imputer", numeric_imputer),
            ("scaler", scaler),
        ])

        categorical_imputer = SimpleImputer(strategy="most_frequent")
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        categorical_pipeline = Pipeline([
            ("imputer", categorical_imputer),
            ("encoder", encoder),
        ])

        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, self.numeric_columns),
            ("categorical", categorical_pipeline, self.categorical_columns),
        ])
        return X_train, X_test, Y_train, Y_test, preprocessor


    def split_info(self, data: pd.DataFrame = None):
        if self.X_train is None and self.X_test is None and self.Y_train is None and self.Y_test is None:
            self.prepare_data_for_training(data)
        return (self.info(X.assign(churn=Y)) for X, Y in ((self.X_train, self.Y_train), (self.X_test, self.Y_test)))

    def train_churn_model(self, config, data_path: str = None):
        if data_path is None:
            data = self.data
        else:
            try:
                logger.info("Loading churn dataset from %s", data_path)
                data = pd.read_csv(data_path)
                logger.info("Loaded churn dataset from %s: %d rows", data_path, len(data))
            except FileNotFoundError:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File not found")
            except pd.errors.EmptyDataError:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Data is empty")
            if len(data) == 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Data is empty")
        X_train, X_test, Y_train, Y_test, preprocessor = self._prepare_data(data)
        try:
            logger.info("Starting churn model training: %s", config.model_type)
            if config.model_type == "logreg":
                model = LogisticRegression(**config.hyperparameters)
            elif config.model_type == "random_forest":
                model = RandomForestClassifier(**config.hyperparameters)
            else:
                logger.error("Unknown model type: %s", config.model_type)
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid model type")
        except TypeError as exc:
            logger.error("Invalid hyperparameters: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid hyperparameters: {exc}",
            )
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        try:
            pipeline.fit(X_train, Y_train)
            predictions = pipeline.predict(X_test)
            metrics = {
                "accuracy": accuracy_score(Y_test, predictions),
                "f1": f1_score(Y_test, predictions, average="macro"),
            }
        except (ValueError, TypeError) as exc:
            logger.error("Churn model training failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Training error: {exc}",
            )
        self.X_train, self.X_test = X_train, X_test
        self.Y_train, self.Y_test = Y_train, Y_test
        self.preprocessor = preprocessor
        self.model = pipeline
        self.model_type = config.model_type
        self.hyperparameters = config.hyperparameters
        time = datetime.now(timezone.utc).isoformat()
        self.save_churn_model(time, metrics)
        self.save_metrics(
            timestamp=time,
            model_type=config.model_type,
            hyperparameters=config.hyperparameters,
            metrics=metrics,
        )
        logger.info("Churn model training completed: %s", config.model_type)
        return self.model

    def get_metrics(self):
        y_pred = self.model.predict(self.X_test)
        return {
            "accuracy": accuracy_score(self.Y_test, y_pred),
            "f1": f1_score(self.Y_test, y_pred, average="macro", pos_label=1),
        }

    def save_churn_model(self, trained_at, metrics=None):
        if metrics is None:
            metrics = self.get_metrics()
        model_data = {
            "model": self.model,
            "trained_at": trained_at,
            "metrics": metrics,
            "model_type": self.model_type,
            "hyperparameters": self.hyperparameters,
        }
        os.makedirs("models", exist_ok=True)
        joblib.dump(model_data, "models/churn_model.joblib")

    def load_churn_model(self):
        data = joblib.load("models/churn_model.joblib")
        self.model = data["model"]
        self.model_type = data["model_type"]
        self.hyperparameters = data["hyperparameters"]

    def model_status(self):
        try:
            data = joblib.load("models/churn_model.joblib")
            return {
                "status": "model was learned",
                "trained_at": data["trained_at"],
                "metrics": data["metrics"],
                "model_type": data["model_type"],
                "hyperparameters": data["hyperparameters"],
            }
        except FileNotFoundError:
            return {"status": "model was not learned"}

    def predict(self, vector: FeatureVectorChurn | list[FeatureVectorChurn]):
        count = len(vector) if isinstance(vector, list) else 1
        logger.info("Churn prediction requested for %d clients", count)
        if self.model is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Model not learned")
        if isinstance(vector, list):
            answer = []
            for i in vector:
                answer.append(self._predict_churn(i))
        else:
            answer = (self._predict_churn(vector))
        return answer

    def _predict_churn(self, vector: FeatureVectorChurn):
        X = pd.DataFrame([vector.model_dump()])
        try:
            churn = int(self.model.predict(X)[0])
            chances = self.model.predict_proba(X)
        except (ValueError, TypeError) as exc:
            logger.error("Churn prediction failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Prediction error: {exc}",
            ) from exc
        return {
            "churn": churn,
            "probability_stay": chances[0][0],
            "probability_churn": chances[0][1],
        }

    def model_schema(self):
        answ = {}
        for name, field in FeatureVectorChurn.model_fields.items():
            answ[name] = field.annotation.__name__
        return answ

    def read_json(self):
        try:
            with open("models/churn_model.json", "r") as file:
                return json.load(file)
        except FileNotFoundError:
            return []

    def save_metrics(self, timestamp, model_type, hyperparameters, metrics):
        data = self.read_json()
        data.append({
            "timestamp": timestamp,
            "model_type": model_type,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
        })
        with open("models/churn_model.json", "w") as file:
            json.dump(data, file)


