import os
from datetime import datetime, timezone
from sys import path

import joblib
import pandas as pd
from fastapi import HTTPException, status
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score

from schemas import DatasetRowChurn, FeatureVectorChurn


class ChurnWorker:
    def __init__(self, data_path: str = "data/churn_dataset.csv"):
        try:
            self.load_churn_model()
        except FileNotFoundError:
            self.model = None
            self.model_type = None
            self.hyperparameters = None
        self.data = pd.read_csv(data_path)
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
        return [DatasetRowChurn(**churn) for churn in (data.head(n).to_dict(orient="records"))]

    def info(self, data: pd.DataFrame = None):
        if data is None:
            data = self.data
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

        X = data.drop(columns="churn")
        Y = data["churn"]
        self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42, stratify=Y
        )

        numeric_imputer = SimpleImputer(strategy="median")
        normalizer = Normalizer(copy=False)

        self.X_train[self.numeric_columns] = numeric_imputer.fit_transform(self.X_train[self.numeric_columns])
        self.X_train[self.numeric_columns] = normalizer.fit_transform(self.X_train[self.numeric_columns])
        self.X_test[self.numeric_columns] = numeric_imputer.transform(self.X_test[self.numeric_columns])
        self.X_test[self.numeric_columns] = normalizer.transform(self.X_test[self.numeric_columns])

        categorical_imputer = SimpleImputer(strategy="most_frequent")
        self.X_train[self.categorical_columns] = categorical_imputer.fit_transform(self.X_train[self.categorical_columns])
        self.X_test[self.categorical_columns] = categorical_imputer.transform(self.X_test[self.categorical_columns])

        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train_encoded = encoder.fit_transform(self.X_train[self.categorical_columns])
        test_encoded = encoder.transform(self.X_test[self.categorical_columns])

        train_encoded = pd.DataFrame(
            train_encoded, columns=encoder.get_feature_names_out(), index=self.X_train.index
        )
        test_encoded = pd.DataFrame(
            test_encoded, columns=encoder.get_feature_names_out(), index=self.X_test.index
        )
        self.X_train = self.X_train[self.numeric_columns].join(train_encoded)
        self.X_test = self.X_test[self.numeric_columns].join(test_encoded)
        self.normalizer, self.categorical_imputer, self.encoder, self.numeric_imputer = normalizer, categorical_imputer, encoder, numeric_imputer

    def split_info(self, data: pd.DataFrame = None):
        if self.X_train is None and self.X_test is None and self.Y_train is None and self.Y_test is None:
            self.prepare_data_for_training(data)
        return (self.info(X.assign(churn=Y)) for X, Y in ((self.X_train, self.Y_train), (self.X_test, self.Y_test)))

    def train_churn_model(self, config, data_path: str = None):
        if data_path is None:
            data = self.data
            self.split_info()
        else:
            try:
                data = pd.read_csv(data_path)
            except FileNotFoundError:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File not found")
            if len(data) == 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Data is empty")
            self.split_info(data)
        if config.model_type == "logreg":
            model = LogisticRegression(**config.hyperparameters)
        elif config.model_type == "random_forest":
            model = RandomForestClassifier(**config.hyperparameters)
        else:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid model type")
        model.fit(self.X_train, self.Y_train)
        self.model = model
        self.model_type = config.model_type
        self.hyperparameters = config.hyperparameters
        self.save_churn_model()
        return self.model

    def get_metrics(self):
        y_pred = self.model.predict(self.X_test)
        return {
            "accuracy": accuracy_score(self.Y_test, y_pred),
            "f1": f1_score(self.Y_test, y_pred, average="macro", pos_label=1),
        }

    def save_churn_model(self):
        model_data = {
            "model": self.model,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "metrics": self.get_metrics(),
            "numeric_imputer": self.numeric_imputer,
            "normalizer": self.normalizer,
            "categorical_imputer": self.categorical_imputer,
            "encoder": self.encoder,
            "model_type": self.model_type,
            "hyperparameters": self.hyperparameters,
        }
        os.makedirs("models", exist_ok=True)
        joblib.dump(model_data, "models/churn_model.joblib")

    def load_churn_model(self):
        data = joblib.load("models/churn_model.joblib")
        self.model = data["model"]
        self.numeric_imputer = data["numeric_imputer"]
        self.normalizer = data["normalizer"]
        self.categorical_imputer = data["categorical_imputer"]
        self.encoder = data["encoder"]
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
        X[self.numeric_columns] = self.numeric_imputer.transform(X[self.numeric_columns])
        X[self.numeric_columns] = self.normalizer.transform(X[self.numeric_columns])
        X[self.categorical_columns] = self.categorical_imputer.transform(X[self.categorical_columns])
        test_encoded = self.encoder.transform(X[self.categorical_columns])
        test_encoded = pd.DataFrame(
            test_encoded, columns=self.encoder.get_feature_names_out(), index=X.index
        )
        X = X[self.numeric_columns].join(test_encoded)
        chances = self.model.predict_proba(X)
        return {
            "churn": int(self.model.predict(X)[0]),
            "probability_stay": chances[0][0],
            "probability_churn": chances[0][1],
        }

