import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from schemas import DatasetRowChurn


class ChurnWorker:
    def __init__(self, path: str = "data/churn_dataset.csv"):
        self.data = pd.read_csv(path)
        self.X_train = None
        self.X_test = None
        self.Y_train = None
        self.Y_test = None

    def preview(self, n):
        return [DatasetRowChurn(**churn) for churn in (self.data.head(n).to_dict(orient="records"))]

    def info(self, data = None):
        if data is None:
            data = self.data
        data_info = {
            "number_of_rows": len(data),
            "number_of_columns": len(data.columns.to_list()),
            "list_of_feature_names": data.columns.to_list(),
            "churn_distribution": (data["churn"].value_counts(normalize=True).sort_index()*100).to_dict(),
        }
        return data_info

    def prepare_data_for_training(self):
        numeric_columns = [
            "monthly_fee",
            "usage_hours",
            "support_requests",
            "account_age_months",
            "failed_payments",
        ]

        categorical_columns = [
            "region",
            "device_type",
            "payment_method",
            "autopay_enabled",
        ]

        X = self.data.drop(columns="churn")
        Y = self.data["churn"]
        self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42, stratify=Y
        )

        numeric_imputer = SimpleImputer(strategy="median")
        self.X_train[numeric_columns] = numeric_imputer.fit_transform(self.X_train[numeric_columns])
        self.X_test[numeric_columns] = numeric_imputer.transform(self.X_test[numeric_columns])

        categorical_imputer = SimpleImputer(strategy="most_frequent")
        self.X_train[categorical_columns] = categorical_imputer.fit_transform(self.X_train[categorical_columns])
        self.X_test[categorical_columns] = categorical_imputer.transform(self.X_test[categorical_columns])

    def split_info(self):
        if self.X_train is None and self.X_test is None and self.Y_train is None and self.Y_test is None:
            self.prepare_data_for_training()
        return (self.info(X.assign(churn=Y)) for X, Y in ((self.X_train, self.Y_train), (self.X_test, self.Y_test)))
