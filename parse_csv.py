import pandas as pd
from pandas.core.methods.to_dict import to_dict

from schemas import DatasetRowChurn


class ChurnReader:
    def __init__(self, path: str = "data/churn_dataset.csv"):
        self.data = pd.read_csv(path)

    def preview(self, n):
        return [DatasetRowChurn(**churn) for churn in (self.data.head(n).to_dict(orient="records"))]

    def info(self):
        data = {
            "number_of_rows": self.data.size,
            "number_of_columns": len(self.data.columns.to_list()),
            "list_of_feature_names": self.data.columns.to_list(),
            "churn_distribution": (self.data["churn"].value_counts(normalize=True).sort_index()*100).to_dict(),
        }
        print()
        return data

churn_reader = ChurnReader()
print(churn_reader.info())