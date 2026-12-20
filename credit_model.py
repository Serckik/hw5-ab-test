"""Обёртка для MLflow: модель вместе с её порогом классификации."""
import mlflow.pyfunc
import pandas as pd


class CreditModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, threshold):
        self.model = model
        self.threshold = threshold

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.model.predict_proba(model_input)[:, 1]
        return pd.DataFrame({"proba": proba, "prediction": (proba >= self.threshold).astype(int)})
