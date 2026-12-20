"""Модель A: CatBoost из ДЗ 4. Обучается один раз и становится первой Production-моделью.

Запуск: python -m src.baseline
"""
import mlflow
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src import config as cfg
from src.data import load, xy
from src.registry import init_mlflow, register, set_stage

PARAMS = dict(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced")


def main():
    init_mlflow()
    X, y = xy(load("train"))
    X_hold, y_hold = xy(load("holdout"))

    with mlflow.start_run(run_name="baseline-catboost"):
        model = CatBoostClassifier(**PARAMS, cat_features=X.select_dtypes("object").columns.tolist(),
                                   random_seed=cfg.SEED, verbose=0, allow_writing_files=False).fit(X, y)
        proba = model.predict_proba(X_hold)[:, 1]
        metrics = {"holdout_auc": roc_auc_score(y_hold, proba), "holdout_f1": f1_score(y_hold, proba >= 0.5)}
        mlflow.log_params({**PARAMS, "threshold": 0.5})
        mlflow.log_metrics(metrics)
        version = register(model, 0.5, metrics, "Исходная модель: CatBoost")
    set_stage(version, "Production")
    print(f"Версия {version} (CatBoost) в Production:", {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
