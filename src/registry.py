"""Регистрация моделей в MLflow Registry и переводы между стадиями.

Запуск: python -m src.registry  (регистрирует models/best_model.pkl и переводит в Staging)

Стадии (Staging, Production) в MLflow помечены устаревшими в пользу алиасов, но задание
требует именно их. В MLflow 2 они полностью работают, поэтому версия закреплена.
"""
import json
import logging

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import roc_auc_score

from src import config as cfg
from src.credit_model import CreditModel
from src.data import load, xy


def init_mlflow():
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(cfg.TRACKING_URI)
    if mlflow.get_experiment_by_name(cfg.EXPERIMENT) is None:
        mlflow.create_experiment(cfg.EXPERIMENT, artifact_location=(cfg.ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(cfg.EXPERIMENT)
    return MlflowClient()


def register(model, threshold, metrics, description):
    """Регистрирует новую версию. Вызывать внутри mlflow.start_run()."""
    X, _ = xy(load("train"))
    wrapped = CreditModel(model, threshold)
    info = mlflow.pyfunc.log_model(
        artifact_path="model", python_model=wrapped, code_paths=[str(cfg.ROOT / "src")],
        signature=infer_signature(X, wrapped.predict(None, X)), registered_model_name=cfg.MODEL_NAME,
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.update_model_version(cfg.MODEL_NAME, version, description=description)
    # Метрики есть и в запуске, но так их видно прямо в карточке версии
    for name, value in metrics.items():
        client.set_model_version_tag(cfg.MODEL_NAME, version, name, f"{value:.4f}")
    return version


def set_stage(version, stage):
    """Переводит версию в стадию; прежняя модель этой стадии уходит в Archived."""
    MlflowClient().transition_model_version_stage(
        cfg.MODEL_NAME, str(version), stage, archive_existing_versions=stage in ("Staging", "Production"))


def version_in(stage):
    found = MlflowClient().get_latest_versions(cfg.MODEL_NAME, stages=[stage])
    return str(found[0].version) if found else None


def check_metrics(metrics):
    """Пускать ли модель в Staging. Пороги заданы в .env до обучения."""
    problems = []
    if metrics["cv_auc"] < cfg.MIN_CV_AUC:
        problems.append(f"cv_auc {metrics['cv_auc']:.3f} ниже {cfg.MIN_CV_AUC}")
    if metrics["auc_current"] < metrics["auc_current_prod"] - cfg.MAX_AUC_DROP:
        problems.append("на новых данных модель заметно хуже текущей Production")
    return problems


def main():
    from pycaret.classification import load_model

    init_mlflow()
    model = load_model(str(cfg.BEST_MODEL), verbose=False)
    info = json.loads(cfg.BEST_MODEL.with_suffix(".json").read_text(encoding="utf-8"))
    metrics = info["metrics"]

    X_cur, y_cur = xy(load("current"))
    production = mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}/Production")
    metrics["auc_current_prod"] = roc_auc_score(y_cur, production.predict(X_cur)["proba"])

    with mlflow.start_run(run_name="register-best-model"):
        mlflow.log_params({"algorithm": info["algorithm"], "threshold": info["threshold"], **info["params"]})
        mlflow.log_metrics(metrics)
        version = register(model, info["threshold"], metrics, f"PyCaret: {info['algorithm']}")
        problems = check_metrics(metrics)
        mlflow.set_tag("metrics_check", "; ".join(problems) or "ok")

    if problems:
        raise SystemExit(f"Версия {version} зарегистрирована, но в Staging не переведена: {'; '.join(problems)}")
    set_stage(version, "Staging")
    print(f"Версия {version} ({info['algorithm']}) прошла проверку метрик и переведена в Staging")


if __name__ == "__main__":
    main()
