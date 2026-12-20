"""Мониторинг и переобучение: данные -> модель A -> проверка дрифта -> AutoML -> модель B.

Запуск: python pipeline.py
"""
import logging

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

import config as cfg
from credit_model import CreditModel


# ---------------------------------------------------------------- данные

def prepare_data():
    """Делит credit-g на старые данные и «прод» с дрифтом, сохраняет в data/.

    train      обучение модели A
    reference  эталон для мониторинга
    window     свежие размеченные заявки: по ним ищем дрифт и переобучаемся
    traffic    клиенты для A/B-теста, в обучении не участвуют
    no_drift   те же новые заявки до сдвига: контроль для проверки дрифта
    """
    raw = fetch_openml("credit-g", version=1, as_frame=True, parser="liac-arff")
    df = raw.data.copy()
    cat = df.select_dtypes("category").columns
    df[cat] = df[cat].astype(str)
    df[cfg.TARGET] = (raw.target == "bad").astype(int)

    def split(data, size):
        return train_test_split(data, test_size=size, stratify=data[cfg.TARGET], random_state=cfg.SEED)

    old, prod = split(df, 0.5)
    train, reference = split(old, 0.3)

    # Дрифт: возраст +5 и доля bad 30% -> 10%
    no_drift = prod
    prod = prod.assign(age=prod["age"] + cfg.AGE_SHIFT)
    good, bad = prod[prod[cfg.TARGET] == 0], prod[prod[cfg.TARGET] == 1]
    share = cfg.BAD_SHARE_AFTER_DRIFT
    bad = bad.sample(round(len(good) * share / (1 - share)), random_state=cfg.SEED)
    window, traffic = split(pd.concat([good, bad]), 0.5)

    parts = {"train": train, "reference": reference, "window": window, "traffic": traffic, "no_drift": no_drift}
    cfg.DATA_DIR.mkdir(exist_ok=True)
    for name, part in parts.items():
        part.to_csv(cfg.DATA_DIR / f"{name}.csv", index_label="client_id")
    return parts


def load_data(name):
    return pd.read_csv(cfg.DATA_DIR / f"{name}.csv", index_col="client_id")


def xy(df):
    return df.drop(columns=cfg.TARGET), df[cfg.TARGET]


# ---------------------------------------------------------------- MLflow

def init_mlflow():
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(cfg.TRACKING_URI)
    if mlflow.get_experiment_by_name(cfg.EXPERIMENT) is None:
        mlflow.create_experiment(cfg.EXPERIMENT, artifact_location=(cfg.ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(cfg.EXPERIMENT)


def register(model, threshold, X_example, alias):
    """Сохраняет модель в MLflow Registry и вешает на версию алиас."""
    wrapped = CreditModel(model, threshold)
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=wrapped,
        code_paths=[str(cfg.ROOT / "credit_model.py")],
        signature=infer_signature(X_example, wrapped.predict(None, X_example)),
        registered_model_name=cfg.MODEL_NAME,
    )
    version = info.registered_model_version
    MlflowClient().set_registered_model_alias(cfg.MODEL_NAME, alias, version)
    return version


# ---------------------------------------------------------------- модель A

def train_champion():
    """Модель A: тот же CatBoost, что в ДЗ 4."""
    X, y = xy(load_data("train"))
    X_ref, y_ref = xy(load_data("reference"))
    params = dict(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced")
    cat = X.select_dtypes("object").columns.tolist()

    with mlflow.start_run(run_name="A-catboost"):
        model = CatBoostClassifier(**params, cat_features=cat, random_seed=cfg.SEED, verbose=0, allow_writing_files=False)
        model.fit(X, y)
        proba = model.predict_proba(X_ref)[:, 1]
        metrics = {"reference_f1": f1_score(y_ref, proba >= 0.5), "reference_auc": roc_auc_score(y_ref, proba)}
        mlflow.log_params({**params, "threshold": 0.5})
        mlflow.log_metrics(metrics)
        version = register(model, 0.5, X, "champion")
    return version, metrics


# ---------------------------------------------------------------- дрифт

def _chi2_two_sample(reference, current, feature_type, threshold):
    counts = pd.concat([reference.value_counts(), current.value_counts()], axis=1).fillna(0)
    counts = counts[counts.sum(axis=1) > 0]
    p_value = chi2_contingency(counts, correction=False).pvalue
    return p_value, p_value < threshold


def check_drift(current, report_name=None):
    """Сравнивает данные с эталоном через Evidently. Возвращает (есть ли дрифт, таблица)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.legacy.calculations.stattests import StatTest, register_stattest
    from evidently.legacy.core import ColumnType
    from evidently.presets import DataDriftPreset

    # Встроенный chi-square даёт много ложных срабатываний, см. ДЗ 4
    register_stattest(
        StatTest(name="chi2_two_sample", display_name="two-sample chi-square p_value",
                 allowed_feature_types=[ColumnType.Categorical]),
        default_impl=_chi2_two_sample,
    )
    reference = load_data("reference")
    num = [c for c in reference.select_dtypes("number").columns if c != cfg.TARGET]
    cat = [c for c in reference.columns if c not in num]
    alpha = cfg.DRIFT_ALPHA / len(reference.columns)

    definition = DataDefinition(numerical_columns=num, categorical_columns=cat)
    ref, cur = (Dataset.from_pandas(d.reset_index(drop=True), data_definition=definition) for d in (reference, current))
    result = Report([DataDriftPreset(num_method="ks", cat_method="chi2_two_sample", threshold=alpha)]).run(cur, ref)
    if report_name:
        cfg.REPORT_DIR.mkdir(exist_ok=True)
        result.save_html(str(cfg.REPORT_DIR / report_name))

    table = pd.DataFrame(
        [{"column": m["config"]["column"], "p_value": float(m["value"])}
         for m in result.dict()["metrics"] if m["config"]["type"].endswith("ValueDrift")]
    ).set_index("column").sort_values("p_value")
    table["drift"] = table["p_value"] < alpha
    return bool(table["drift"].any()), table


# ---------------------------------------------------------------- переобучение

def best_threshold(y, proba, bad_share):
    """Порог с лучшим F1 при текущей доле bad.

    В обучающих данных bad больше, чем сейчас в проде, поэтому их вес снижаем.
    """
    y = np.asarray(y)
    weight = np.where(y == 1, bad_share / y.mean(), (1 - bad_share) / (1 - y.mean()))
    grid = np.unique(np.quantile(proba, np.linspace(0.4, 0.98, 59)))
    scores = [f1_score(y, proba >= t, sample_weight=weight) for t in grid]
    return float(grid[int(np.argmax(scores))]), float(max(scores))


def retrain():
    """Модель B: PyCaret выбирает лучший алгоритм на старых и новых данных вместе."""
    from pycaret.classification import ClassificationExperiment

    window = load_data("window")
    data = pd.concat([load_data("train"), load_data("reference"), window])
    X, y = xy(data)
    bad_share = window[cfg.TARGET].mean()

    with mlflow.start_run(run_name="B-pycaret"):
        exp = ClassificationExperiment()
        exp.setup(data.reset_index(drop=True), target=cfg.TARGET, session_id=cfg.SEED, fold=5, train_size=0.8,
                  html=False, verbose=False, system_log=False)
        # AUC не зависит от порога и доли классов, поэтому алгоритм выбираем по нему
        # CatBoost передаём со своими настройками: иначе параллельные фолды мешают друг другу
        # в папке catboost_info, а PyCaret молча ставит за упавшие фолды 0
        candidates = [m for m in exp.models().index if m not in ("catboost", "lightgbm")]
        candidates += [CatBoostClassifier(random_seed=cfg.SEED, verbose=0, allow_writing_files=False),
                       LGBMClassifier(random_state=cfg.SEED, verbose=-1)]
        best = exp.compare_models(include=candidates, sort="AUC", errors="raise", verbose=False)
        leaderboard = exp.pull()
        tuned = exp.tune_model(best, optimize="AUC", n_iter=20, choose_better=True, verbose=False)
        model = exp.finalize_model(tuned)

        # Порог подбираем по предсказаниям на кросс-валидации, а не на обучении
        folds = StratifiedKFold(5, shuffle=True, random_state=cfg.SEED)
        proba = cross_val_predict(clone(model), X, y, cv=folds, method="predict_proba")[:, 1]
        threshold, cv_f1 = best_threshold(y, proba, bad_share)

        for _, row in leaderboard.iterrows():
            with mlflow.start_run(run_name=row["Model"], nested=True):
                mlflow.log_metrics({f"cv_{m.lower()}": float(row[m]) for m in ("AUC", "F1", "Accuracy")})
        metrics = {"cv_auc": roc_auc_score(y, proba), "cv_f1_current_balance": cv_f1}
        mlflow.log_params({"algorithm": leaderboard.iloc[0]["Model"], "threshold": round(threshold, 4),
                           "n_rows": len(data), "bad_share_now": round(bad_share, 4)})
        mlflow.log_metrics(metrics)
        version = register(model, threshold, X, "challenger")
    return version, leaderboard, {**metrics, "threshold": threshold}


def main():
    init_mlflow()
    prepare_data()
    version, metrics = train_champion()
    print(f"Модель A: версия {version}, F1 на эталоне {metrics['reference_f1']:.3f}")

    drift, table = check_drift(load_data("window"), "drift_window.html")
    print("Дрифт:", table.index[table["drift"]].tolist() or "нет")
    if not drift:
        print("Переобучение не нужно")
        return

    version, leaderboard, metrics = retrain()
    print(leaderboard[["Model", "AUC", "F1", "Accuracy"]].head().to_string(index=False))
    print(f"Модель B: версия {version}, {leaderboard.iloc[0]['Model']}, порог {metrics['threshold']:.3f}")


if __name__ == "__main__":
    main()
