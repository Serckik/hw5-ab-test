"""AutoML: PyCaret перебирает алгоритмы, выбирает и сохраняет лучшую модель.

Запуск: python -m src.automl
Результат: models/best_model.pkl, models/best_model.json, reports/leaderboard.csv
"""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config as cfg
from src.data import load, xy
from src.registry import init_mlflow


def best_threshold(y, proba, bad_share):
    """Порог с лучшим F1 при текущей доле bad.

    В обучающих данных bad больше, чем сейчас в проде, поэтому их вес снижаем.
    """
    y = np.asarray(y)
    weight = np.where(y == 1, bad_share / y.mean(), (1 - bad_share) / (1 - y.mean()))
    grid = np.unique(np.quantile(proba, np.linspace(0.4, 0.98, 59)))
    scores = [f1_score(y, proba >= t, sample_weight=weight) for t in grid]
    return float(grid[int(np.argmax(scores))]), float(max(scores))


def main():
    from pycaret.classification import ClassificationExperiment

    init_mlflow()
    # Учимся на старых и новых данных вместе: в новых всего около 20 случаев bad,
    # на них одних модель получается хуже текущей
    current = load("current")
    data = pd.concat([load("train"), load("holdout"), current], ignore_index=True)
    is_current = np.arange(len(data)) >= len(data) - len(current)
    X, y = xy(data)

    exp = ClassificationExperiment()
    exp.setup(data, target=cfg.TARGET, session_id=cfg.SEED, fold=5, train_size=0.8,
              log_experiment=True, experiment_name=cfg.EXPERIMENT,  # каждый алгоритм = запуск в MLflow
              html=False, verbose=False, system_log=False)

    # CatBoost и LightGBM передаём со своими настройками. Иначе параллельные фолды CatBoost
    # мешают друг другу в папке catboost_info, и PyCaret молча ставит за них нули.
    # errors="raise" - чтобы такие сбои не терялись.
    models = [m for m in exp.models().index if m not in ("catboost", "lightgbm")]
    models += [CatBoostClassifier(random_seed=cfg.SEED, verbose=0, allow_writing_files=False),
               LGBMClassifier(random_state=cfg.SEED, verbose=-1)]
    # AUC не зависит от порога и доли классов, поэтому алгоритм выбираем по нему
    best = exp.compare_models(include=models, sort="AUC", errors="raise", verbose=False)
    leaderboard = exp.pull()
    tuned = exp.tune_model(best, optimize="AUC", n_iter=20, choose_better=True, verbose=False)
    final = exp.finalize_model(tuned)
    cfg.MODELS.mkdir(exist_ok=True)
    exp.save_model(final, str(cfg.BEST_MODEL), verbose=False)

    # Порог и метрики считаем по кросс-валидации, а не по обучающим предсказаниям
    folds = StratifiedKFold(5, shuffle=True, random_state=cfg.SEED)
    proba = cross_val_predict(clone(final), X, y, cv=folds, method="predict_proba")[:, 1]
    threshold, cv_f1 = best_threshold(y, proba, current[cfg.TARGET].mean())

    algorithm = str(leaderboard.iloc[0]["Model"])
    info = {
        "algorithm": algorithm, "threshold": round(threshold, 4),
        "params": {"n_rows": len(data), "bad_share_now": round(float(current[cfg.TARGET].mean()), 4),
                   "candidates": len(leaderboard)},
        "metrics": {"cv_auc": roc_auc_score(y, proba), "cv_f1_current_balance": cv_f1,
                    "auc_current": roc_auc_score(y[is_current], proba[is_current])},
    }
    cfg.BEST_MODEL.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg.REPORTS.mkdir(exist_ok=True)
    leaderboard.to_csv(cfg.REPORTS / "leaderboard.csv", index=False)

    print(leaderboard[["Model", "AUC", "F1", "Accuracy"]].head(8).to_string(index=False))
    print(f"Лучшая модель: {algorithm}, порог {threshold:.3f}, сохранена в models/best_model.pkl")


if __name__ == "__main__":
    main()
