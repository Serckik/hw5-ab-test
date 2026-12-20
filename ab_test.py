"""A/B-тест: отправляет заявки в роутер, сравнивает модели и принимает решение.

Запуск (роутер должен работать): python ab_test.py
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import mlflow
import numpy as np
import pandas as pd
import requests
from mlflow import MlflowClient
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_score, recall_score

import config as cfg
from pipeline import init_mlflow, load_data, xy

URL = f"http://127.0.0.1:{cfg.ROUTER_PORT}"


def current_test():
    """Какой тест сейчас идёт в роутере: {"experiment": ..., "versions": {"A": ..., "B": ...}}."""
    test = requests.get(f"{URL}/health", timeout=10).json()
    aliases = MlflowClient().get_registered_model(cfg.MODEL_NAME).aliases
    registry = {v: str(aliases.get(a)) for v, a in (("A", "champion"), ("B", "challenger"))}
    if test["versions"] != registry:
        raise RuntimeError(f"В роутере {test['versions']}, в Registry {registry}. "
                           "Нужна модель challenger (python pipeline.py) и перезапуск роутера.")
    return test


def send_traffic(n=cfg.N_REQUESTS):
    """Имитирует поток заявок: клиенты из traffic выбираются с возвращением.

    Реальный исход кредита приходит отдельным запросом /feedback, как в жизни.
    """
    sample = load_data("traffic").sample(n, replace=True, random_state=cfg.SEED)
    X, y = xy(sample)
    jobs = list(enumerate(zip(X.to_dict("records"), y)))

    def send(job):
        i, (features, label) = job
        application_id = f"app-{i:05d}"
        requests.post(f"{URL}/predict", json={"application_id": application_id, "features": features},
                      timeout=60).raise_for_status()
        requests.post(f"{URL}/feedback", json={"application_id": application_id, "label": int(label)},
                      timeout=60).raise_for_status()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(send, jobs))


def load_log(test):
    conn = sqlite3.connect(cfg.AB_LOG)
    log = pd.read_sql("SELECT * FROM requests WHERE label IS NOT NULL AND experiment = ?", conn,
                      params=(test["experiment"],))
    conn.close()
    return log


def cost(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return float(np.mean(cfg.COST_FN * ((y == 1) & (pred == 0)) + cfg.COST_FP * ((y == 0) & (pred == 1))))


def summarize(y, pred):
    return {
        "n": len(y), "bad_share": np.mean(y), "reject_share": np.mean(pred),
        "f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "accuracy": np.mean(np.asarray(y) == np.asarray(pred)), "cost": cost(y, pred),
    }


def bootstrap_diff(a, b, n_boot=2000):
    """95% интервалы для разности B - A по F1 и средним потерям."""
    rng = np.random.default_rng(cfg.SEED)
    (ya, pa), (yb, pb) = [(d["label"].values, d["prediction"].values) for d in (a, b)]
    diffs = []
    for _ in range(n_boot):
        i, j = rng.integers(0, len(ya), len(ya)), rng.integers(0, len(yb), len(yb))
        diffs.append((f1_score(yb[j], pb[j]) - f1_score(ya[i], pa[i]), cost(yb[j], pb[j]) - cost(ya[i], pa[i])))
    low, high = np.quantile(diffs, [0.025, 0.975], axis=0)
    return {"f1": (low[0], high[0]), "cost": (low[1], high[1])}


def decide(ci, srm_p):
    """Правило задано до запуска теста.

    B заменяет A, если F1 значимо вырос, а потери не стали значимо больше.
    """
    if srm_p < 0.001:
        return False, "трафик разделился не в заданной пропорции, тесту нельзя верить"
    if ci["f1"][0] <= 0:
        return False, "значимого роста F1 нет"
    if ci["cost"][0] > 0:
        return False, "F1 вырос, но потери значимо больше"
    return True, "F1 значимо вырос, потери не увеличились"


def analyze(log):
    a, b = log[log["variant"] == "A"], log[log["variant"] == "B"]
    table = pd.DataFrame({"A": summarize(a["label"], a["prediction"]), "B": summarize(b["label"], b["prediction"])})
    srm_p = binomtest(len(b), len(log), cfg.CHALLENGER_SHARE).pvalue
    ci = bootstrap_diff(a, b)
    promote, reason = decide(ci, srm_p)
    return {"table": table, "srm_p": srm_p, "ci": ci, "promote": promote, "reason": reason}


def check_unique_clients(test, n_boot=2000):
    """Та же пара моделей на клиентах без повторов: каждый клиент оценён обеими."""
    X, y = xy(load_data("traffic"))
    pred = {v: mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}/{n}").predict(X)["prediction"].values
            for v, n in test["versions"].items()}
    y = y.values
    rng = np.random.default_rng(cfg.SEED)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], pred["B"][i], zero_division=0) - f1_score(y[i], pred["A"][i], zero_division=0))
    table = pd.DataFrame({v: summarize(y, p) for v, p in pred.items()})
    return table, tuple(np.quantile(diffs, [0.025, 0.975]))


def apply_decision(test, result):
    """Записывает итог в MLflow и при победе B переносит на неё алиас champion."""
    client = MlflowClient()
    old, new = test["versions"]["A"], test["versions"]["B"]
    with mlflow.start_run(run_name="ab-test"):
        for variant in ("A", "B"):
            mlflow.log_metrics({f"{variant}_{k}": float(v) for k, v in result["table"][variant].items()})
        mlflow.log_params({"version_A": old, "version_B": new})
        mlflow.set_tags({"decision": "promote B" if result["promote"] else "keep A", "reason": result["reason"]})
    client.set_model_version_tag(cfg.MODEL_NAME, new, "ab_test", "won" if result["promote"] else "lost")
    if result["promote"]:
        client.set_registered_model_alias(cfg.MODEL_NAME, "previous_champion", old)
        client.set_registered_model_alias(cfg.MODEL_NAME, "champion", new)
    client.delete_registered_model_alias(cfg.MODEL_NAME, "challenger")  # тест окончен


def main():
    init_mlflow()
    test = current_test()
    send_traffic()
    result = analyze(load_log(test))
    unique, unique_ci = check_unique_clients(test)

    print(result["table"].round(3).to_string())
    for name, (low, high) in result["ci"].items():
        print(f"Разность B - A, {name}: 95% ДИ [{low:+.3f}; {high:+.3f}]")
    print(f"Деление трафика: p = {result['srm_p']:.3f}")
    print(f"Без повторов ({int(unique.loc['n', 'A'])} клиентов): F1 A = {unique.loc['f1', 'A']:.3f}, "
          f"B = {unique.loc['f1', 'B']:.3f}, ДИ разности [{unique_ci[0]:+.3f}; {unique_ci[1]:+.3f}]")
    print("Решение:", "B становится champion" if result["promote"] else "оставляем A", "-", result["reason"])
    apply_decision(test, result)


if __name__ == "__main__":
    main()
