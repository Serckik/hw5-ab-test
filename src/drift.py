"""Проверка data drift: сравнивает обучающие и текущие данные по PSI.

Запуск: python -m src.drift [--current data/current.csv]

Код выхода читает сенсор Airflow:
    0   дрифт есть (PSI > порога), можно переобучать
    99  дрифта нет
    другой код - ошибка
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config as cfg
from src.data import load

NO_DRIFT_EXIT_CODE = 99


def psi(reference, current, bins=10):
    """Population Stability Index: < 0.1 стабильно, 0.1-0.2 небольшой сдвиг, > 0.2 дрифт."""
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > bins:
        # Границы по квантилям обучающих данных, края открыты для новых значений
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    counts = pd.concat([reference.value_counts(), current.value_counts()], axis=1).fillna(0).to_numpy()
    counts = counts[counts.sum(axis=1) > 0]
    # Сглаживание: пустая категория иначе даёт деление на ноль
    share = (counts + 0.5) / (counts + 0.5).sum(axis=0)
    return float(((share[:, 1] - share[:, 0]) * np.log(share[:, 1] / share[:, 0])).sum())


def check(current):
    reference = load("train")
    rows = []
    for col in reference.columns:
        numeric = pd.api.types.is_numeric_dtype(reference[col]) and reference[col].nunique() > 10
        rows.append({
            "column": col,
            "psi": psi(reference[col], current[col]),
            # KS только для справки, решение принимаем по PSI
            "ks_p_value": float(ks_2samp(reference[col], current[col]).pvalue) if numeric else None,
        })
    table = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    table["drift"] = table["psi"] > cfg.PSI_THRESHOLD
    return bool(table["drift"].any()), table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default="data/current.csv")
    path = cfg.ROOT / parser.parse_args().current

    drift, table = check(pd.read_csv(path))
    cfg.LOGS.mkdir(exist_ok=True)
    cfg.DRIFT_LOG.write_text(json.dumps({
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "current": path.name, "threshold": cfg.PSI_THRESHOLD, "drift": drift,
        "columns": json.loads(table.to_json(orient="records")),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(table.head(6).round(4).to_string(index=False))
    print(f"Порог PSI {cfg.PSI_THRESHOLD}. Дрифт:", table.loc[table["drift"], "column"].tolist() or "нет")
    sys.exit(0 if drift else NO_DRIFT_EXIT_CODE)


if __name__ == "__main__":
    main()
