"""Анализ A/B-теста: метрики, значимость, бизнес-показатели, решение и отчёт.

Запуск: python -m src.ab_analysis [--dry-run]
Результат: reports/ab_report.md, графики и таблицы в reports/. По итогам теста модель B
переводится в Production или Archived (с --dry-run стадии не меняются).
"""
import argparse
import sqlite3
import sys

import matplotlib
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm, ttest_ind
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from src import config as cfg
from src.data import load, xy
from src.registry import init_mlflow, set_stage, version_in

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"A": "#2a78d6", "B": "#eb6834"}


def load_log(experiment):
    conn = sqlite3.connect(cfg.AB_DB)
    log = pd.read_sql("SELECT * FROM requests WHERE experiment = ? AND label IS NOT NULL ORDER BY ts",
                      conn, params=(experiment,))
    conn.close()
    approved = log["prediction"] == 0
    log["correct"] = (log["prediction"] == log["label"]).astype(int)
    log["approved"] = approved.astype(int)
    log["revenue"] = np.where(approved, np.where(log["label"] == 1, -cfg.LOSS_BAD, cfg.PROFIT_GOOD), 0)
    return log


def metrics(d):
    y, pred = d["label"], d["prediction"]
    return {
        "Запросов": len(d),
        "Accuracy": d["correct"].mean(), "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, d["proba"]),
        "Conversion rate (доля одобренных)": d["approved"].mean(),
        "Отказ надёжным клиентам": 1 - d.loc[y == 0, "approved"].mean(),
        "Доход на заявку, усл. ед.": d["revenue"].mean(),
        "Время ответа (медиана), мс": d["latency_ms"].median(),
    }


def split_p_value(log):
    """Sample ratio mismatch: совпадает ли деление трафика с заданной долей."""
    expected, variance = log["share_b"].sum(), (log["share_b"] * (1 - log["share_b"])).sum()
    return float(2 * norm.sf(abs((log["variant"] == "B").sum() - expected) / np.sqrt(variance)))


def chi2_p(a, b, column):
    table = pd.crosstab(pd.concat([a, b])["variant"], pd.concat([a, b])[column])
    return float(chi2_contingency(table).pvalue)


def f1_interval(a, b, n_boot=2000):
    """F1 не среднее по запросам, t-тест к нему неприменим. Интервал считаем бутстрэпом."""
    rng = np.random.default_rng(cfg.SEED)
    (ya, pa), (yb, pb) = [(d["label"].to_numpy(), d["prediction"].to_numpy()) for d in (a, b)]
    diffs = []
    for _ in range(n_boot):
        i, j = rng.integers(0, len(ya), len(ya)), rng.integers(0, len(yb), len(yb))
        diffs.append(f1_score(yb[j], pb[j]) - f1_score(ya[i], pa[i]))
    return tuple(float(x) for x in np.quantile(diffs, [cfg.ALPHA / 2, 1 - cfg.ALPHA / 2]))


def unique_clients(old, new, n_boot=2000):
    """Обе модели на каждом клиенте из traffic ровно по одному разу.

    В тесте клиенты повторяются, поэтому p-value получаются слишком оптимистичными.
    Здесь повторов нет - это честная оценка того, насколько можно верить разнице.
    """
    X, y = xy(load("traffic"))
    y = y.to_numpy()
    pred = [mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}/{v}").predict(X)["prediction"].to_numpy()
            for v in (old, new)]
    rng = np.random.default_rng(cfg.SEED)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], pred[1][i], zero_division=0) - f1_score(y[i], pred[0][i], zero_division=0))
    low, high = np.quantile(diffs, [cfg.ALPHA / 2, 1 - cfg.ALPHA / 2])
    return {"n": len(y), "bad": int(y.sum()), "found": [int(p[y == 1].sum()) for p in pred],
            "f1": [f1_score(y, p) for p in pred], "low": float(low), "high": float(high)}


def significance(a, b):
    bad_a, bad_b = a[a["label"] == 1], b[b["label"] == 1]
    return {
        "Accuracy": ("chi-square", chi2_p(a, b, "correct")),
        "Recall": ("chi-square", chi2_p(bad_a, bad_b, "correct")),
        "Conversion rate (доля одобренных)": ("chi-square", chi2_p(a, b, "approved")),
        "Доход на заявку, усл. ед.": ("t-тест Уэлча", float(ttest_ind(a["revenue"], b["revenue"], equal_var=False).pvalue)),
    }


def decide(split_p, f1_ci, revenue_diff, revenue_p):
    """Правило задано до теста: F1 значимо вырос, а доход значимо не упал."""
    if split_p < 0.001:
        return False, "трафик разделился не в заданной пропорции, результатам нельзя верить"
    if f1_ci[0] <= 0:
        return False, "значимого роста F1 нет"
    if revenue_diff < 0 and revenue_p < cfg.ALPHA:
        return False, "F1 вырос, но доход на заявку значимо упал"
    return True, "F1 значимо вырос, доход не упал"


def plot(a, b):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, d) in zip(axes, (("A", a), ("B", b))):
        cm = confusion_matrix(d["label"], d["prediction"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black")
        ax.set(title=f"Модель {name} (v{d['model_version'].iloc[0]})", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["одобрить", "отказать"], yticklabels=["надёжный", "проблемный"],
               xlabel="решение модели", ylabel="на самом деле")
    for name, d in (("A", a), ("B", b)):
        fpr, tpr, _ = roc_curve(d["label"], d["proba"])
        axes[2].plot(fpr, tpr, color=COLORS[name], lw=2,
                     label=f"Модель {name}: AUC {roc_auc_score(d['label'], d['proba']):.3f}")
    axes[2].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[2].set(title="ROC-кривые", xlabel="доля ложных отказов", ylabel="доля найденных проблемных")
    axes[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(cfg.REPORTS / "ab_plots.png", dpi=150)
    plt.close(fig)


def markdown_table(table, tests):
    lines = ["| Метрика | A | B | Разница | Тест | p-value |", "|---|---|---|---|---|---|"]
    for name, row in table.iterrows():
        digits = 0 if name == "Запросов" else 1 if "мс" in name else 3
        test, p = tests.get(name, ("", None))
        diff = "" if name == "Запросов" else f"{row['B'] - row['A']:+.{digits}f}"
        p_text = "" if p is None else "< 0.001" if p < 0.001 else f"{p:.3f}"
        lines.append(f"| {name} | {row['A']:.{digits}f} | {row['B']:.{digits}f} | {diff} | {test} | {p_text} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="только отчёт, стадии не менять")
    dry_run = parser.parse_args().dry_run

    client = init_mlflow()
    old, new = version_in("Production"), version_in("Staging")
    if not new:
        sys.exit("В Staging нет модели, анализировать нечего")
    log = load_log(f"v{old}-vs-v{new}")
    if log.empty:
        sys.exit("Нет запросов с известным исходом: сначала python app.py и python -m src.simulate")

    a, b = log[log["variant"] == "A"], log[log["variant"] == "B"]
    table = pd.DataFrame({"A": metrics(a), "B": metrics(b)})
    tests = significance(a, b)
    split_p, ci = split_p_value(log), f1_interval(a, b)
    revenue = "Доход на заявку, усл. ед."
    promote, reason = decide(split_p, ci, table.loc[revenue, "B"] - table.loc[revenue, "A"], tests[revenue][1])
    # Рост F1, который такой тест замечает с вероятностью 80%: (1.96 + 0.84) стандартных ошибок
    detectable = 2.8 * (ci[1] - ci[0]) / (2 * 1.96)

    uniq = unique_clients(old, new)
    split_text = ("трафик разделился НЕ так, как задано" if split_p < 0.001 else
                  "заметного перекоса в делении трафика нет")

    cfg.REPORTS.mkdir(exist_ok=True)
    plot(a, b)
    table.to_csv(cfg.REPORTS / "ab_metrics.csv", index_label="metric")
    log.to_csv(cfg.LOGS / "ab_requests.csv", index=False)
    log.head(50).to_csv(cfg.REPORTS / "ab_requests_sample.csv", index=False)

    verdict = f"модель B (v{new}) переводим в Production" if promote else f"в Production остаётся модель A (v{old})"
    report = f"""# Отчёт по A/B-тесту

**Решение: {verdict}.** Причина: {reason}.

- A: версия {old}, Production. B: версия {new}, Staging ({client.get_model_version(cfg.MODEL_NAME, new).description}).
- Запросов с известным исходом: {len(log)}; {split_text} (p = {split_p:.3f}, тревога при p < 0.001).
- Разность F1 (B - A): {table.loc['F1', 'B'] - table.loc['F1', 'A']:+.3f}, 95% интервал от {ci[0]:+.3f} до {ci[1]:+.3f}.
- Тест такого размера надёжно замечает рост F1 примерно от {detectable:.2f}.

{markdown_table(table, tests)}

Положительный класс - проблемный заёмщик. Recall: какую долю проблемных модель нашла.
Conversion rate: доля заявок, по которым выдан кредит.
Доход: +{cfg.PROFIT_GOOD} за надёжного клиента с кредитом, -{cfg.LOSS_BAD} за проблемного, 0 за отказ.
User engagement для кредитного скоринга не измеряется: клиент подаёт одну заявку.

## Насколько этому можно верить

Поток собран из {uniq['n']} реальных клиентов с повторами, поэтому p-value в таблице слишком оптимистичны.
Без повторов проблемных клиентов всего {uniq['bad']}: модель A нашла {uniq['found'][0]}, модель B - {uniq['found'][1]}.
F1 без повторов: A {uniq['f1'][0]:.3f}, B {uniq['f1'][1]:.3f}, 95% интервал разности от {uniq['low']:+.3f} до {uniq['high']:+.3f}.

![Матрицы ошибок и ROC](ab_plots.png)
"""
    (cfg.REPORTS / "ab_report.md").write_text(report, encoding="utf-8")
    print(report)

    with mlflow.start_run(run_name="ab-test"):
        mlflow.log_params({"version_A": old, "version_B": new, "requests": len(log)})
        for variant in ("A", "B"):
            for name in ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC"):
                mlflow.log_metric(f"{variant}_{name}", float(table.loc[name, variant]))
            mlflow.log_metric(f"{variant}_revenue", float(table.loc[revenue, variant]))
        mlflow.log_metrics({"f1_diff_low": ci[0], "f1_diff_high": ci[1]})
        mlflow.set_tags({"decision": "promote B" if promote else "keep A", "reason": reason, "dry_run": dry_run})
        mlflow.log_artifacts(str(cfg.REPORTS), "reports")

    if not dry_run:
        client.set_model_version_tag(cfg.MODEL_NAME, new, "ab_test", "won" if promote else "lost")
        set_stage(new, "Production" if promote else "Archived")
        print(f"Версия {new} переведена в {'Production' if promote else 'Archived'}. "
              "Чтобы роутер это увидел: POST /reload")


if __name__ == "__main__":
    main()
