"""Готовит данные: старые заявки, новые заявки с дрифтом, клиенты для A/B-теста.

Запуск: python -m src.data
"""
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src import config as cfg

AGE_SHIFT = 5
BAD_SHARE_AFTER_DRIFT = 0.10


def prepare():
    """
    train     на этих данных обучена модель A
    holdout   отложенная часть старых данных, метрики модели A
    current   новые размеченные заявки: по ним ищем дрифт и переобучаемся
    traffic   клиенты для A/B-теста, ни одна модель на них не училась
    no_drift  новые заявки до сдвига: контроль, здесь дрифта быть не должно
    """
    raw = fetch_openml("credit-g", version=1, as_frame=True, parser="liac-arff")
    df = raw.data.copy()
    cat = df.select_dtypes("category").columns
    # В категориях есть "<100", "0<=X<200": XGBoost не принимает < и > в именах признаков
    for sign, name in (("<=", " le "), (">=", " ge "), ("<", " lt "), (">", " gt ")):
        df[cat] = df[cat].apply(lambda c: c.astype(str).str.replace(sign, name, regex=False).str.strip())
    df[cfg.TARGET] = (raw.target == "bad").astype(int)

    def split(data, size):
        return train_test_split(data, test_size=size, stratify=data[cfg.TARGET], random_state=cfg.SEED)

    old, new = split(df, 0.5)
    train, holdout = split(old, 0.3)

    # Дрифт как в ДЗ 4: возраст +5 лет, доля bad 30% -> 10%
    shifted = new.assign(age=new["age"] + AGE_SHIFT)
    good, bad = shifted[shifted[cfg.TARGET] == 0], shifted[shifted[cfg.TARGET] == 1]
    share = BAD_SHARE_AFTER_DRIFT
    bad = bad.sample(round(len(good) * share / (1 - share)), random_state=cfg.SEED)
    current, traffic = split(pd.concat([good, bad]), 0.5)

    cfg.DATA.mkdir(exist_ok=True)
    parts = {"train": train, "holdout": holdout, "current": current, "traffic": traffic, "no_drift": new}
    for name, part in parts.items():
        part.to_csv(cfg.DATA / f"{name}.csv", index=False)
        print(f"{name:<9} строк {len(part):>3}, доля bad {part[cfg.TARGET].mean():.2f}, "
              f"средний возраст {part['age'].mean():.1f}")


def load(name):
    return pd.read_csv(cfg.DATA / f"{name}.csv")


def xy(df):
    return df.drop(columns=cfg.TARGET), df[cfg.TARGET]


if __name__ == "__main__":
    prepare()
