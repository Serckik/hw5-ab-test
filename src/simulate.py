"""Имитация потока заявок в роутер. Роутер (python app.py) должен работать.

Запуск: python -m src.simulate

1. Проверка смены доли на ходу: 500 запросов при 70/30. В анализ не идут.
2. Сам тест: AB_REQUESTS запросов при 50/50, по каждому приходит исход кредита.
"""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

from src import config as cfg
from src.data import load, xy

URL = f"http://127.0.0.1:{cfg.ROUTER_PORT}"


def post(path, body):
    response = requests.post(URL + path, json=body, timeout=60)
    response.raise_for_status()
    return response.json()


def send(prefix, n, share_b, with_labels, seed):
    post("/config", {"share_b": share_b})
    # Клиентов всего 195, поэтому новые пользователи - их копии (выбор с возвращением)
    X, y = xy(load("traffic").sample(n, replace=True, random_state=seed))

    def one(job):
        i, (features, label) = job
        answer = post("/predict", {"user_id": f"{prefix}-{i:05d}", "features": features})
        if with_labels:
            # В жизни исход приходит через месяцы, отдельным запросом
            post("/feedback", {"request_id": answer["request_id"], "label": int(label)})
        return answer["variant"]

    with ThreadPoolExecutor(8) as pool:
        counts = Counter(pool.map(one, enumerate(zip(X.to_dict("records"), y))))
    print(f"Доля B задана {share_b:.0%}, получилось {counts['B'] / n:.1%} "
          f"(A: {counts['A']}, B: {counts['B']})", flush=True)


def main():
    health = requests.get(f"{URL}/health", timeout=10).json()
    if "B" not in health["versions"]:
        sys.exit("В Staging нет модели: сначала нужны src.automl и src.registry, затем POST /reload")
    if any(row["labels"] for row in requests.get(f"{URL}/stats", timeout=10).json()):
        sys.exit(f"Тест {health['experiment']} уже проведён, анализ: python -m src.ab_analysis")
    send("demo", 500, 0.3, with_labels=False, seed=cfg.SEED + 1)
    send("user", cfg.AB_REQUESTS, 0.5, with_labels=True, seed=cfg.SEED)


if __name__ == "__main__":
    main()
