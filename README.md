# ДЗ 5. ML-процесс от мониторинга до A/B-теста

Evidently находит дрифт → PyCaret подбирает новую модель → MLflow Registry хранит версии → Flask-роутер делит заявки 50/50 → A/B-тест решает, какую модель оставить.

Показывать: `hw5_ab_test.ipynb`. Он уже выполнен, с выводами и графиками.

| Файл | Что делает |
|---|---|
| `pipeline.py` | данные, модель A, проверка дрифта, переобучение, регистрация |
| `router.py` | Flask-роутер: `/predict`, `/feedback`, `/stats`, `/health` |
| `ab_test.py` | поток заявок, анализ, решение |
| `credit_model.py` | обёртка: модель вместе с порогом |
| `config.py` | настройки |
| `reports/drift_window.html` | отчёт Evidently |

## Запуск

Нужен Python 3.9–3.11 и отдельное окружение: версии библиотек не совпадают с ДЗ 4.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Дальше либо выполнить ноутбук целиком (около 5 минут), либо по шагам:

```
.venv\Scripts\python pipeline.py      # дрифт, переобучение, регистрация
.venv\Scripts\python router.py        # оставить работать
.venv\Scripts\python ab_test.py       # в другом терминале
```

Посмотреть модели и запуски в MLflow (http://localhost:5000):

```
.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Чтобы начать с нуля, удалите `mlflow.db`, `mlartifacts/` и `ab_log.db`. Без этого новые прогоны просто добавят следующие версии модели. Папку лучше не переносить: MLflow хранит полные пути к моделям. После переноса удалите эти файлы и выполните ноутбук заново.
