"""DAG: раз в сутки проверяет data drift и при PSI > порога запускает переобучение.

drift_sensor -> train_automl -> register_staging

Почему задачи вызывают скрипты, а не импортируют код:
- Airflow и PyCaret требуют несовместимых версий библиотек, поэтому живут в разных окружениях;
- на macOS задача Airflow может упасть, если ML-библиотеки загружаются в его дочернем
  процессе (fork). Отдельный процесс Python этого избегает.

Запуск по требованию: кнопка Trigger в интерфейсе. В параметре current можно выбрать
data/no_drift.csv и убедиться, что без дрифта переобучения нет.
"""
import logging
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from airflow.models.dag import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.sensors.python import PythonSensor

PROJECT = Path(__file__).resolve().parents[1]
ML_PYTHON = os.getenv("ML_PYTHON", str(PROJECT / ".venv" / "bin" / "python"))

# Как долго сенсор ждёт дрифт за один запуск и как часто перепроверяет данные
SENSOR_TIMEOUT = int(os.getenv("DRIFT_SENSOR_TIMEOUT", "60"))
SENSOR_INTERVAL = int(os.getenv("DRIFT_SENSOR_INTERVAL", "20"))

NO_DRIFT_EXIT_CODE = 99  # см. src/drift.py


def run(module):
    return f'cd "{PROJECT}" && "{ML_PYTHON}" -m {module}'


def drift_found(current):
    """True - дрифт есть, False - пока нет (сенсор проверит ещё раз), ошибка - задача упадёт.

    BashSensor здесь не подходит: вместе с soft_fail он помечает skipped и ошибку скрипта,
    и сломанный мониторинг выглядел бы как "дрифта нет".
    """
    result = subprocess.run([ML_PYTHON, "-m", "src.drift", "--current", current], cwd=PROJECT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    logging.info("src.drift, код выхода %s:\n%s", result.returncode, result.stdout)
    if result.returncode not in (0, NO_DRIFT_EXIT_CODE):
        raise RuntimeError(f"Проверка дрифта завершилась с ошибкой, код {result.returncode}")
    return result.returncode == 0


with DAG(
    dag_id="retrain_on_drift",
    description="Мониторинг data drift, AutoML и регистрация модели в Staging",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,  # за пропущенные дни запускаться не нужно
    max_active_runs=1,  # два переобучения одновременно испортят models/best_model.pkl
    params={"current": Param("data/current.csv", enum=["data/current.csv", "data/no_drift.csv"],
                             description="Какие данные считать текущими")},
    tags=["mlops", "hw5"],
    doc_md=__doc__,
) as dag:
    # soft_fail: не дождались дрифта - сенсор и следующие задачи получают статус skipped
    drift_sensor = PythonSensor(
        task_id="drift_sensor",
        python_callable=drift_found,
        op_kwargs={"current": "{{ params.current }}"},
        poke_interval=SENSOR_INTERVAL,
        timeout=SENSOR_TIMEOUT,
        soft_fail=True,
    )
    train_automl = BashOperator(
        task_id="train_automl",
        bash_command=run("src.automl"),
        execution_timeout=timedelta(hours=1),
    )
    register_staging = BashOperator(
        task_id="register_staging",
        bash_command=run("src.registry"),
    )

    drift_sensor >> train_automl >> register_staging
