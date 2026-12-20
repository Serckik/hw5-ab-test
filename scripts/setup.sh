#!/usr/bin/env bash
# Готовит проект на macOS или Linux: два окружения, данные, модель A.
# Запуск: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
AIRFLOW_VERSION=2.11.2
if ! command -v "$PY" >/dev/null; then
  echo "Нужен Python 3.11 (PyCaret не работает на 3.12+). На Mac: brew install python@3.11" >&2
  exit 1
fi
if [ "$(uname)" = "Darwin" ] && ! { command -v brew >/dev/null && brew list libomp >/dev/null 2>&1; }; then
  echo "Для LightGBM и XGBoost нужна libomp: brew install libomp" >&2
  exit 1
fi

echo "Загрузка пакетов (больше 1 ГБ) идёт без вывода и может занять много минут, это нормально."
[ -f .env ] || cp .env.example .env

echo "== Окружение для ML (.venv)"
"$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt

echo "== Окружение для Airflow (.venv-airflow)"
"$PY" -m venv .venv-airflow
.venv-airflow/bin/python -m pip install -q --upgrade pip
.venv-airflow/bin/python -m pip install -q "apache-airflow==$AIRFLOW_VERSION" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-$AIRFLOW_VERSION/constraints-3.11.txt"
if [ "$(uname)" = "Darwin" ]; then
  # На macOS C-модуль setproctitle падает после fork (SIGSEGV), и веб-сервер Airflow не запускается.
  # Без этого файла пакет сам переходит на пустые функции: теряются только имена процессов в ps.
  rm -f .venv-airflow/lib/python3.11/site-packages/setproctitle/_setproctitle*.so
fi

echo "== Данные и модель A"
.venv/bin/python -m src.data
.venv/bin/python -m src.baseline
echo "Готово. Дальше: bash scripts/airflow.sh"
