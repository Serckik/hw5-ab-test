#!/usr/bin/env bash
# Запускает Airflow локально. Без аргументов - веб-интерфейс на http://localhost:8080,
# с аргументами - команду airflow, например:
#   bash scripts/airflow.sh dags test retrain_on_drift
set -euo pipefail
cd "$(dirname "$0")/.."

export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export ML_PYTHON="$PWD/.venv/bin/python"
# macOS: без этого процессы Airflow могут падать после fork
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export no_proxy="*"

export PATH="$PWD/.venv-airflow/bin:$PATH"
if [ "$#" -gt 0 ]; then
  airflow db migrate >/dev/null
  exec airflow "$@"
fi
echo "Логин admin, пароль появится в логе и в airflow_home/standalone_admin_password.txt"
exec airflow standalone
