"""Общие настройки процесса."""
import logging
import os
import warnings
from pathlib import Path

# Убираем служебные сообщения библиотек из вывода
warnings.filterwarnings("ignore")
logging.getLogger("waitress").setLevel(logging.ERROR)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
AB_LOG = ROOT / "ab_log.db"

SEED = 42
TARGET = "target"  # 1 = bad, проблемный заёмщик

# Имитация дрифта, как в ДЗ 4
AGE_SHIFT = 5
BAD_SHARE_AFTER_DRIFT = 0.10

# Дрифт объявляем при p-value < ALPHA / число столбцов (поправка Бонферрони)
DRIFT_ALPHA = 0.05

# MLflow
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "credit-scoring"
MODEL_NAME = "credit-scoring"

# A/B-тест. Правило решения задано до запуска теста, см. ab_test.decide()
ROUTER_PORT = 5001
CHALLENGER_SHARE = 0.5
AB_SALT = "credit-ab-1"
N_REQUESTS = 4000
# Матрица потерь из описания German Credit: выдать кредит проблемному в 5 раз
# дороже, чем отказать надёжному
COST_FN, COST_FP = 5, 1
