"""Настройки проекта. Значения берутся из .env, иначе используются умолчания."""
import logging
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

warnings.filterwarnings("ignore")
logging.getLogger("waitress").setLevel(logging.ERROR)


def env(name, default):
    """Значение из окружения, приведённое к типу умолчания. Пустая строка = умолчание."""
    value = os.getenv(name, "").strip()
    return type(default)(value) if value else default


DATA, MODELS, LOGS, REPORTS = (ROOT / d for d in ("data", "models", "logs", "reports"))
AB_DB = LOGS / "ab_requests.db"
DRIFT_LOG = LOGS / "drift_report.json"
BEST_MODEL = MODELS / "best_model"  # PyCaret сам добавит .pkl

SEED = env("SEED", 42)
TARGET = "target"  # 1 = bad, проблемный заёмщик

PSI_THRESHOLD = env("PSI_THRESHOLD", 0.2)
MIN_CV_AUC = env("MIN_CV_AUC", 0.70)
MAX_AUC_DROP = env("MAX_AUC_DROP", 0.05)

TRACKING_URI = env("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
EXPERIMENT = env("EXPERIMENT_NAME", "credit-scoring")
MODEL_NAME = env("MODEL_NAME", "credit-scoring")

ROUTER_PORT = env("ROUTER_PORT", 5001)
SHARE_B = env("SHARE_B", 0.5)
AB_REQUESTS = env("AB_REQUESTS", 4000)
ALPHA = 0.05

# Деньги в условных единицах, соотношение 5 к 1 из описания датасета German Credit:
# надёжный клиент с кредитом приносит 1, проблемный с кредитом стоит 5, отказ даёт 0
PROFIT_GOOD, LOSS_BAD = 1, 5
