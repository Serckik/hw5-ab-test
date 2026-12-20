"""Flask-роутер для A/B-теста: делит запросы между Production (A) и Staging (B).

Запуск: python app.py

POST /predict   {"user_id": "...", "features": {...}}      -> решение модели
POST /feedback  {"request_id": "...", "label": 0 или 1}    -> чем закончился кредит
GET  /config                                               -> текущая доля трафика B
POST /config    {"share_b": 0.3}                           -> поменять долю на ходу (70/30)
POST /reload                                               -> перечитать модели из Registry
GET  /stats, GET /health
"""
import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone

import mlflow
import pandas as pd
from flask import Flask, jsonify, request

from src import config as cfg
from src.registry import init_mlflow, version_in

STAGES = {"A": "Production", "B": "Staging"}


def choose_variant(user_id, share_b):
    """Делим по хешу user_id: при той же доле пользователь всегда попадает к одной модели.

    Это вариант правила user_id % 2, но с любой долей. При росте доли B пользователи
    переходят только из A в B, остальные своей модели не меняют.
    """
    bucket = int(hashlib.md5(str(user_id).encode()).hexdigest(), 16) % 10_000
    return "B" if bucket < share_b * 10_000 else "A"


def execute(sql, args=()):
    conn = sqlite3.connect(cfg.AB_DB, timeout=30)
    try:
        with conn:
            return conn.execute(sql, args).rowcount
    finally:
        conn.close()


def error(message, code=400):
    return jsonify(error=message), code


def create_app():
    init_mlflow()
    cfg.LOGS.mkdir(exist_ok=True)
    execute("""CREATE TABLE IF NOT EXISTS requests (
        request_id TEXT PRIMARY KEY, ts TEXT, experiment TEXT, user_id TEXT, variant TEXT,
        model_version TEXT, share_b REAL, features TEXT, proba REAL, prediction INTEGER,
        latency_ms REAL, label INTEGER)""")

    lock = threading.Lock()
    state = {"share_b": cfg.SHARE_B}

    def load_models():
        versions = {v: version_in(stage) for v, stage in STAGES.items()}
        versions = {v: n for v, n in versions.items() if n}
        if "A" not in versions:
            raise RuntimeError("В Registry нет Production-модели, запустите python -m src.baseline")
        models = {v: mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}/{n}") for v, n in versions.items()}
        with lock:
            state.update(versions=versions, models=models,
                         experiment="-vs-".join(f"v{n}" for n in versions.values()))

    load_models()
    app = Flask(__name__)

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "user_id" not in body or not isinstance(body.get("features"), dict):
            return error("нужны поля user_id и features")
        with lock:  # единый снимок: доля и модели не изменятся посреди запроса
            now = dict(state)

        columns = {c.name: c.type.to_pandas() for c in now["models"]["A"].metadata.get_input_schema().inputs}
        missing = [c for c in columns if c not in body["features"]]
        if missing:
            return error(f"не хватает признаков: {missing}")
        try:
            row = pd.DataFrame([body["features"]])[list(columns)].astype(columns)
        except (ValueError, TypeError) as e:
            return error(f"неверный тип признака: {e}")

        # Пока в Staging пусто, все запросы получает Production
        share_b = now["share_b"] if "B" in now["models"] else 0.0
        variant = choose_variant(body["user_id"], share_b)
        started = time.perf_counter()
        result = now["models"][variant].predict(row).iloc[0]
        latency = (time.perf_counter() - started) * 1000

        answer = {"request_id": uuid.uuid4().hex, "variant": variant, "model_version": now["versions"][variant],
                  "proba": float(result["proba"]), "prediction": int(result["prediction"])}
        execute("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)", (
            answer["request_id"], datetime.now(timezone.utc).isoformat(timespec="milliseconds"), now["experiment"],
            str(body["user_id"]), variant, answer["model_version"], share_b,
            json.dumps(row.iloc[0].to_dict(), ensure_ascii=False), answer["proba"], answer["prediction"], latency))
        return jsonify(**answer, decision="reject" if answer["prediction"] else "approve")

    @app.post("/feedback")
    def feedback():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "request_id" not in body or body.get("label") not in (0, 1):
            return error("нужны request_id и label (0 или 1)")
        found = execute("UPDATE requests SET label = ? WHERE request_id = ?",
                        (int(body["label"]), str(body["request_id"])))
        return jsonify(status="ok") if found else error("запрос не найден", 404)

    @app.get("/config")
    def get_config():
        return jsonify(share_b=state["share_b"])

    @app.post("/config")
    def set_config():
        share = (request.get_json(silent=True) or {}).get("share_b")
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 1:
            return error("share_b должна быть числом от 0 до 1")
        with lock:
            state["share_b"] = float(share)
        return jsonify(share_b=state["share_b"])

    @app.post("/reload")
    def reload():
        load_models()
        return health()

    @app.get("/stats")
    def stats():
        conn = sqlite3.connect(cfg.AB_DB)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT variant, model_version, share_b, COUNT(*) AS requests, COUNT(label) AS labels,
            AVG(prediction) AS reject_share, AVG(latency_ms) AS latency_ms
            FROM requests WHERE experiment = ? GROUP BY share_b, variant, model_version""",
                            (state["experiment"],)).fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/health")
    def health():
        return jsonify(status="ok", experiment=state["experiment"], versions=state["versions"],
                       share_b=state["share_b"])

    return app


if __name__ == "__main__":
    from waitress import serve

    print(f"Роутер: http://localhost:{cfg.ROUTER_PORT}/health", flush=True)
    serve(create_app(), host="127.0.0.1", port=cfg.ROUTER_PORT, threads=8)
