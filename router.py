"""Flask-роутер для A/B-теста: делит заявки между champion (A) и challenger (B).

Запуск: python router.py

POST /predict   {"application_id": "...", "features": {...}} -> решение модели
POST /feedback  {"application_id": "...", "label": 0 или 1}  -> чем закончился кредит
GET  /stats     сколько заявок и меток у каждой модели
GET  /health    какие версии загружены
"""
import hashlib
import sqlite3
import time

import mlflow
import pandas as pd
from flask import Flask, jsonify, request
from mlflow import MlflowClient

import config as cfg

ALIASES = {"A": "champion", "B": "challenger"}


def choose_variant(application_id, has_challenger=True):
    """Одна и та же заявка всегда попадает к одной и той же модели."""
    if not has_challenger:
        return "A"
    digest = hashlib.md5(f"{cfg.AB_SALT}:{application_id}".encode()).hexdigest()
    return "B" if int(digest, 16) % 10_000 < cfg.CHALLENGER_SHARE * 10_000 else "A"


def db():
    conn = sqlite3.connect(cfg.AB_LOG, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def execute(sql, args=()):
    conn = db()
    try:
        with conn:
            return conn.execute(sql, args).rowcount
    finally:
        conn.close()


def create_app():
    mlflow.set_tracking_uri(cfg.TRACKING_URI)
    client = MlflowClient()
    aliases = client.get_registered_model(cfg.MODEL_NAME).aliases
    # Вне A/B-теста challenger нет, тогда все заявки получает champion
    versions = {v: str(aliases[a]) for v, a in ALIASES.items() if a in aliases}
    experiment = "-vs-".join(f"v{n}" for n in versions.values())
    models = {v: mlflow.pyfunc.load_model(f"models:/{cfg.MODEL_NAME}/{n}") for v, n in versions.items()}
    schema = models["A"].metadata.get_input_schema()
    columns = {c.name: c.type.to_pandas() for c in schema.inputs}

    execute("""CREATE TABLE IF NOT EXISTS requests (
        experiment TEXT, application_id TEXT, variant TEXT, version TEXT,
        proba REAL, prediction INTEGER, latency_ms REAL, label INTEGER,
        PRIMARY KEY (experiment, application_id))""")

    app = Flask(__name__)

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "application_id" not in body or not isinstance(body.get("features"), dict):
            return jsonify(error="нужны поля application_id и features"), 400
        missing = [c for c in columns if c not in body["features"]]
        if missing:
            return jsonify(error=f"не хватает признаков: {missing}"), 400
        try:
            row = pd.DataFrame([body["features"]])[list(columns)].astype(columns)
        except (ValueError, TypeError) as e:
            return jsonify(error=f"неверный тип признака: {e}"), 400

        application_id = str(body["application_id"])
        variant = choose_variant(application_id, "B" in versions)
        started = time.perf_counter()
        result = models[variant].predict(row).iloc[0]
        latency = (time.perf_counter() - started) * 1000
        proba, prediction = float(result["proba"]), int(result["prediction"])

        # Повторный запрос по той же заявке не создаёт вторую запись
        execute("INSERT OR IGNORE INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (experiment, application_id, variant, versions[variant], proba, prediction, latency))
        return jsonify(application_id=application_id, variant=variant, version=versions[variant], proba=proba,
                       prediction=prediction, decision="reject" if prediction else "approve")

    @app.post("/feedback")
    def feedback():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "application_id" not in body or body.get("label") not in (0, 1):
            return jsonify(error="нужны application_id и label (0 или 1)"), 400
        updated = execute("UPDATE requests SET label = ? WHERE experiment = ? AND application_id = ?",
                          (int(body["label"]), experiment, str(body["application_id"])))
        return (jsonify(status="ok"), 200) if updated else (jsonify(error="заявка не найдена"), 404)

    @app.get("/stats")
    def stats():
        conn = db()
        rows = conn.execute("""SELECT variant, version, COUNT(*) AS requests, COUNT(label) AS labels,
            AVG(prediction) AS reject_share, AVG(latency_ms) AS latency_ms
            FROM requests WHERE experiment = ? GROUP BY variant, version""", (experiment,)).fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    @app.get("/health")
    def health():
        return jsonify(status="ok", experiment=experiment, versions=versions)

    return app


if __name__ == "__main__":
    from waitress import serve

    print(f"Роутер: http://localhost:{cfg.ROUTER_PORT}/health", flush=True)
    serve(create_app(), host="127.0.0.1", port=cfg.ROUTER_PORT, threads=8)
