"""Модуль сохранения результатов аналитики в PostgreSQL."""

import logging
import os

import pandas as pd
import json
import joblib
from io import BytesIO
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)


def save_analysis_results(
    results: pd.DataFrame,
    connection_url: str | None = None,
) -> int:
    """
    Сохраняет результаты аналитики в PostgreSQL.

    DataFrame должен содержать столбцы:
    metric_name, metric_value, description.

    Возвращает количество сохранённых записей.
    """
    required_columns = {
        "metric_name",
        "metric_value",
        "description",
    }

    if not isinstance(results, pd.DataFrame):
        raise TypeError("results должен быть pandas DataFrame.")

    if not required_columns.issubset(results.columns):
        raise ValueError(f"Необходимые столбцы: {sorted(required_columns)}")

    if results.empty:
        logger.info("Нет результатов для сохранения.")
        return 0

    load_dotenv()

    if not connection_url:
        connection_url = os.getenv("DATABASE_URL")

    if not connection_url:
        raise ValueError("Не задан DATABASE_URL в файле .env.")

    records = results[list(required_columns)].copy()
    records["metric_name"] = records["metric_name"].astype(str)
    records["metric_value"] = pd.to_numeric(
        records["metric_value"],
        errors="raise",
    )
    records["description"] = records["description"].fillna("").astype(str)

    if (
        not records["metric_value"]
        .map(lambda value: pd.notna(value) and abs(value) != float("inf"))
        .all()
    ):
        raise ValueError("Значения метрик должны быть конечными числами.")

    engine = create_engine(connection_url)

    try:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT INTO analysis_results
                    (metric_name, metric_value, description)
                    VALUES
                    (:metric_name, :metric_value, :description)
                """),
                records.to_dict(orient="records"),
            )

        saved_count = len(records)
        logger.info(
            "В PostgreSQL сохранено результатов: %s",
            saved_count,
        )
        return saved_count

    finally:
        engine.dispose()


def save_model(
    model,
    model_name: str,
    model_type: str,
    metrics: dict | None = None,
    connection_url: str | None = None,
) -> int:
    """Сохраняет обученную ML-модель в PostgreSQL."""

    if model is None:
        raise ValueError("Модель не может быть пустой.")

    if not model_name.strip() or not model_type.strip():
        raise ValueError("Название и тип модели обязательны.")

    load_dotenv()

    if not connection_url:
        connection_url = os.getenv("DATABASE_URL")

    if not connection_url:
        raise ValueError("Не задан DATABASE_URL в файле .env.")

    buffer = BytesIO()
    joblib.dump(model, buffer)
    model_artifact = buffer.getvalue()

    metrics_json = json.dumps(
        metrics or {},
        ensure_ascii=False,
        allow_nan=False,
    )

    engine = create_engine(connection_url)

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    INSERT INTO model_registry
                    (model_name, model_type, model_artifact, metrics)
                    VALUES
                    (:model_name, :model_type, :model_artifact,
                     CAST(:metrics AS JSONB))
                    RETURNING model_id
                """),
                {
                    "model_name": model_name,
                    "model_type": model_type,
                    "model_artifact": model_artifact,
                    "metrics": metrics_json,
                },
            )

            model_id = result.scalar_one()

        logger.info(
            "ML-модель сохранена в PostgreSQL. ID: %s",
            model_id,
        )

        return model_id

    finally:
        engine.dispose()
