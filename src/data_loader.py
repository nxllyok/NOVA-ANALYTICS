"""Модуль загрузки данных для NOVA ANALYTICS."""

from pathlib import Path
import logging

import pandas as pd
import requests
from sqlalchemy import create_engine, text
import os
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Загружает данные из CSV-файла."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    data = pd.read_csv(path)
    logger.info("CSV-файл успешно загружен: %s", path)

    return data


def load_excel(file_path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Загружает данные из Excel-файла."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    data = pd.read_excel(path, sheet_name=sheet_name)
    logger.info("Excel-файл успешно загружен: %s", path)

    return data


def load_from_postgresql(
    connection_url: str | None = None,
    query: str = "SELECT * FROM sales",
) -> pd.DataFrame:
    """Загружает данные из PostgreSQL с помощью SELECT-запроса."""

    load_dotenv()

    if not connection_url:
        connection_url = os.getenv("DATABASE_URL")

    if not connection_url:
        raise ValueError("Не задан DATABASE_URL в файле .env.")

    normalized_query = query.strip().lower()

    if not (
        normalized_query.startswith("select") or normalized_query.startswith("with")
    ):
        raise ValueError("Разрешены только запросы SELECT и WITH.")

    engine = create_engine(
        connection_url,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )

    try:
        with engine.connect() as connection:
            data = pd.read_sql_query(
                text(query),
                connection,
            )

        logger.info(
            "Из PostgreSQL загружено записей: %s",
            len(data),
        )

        return data

    finally:
        engine.dispose()


def load_from_api(
    api_url: str, params: dict | None = None, timeout: int = 20
) -> pd.DataFrame:
    """Получает табличные данные из REST API."""
    response = requests.get(api_url, params=params, timeout=timeout)
    response.raise_for_status()

    result = response.json()

    if isinstance(result, dict):
        result = result.get("data", result.get("results", result))

    if not isinstance(result, list):
        raise ValueError(
            "API должен возвращать список записей " "или объект с полем data/results."
        )

    data = pd.DataFrame(result)
    logger.info("Из REST API получено записей: %s", len(data))

    return data
