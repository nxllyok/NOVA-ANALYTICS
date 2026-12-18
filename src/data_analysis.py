"""Аналитический модуль NOVA ANALYTICS."""

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

logger = logging.getLogger(__name__)


def calculate_descriptive_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Рассчитывает основные статистические показатели."""

    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Передан пустой или некорректный набор данных.")

    numeric = data.select_dtypes(include=np.number)

    if numeric.empty:
        raise ValueError("В данных отсутствуют числовые столбцы.")

    result = pd.DataFrame(
        {
            "Среднее": numeric.mean(),
            "Медиана": numeric.median(),
            "Мода": numeric.mode().iloc[0],
            "Стандартное отклонение": numeric.std(),
            "Минимум": numeric.min(),
            "Максимум": numeric.max(),
        }
    )

    logger.info("Описательная статистика рассчитана.")
    return result


def calculate_monthly_trend(
    data: pd.DataFrame,
    date_column: str = "date",
    value_column: str = "revenue",
) -> pd.DataFrame:
    """Рассчитывает месячную динамику показателя."""

    required = {date_column, value_column}

    if not required.issubset(data.columns):
        raise ValueError(
            f"Не найдены необходимые столбцы: {required - set(data.columns)}"
        )

    prepared = data[[date_column, value_column]].copy()
    prepared[date_column] = pd.to_datetime(prepared[date_column], errors="coerce")
    prepared[value_column] = pd.to_numeric(prepared[value_column], errors="coerce")
    prepared = prepared.replace([np.inf, -np.inf], np.nan).dropna()

    if prepared.empty:
        raise ValueError("Нет корректных данных для анализа тренда.")

    monthly = (
        prepared.set_index(date_column)[value_column]
        .resample("ME")
        .sum()
        .to_frame("Выручка")
    )

    monthly["Изменение"] = monthly["Выручка"].diff()
    monthly["Изменение, %"] = monthly["Выручка"].pct_change() * 100

    logger.info("Месячный тренд рассчитан.")
    return monthly


def decompose_time_series(
    data: pd.DataFrame,
    date_column: str = "date",
    value_column: str = "revenue",
    period: int = 12,
) -> pd.DataFrame:
    """Разделяет временной ряд на тренд, сезонность и остаток."""

    if period < 2:
        raise ValueError("Период должен быть не меньше 2.")

    required = {date_column, value_column}

    if not required.issubset(data.columns):
        raise ValueError(
            f"Не найдены необходимые столбцы: {required - set(data.columns)}"
        )

    prepared = data[[date_column, value_column]].copy()
    prepared[date_column] = pd.to_datetime(prepared[date_column], errors="coerce")
    prepared[value_column] = pd.to_numeric(prepared[value_column], errors="coerce")
    prepared = prepared.replace([np.inf, -np.inf], np.nan).dropna()

    if prepared.empty:
        raise ValueError("Нет корректных данных для сезонного разложения.")

    monthly = (
        prepared.set_index(date_column)[value_column]
        .resample("MS")
        .sum()
        .asfreq("MS", fill_value=0)
    )

    if len(monthly) < period * 2:
        raise ValueError(
            f"Для сезонного разложения нужно не менее "
            f"{period * 2} наблюдений. Получено: {len(monthly)}."
        )

    if monthly.nunique() < 2:
        raise ValueError("Временной ряд не содержит достаточной вариативности.")

    decomposition = seasonal_decompose(
        monthly,
        model="additive",
        period=period,
        extrapolate_trend="period",
    )

    result = pd.DataFrame(
        {
            "Фактические значения": monthly,
            "Тренд": decomposition.trend,
            "Сезонность": decomposition.seasonal,
            "Остаток": decomposition.resid,
        }
    )

    logger.info("Сезонное разложение временного ряда выполнено.")
    return result


def detect_statistical_anomalies(
    data: pd.DataFrame,
    column: str,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Находит статистические аномалии с помощью Z-score."""

    if column not in data.columns:
        raise ValueError(f"Столбец '{column}' не найден.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Порог Z-score должен быть положительным числом.")

    values = pd.to_numeric(data[column], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)

    standard_deviation = values.std()

    if pd.isna(standard_deviation) or standard_deviation == 0:
        result = data.iloc[0:0].copy()
    else:
        z_score = (values - values.mean()) / standard_deviation
        result = data.loc[z_score.abs() > threshold].copy()

    logger.info("Обнаружено аномалий: %s", len(result))
    return result
