"""NOVA ANALYTICS data processing module."""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


def validate_data(data: pd.DataFrame) -> dict:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    result = {
        "количество_строк": len(data),
        "количество_столбцов": len(data.columns),
        "пропуски": data.isnull().sum().to_dict(),
        "дубликаты": int(data.duplicated().sum()),
        "типы_данных": data.dtypes.astype(str).to_dict(),
        "пустые_столбцы": data.columns[data.isnull().all()].tolist(),
        "уникальные_значения": data.nunique(dropna=True).to_dict(),
    }

    logger.info("Validation completed: %s", result)
    return result


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    cleaned = data.drop_duplicates().copy()

    logger.info("Removed duplicates: %s", len(data) - len(cleaned))

    return cleaned


def handle_missing_values(
    data: pd.DataFrame,
    strategy: str = "median",
) -> pd.DataFrame:
    if strategy not in {"mean", "median", "drop"}:
        raise ValueError("Strategy must be mean, median or drop.")

    cleaned = data.copy()

    if strategy == "drop":
        cleaned = cleaned.dropna()
    else:
        numeric_columns = cleaned.select_dtypes(include=np.number).columns

        for column in numeric_columns:
            if cleaned[column].isnull().any():
                if cleaned[column].notna().any():
                    replacement = (
                        cleaned[column].mean()
                        if strategy == "mean"
                        else cleaned[column].median()
                    )
                    cleaned[column] = cleaned[column].fillna(replacement)

        categorical_columns = cleaned.select_dtypes(
            include=["object", "category", "string"]
        ).columns

        for column in categorical_columns:
            if cleaned[column].isnull().any():
                mode = cleaned[column].mode(dropna=True)

                if not mode.empty:
                    cleaned[column] = cleaned[column].fillna(mode.iloc[0])

        datetime_columns = cleaned.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns

        for column in datetime_columns:
            if cleaned[column].isnull().any():
                cleaned = cleaned.dropna(subset=[column])

    logger.info("Missing values handled. Strategy: %s", strategy)

    return cleaned


def detect_outliers_iqr(
    data: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.Series:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame.")

    if columns is None:
        columns = data.select_dtypes(include=np.number).columns.tolist()

    missing_columns = set(columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Columns not found: {sorted(missing_columns)}")

    result = pd.Series(False, index=data.index)

    for column in columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"Column {column} must be numeric.")

        values = data[column].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        result |= ((data[column] < lower) | (data[column] > upper)).fillna(False)

    logger.info("IQR outliers detected: %s", result.sum())

    return result


def detect_outliers_zscore(
    data: pd.DataFrame,
    threshold: float = 3.0,
    columns: list[str] | None = None,
) -> pd.Series:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Z-score threshold must be positive and finite.")

    if columns is None:
        columns = data.select_dtypes(include=np.number).columns.tolist()

    missing_columns = set(columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Columns not found: {sorted(missing_columns)}")

    result = pd.Series(False, index=data.index)

    for column in columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"Column {column} must be numeric.")

        values = data[column]
        std = values.std()

        if pd.isna(std) or std == 0:
            continue

        z_scores = (values - values.mean()) / std

        result |= (z_scores.abs() > threshold).fillna(False)

    logger.info("Z-score outliers detected: %s", result.sum())

    return result


def handle_outliers(
    data: pd.DataFrame,
    method: str = "iqr",
    strategy: str = "none",
    columns: list[str] | None = None,
    threshold: float = 3.0,
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame.")

    if method not in {"iqr", "zscore"}:
        raise ValueError("Method must be iqr or zscore.")

    if strategy not in {"none", "remove", "clip"}:
        raise ValueError("Strategy must be none, remove or clip.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive and finite.")

    if columns is None:
        columns = data.select_dtypes(include=np.number).columns.tolist()
    else:
        columns = list(columns)

    missing_columns = set(columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Columns not found: {sorted(missing_columns)}")

    for column in columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(f"Column {column} must be numeric.")

    if not columns:
        return data.copy()

    if method == "iqr":
        outlier_mask = detect_outliers_iqr(data, columns)
    else:
        outlier_mask = detect_outliers_zscore(
            data,
            threshold=threshold,
            columns=columns,
        )

    outlier_count = int(outlier_mask.sum())

    logger.info(
        "Outliers detected: %s. Method: %s. Strategy: %s.",
        outlier_count,
        method,
        strategy,
    )

    cleaned = data.copy()

    if strategy == "remove":
        cleaned = cleaned.loc[~outlier_mask].copy()

    elif strategy == "clip":
        for column in columns:
            values = cleaned[column].dropna()

            if values.empty:
                continue

            if method == "iqr":
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
            else:
                mean = values.mean()
                std = values.std()

                if pd.isna(std) or std == 0:
                    continue

                lower = mean - threshold * std
                upper = mean + threshold * std

            cleaned[column] = cleaned[column].clip(
                lower=lower,
                upper=upper,
            )

    logger.info(
        "Outlier processing completed. Rows before: %s, after: %s.",
        len(data),
        len(cleaned),
    )

    return cleaned


def clean_data(
    data: pd.DataFrame,
    missing_strategy: str = "median",
    outlier_method: str = "iqr",
    outlier_strategy: str = "none",
    outlier_columns: list[str] | None = None,
    outlier_threshold: float = 3.0,
) -> pd.DataFrame:
    cleaned = remove_duplicates(data)

    cleaned = handle_missing_values(
        cleaned,
        missing_strategy,
    )

    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(
            cleaned["date"],
            errors="coerce",
        )

    cleaned = handle_outliers(
        cleaned,
        method=outlier_method,
        strategy=outlier_strategy,
        columns=outlier_columns,
        threshold=outlier_threshold,
    )

    logger.info("Data cleaning completed.")

    return cleaned


def encode_categories(
    data: pd.DataFrame,
    method: str = "onehot",
) -> pd.DataFrame:
    if method not in {"onehot", "label"}:
        raise ValueError("Method must be onehot or label.")

    cleaned = data.copy()

    if method == "onehot":
        return pd.get_dummies(
            cleaned,
            drop_first=False,
            dtype=int,
        )

    for column in cleaned.select_dtypes(
        include=["object", "category", "string"]
    ).columns:
        encoder = LabelEncoder()
        cleaned[column] = encoder.fit_transform(cleaned[column].astype(str))

    return cleaned


def scale_numeric_data(
    data: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    cleaned = data.copy()

    if columns is None:
        columns = cleaned.select_dtypes(include=np.number).columns.tolist()

    missing_columns = set(columns) - set(cleaned.columns)

    if missing_columns:
        raise ValueError(f"Columns not found: {sorted(missing_columns)}")

    if not columns:
        return cleaned

    for column in columns:
        if not pd.api.types.is_numeric_dtype(cleaned[column]):
            raise TypeError(f"Column {column} must be numeric.")

    if cleaned[columns].isnull().any().any():
        raise ValueError("Handle missing values before scaling.")

    scaler = StandardScaler()
    cleaned[columns] = scaler.fit_transform(cleaned[columns])

    logger.info("Numeric scaling completed.")

    return cleaned


def calculate_statistics(data: pd.DataFrame) -> pd.DataFrame:
    numeric = data.select_dtypes(include=np.number)

    statistics = pd.DataFrame(
        {
            "Среднее": numeric.mean(),
            "Медиана": numeric.median(),
            "Стандартное отклонение": numeric.std(),
            "Минимум": numeric.min(),
            "Максимум": numeric.max(),
        }
    )

    return statistics
