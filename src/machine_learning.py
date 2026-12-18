"""Модуль машинного обучения NOVA ANALYTICS."""

import logging

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = {
    "date",
    "city",
    "product",
    "category",
    "quantity",
    "unit_price",
    "advertising_cost",
}


def validate_training_parameters(
    test_size: float,
    random_state: int,
) -> None:
    """Проверяет параметры обучения моделей."""

    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, (int, float))
        or not np.isfinite(test_size)
        or not 0 < test_size < 1
    ):
        raise ValueError("test_size должен быть числом между 0 и 1.")

    if isinstance(random_state, bool) or not isinstance(
        random_state, (int, np.integer)
    ):
        raise ValueError("random_state должен быть целым числом.")


def prepare_sales_data(data: pd.DataFrame) -> pd.DataFrame:
    """Подготавливает данные о продажах для машинного обучения."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Ожидается объект pandas DataFrame.")

    if data.empty:
        raise ValueError("Передан пустой набор данных.")

    missing = REQUIRED_COLUMNS - set(data.columns)

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    prepared = data.copy()

    prepared["date"] = pd.to_datetime(
        prepared["date"],
        errors="coerce",
    )

    numeric_columns = [
        "quantity",
        "unit_price",
        "advertising_cost",
    ]

    for column in numeric_columns:
        prepared[column] = pd.to_numeric(
            prepared[column],
            errors="coerce",
        )

    prepared[numeric_columns] = prepared[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    prepared = prepared.dropna(
        subset=[
            "date",
            "city",
            "category",
            "quantity",
            "unit_price",
        ]
    )

    prepared = prepared[
        prepared["city"].astype(str).str.strip().ne("")
        & prepared["category"].astype(str).str.strip().ne("")
    ]

    prepared = prepared[prepared["quantity"].ge(0) & prepared["unit_price"].ge(0)]

    if prepared.empty:
        raise ValueError("Нет корректных записей для обучения.")

    prepared["month"] = prepared["date"].dt.month
    prepared["revenue"] = prepared["quantity"] * prepared["unit_price"]

    prepared = prepared.replace([np.inf, -np.inf], np.nan)
    prepared = prepared.dropna(subset=["revenue"])

    if prepared.empty:
        raise ValueError("Не удалось рассчитать целевую переменную.")

    logger.info(
        "Данные подготовлены для ML. Записей: %s",
        len(prepared),
    )

    return prepared


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Создаёт конвейер обработки числовых и категориальных признаков."""

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        transformers.append(("categorical", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("Не заданы признаки для обработки.")

    return ColumnTransformer(transformers)


def train_regression_model(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Обучает модель регрессии для прогнозирования выручки."""

    validate_training_parameters(test_size, random_state)
    prepared = prepare_sales_data(data)

    numeric_features = [
        "quantity",
        "advertising_cost",
        "month",
    ]

    categorical_features = ["city"]

    features = numeric_features + categorical_features
    target = "revenue"

    if len(prepared) < 8:
        raise ValueError("Для обучения регрессии необходимо не менее 8 записей.")

    if prepared[target].nunique() < 2:
        raise ValueError(
            "Для регрессии необходимо минимум два различных значения цели."
        )

    X = prepared[features]
    y = prepared[target]

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )
    except ValueError as error:
        raise ValueError(
            f"Не удалось разделить данные для регрессии: {error}"
        ) from error

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    try:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Ошибка обучения регрессионной модели: {error}") from error

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }

    logger.info(
        "Регрессионная модель обучена. Метрики: %s",
        metrics,
    )

    return {
        "model": model,
        "metrics": metrics,
        "y_test": y_test,
        "predictions": predictions,
    }


def train_classification_model(
    data: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Обучает модель классификации категорий товаров."""

    validate_training_parameters(test_size, random_state)
    prepared = prepare_sales_data(data)

    numeric_features = [
        "quantity",
        "advertising_cost",
        "month",
    ]

    categorical_features = ["city"]

    features = numeric_features + categorical_features
    target = "category"

    if len(prepared) < 10:
        raise ValueError("Для классификации необходимо не менее 10 записей.")

    if prepared[target].nunique() != 2:
        raise ValueError("Демонстрационная классификация рассчитана на два класса.")

    class_counts = prepared[target].value_counts()

    if class_counts.min() < 2:
        raise ValueError("Для каждого класса необходимо минимум 2 записи.")

    test_count = int(np.ceil(len(prepared) * test_size))
    train_count = len(prepared) - test_count
    number_of_classes = prepared[target].nunique()

    if test_count < number_of_classes:
        raise ValueError("Тестовая выборка должна содержать записи каждого класса.")

    if train_count < number_of_classes:
        raise ValueError("Обучающая выборка должна содержать записи каждого класса.")

    X = prepared[features]
    y = prepared[target]

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    except ValueError as error:
        raise ValueError(
            f"Не удалось разделить данные для классификации: {error}"
        ) from error

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    try:
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Ошибка обучения классификационной модели: {error}"
        ) from error

    positive_class = model.classes_[1]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    metrics = {
        "Accuracy": float(accuracy_score(y_test, predictions)),
        "Precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=positive_class,
                zero_division=0,
            )
        ),
        "Recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label=positive_class,
                zero_division=0,
            )
        ),
        "F1-score": float(
            f1_score(
                y_test,
                predictions,
                pos_label=positive_class,
                zero_division=0,
            )
        ),
        "ROC-AUC": float(
            roc_auc_score(
                y_test,
                probabilities,
            )
        ),
    }

    logger.info(
        "Модель классификации обучена. Метрики: %s",
        metrics,
    )

    return {
        "model": model,
        "metrics": metrics,
        "y_test": y_test,
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": matrix,
        "class_labels": model.classes_.tolist(),
    }
