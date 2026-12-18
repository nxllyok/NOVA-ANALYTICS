import json
from io import BytesIO

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.database import save_analysis_results, save_model


def test_save_analysis_results():
    results = pd.DataFrame(
        {
            "metric_name": ["revenue", "average_quantity"],
            "metric_value": [62310.0, 10.7],
            "description": [
                "Общая выручка",
                "Среднее количество проданных товаров",
            ],
        }
    )

    saved_count = save_analysis_results(results)

    assert saved_count == 2


def test_empty_results():
    results = pd.DataFrame(columns=["metric_name", "metric_value", "description"])

    assert save_analysis_results(results) == 0


def test_invalid_columns():
    results = pd.DataFrame({"wrong_column": [1, 2]})

    with pytest.raises(ValueError):
        save_analysis_results(results)


def test_save_regression_model():
    model = LinearRegression()
    model.fit([[1], [2], [3]], [2, 4, 6])

    model_id = save_model(
        model=model,
        model_name="Test Regression",
        model_type="regression",
        metrics={"MAE": 0.1, "RMSE": 0.2},
    )

    assert isinstance(model_id, int)
    assert model_id > 0


def test_save_classification_model():
    model = LogisticRegression()
    model.fit([[1], [2], [3], [4]], [0, 0, 1, 1])

    model_id = save_model(
        model=model,
        model_name="Test Classification",
        model_type="classification",
        metrics={"Accuracy": 0.9, "F1-score": 0.85},
    )

    assert isinstance(model_id, int)
    assert model_id > 0


def test_save_model_rejects_none():
    with pytest.raises(ValueError):
        save_model(
            model=None,
            model_name="Invalid Model",
            model_type="regression",
        )


def test_save_model_rejects_empty_name():
    model = LinearRegression()

    with pytest.raises(ValueError):
        save_model(
            model=model,
            model_name=" ",
            model_type="regression",
        )


def test_model_serialization_preserves_metrics():
    metrics = {"MAE": 12.5, "RMSE": 15.2}
    serialized = json.dumps(metrics, ensure_ascii=False)

    assert json.loads(serialized) == metrics

    model = LinearRegression()
    model.fit([[1], [2], [3]], [2, 4, 6])

    buffer = BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)

    restored_model = joblib.load(buffer)

    assert restored_model.predict([[4]])[0] == pytest.approx(8.0)
