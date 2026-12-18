import pandas as pd
import pytest

from src.data_processing import handle_outliers, clean_data


@pytest.fixture
def sample_data():
    return pd.DataFrame({"sales": [10, 11, 12, 13, 14, 15, 1000]})


def test_outliers_none(sample_data):
    result = handle_outliers(sample_data, strategy="none")

    assert len(result) == 7
    assert result["sales"].iloc[-1] == 1000


def test_outliers_remove(sample_data):
    result = handle_outliers(sample_data, strategy="remove")

    assert len(result) == 6
    assert 1000 not in result["sales"].values


def test_outliers_clip(sample_data):
    result = handle_outliers(sample_data, strategy="clip")

    assert result["sales"].max() == 19


def test_zscore_detection():
    data = pd.DataFrame({"sales": [10, 11, 12, 13, 14, 15, 1000]})

    result = handle_outliers(
        data,
        method="zscore",
        strategy="remove",
        threshold=2,
    )

    assert len(result) < len(data)


def test_invalid_method(sample_data):
    with pytest.raises(ValueError):
        handle_outliers(sample_data, method="invalid")


def test_invalid_strategy(sample_data):
    with pytest.raises(ValueError):
        handle_outliers(sample_data, strategy="invalid")


def test_clean_data_outlier_integration(sample_data):
    result = clean_data(
        sample_data,
        outlier_strategy="remove",
    )

    assert len(result) == 6
