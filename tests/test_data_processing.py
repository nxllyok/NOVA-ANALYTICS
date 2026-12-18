import unittest

import numpy as np
import pandas as pd

from src.data_processing import (
    validate_data,
    remove_duplicates,
    handle_missing_values,
    detect_outliers_iqr,
    detect_outliers_zscore,
    clean_data,
    encode_categories,
    scale_numeric_data,
    calculate_statistics,
)


class TestDataProcessing(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame(
            {
                "quantity": [2, 4, 6, 8, 10, 12, 14, 16, 18, 100],
                "city": [
                    "Paris",
                    "Berlin",
                    "Paris",
                    "Madrid",
                    "Berlin",
                    "Paris",
                    "Madrid",
                    "Berlin",
                    "Paris",
                    "Madrid",
                ],
            }
        )

    def test_validation(self):
        result = validate_data(self.data)

        self.assertEqual(result["количество_строк"], 10)
        self.assertEqual(result["количество_столбцов"], 2)
        self.assertEqual(result["дубликаты"], 0)

    def test_validation_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            validate_data(pd.DataFrame())

    def test_validation_rejects_wrong_type(self):
        with self.assertRaises(TypeError):
            validate_data([1, 2, 3])

    def test_validation_detects_missing_values(self):
        data = pd.DataFrame({"value": [1, None, 3]})
        result = validate_data(data)

        self.assertEqual(result["пропуски"]["value"], 1)

    def test_duplicate_removal(self):
        duplicated = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True,
        )

        result = remove_duplicates(duplicated)

        self.assertEqual(len(result), 10)

    def test_missing_values_mean(self):
        data = pd.DataFrame({"value": [1.0, None, 3.0]})
        result = handle_missing_values(data, "mean")

        self.assertAlmostEqual(result["value"].iloc[1], 2.0)

    def test_missing_values_median(self):
        data = pd.DataFrame({"value": [1.0, None, 9.0]})
        result = handle_missing_values(data, "median")

        self.assertAlmostEqual(result["value"].iloc[1], 5.0)

    def test_missing_values_drop(self):
        data = pd.DataFrame({"value": [1.0, None, 3.0]})
        result = handle_missing_values(data, "drop")

        self.assertEqual(len(result), 2)
        self.assertFalse(result.isnull().any().any())

    def test_missing_categorical_values(self):
        data = pd.DataFrame({"city": ["Paris", None, "Paris", "Berlin"]})

        result = handle_missing_values(data, "median")

        self.assertFalse(result["city"].isnull().any())
        self.assertEqual(result["city"].iloc[1], "Paris")

    def test_invalid_missing_strategy(self):
        with self.assertRaises(ValueError):
            handle_missing_values(self.data, "unknown")

    def test_iqr_detection(self):
        result = detect_outliers_iqr(
            self.data,
            ["quantity"],
        )

        self.assertTrue(result.iloc[-1])

    def test_iqr_rejects_missing_column(self):
        with self.assertRaises(ValueError):
            detect_outliers_iqr(
                self.data,
                ["unknown"],
            )

    def test_zscore_detection(self):
        data = pd.DataFrame({"quantity": [10] * 20 + [1000]})

        result = detect_outliers_zscore(
            data,
            columns=["quantity"],
        )

        self.assertTrue(result.iloc[-1])

    def test_zscore_rejects_invalid_threshold(self):
        with self.assertRaises(ValueError):
            detect_outliers_zscore(
                self.data,
                threshold=0,
            )

    def test_clean_data(self):
        data = pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-02"],
                "quantity": [5, 10],
            }
        )

        result = clean_data(data)

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["date"]))

    def test_onehot_encoding(self):
        result = encode_categories(
            self.data,
            method="onehot",
        )

        self.assertIn("city_Paris", result.columns)
        self.assertIn("city_Berlin", result.columns)

    def test_label_encoding(self):
        result = encode_categories(
            self.data,
            method="label",
        )

        self.assertTrue(pd.api.types.is_numeric_dtype(result["city"]))

    def test_invalid_encoding_method(self):
        with self.assertRaises(ValueError):
            encode_categories(
                self.data,
                method="unknown",
            )

    def test_numeric_scaling(self):
        result = scale_numeric_data(
            self.data,
            columns=["quantity"],
        )

        self.assertAlmostEqual(
            result["quantity"].mean(),
            0.0,
            places=7,
        )

        self.assertAlmostEqual(
            result["quantity"].std(ddof=0),
            1.0,
            places=7,
        )

    def test_statistics(self):
        result = calculate_statistics(self.data)

        self.assertIn("Среднее", result.columns)
        self.assertIn("Медиана", result.columns)
        self.assertIn("Стандартное отклонение", result.columns)

    def test_scaling_rejects_missing_column(self):
        with self.assertRaises(ValueError):
            scale_numeric_data(
                self.data,
                columns=["unknown"],
            )


if __name__ == "__main__":
    unittest.main()
