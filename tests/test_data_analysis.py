import unittest
import pandas as pd

from src.data_analysis import (
    calculate_descriptive_statistics,
    calculate_monthly_trend,
    decompose_time_series,
    detect_statistical_anomalies,
)


class TestDataAnalysis(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame(
            {
                "date": pd.date_range(start="2024-01-01", periods=24, freq="MS"),
                "revenue": [
                    100,
                    110,
                    120,
                    130,
                    140,
                    150,
                    160,
                    170,
                    180,
                    190,
                    200,
                    210,
                    120,
                    130,
                    140,
                    150,
                    160,
                    170,
                    180,
                    190,
                    200,
                    210,
                    220,
                    230,
                ],
                "quantity": [
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    21,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    19,
                    20,
                    21,
                    22,
                    23,
                ],
            }
        )

    def test_descriptive_statistics(self):
        result = calculate_descriptive_statistics(self.data)

        self.assertIn("Среднее", result.columns)
        self.assertIn("Мода", result.columns)

    def test_monthly_trend(self):
        result = calculate_monthly_trend(self.data)

        self.assertEqual(len(result), 24)
        self.assertIn("Изменение, %", result.columns)

    def test_time_series_decomposition(self):
        result = decompose_time_series(self.data)

        self.assertIn("Тренд", result.columns)
        self.assertIn("Сезонность", result.columns)
        self.assertIn("Остаток", result.columns)

    def test_anomaly_detection(self):
        data = self.data.copy()
        data.loc[23, "revenue"] = 10000

        result = detect_statistical_anomalies(data, column="revenue")

        self.assertFalse(result.empty)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            calculate_monthly_trend(self.data, value_column="unknown")


if __name__ == "__main__":
    unittest.main()
