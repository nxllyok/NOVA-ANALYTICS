import unittest
import pandas as pd

from src.data_loader import load_csv
from src.machine_learning import (
    prepare_sales_data,
    train_regression_model,
    train_classification_model,
)


class TestMachineLearning(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_csv("data/sales_data.csv")

    def test_prepare_sales_data(self):
        result = prepare_sales_data(self.data)

        self.assertIn("revenue", result.columns)
        self.assertIn("month", result.columns)
        self.assertEqual(len(result), 20)

    def test_regression_model(self):
        result = train_regression_model(self.data)

        self.assertIn("MAE", result["metrics"])
        self.assertIn("RMSE", result["metrics"])
        self.assertIn("R2", result["metrics"])

        self.assertEqual(len(result["predictions"]), 5)

    def test_classification_model(self):
        result = train_classification_model(self.data)

        self.assertIn("Accuracy", result["metrics"])
        self.assertIn("Precision", result["metrics"])
        self.assertIn("Recall", result["metrics"])
        self.assertIn("F1-score", result["metrics"])
        self.assertIn("ROC-AUC", result["metrics"])

        self.assertEqual(len(result["predictions"]), 5)

    def test_missing_columns(self):
        incomplete = pd.DataFrame(
            {
                "date": ["2026-01-01"],
                "quantity": [5],
            }
        )

        with self.assertRaises(ValueError):
            prepare_sales_data(incomplete)


if __name__ == "__main__":
    unittest.main()
