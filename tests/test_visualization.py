import unittest
from pathlib import Path
import tempfile

from src.data_loader import load_csv
from src.visualization import (
    save_revenue_trend,
    save_category_chart,
    save_prediction_chart,
    create_interactive_revenue_chart,
)


class TestVisualization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_csv("data/sales_data.csv")

    def test_revenue_trend(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trend.png"

            result = save_revenue_trend(self.data, str(path))

            self.assertTrue(result.exists())

    def test_category_chart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "category.png"

            result = save_category_chart(self.data, str(path))

            self.assertTrue(result.exists())

    def test_prediction_chart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "predictions.png"

            result = save_prediction_chart([100, 200, 300], [110, 190, 310], str(path))

            self.assertTrue(result.exists())

    def test_interactive_chart(self):
        result = create_interactive_revenue_chart(self.data)

        self.assertIsNotNone(result)
        self.assertEqual(len(result.data), 1)
        self.assertEqual(result.data[0].type, "scatter")
        self.assertEqual(result.data[0].mode, "lines+markers")


if __name__ == "__main__":
    unittest.main()
