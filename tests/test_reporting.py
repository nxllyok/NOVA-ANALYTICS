import unittest
import tempfile
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.reporting import export_excel_report
from src.data_loader import load_csv
from src.data_analysis import calculate_descriptive_statistics


class TestReporting(unittest.TestCase):

    def test_excel_report(self):
        data = load_csv("data/sales_data.csv")
        statistics = calculate_descriptive_statistics(data)

        metrics = {
            "MAE": 125.5,
            "RMSE": 180.2,
            "R2": 0.85,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "report.xlsx"

            result = export_excel_report(
                data=data,
                statistics=statistics,
                metrics=metrics,
                output_path=str(output),
            )

            self.assertTrue(result.exists())

            workbook = load_workbook(result)

            self.assertIn("Данные", workbook.sheetnames)
            self.assertIn("Статистика", workbook.sheetnames)
            self.assertIn("Метрики моделей", workbook.sheetnames)

            self.assertEqual(
                workbook["Данные"].max_row,
                21,
            )

            self.assertEqual(
                workbook["Метрики моделей"].max_row,
                4,
            )

    def test_empty_metrics(self):
        data = pd.DataFrame({"value": [1, 2, 3]})
        statistics = pd.DataFrame({"Среднее": [2]})

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "empty_metrics.xlsx"

            result = export_excel_report(
                data=data,
                statistics=statistics,
                output_path=str(output),
            )

            self.assertTrue(result.exists())


class TestPDFReporting(unittest.TestCase):

    def test_pdf_report(self):
        from src.reporting import export_pdf_report

        data = load_csv("data/sales_data.csv")
        statistics = calculate_descriptive_statistics(data)

        metrics = {
            "MAE": 125.5,
            "RMSE": 180.2,
            "R2": 0.85,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "report.pdf"

            result = export_pdf_report(
                data=data,
                statistics=statistics,
                metrics=metrics,
                output_path=str(output),
            )

            self.assertTrue(result.exists())
            self.assertGreater(result.stat().st_size, 1000)

            with open(result, "rb") as file:
                header = file.read(5)

            self.assertEqual(header, b"%PDF-")

    def test_pdf_with_empty_metrics(self):
        from src.reporting import export_pdf_report

        data = pd.DataFrame({"value": [10, 20, 30]})
        statistics = pd.DataFrame({"Среднее": [20]})

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "simple_report.pdf"

            result = export_pdf_report(
                data=data,
                statistics=statistics,
                output_path=str(output),
            )

            self.assertTrue(result.exists())


if __name__ == "__main__":
    unittest.main()
