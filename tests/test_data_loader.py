import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from src.data_loader import load_csv, load_excel, load_from_api


class TestDataLoader(unittest.TestCase):

    def test_load_csv(self):
        data = load_csv("data/sales_data.csv")

        self.assertEqual(len(data), 20)
        self.assertIn("city", data.columns)
        self.assertIn("quantity", data.columns)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_csv("data/nonexistent.csv")

    def test_load_excel(self):
        sample = pd.DataFrame(
            {
                "city": ["Paris", "Berlin"],
                "quantity": [5, 10],
            }
        )

        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "sample.xlsx"
            sample.to_excel(file_path, index=False)

            result = load_excel(file_path)

        self.assertEqual(len(result), 2)
        self.assertIn("city", result.columns)

    @patch("src.data_loader.requests.get")
    def test_load_api_success(self, mock_get):
        mock_response = Mock()
        mock_response.json.return_value = {
            "data": [
                {"city": "Paris", "sales": 100},
                {"city": "Berlin", "sales": 200},
            ]
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = load_from_api("https://example.com/api")

        self.assertEqual(len(result), 2)
        self.assertIn("city", result.columns)
        mock_get.assert_called_once()

    @patch("src.data_loader.requests.get")
    def test_load_api_http_error(self, mock_get):
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = Exception("HTTP error")
        mock_get.return_value = mock_response

        with self.assertRaises(Exception):
            load_from_api("https://example.com/api")

    @patch("src.data_loader.requests.get")
    def test_load_api_invalid_format(self, mock_get):
        mock_response = Mock()
        mock_response.json.return_value = "invalid response"
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        with self.assertRaises(ValueError):
            load_from_api("https://example.com/api")


if __name__ == "__main__":
    unittest.main()
