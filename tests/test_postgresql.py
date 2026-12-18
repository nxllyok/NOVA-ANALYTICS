import os
import unittest

import pandas as pd
from dotenv import load_dotenv

from src.data_loader import load_from_postgresql


class TestPostgreSQL(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        load_dotenv()
        cls.database_url = os.getenv("DATABASE_URL")

    def test_database_connection_and_join(self):
        if not self.database_url:
            self.skipTest("DATABASE_URL не настроен")

        query = """
            SELECT
                s.city,
                p.category,
                COUNT(s.sale_id) AS total_transactions,
                SUM(s.quantity * s.unit_price) AS total_revenue
            FROM sales AS s
            INNER JOIN products AS p
                ON s.product_id = p.product_id
            GROUP BY s.city, p.category
        """

        result = load_from_postgresql(
            connection_url=self.database_url,
            query=query,
        )

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 6)
        self.assertAlmostEqual(
            result["total_revenue"].sum(),
            62310.0,
        )

    def test_write_query_is_rejected(self):
        with self.assertRaises(ValueError):
            load_from_postgresql(
                connection_url=self.database_url,
                query="DELETE FROM sales",
            )


if __name__ == "__main__":
    unittest.main()
