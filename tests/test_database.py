import os
import unittest
from collections.abc import Callable
from unittest.mock import MagicMock, patch

from database import ProductDatabase
from psycopg2.extensions import connection as PsycopgConnection


class ProductDatabaseTests(unittest.TestCase):
    engine: MagicMock
    rds: MagicMock
    database: ProductDatabase
    creator: Callable[[], PsycopgConnection]

    @patch.dict(
        os.environ,
        {
            "PG_HOST": "db.example",
            "PG_PORT": "5432",
            "PG_DATABASE": "products",
            "PG_SCHEMA": "product_data",
            "RDS_IAM_USER": "processor",
            "MAX_PAGES_PER_RUN": "25",
        },
        clear=False,
    )
    @patch("database.create_engine")
    @patch("database.boto3.client")
    def setUp(self, mock_boto_client: MagicMock, mock_create_engine: MagicMock) -> None:
        self.engine = MagicMock()
        mock_create_engine.return_value = self.engine
        self.rds = mock_boto_client.return_value
        self.database = ProductDatabase()
        self.creator = mock_create_engine.call_args.kwargs["creator"]

    def tearDown(self) -> None:
        self.database.close()

    def test_selects_unprocessed_urls_and_minimized_s3_keys(self) -> None:
        connection = self.engine.connect.return_value.__enter__.return_value
        connection.execute.return_value.mappings.return_value = [
            {"url": "https://shop.example/item", "s3_key": "pages/item.html"}
        ]

        pages = self.database.select_pages_to_process()

        self.assertEqual(pages, [{"url": "https://shop.example/item", "s3_key": "pages/item.html"}])
        query = str(connection.execute.call_args.args[0])
        self.assertIn("minimized_pages", query)
        self.assertIn("NOT EXISTS", query)
        self.assertIn("pc.type = 'product'", query)
        self.assertIn("p.is_active = TRUE", query)
        self.assertIn("p.s3_key NOT IN ('NOT_CRAWLED', 'REDIRECT')", query)
        self.assertIn("p.last_crawled_at >= NOW() - INTERVAL '14 days'", query)
        self.assertEqual(connection.execute.call_args.args[1], {"limit": 25})

    def test_upserts_null_fields_and_updates_inference_timestamp(self) -> None:
        connection = self.engine.begin.return_value.__enter__.return_value

        self.database.upsert_product(
            "https://shop.example/item",
            subcategory="Sofas & Chairs",
            attributes={"color": "blue"},
        )

        query, parameters = connection.execute.call_args.args
        self.assertIn("ON CONFLICT (url) DO UPDATE", str(query))
        self.assertIn("subcategory = EXCLUDED.subcategory", str(query))
        self.assertIn("last_inferred_at = CURRENT_TIMESTAMP", str(query))
        self.assertEqual(
            parameters,
            [
                {
                    "url": "https://shop.example/item",
                    "name": None,
                    "image_url": None,
                    "category": None,
                    "subcategory": "Sofas & Chairs",
                    "brand": None,
                    "attributes": {"color": "blue"},
                }
            ],
        )

    def test_upserts_a_chunk_in_one_transaction(self) -> None:
        products = [
            {
                "url": "https://shop.example/one",
                "name": "One",
                "image_url": None,
                "category": None,
                "subcategory": None,
                "brand": None,
                "attributes": None,
            },
            {
                "url": "https://shop.example/two",
                "name": None,
                "image_url": None,
                "category": None,
                "subcategory": None,
                "brand": None,
                "attributes": None,
            },
        ]

        self.database.upsert_products(products)

        self.engine.begin.assert_called_once_with()
        connection = self.engine.begin.return_value.__enter__.return_value
        self.assertEqual(connection.execute.call_args.args[1], products)

    @patch("database.psycopg2.connect")
    def test_each_new_connection_uses_a_fresh_iam_token(
        self, mock_connect: MagicMock
    ) -> None:
        self.rds.generate_db_auth_token.side_effect = ["token-1", "token-2"]
        self.creator()
        self.creator()

        self.assertEqual(self.rds.generate_db_auth_token.call_count, 2)
        self.assertEqual(mock_connect.call_args.kwargs["password"], "token-2")


if __name__ == "__main__":
    unittest.main()
