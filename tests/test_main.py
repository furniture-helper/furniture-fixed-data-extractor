import os
import unittest
from unittest.mock import MagicMock, patch

from inference import InferenceServerError
from main import main


class MainTests(unittest.TestCase):
    @patch.dict(os.environ, {"MINIMIZED_HTML_BUCKET_NAME": "minimized-pages"})
    @patch("main.ProductDatabase")
    @patch("main.boto3.client")
    @patch("main.ProductExtractor.from_s3")
    def test_retrieves_selected_page_content_from_s3(
        self,
        mock_extractor_factory: MagicMock,
        mock_s3_client: MagicMock,
        mock_database_class: MagicMock,
    ) -> None:
        database = mock_database_class.return_value
        database.select_pages_to_process.return_value = [
            {"url": "https://shop.example/item", "s3_key": "pages/item.html"}
        ]

        def get_object(*, Bucket: str, Key: str) -> dict[str, MagicMock]:
            self.assertTrue(mock_extractor_factory.called)
            return {
                "Body": MagicMock(read=MagicMock(return_value=b"<html>product</html>"))
            }

        mock_s3_client.return_value.get_object.side_effect = get_object
        extractor = mock_extractor_factory.return_value
        extractor.extract.return_value = [
            {
                "name": "Chair",
                "image_url": "https://shop.example/chair.jpg",
                "category": "Furniture & Bedding",
                "subcategory": "Sofas & Chairs",
                "brand": "Example",
                "attributes": {"color": "blue"},
            }
        ]

        with patch("main.logger.info") as log_info:
            main()

        mock_s3_client.return_value.get_object.assert_called_once_with(
            Bucket="minimized-pages", Key="pages/item.html"
        )
        log_info.assert_any_call(
            "Retrieved minimized page content for %s (%d characters)",
            "https://shop.example/item",
            len("<html>product</html>"),
        )
        log_info.assert_any_call(
            "Extracted product data for page %d/%d: %s",
            1,
            1,
            "https://shop.example/item",
        )
        mock_extractor_factory.assert_called_once()
        database.upsert_product.assert_called_once_with(
            "https://shop.example/item",
            name="Chair",
            image_url="https://shop.example/chair.jpg",
            category="Furniture & Bedding",
            subcategory="Sofas & Chairs",
            brand="Example",
            attributes={"color": "blue"},
        )
        database.close.assert_called_once_with()
        extractor.close.assert_called_once_with()

    @patch.dict(os.environ, {"MINIMIZED_HTML_BUCKET_NAME": "minimized-pages"})
    @patch("main._PAGE_CHUNK_SIZE", 1)
    @patch("main.ProductDatabase")
    @patch("main.boto3.client")
    @patch("main.ProductExtractor.from_s3")
    def test_keeps_saved_chunks_and_fails_when_the_server_dies(
        self,
        mock_extractor_factory: MagicMock,
        mock_s3_client: MagicMock,
        mock_database_class: MagicMock,
    ) -> None:
        database = mock_database_class.return_value
        database.select_pages_to_process.return_value = [
            {"url": "https://shop.example/one", "s3_key": "one.html"},
            {"url": "https://shop.example/two", "s3_key": "two.html"},
        ]
        mock_s3_client.return_value.get_object.return_value = {
            "Body": MagicMock(read=MagicMock(return_value=b"<html></html>"))
        }
        empty_result = dict.fromkeys(
            ("name", "image_url", "category", "subcategory", "brand", "attributes")
        )
        mock_extractor_factory.return_value.extract.side_effect = [
            [empty_result],
            InferenceServerError("server died"),
        ]

        with self.assertRaises(InferenceServerError):
            main()

        database.upsert_product.assert_called_once()
        self.assertEqual(
            database.upsert_product.call_args.args[0], "https://shop.example/one"
        )

    @patch.dict(os.environ, {"MINIMIZED_HTML_BUCKET_NAME": "minimized-pages"})
    @patch("main.ProductDatabase")
    @patch("main.boto3.client")
    @patch("main.ProductExtractor.from_s3", side_effect=RuntimeError("model unavailable"))
    def test_fails_before_page_download_when_model_loading_fails(
        self,
        _mock_extractor_factory: MagicMock,
        mock_s3_client: MagicMock,
        mock_database_class: MagicMock,
    ) -> None:
        database = mock_database_class.return_value
        database.select_pages_to_process.return_value = [
            {"url": "https://shop.example/item", "s3_key": "pages/item.html"}
        ]
        mock_s3_client.return_value.get_object.return_value = {
            "Body": MagicMock(read=MagicMock(return_value=b"<html>product</html>"))
        }

        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            main()

        mock_s3_client.return_value.get_object.assert_not_called()
        database.upsert_product.assert_not_called()
        database.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
