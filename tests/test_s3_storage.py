import threading
import unittest
from typing import cast
from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError

from database import PageToProcess
from s3_storage import S3Client, retrieve_page_contents


class S3StorageTests(unittest.TestCase):
    def test_downloads_pages_concurrently_using_minimized_page_keys(self) -> None:
        pages: list[PageToProcess] = [
            {"url": "https://shop.example/one", "s3_key": "minimized/one.html"},
            {"url": "https://shop.example/two", "s3_key": "minimized/two.html"},
        ]
        both_downloads_started = threading.Barrier(2)
        s3_client = MagicMock()

        def get_object(*, Bucket: str, Key: str) -> dict[str, MagicMock]:
            both_downloads_started.wait(timeout=5)
            return {"Body": MagicMock(read=MagicMock(return_value=Key.encode()))}

        s3_client.get_object.side_effect = get_object

        page_contents = retrieve_page_contents(
            pages,
            bucket_name="minimized-pages",
            s3_client=cast(S3Client, s3_client),
        )

        self.assertEqual(
            page_contents,
            [
                {"url": "https://shop.example/one", "html": "minimized/one.html"},
                {"url": "https://shop.example/two", "html": "minimized/two.html"},
            ],
        )
        self.assertEqual(s3_client.get_object.call_count, 2)
        self.assertEqual(
            {
                call.kwargs["Key"]
                for call in s3_client.get_object.call_args_list
            },
            {"minimized/one.html", "minimized/two.html"},
        )
        self.assertTrue(
            all(
                call.kwargs["Bucket"] == "minimized-pages"
                for call in s3_client.get_object.call_args_list
            )
        )

    def test_empty_page_list_does_not_make_s3_requests(self) -> None:
        s3_client = MagicMock()

        self.assertEqual(
            retrieve_page_contents([], bucket_name="minimized-pages", s3_client=s3_client),
            [],
        )
        s3_client.get_object.assert_not_called()

    def test_missing_object_keeps_page_for_null_result_persistence(self) -> None:
        page: PageToProcess = {
            "url": "https://shop.example/unavailable",
            "s3_key": "missing.html",
        }
        s3_client = MagicMock()
        s3_client.get_object.side_effect = ClientError(
            {"Error": {"Code": "NoSuchKey"}}, "GetObject"
        )

        with patch("s3_storage.logger.warning") as log_warning:
            contents = retrieve_page_contents(
                [page],
                bucket_name="minimized-pages",
                s3_client=cast(S3Client, s3_client),
            )

        log_warning.assert_called_once()
        self.assertEqual(
            log_warning.call_args.kwargs["extra"]["context"]["reason"],
            "missing_s3_object",
        )
        self.assertNotIn(page["url"], str(log_warning.call_args))
        self.assertEqual(
            contents,
            [{"url": "https://shop.example/unavailable", "html": None}],
        )

    def test_infrastructure_failure_propagates(self) -> None:
        s3_client = MagicMock()
        s3_client.get_object.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied"}}, "GetObject"
        )

        with self.assertRaises(ClientError):
            retrieve_page_contents(
                [{"url": "https://shop.example/item", "s3_key": "item.html"}],
                bucket_name="minimized-pages",
                s3_client=cast(S3Client, s3_client),
            )


if __name__ == "__main__":
    unittest.main()
