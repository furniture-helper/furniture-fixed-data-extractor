from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Protocol, TypedDict

from botocore.exceptions import ClientError

from database import PageToProcess
from logger import logger, page_id


class S3Body(Protocol):
    def read(self) -> bytes: ...


class S3Object(TypedDict):
    Body: S3Body


class S3Client(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> S3Object: ...


class PageContent(TypedDict):
    url: str
    html: str | None


_MAX_DOWNLOAD_WORKERS = 32


def _download_page(
    page: PageToProcess, *, s3_client: S3Client, bucket_name: str
) -> PageContent:
    """Return NULL HTML for a bad object; let other S3 errors abort the run."""
    try:
        response = s3_client.get_object(Bucket=bucket_name, Key=page["s3_key"])
        return {
            "url": page["url"],
            "html": response["Body"].read().decode("utf-8"),
        }
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") != "NoSuchKey":
            raise
        logger.warning(
            "Minimized page object is missing",
            extra={
                "event": "page.content_unavailable",
                "context": {
                    "page_id": page_id(page["url"]),
                    "reason": "missing_s3_object",
                },
            },
        )
    except UnicodeDecodeError:
        logger.warning(
            "Minimized page object could not be decoded",
            extra={
                "event": "page.content_unavailable",
                "context": {
                    "page_id": page_id(page["url"]),
                    "reason": "invalid_utf8",
                },
            },
        )
    return {"url": page["url"], "html": None}


def retrieve_page_contents(
    pages: Sequence[PageToProcess], *, bucket_name: str, s3_client: S3Client
) -> list[PageContent]:
    """Download minimized HTML concurrently, preserving the input page order."""
    if not pages:
        return []

    download = partial(
        _download_page, s3_client=s3_client, bucket_name=bucket_name
    )
    with ThreadPoolExecutor(
        max_workers=min(_MAX_DOWNLOAD_WORKERS, len(pages))
    ) as executor:
        return list(executor.map(download, pages))
