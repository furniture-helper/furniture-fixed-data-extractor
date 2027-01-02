import os
from collections.abc import Iterator
from typing import cast

import boto3

from database import PageToProcess, ProductDatabase, ProductUpsertParameters
from inference import (
    ModelS3Client,
    ProductExtractor,
    configured_batch_size,
)
from logger import logger, page_id
from s3_storage import PageContent, S3Client, retrieve_page_contents


# Results are saved in chunks, bounding the work lost if the job dies.
_BATCHES_PER_CHUNK = 8


def _page_contents(
    pages: list[PageToProcess],
    *,
    download_size: int,
    bucket_name: str,
    s3_client: S3Client,
) -> Iterator[PageContent]:
    """Download pages a few at a time, as inference asks for them."""
    for start in range(0, len(pages), download_size):
        for page in retrieve_page_contents(
            pages[start : start + download_size],
            bucket_name=bucket_name,
            s3_client=s3_client,
        ):
            if page["html"] is not None:
                logger.info(
                    "Retrieved minimized page content",
                    extra={
                        "event": "page.content_retrieved",
                        "context": {
                            "page_id": page_id(page["url"]),
                            "html_characters": len(page["html"]),
                        },
                    },
                )
            yield page


def _save_chunk(
    products: list[ProductUpsertParameters],
    *,
    offset: int,
    total: int,
    database: ProductDatabase,
) -> None:
    database.upsert_products(products)
    logger.info(
        "Persisted product inference chunk",
        extra={
            "event": "database.chunk_committed",
            "context": {
                "first_page": offset + 1,
                "last_page": offset + len(products),
                "selected_pages": total,
                "persisted_pages": len(products),
            },
        },
    )


def main() -> None:
    database = ProductDatabase()
    extractor: ProductExtractor | None = None
    try:
        database.check_connection()
        pages = database.select_pages_to_process()
        logger.info(
            "Selected pages for product inference",
            extra={
                "event": "inference.run_started",
                "context": {"selected_pages": len(pages)},
            },
        )
        bucket_name = os.environ.get("MINIMIZED_HTML_BUCKET_NAME")
        if not bucket_name:
            raise ValueError(
                "Required environment variable MINIMIZED_HTML_BUCKET_NAME is not set"
            )
        s3_client = boto3.client("s3")
        if pages:
            batch_size = configured_batch_size()
            extractor = ProductExtractor.from_s3(
                os.environ.get("MODEL_S3_PATH"),
                s3_client=cast(ModelS3Client, s3_client),
                batch_size=batch_size,
            )
            chunk_size = batch_size * _BATCHES_PER_CHUNK
            contents = _page_contents(
                pages,
                download_size=batch_size,
                bucket_name=bucket_name,
                s3_client=cast(S3Client, s3_client),
            )
            products: list[ProductUpsertParameters] = []
            saved = 0
            for page, result in extractor.extract(contents):
                products.append(
                    {
                        "url": page["url"],
                        "name": result["name"],
                        "image_url": result["image_url"],
                        "category": result["category"],
                        "subcategory": result["subcategory"],
                        "brand": result["brand"],
                        "attributes": result["attributes"],
                    }
                )
                if len(products) == chunk_size or saved + len(products) == len(pages):
                    _save_chunk(
                        products, offset=saved, total=len(pages), database=database
                    )
                    saved += len(products)
                    products = []
    finally:
        try:
            if extractor is not None:
                extractor.close()
        finally:
            database.close()
    logger.info(
        "Completed product inference run",
        extra={
            "event": "inference.run_completed",
            "context": {
                "selected_pages": len(pages),
                "persisted_pages": len(pages),
            },
        },
    )


if __name__ == "__main__":
    main()
