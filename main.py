import os
from typing import cast

import boto3

from database import PageToProcess, ProductDatabase, ProductUpsertParameters
from inference import (
    ModelS3Client,
    ProductExtractor,
    configured_batch_size,
)
from logger import logger, page_id
from s3_storage import S3Client, retrieve_page_contents


# Results are saved after each chunk, bounding the work lost if the job dies.
_PAGE_CHUNK_SIZE = 32


def _process_chunk(
    pages: list[PageToProcess],
    *,
    offset: int,
    total: int,
    database: ProductDatabase,
    extractor: ProductExtractor,
    bucket_name: str,
    s3_client: S3Client,
) -> None:
    page_contents = retrieve_page_contents(
        pages, bucket_name=bucket_name, s3_client=s3_client
    )
    for page in page_contents:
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

    results = extractor.extract(page_contents)
    products: list[ProductUpsertParameters] = [
        {
            "url": page["url"],
            "name": result["name"],
            "image_url": result["image_url"],
            "category": result["category"],
            "subcategory": result["subcategory"],
            "brand": result["brand"],
            "attributes": result["attributes"],
        }
        for page, result in zip(page_contents, results, strict=True)
    ]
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
            extractor = ProductExtractor.from_s3(
                os.environ.get("MODEL_S3_PATH"),
                s3_client=cast(ModelS3Client, s3_client),
                batch_size=configured_batch_size(),
            )
            for offset in range(0, len(pages), _PAGE_CHUNK_SIZE):
                _process_chunk(
                    pages[offset : offset + _PAGE_CHUNK_SIZE],
                    offset=offset,
                    total=len(pages),
                    database=database,
                    extractor=extractor,
                    bucket_name=bucket_name,
                    s3_client=cast(S3Client, s3_client),
                )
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
