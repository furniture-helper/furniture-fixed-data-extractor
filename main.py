import os
from typing import cast

import boto3

from database import ProductDatabase
from inference import (
    ModelS3Client,
    ProductExtractor,
    ProductResult,
    configured_batch_size,
)
from logger import logger
from s3_storage import PageContent, S3Client, retrieve_page_contents


def main() -> None:
    database = ProductDatabase()
    try:
        database.check_connection()
        pages = database.select_pages_to_process()
        bucket_name = os.environ.get("MINIMIZED_HTML_BUCKET_NAME")
        if not bucket_name:
            raise ValueError(
                "Required environment variable MINIMIZED_HTML_BUCKET_NAME is not set"
            )
        s3_client = boto3.client("s3")
        extractor = None
        if pages:
            extractor = ProductExtractor.from_s3(
                os.environ.get("MODEL_S3_PATH"),
                s3_client=cast(ModelS3Client, s3_client),
                batch_size=configured_batch_size(),
            )
        page_contents = retrieve_page_contents(
            pages,
            bucket_name=bucket_name,
            s3_client=cast(S3Client, s3_client),
        )
        product_results: dict[str, ProductResult] = {
            page["url"]: {
                "name": None,
                "image_url": None,
                "category": None,
                "subcategory": None,
                "brand": None,
                "attributes": None,
            }
            for page in page_contents
        }
        inferable_pages: list[PageContent] = [
            page for page in page_contents if page["html"] is not None
        ]
        if inferable_pages:
            for page in inferable_pages:
                logger.info(
                    "Retrieved minimized page content for %s (%d characters)",
                    page["url"],
                    len(cast(str, page["html"])),
                )
            if extractor is None:
                raise RuntimeError("Product extractor was not initialized")
            try:
                inferred_results = extractor.extract(inferable_pages)
                for page, result in zip(inferable_pages, inferred_results, strict=True):
                    product_results[page["url"]] = result
            except Exception:
                logger.exception(
                    "Product inference failed; persisting NULL results"
                )

        for index, page in enumerate(pages, start=1):
            result = product_results[page["url"]]
            logger.info(
                "Extracted product data for page %d/%d: %s",
                index,
                len(pages),
                page["url"],
            )
            database.upsert_product(
                page["url"],
                name=result["name"],
                image_url=result["image_url"],
                category=result["category"],
                subcategory=result["subcategory"],
                brand=result["brand"],
                attributes=result["attributes"],
            )
    finally:
        database.close()
    logger.info("Completed product inference run.")



if __name__ == "__main__":
    main()
