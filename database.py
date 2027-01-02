import os
import re
from collections.abc import Sequence
from typing import Protocol, TypeAlias, TypedDict, cast

import boto3
import psycopg2
from psycopg2.extensions import connection as PsycopgConnection
from sqlalchemy import Integer, bindparam, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine


JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class PageToProcess(TypedDict):
    url: str
    s3_key: str


class ProductUpsertParameters(TypedDict):
    url: str
    name: str | None
    image_url: str | None
    category: str | None
    subcategory: str | None
    brand: str | None
    attributes: JSONValue


class RDSAuthClient(Protocol):
    def generate_db_auth_token(
        self, *, DBHostname: str, Port: int, DBUsername: str
    ) -> str: ...


_SCHEMA_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IAM_TOKEN_REFRESH_SECONDS = 14 * 60

PENDING_PAGES_SQL = """
SELECT pc.url, mp.s3_key
FROM {schema}.page_classifications AS pc
INNER JOIN {schema}.minimized_pages AS mp ON mp.url = pc.url
INNER JOIN {schema}.pages AS p ON p.url = pc.url
WHERE pc.type = 'product'
AND p.is_active = TRUE
AND p.s3_key NOT IN ('NOT_CRAWLED', 'REDIRECT')
AND p.last_crawled_at >= NOW() - INTERVAL '14 days'
AND NOT EXISTS (
    SELECT 1
    FROM {schema}.products_fixed_data AS pfd
    WHERE pfd.url = pc.url
)
ORDER BY RANDOM()
LIMIT :limit
"""

UPSERT_PRODUCT_SQL = """
INSERT INTO {schema}.products_fixed_data
    (url, name, image_url, category, subcategory, brand, attributes, last_inferred_at)
VALUES
    (:url, :name, :image_url, :category, :subcategory, :brand, :attributes,
     CURRENT_TIMESTAMP)
ON CONFLICT (url) DO UPDATE SET
    name = EXCLUDED.name,
    image_url = EXCLUDED.image_url,
    category = EXCLUDED.category,
    subcategory = EXCLUDED.subcategory,
    brand = EXCLUDED.brand,
    attributes = EXCLUDED.attributes,
    last_inferred_at = CURRENT_TIMESTAMP,
    updated_at = CURRENT_TIMESTAMP
"""


class ProductDatabase:
    """PostgreSQL access for selecting pending pages and upserting extraction results."""

    def __init__(self) -> None:
        self.host = self._required_env("PG_HOST")
        self.port = int(self._required_env("PG_PORT"))
        self.database = self._required_env("PG_DATABASE")
        self.schema = self._required_env("PG_SCHEMA")
        self.user = self._required_env("RDS_IAM_USER")
        self.max_pages_per_run = self._optional_positive_int_env("MAX_PAGES_PER_RUN")

        if not _SCHEMA_PATTERN.fullmatch(self.schema):
            raise ValueError("PG_SCHEMA must be a valid PostgreSQL schema identifier")

        self._rds = cast(RDSAuthClient, boto3.client("rds"))
        self._engine: Engine = create_engine(
            "postgresql+psycopg2://",
            creator=self._connect,
            pool_recycle=_IAM_TOKEN_REFRESH_SECONDS,
            pool_pre_ping=True,
        )

    @staticmethod
    def _required_env(name: str) -> str:
        value = os.environ.get(name)
        if not value:
            raise ValueError(f"Required environment variable {name} is not set")
        return value

    @staticmethod
    def _optional_positive_int_env(name: str) -> int | None:
        value = os.environ.get(name)
        if value is None:
            return None
        try:
            limit = int(value)
        except ValueError as error:
            raise ValueError(f"{name} must be a positive integer") from error
        if limit <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return limit

    def _connect(self) -> PsycopgConnection:
        token = self._rds.generate_db_auth_token(
            DBHostname=self.host,
            Port=self.port,
            DBUsername=self.user,
        )
        return psycopg2.connect(
            host=self.host,
            port=self.port,
            dbname=self.database,
            user=self.user,
            password=token,
            sslmode="require",
        )

    def select_pages_to_process(self) -> list[PageToProcess]:
        """Return URLs with minimized pages that have not yet been inferred."""
        query = text(PENDING_PAGES_SQL.format(schema=f'"{self.schema}"')).bindparams(
            bindparam("limit", type_=Integer)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(query, {"limit": self.max_pages_per_run}).mappings()
            return [
                PageToProcess(
                    url=cast(str, row["url"]),
                    s3_key=cast(str, row["s3_key"]),
                )
                for row in rows
            ]

    def check_connection(self) -> None:
        """Raise the underlying database error if PostgreSQL is unreachable."""
        with self._engine.connect() as connection:
            connection.execute(text("SELECT 1")).scalar_one()

    def upsert_product(
        self,
        url: str,
        *,
        name: str | None = None,
        image_url: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        brand: str | None = None,
        attributes: JSONValue = None,
    ) -> None:
        """Insert or update a product result; omitted product fields are stored as NULL."""
        self.upsert_products(
            [
                {
                    "url": url,
                    "name": name,
                    "image_url": image_url,
                    "category": category,
                    "subcategory": subcategory,
                    "brand": brand,
                    "attributes": attributes,
                }
            ]
        )

    def upsert_products(
        self, products: Sequence[ProductUpsertParameters]
    ) -> None:
        """Insert or update a page chunk atomically."""
        if not products:
            return
        query = text(UPSERT_PRODUCT_SQL.format(schema=f'"{self.schema}"')).bindparams(
            bindparam("attributes", type_=JSONB)
        )
        with self._engine.begin() as connection:
            connection.execute(query, list(products))

    def close(self) -> None:
        self._engine.dispose()
