"""VectorStorePort 的 PostgreSQL + pgvector 实现。"""

from __future__ import annotations

import json
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, MetaData, String, Table, select, text

from knowresearch.adapters.postgres_base import (
    JSONType,
    create_postgres_engine,
)
from knowresearch.core.ports import VectorStorePort
from knowresearch.core.schemas import Record


class PostgresVectorStore(VectorStorePort):
    """基于 pgvector 的持久化向量存储。"""

    def __init__(
        self,
        database_url: str,
        dimension: int,
        table_name: str = "chunk_vectors",
    ):
        if dimension <= 0:
            raise ValueError("dimension 必须大于 0")
        self._dimension = dimension
        self._table_name = table_name
        self.engine = create_postgres_engine(database_url)
        self.metadata = MetaData()
        self.table = Table(
            table_name,
            self.metadata,
            Column("id", String, primary_key=True),
            Column("embedding", Vector(dimension), nullable=False),
            Column("data", JSONType, nullable=False),
        )
        self._ensure_schema()

    @property
    def dimension(self) -> int:
        return self._dimension

    def _ensure_schema(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        self.metadata.create_all(self.engine)
        with self.engine.connect() as conn:
            actual_type = conn.execute(
                text(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute AS a
                    WHERE a.attrelid = CAST(:table_name AS regclass)
                      AND a.attname = 'embedding'
                    """
                ),
                {"table_name": self._table_name},
            ).scalar_one()
        expected_type = f"vector({self._dimension})"
        if actual_type != expected_type:
            raise RuntimeError(
                f"向量表 {self._table_name} 的维度为 {actual_type}，"
                f"当前模型需要 {expected_type}。请备份数据后重建该向量表。"
            )

    def add(self, records: list[Record], embeddings: list[list[float]]) -> None:
        if len(records) != len(embeddings):
            raise ValueError("records 和 embeddings 数量必须一致")
        if any(len(embedding) != self._dimension for embedding in embeddings):
            raise ValueError(
                f"embedding 维度必须为 {self._dimension}，请检查模型配置。"
            )

        params = [
            {
                "id": record.id,
                "embedding": embedding,
                "data": json.dumps(record.model_dump(mode="json"), ensure_ascii=False),
            }
            for record, embedding in zip(records, embeddings)
        ]
        if not params:
            return

        stmt = text(
            f"""
            INSERT INTO {self._table_name} (id, embedding, data)
            VALUES (:id, :embedding, :data)
            ON CONFLICT (id) DO UPDATE
            SET embedding = EXCLUDED.embedding,
                data = EXCLUDED.data
            """
        )
        with self.engine.begin() as conn:
            conn.execute(stmt, params)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
    ) -> list[tuple[Record, float]]:
        if top_k <= 0:
            return []
        if len(query_embedding) != self._dimension:
            raise ValueError(
                f"query_embedding 维度必须为 {self._dimension}，"
                f"实际为 {len(query_embedding)}。"
            )

        stmt = text(
            f"""
            SELECT data,
                   1 - (embedding <=> CAST(:query AS vector)) AS score
            FROM {self._table_name}
            ORDER BY embedding <=> CAST(:query AS vector)
            LIMIT :limit
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(
                stmt,
                {"query": query_embedding, "limit": top_k},
            ).mappings().all()

        return [
            (Record(**self._load_data(row["data"])), float(row["score"]))
            for row in rows
        ]

    def get_by_ids(self, record_ids: list[str]) -> list[Record]:
        if not record_ids:
            return []
        stmt = select(self.table.c.data).where(self.table.c.id.in_(record_ids))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [Record(**self._load_data(row["data"])) for row in rows]

    def find_visual_anchors(self, labels: list[str]) -> list[Record]:
        if not labels:
            return []
        found: dict[str, Record] = {}
        with self.engine.connect() as conn:
            for label in labels:
                stmt = text(
                    f"""
                    SELECT data FROM {self._table_name}
                    WHERE EXISTS (
                        SELECT 1
                        FROM jsonb_array_elements_text(
                            COALESCE(data->'metadata'->'labels', '[]'::jsonb)
                        ) AS elem
                        WHERE elem = :label
                    )
                    """
                )
                rows = conn.execute(stmt, {"label": label}).mappings().all()
                for row in rows:
                    record = Record(**self._load_data(row["data"]))
                    found[record.id] = record
        return list(found.values())

    def delete(self, record_ids: list[str]) -> None:
        if not record_ids:
            return
        with self.engine.begin() as conn:
            conn.execute(self.table.delete().where(self.table.c.id.in_(record_ids)))

    def clear(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(self.table.delete())

    def list_all(self) -> list[Record]:
        """列出全部向量记录，用于启动时重建 BM25 全文索引。"""
        stmt = text(
            f"SELECT data FROM {self._table_name}"
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [Record(**self._load_data(row["data"])) for row in rows]

    @staticmethod
    def _load_data(data: Any) -> dict:
        if isinstance(data, str):
            return json.loads(data)
        return data
