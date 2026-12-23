from __future__ import annotations

import os
import uuid
from typing import Any, Iterable

from qdrant_client import QdrantClient, models

from .config import CollectionConfig, ConnectionConfig
from .loader import EmbeddingRecord

_DISTANCE_MAP: dict[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "ip": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
    "euclidean": models.Distance.EUCLID,
    "l2": models.Distance.EUCLID,
    "manhattan": models.Distance.MANHATTAN,
}

# Фиксированный namespace гарантирует детерминированный UUID5 для каждого chunk_id.
_POINT_ID_NAMESPACE = uuid.UUID("7f3b9a20-4c11-4f88-9b70-0d1f3e9c8a01")


class VectorStoreError(RuntimeError):
    """Ошибка операции с Qdrant."""


def resolve_distance(name: str) -> models.Distance:
    key = name.lower()
    if key not in _DISTANCE_MAP:
        raise VectorStoreError(f"Неподдерживаемая метрика расстояния: {name!r}.")
    return _DISTANCE_MAP[key]


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Qdrant принимает только uint64 или UUID в качестве point id."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


def build_payload(record: EmbeddingRecord) -> dict[str, Any]:
    """Сохраняем текст, обязательные поля и все дополнительные metadata."""
    payload: dict[str, Any] = dict(record.metadata)
    payload.update(
        {
            "text": record.text,
            "id": record.chunk_id,
            "chunk_id": record.chunk_id,
            "document_id": record.document_id,
            "embedding_model": record.embedding_model,
            "embedding_dimensions": record.embedding_dimensions,
        }
    )
    return payload


class QdrantVectorStore:
    def __init__(self, conn: ConnectionConfig, collection: CollectionConfig) -> None:
        self.conn = conn
        self.collection = collection
        self.distance = resolve_distance(collection.distance_metric)
        self.client = self._connect(conn)

    @staticmethod
    def _connect(conn: ConnectionConfig) -> QdrantClient:
        if conn.mode == "memory":
            return QdrantClient(":memory:")
        if conn.mode == "local":
            conn.storage_path.mkdir(parents=True, exist_ok=True)
            return QdrantClient(path=str(conn.storage_path))
        if conn.mode == "server":
            api_key = os.getenv(conn.api_key_env) if conn.api_key_env else None
            return QdrantClient(url=conn.url, api_key=api_key or None)
        raise VectorStoreError(f"Неподдерживаемый режим подключения: {conn.mode!r}.")

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass

    def prepare_collection(self) -> str:
        """Создаёт/пересоздаёт коллекцию либо проверяет параметры существующей."""
        name = self.collection.name
        exists = self.client.collection_exists(collection_name=name)

        if exists and self.collection.recreate_collection:
            self.client.delete_collection(collection_name=name)
            self._create_collection(name)
            return "recreated"

        if not exists:
            self._create_collection(name)
            return "created"

        # Коллекция существует и recreate_collection=False — проверяем совместимость параметров
        params = self.get_vector_params()
        if params["size"] != self.collection.vector_size:
            raise VectorStoreError(
                f"Коллекция '{name}' уже существует с vector_size={params['size']}, "
                f"а в конфиге указано {self.collection.vector_size}. "
                f"Включите recreate_collection: true или обновите конфиг."
            )
        if params["distance"] != self.distance:
            raise VectorStoreError(
                f"Коллекция '{name}' уже существует с distance={params['distance'].value}, "
                f"а в конфиге указано {self.distance.value}. "
                f"Включите recreate_collection: true или обновите конфиг."
            )
        return "reused"

    def _create_collection(self, name: str) -> None:
        self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=self.collection.vector_size,
                distance=self.distance,
            ),
        )
        # В local/memory-режиме payload-индексы не применяются, создаём их только на сервере
        if self.conn.mode == "server":
            for field_name in ("document_id", "source", "section", "category"):
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def get_vector_params(self) -> dict[str, Any]:
        info = self.client.get_collection(collection_name=self.collection.name)
        vectors_cfg = info.config.params.vectors
        if not isinstance(vectors_cfg, models.VectorParams):
            raise VectorStoreError(
                f"Ожидалась стандартная (unnamed) конфигурация векторов в '{self.collection.name}', "
                f"получено: {type(vectors_cfg).__name__}."
            )
        return {
            "size": vectors_cfg.size,
            "distance": vectors_cfg.distance,
        }

    def upsert_records(self, records: list[EmbeddingRecord]) -> int:
        batch_size = self.collection.batch_size
        uploaded = 0

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=chunk_id_to_point_id(rec.chunk_id),
                    vector=rec.embedding,
                    payload=build_payload(rec),
                )
                for rec in batch
            ]
            self.client.upsert(
                collection_name=self.collection.name,
                points=points,
                wait=True,
            )
            uploaded += len(points)

        return uploaded

    def count(self) -> int:
        return int(
            self.client.count(
                collection_name=self.collection.name,
                exact=True,
            ).count
        )

    def iter_points(self, max_points: int | None = None, batch_size: int = 100) -> Iterable[models.Record]:
        yielded = 0
        offset: Any = None
        while True:
            limit = batch_size
            if max_points is not None:
                remaining = max_points - yielded
                if remaining <= 0:
                    break
                limit = min(batch_size, remaining)

            points, next_offset = self.client.scroll(
                collection_name=self.collection.name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if not points:
                break

            for point in points:
                yield point
                yielded += 1
                if max_points is not None and yielded >= max_points:
                    return

            if next_offset is None:
                break
            offset = next_offset

    def search(self, query_vector: list[float], top_k: int) -> list[models.ScoredPoint]:
        response = self.client.query_points(
            collection_name=self.collection.name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        return list(response.points)