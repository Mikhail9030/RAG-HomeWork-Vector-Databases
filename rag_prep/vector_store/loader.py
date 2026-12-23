from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class EmbeddingsLoadError(ValueError):
    """Ошибка чтения или валидации файла embeddings.jsonl."""


@dataclass(frozen=True)
class EmbeddingRecord:
    chunk_id: str
    document_id: str
    text: str
    embedding: list[float]
    embedding_model: str
    embedding_dimensions: int
    metadata: dict[str, Any]
    line_number: int


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Обнаружено недопустимое JSON-значение числа: {token}")


def _require_non_empty_str_field(container: dict[str, Any], key: str, context: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EmbeddingsLoadError(f"{context}: поле '{key}' отсутствует или не является непустой строкой.")
    return value.strip()


def _validate_vector(raw_vector: Any, expected_dim: int, meta_dim: int, context: str) -> list[float]:
    if not isinstance(raw_vector, list):
        raise EmbeddingsLoadError(f"{context}: поле 'embedding' должно быть списком чисел.")
    if len(raw_vector) == 0:
        raise EmbeddingsLoadError(f"{context}: поле 'embedding' пустое (0 значений).")
    if len(raw_vector) != expected_dim:
        raise EmbeddingsLoadError(
            f"{context}: размерность embedding ({len(raw_vector)}) не совпадает "
            f"с конфигурацией vector_size ({expected_dim})."
        )
    if meta_dim != len(raw_vector):
        raise EmbeddingsLoadError(
            f"{context}: metadata.embedding_dimensions ({meta_dim}) не совпадает "
            f"с фактической длиной embedding ({len(raw_vector)})."
        )

    clean: list[float] = []
    for idx, val in enumerate(raw_vector):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise EmbeddingsLoadError(
                f"{context}: embedding[{idx}] не является числом (значение: {val!r})."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise EmbeddingsLoadError(
                f"{context}: embedding[{idx}] содержит недопустимое значение {val!r} "
                f"(NaN/Infinity/-Infinity)."
            )
        clean.append(fval)

    return clean


def load_embeddings(
    path: Path,
    expected_vector_size: int,
    min_expected_records: int = 1,
) -> list[EmbeddingRecord]:
    if not path.exists():
        raise EmbeddingsLoadError(f"Входной файл с embeddings не найден: {path}")
    if not path.is_file():
        raise EmbeddingsLoadError(f"Указанный путь не является файлом: {path}")

    records: list[EmbeddingRecord] = []
    seen_chunk_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue

            context = f"Файл {path}, строка {line_number}"
            try:
                obj = json.loads(line, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise EmbeddingsLoadError(f"{context}: ошибка парсинга JSONL — {exc}") from exc

            if not isinstance(obj, dict):
                raise EmbeddingsLoadError(f"{context}: каждая строка JSONL должна быть JSON-объектом.")

            text = _require_non_empty_str_field(obj, "text", context)

            metadata = obj.get("metadata")
            if not isinstance(metadata, dict):
                raise EmbeddingsLoadError(f"{context}: поле 'metadata' отсутствует или не является объектом.")

            chunk_id = _require_non_empty_str_field(metadata, "id", f"{context} (metadata)")
            context_with_id = f"{context} (chunk_id={chunk_id!r})"

            if chunk_id in seen_chunk_ids:
                raise EmbeddingsLoadError(f"{context_with_id}: дублирующийся metadata.id.")
            seen_chunk_ids.add(chunk_id)

            document_id = _require_non_empty_str_field(
                metadata, "document_id", f"{context_with_id} (metadata)"
            )
            embedding_model = _require_non_empty_str_field(
                metadata, "embedding_model", f"{context_with_id} (metadata)"
            )

            meta_dim = metadata.get("embedding_dimensions")
            if isinstance(meta_dim, bool) or not isinstance(meta_dim, int) or meta_dim <= 0:
                raise EmbeddingsLoadError(
                    f"{context_with_id}: metadata.embedding_dimensions должно быть "
                    f"положительным целым числом, получено: {meta_dim!r}."
                )

            if "embedding" not in obj:
                raise EmbeddingsLoadError(f"{context_with_id}: отсутствует поле 'embedding'.")

            vector = _validate_vector(obj["embedding"], expected_vector_size, meta_dim, context_with_id)

            records.append(
                EmbeddingRecord(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    text=text,
                    embedding=vector,
                    embedding_model=embedding_model,
                    embedding_dimensions=meta_dim,
                    metadata=dict(metadata),
                    line_number=line_number,
                )
            )

    if len(records) < min_expected_records:
        raise EmbeddingsLoadError(
            f"Файл {path} содержит {len(records)} записей, "
            f"но требуется минимум {min_expected_records}."
        )

    return records