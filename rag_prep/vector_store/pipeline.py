from __future__ import annotations

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import models

from .config import VectorStoreConfig, load_config
from .loader import EmbeddingRecord, load_embeddings
from .store import QdrantVectorStore, chunk_id_to_point_id


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _extract_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "text"}


def _select_query_records(records: list[EmbeddingRecord], cfg: VectorStoreConfig) -> list[EmbeddingRecord]:
    if cfg.test_search.query_chunk_ids:
        by_id = {rec.chunk_id: rec for rec in records}
        selected: list[EmbeddingRecord] = []
        missing: list[str] = []
        for qid in cfg.test_search.query_chunk_ids:
            if qid in by_id:
                selected.append(by_id[qid])
            else:
                missing.append(qid)
        if missing:
            raise ValueError(
                f"Указанные в test_search.query_chunk_ids чанки не найдены во входном файле: {missing}"
            )
        return selected

    total = len(records)
    count = min(cfg.test_search.num_queries, total)
    if count == 1:
        return [records[0]]
    indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    # Убираем возможные дубликаты при малых total
    unique_indices = list(dict.fromkeys(indices))
    return [records[i] for i in unique_indices]


def _validate_index(
    store: QdrantVectorStore,
    records: list[EmbeddingRecord],
    cfg: VectorStoreConfig,
) -> dict[str, Any]:
    errors: list[str] = []
    input_count = len(records)
    indexed_count = store.count()
    counts_match = indexed_count == input_count
    if not counts_match:
        errors.append(
            f"Несовпадение количества записей: во входном файле {input_count}, в индексе {indexed_count}."
        )

    params = store.get_vector_params()
    actual_dim = params["size"]
    actual_dist: models.Distance = params["distance"]

    dims_match = actual_dim == cfg.collection.vector_size
    if not dims_match:
        errors.append(
            f"Несовпадение размерности векторов коллекции: ожидалось {cfg.collection.vector_size}, "
            f"получено {actual_dim}."
        )

    dist_match = actual_dist == store.distance
    if not dist_match:
        errors.append(
            f"Несовпадение метрики расстояния: ожидалось {store.distance.value}, "
            f"получено {actual_dist.value}."
        )

    max_points = None if cfg.validation.check_all_points else cfg.validation.sample_size
    checked_points = 0
    missing_payload = 0
    missing_text = 0
    missing_chunk_id = 0
    missing_document_id = 0
    missing_metadata_fields = 0
    invalid_vectors = 0

    for point in store.iter_points(max_points=max_points):
        checked_points += 1
        payload = point.payload
        if not isinstance(payload, dict) or not payload:
            missing_payload += 1
            continue

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            missing_text += 1

        cid = payload.get("id") or payload.get("chunk_id")
        if not isinstance(cid, str) or not cid.strip():
            missing_chunk_id += 1

        did = payload.get("document_id")
        if not isinstance(did, str) or not did.strip():
            missing_document_id += 1

        model = payload.get("embedding_model")
        emb_dim = payload.get("embedding_dimensions")
        if not isinstance(model, str) or not model.strip() or isinstance(emb_dim, bool) or not isinstance(emb_dim, int):
            missing_metadata_fields += 1

        vec = point.vector
        if (
            not isinstance(vec, list)
            or len(vec) != cfg.collection.vector_size
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec)
        ):
            invalid_vectors += 1

    if checked_points == 0:
        errors.append("Не удалось прочитать ни одной точки из индекса при валидации.")
    if missing_payload:
        errors.append(f"Точки без payload: {missing_payload}.")
    if missing_text:
        errors.append(f"Точки без текста чанка: {missing_text}.")
    if missing_chunk_id:
        errors.append(f"Точки без id чанка: {missing_chunk_id}.")
    if missing_document_id:
        errors.append(f"Точки без id документа: {missing_document_id}.")
    if missing_metadata_fields:
        errors.append(f"Точки с неполными метаданными (embedding_model/embedding_dimensions): {missing_metadata_fields}.")
    if invalid_vectors:
        errors.append(f"Точки с некорректным вектором: {invalid_vectors}.")

    payload_valid = all(
        x == 0
        for x in (
            missing_payload,
            missing_text,
            missing_chunk_id,
            missing_document_id,
            missing_metadata_fields,
        )
    ) and checked_points > 0
    vectors_valid = invalid_vectors == 0 and checked_points > 0

    search_smoke_ok = False
    search_smoke_error: str | None = None
    try:
        hits = store.search(records[0].embedding, top_k=1)
        if hits and hits[0].payload and hits[0].score is not None and math.isfinite(float(hits[0].score)):
            search_smoke_ok = True
        else:
            search_smoke_error = "Поисковый запрос вернул пустой результат или неполный payload."
            errors.append(search_smoke_error)
    except Exception as exc:
        search_smoke_error = f"Ошибка при тестовом поиске: {exc}"
        errors.append(search_smoke_error)

    status = "passed" if not errors else "failed"
    return {
        "status": status,
        "collection_name": cfg.collection.name,
        "input_embeddings_count": input_count,
        "indexed_points_count": indexed_count,
        "counts_match": counts_match,
        "vector_dimension_expected": cfg.collection.vector_size,
        "vector_dimension_collection": actual_dim,
        "vector_dimensions_match": dims_match,
        "distance_metric_expected": store.distance.value,
        "distance_metric_collection": actual_dist.value,
        "distance_metric_match": dist_match,
        "checked_points_count": checked_points,
        "check_mode": "all" if cfg.validation.check_all_points else f"sample_{cfg.validation.sample_size}",
        "payload_checks": {
            "payload_valid": payload_valid,
            "missing_payload": missing_payload,
            "missing_text": missing_text,
            "missing_chunk_id": missing_chunk_id,
            "missing_document_id": missing_document_id,
            "missing_metadata_fields": missing_metadata_fields,
        },
        "vectors_valid": vectors_valid,
        "invalid_vectors": invalid_vectors,
        "search_smoke_test": {
            "ok": search_smoke_ok,
            "error": search_smoke_error,
        },
        "errors": errors,
    }


def _assess_relevance(
    query_rec: EmbeddingRecord,
    formatted_results: list[dict[str, Any]],
    distance: models.Distance,
    cfg: VectorStoreConfig,
) -> tuple[bool, str]:
    if not formatted_results:
        return False, "Поиск не вернул ни одного результата."

    top1 = formatted_results[0]
    top1_id = top1["chunk_id"]
    top1_score = float(top1["score"])

    if not cfg.test_search.exclude_self:
        if top1_id != query_rec.chunk_id:
            return (
                False,
                f"Нерелевантно: на первом месте оказался чанк '{top1_id}' вместо исходного '{query_rec.chunk_id}'.",
            )
        if distance == models.Distance.COSINE and top1_score < cfg.test_search.min_self_cosine_score:
            return (
                False,
                f"Совпал id чанка, но cosine score={top1_score:.4f} ниже порога {cfg.test_search.min_self_cosine_score}.",
            )
        if distance in (models.Distance.EUCLID, models.Distance.MANHATTAN) and top1_score > cfg.test_search.max_self_distance:
            return (
                False,
                f"Совпал id чанка, но distance={top1_score:.6f} выше порога {cfg.test_search.max_self_distance}.",
            )

        extra_note = ""
        if len(formatted_results) > 1:
            second = formatted_results[1]
            same_doc = second["metadata"].get("document_id") == query_rec.document_id
            extra_note = (
                f" Второй результат ('{second['chunk_id']}', score={second['score']:.4f}) "
                f"{'из того же документа' if same_doc else 'из другого документа'}."
            )
        return (
            True,
            f"Релевантно: top-1 точно совпал с тестовым чанком '{top1_id}' (score={top1_score:.4f}).{extra_note}",
        )

    # Если exclude_self=True — оцениваем ближайшего соседа
    same_doc = top1["metadata"].get("document_id") == query_rec.document_id
    if distance == models.Distance.COSINE:
        ok = top1_score >= cfg.test_search.min_neighbor_cosine_score or same_doc
        reason = (
            f"Ближайший сосед '{top1_id}' (score={top1_score:.4f}, "
            f"{'тот же документ' if same_doc else 'другой документ'})."
        )
        return ok, ("Релевантно: " if ok else "Требуется ручная проверка: ") + reason

    return True, f"Возвращён ближайший сосед '{top1_id}' (score={top1_score:.4f})."


def _run_test_searches(
    store: QdrantVectorStore,
    records: list[EmbeddingRecord],
    cfg: VectorStoreConfig,
) -> dict[str, Any]:
    query_records = _select_query_records(records, cfg)
    limit = cfg.test_search.top_k + (1 if cfg.test_search.exclude_self else 0)
    queries_output: list[dict[str, Any]] = []

    for rec in query_records:
        raw_hits = store.search(rec.embedding, top_k=limit)
        formatted_results: list[dict[str, Any]] = []
        rank = 1

        for hit in raw_hits:
            payload = dict(hit.payload) if isinstance(hit.payload, dict) else {}
            chunk_id = str(payload.get("chunk_id") or payload.get("id") or "")
            if cfg.test_search.exclude_self and chunk_id == rec.chunk_id:
                continue
            formatted_results.append(
                {
                    "rank": rank,
                    "point_id": str(hit.id),
                    "chunk_id": chunk_id,
                    "score": round(float(hit.score), 6),
                    "text": payload.get("text", ""),
                    "metadata": _extract_metadata(payload),
                }
            )
            rank += 1
            if len(formatted_results) >= cfg.test_search.top_k:
                break

        looks_relevant, assessment = _assess_relevance(rec, formatted_results, store.distance, cfg)
        queries_output.append(
            {
                "test_chunk_id": rec.chunk_id,
                "test_point_id": chunk_id_to_point_id(rec.chunk_id),
                "query_text": rec.text,
                "query_document_id": rec.document_id,
                "top_k": cfg.test_search.top_k,
                "exclude_self": cfg.test_search.exclude_self,
                "results": formatted_results,
                "looks_relevant": looks_relevant,
                "relevance_assessment": assessment,
            }
        )

    all_relevant = all(q["looks_relevant"] for q in queries_output) if queries_output else False
    return {
        "collection_name": cfg.collection.name,
        "distance_metric": store.distance.value,
        "search_mode": "existing_embedding_lookup",
        "queries_count": len(queries_output),
        "all_queries_relevant": all_relevant,
        "queries": queries_output,
    }


def run_indexing_pipeline(config_path: str | Path) -> dict[str, Any]:
    started_perf = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    run_id = f"vs_{started_at.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    cfg = load_config(config_path)
    records = load_embeddings(
        path=cfg.embeddings_path,
        expected_vector_size=cfg.collection.vector_size,
        min_expected_records=cfg.validation.min_expected_records,
    )

    store = QdrantVectorStore(cfg.connection, cfg.collection)
    try:
        collection_action = store.prepare_collection()
        uploaded_count = store.upsert_records(records)
        validation_report = _validate_index(store, records, cfg)
        search_report = _run_test_searches(store, records, cfg)
    finally:
        store.close()

    _write_json(cfg.artifacts.validation_path, validation_report)
    _write_json(cfg.artifacts.search_results_path, search_report)

    duration = round(time.perf_counter() - started_perf, 3)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": started_at.isoformat(),
        "duration_seconds": duration,
        "config_path": str(cfg.config_path),
        "config": cfg.raw_config,
        "vector_store": cfg.provider,
        "connection_mode": cfg.connection.mode,
        "storage_path": str(cfg.connection.storage_path) if cfg.connection.mode == "local" else None,
        "collection_name": cfg.collection.name,
        "collection_action": collection_action,
        "distance_metric": cfg.collection.distance_metric,
        "vector_size": cfg.collection.vector_size,
        "embeddings_path": str(cfg.embeddings_path),
        "input_embeddings_count": len(records),
        "uploaded_records_count": uploaded_count,
        "indexed_points_count": validation_report["indexed_points_count"],
        "basic_checks": {
            "validation_status": validation_report["status"],
            "counts_match": validation_report["counts_match"],
            "dimensions_match": validation_report["vector_dimensions_match"],
            "distance_metric_match": validation_report["distance_metric_match"],
            "payload_valid": validation_report["payload_checks"]["payload_valid"],
            "vectors_valid": validation_report["vectors_valid"],
            "search_smoke_ok": validation_report["search_smoke_test"]["ok"],
            "test_queries_relevant": search_report["all_queries_relevant"],
        },
        "artifacts": {
            "validation_path": str(cfg.artifacts.validation_path),
            "search_results_path": str(cfg.artifacts.search_results_path),
            "manifest_path": str(cfg.artifacts.manifest_path),
        },
    }
    _write_json(cfg.artifacts.manifest_path, manifest)

    return manifest