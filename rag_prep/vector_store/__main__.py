from __future__ import annotations

import argparse
import sys

from .config import ConfigError
from .loader import EmbeddingsLoadError
from .pipeline import run_indexing_pipeline
from .store import VectorStoreError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag_prep.vector_store",
        description="Индексация готовых embeddings из JSONL в Qdrant с валидацией и тестовым поиском.",
    )
    parser.add_argument(
        "--config",
        default="config/vector_store.yaml",
        help="Путь к YAML-файлу конфигурации (по умолчанию: config/vector_store.yaml).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = run_indexing_pipeline(args.config)
    except (ConfigError, EmbeddingsLoadError, VectorStoreError, ValueError) as exc:
        print(f"[ОШИБКА] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[НЕОЖИДАННАЯ ОШИБКА] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    checks = manifest["basic_checks"]
    print(f"Запуск завершён: run_id={manifest['run_id']}")
    print(f"Vector store: {manifest['vector_store']} ({manifest['connection_mode']})")
    print(f"Коллекция: {manifest['collection_name']} ({manifest['collection_action']})")
    print(
        f"Записей: входных={manifest['input_embeddings_count']}, "
        f"загружено={manifest['uploaded_records_count']}, "
        f"в индексе={manifest['indexed_points_count']}"
    )
    print(f"Статус проверки: {checks['validation_status']}")
    print(f"Все тестовые запросы релевантны: {checks['test_queries_relevant']}")
    print("Артефакты:")
    for key, val in manifest["artifacts"].items():
        print(f"  - {key}: {val}")

    if checks["validation_status"] != "passed":
        print("[ОШИБКА] Валидация индекса не пройдена. Подробности в validation.json.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())