from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_MODES = {"local", "memory", "server"}
VALID_DISTANCES = {"cosine", "dot", "ip", "euclid", "euclidean", "l2", "manhattan"}


class ConfigError(ValueError):
    """Ошибка конфигурации этапа индексации."""


@dataclass(frozen=True)
class ConnectionConfig:
    mode: str = "local"
    storage_path: Path = Path("data/qdrant_storage")
    url: str | None = None
    api_key_env: str | None = "QDRANT_API_KEY"


@dataclass(frozen=True)
class CollectionConfig:
    name: str
    vector_size: int
    distance_metric: str = "cosine"
    recreate_collection: bool = True
    batch_size: int = 128


@dataclass(frozen=True)
class ArtifactsConfig:
    output_dir: Path = Path("data/vector_store")
    validation_path: Path = Path("data/vector_store/validation.json")
    search_results_path: Path = Path("data/vector_store/search_results.json")
    manifest_path: Path = Path("data/vector_store/manifest.json")


@dataclass(frozen=True)
class ValidationConfig:
    check_all_points: bool = True
    sample_size: int = 100
    min_expected_records: int = 1


@dataclass(frozen=True)
class TestSearchConfig:
    num_queries: int = 3
    query_chunk_ids: tuple[str, ...] = field(default_factory=tuple)
    top_k: int = 5
    exclude_self: bool = False
    min_self_cosine_score: float = 0.99
    max_self_distance: float = 0.001
    min_neighbor_cosine_score: float = 0.25


@dataclass(frozen=True)
class VectorStoreConfig:
    provider: str
    embeddings_path: Path
    connection: ConnectionConfig
    collection: CollectionConfig
    artifacts: ArtifactsConfig
    validation: ValidationConfig
    test_search: TestSearchConfig
    raw_config: dict[str, Any]
    config_path: Path


def _require_mapping(value: Any, section: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Секция '{section}' в конфиге должна быть словарём (YAML mapping).")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"Параметр '{name}' должен быть целым положительным числом, получено: {value!r}.")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Параметр '{name}' должен быть непустой строкой, получено: {value!r}.")
    return value.strip()


def load_config(config_path: str | Path) -> VectorStoreConfig:
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Файл конфигурации не найден: {path}")
    if not path.is_file():
        raise ConfigError(f"Путь к конфигурации не является файлом: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Ошибка синтаксиса YAML в {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Файл конфигурации {path} должен содержать корневой YAML-словарь.")

    provider = _require_non_empty_str(raw.get("provider", "qdrant"), "provider").lower()
    if provider != "qdrant":
        raise ConfigError(f"Неподдерживаемый provider: {provider!r}. Ожидается 'qdrant'.")

    embeddings_path = Path(_require_non_empty_str(raw.get("embeddings_path"), "embeddings_path"))

    conn_raw = _require_mapping(raw.get("connection", {}), "connection")
    mode = _require_non_empty_str(conn_raw.get("mode", "local"), "connection.mode").lower()
    if mode not in VALID_MODES:
        raise ConfigError(
            f"Некорректный connection.mode: {mode!r}. Допустимые значения: {sorted(VALID_MODES)}."
        )
    storage_path = Path(str(conn_raw.get("storage_path", "data/qdrant_storage")))
    url_val = conn_raw.get("url")
    url = str(url_val).strip() if url_val is not None and str(url_val).strip() else None
    if mode == "server" and not url:
        raise ConfigError("Для режима connection.mode='server' обязательно укажите connection.url.")
    api_key_env_val = conn_raw.get("api_key_env", "QDRANT_API_KEY")
    api_key_env = str(api_key_env_val).strip() if api_key_env_val else None
    connection = ConnectionConfig(
        mode=mode,
        storage_path=storage_path,
        url=url,
        api_key_env=api_key_env,
    )

    col_raw = _require_mapping(raw.get("collection"), "collection")
    distance_metric = _require_non_empty_str(
        col_raw.get("distance_metric", "cosine"), "collection.distance_metric"
    ).lower()
    if distance_metric not in VALID_DISTANCES:
        raise ConfigError(
            f"Некорректный collection.distance_metric: {distance_metric!r}. "
            f"Допустимые значения: {sorted(VALID_DISTANCES)}."
        )
    recreate = col_raw.get("recreate_collection", True)
    if not isinstance(recreate, bool):
        raise ConfigError("Параметр 'collection.recreate_collection' должен быть boolean (true/false).")

    collection = CollectionConfig(
        name=_require_non_empty_str(col_raw.get("name"), "collection.name"),
        vector_size=_require_positive_int(col_raw.get("vector_size"), "collection.vector_size"),
        distance_metric=distance_metric,
        recreate_collection=recreate,
        batch_size=_require_positive_int(col_raw.get("batch_size", 128), "collection.batch_size"),
    )

    art_raw = _require_mapping(raw.get("artifacts", {}), "artifacts")
    output_dir = Path(str(art_raw.get("output_dir", "data/vector_store")))
    artifacts = ArtifactsConfig(
        output_dir=output_dir,
        validation_path=Path(str(art_raw.get("validation_path", output_dir / "validation.json"))),
        search_results_path=Path(
            str(art_raw.get("search_results_path", output_dir / "search_results.json"))
        ),
        manifest_path=Path(str(art_raw.get("manifest_path", output_dir / "manifest.json"))),
    )

    val_raw = _require_mapping(raw.get("validation", {}), "validation")
    check_all_points = val_raw.get("check_all_points", True)
    if not isinstance(check_all_points, bool):
        raise ConfigError("Параметр 'validation.check_all_points' должен быть boolean.")
    validation = ValidationConfig(
        check_all_points=check_all_points,
        sample_size=_require_positive_int(val_raw.get("sample_size", 100), "validation.sample_size"),
        min_expected_records=_require_positive_int(
            val_raw.get("min_expected_records", 1), "validation.min_expected_records"
        ),
    )

    search_raw = _require_mapping(raw.get("test_search", {}), "test_search")
    raw_query_ids = search_raw.get("query_chunk_ids", [])
    if raw_query_ids is None:
        raw_query_ids = []
    if not isinstance(raw_query_ids, list) or not all(
        isinstance(x, str) and x.strip() for x in raw_query_ids
    ):
        raise ConfigError("Параметр 'test_search.query_chunk_ids' должен быть списком непустых строк.")
    exclude_self = search_raw.get("exclude_self", False)
    if not isinstance(exclude_self, bool):
        raise ConfigError("Параметр 'test_search.exclude_self' должен быть boolean.")

    test_search = TestSearchConfig(
        num_queries=_require_positive_int(search_raw.get("num_queries", 3), "test_search.num_queries"),
        query_chunk_ids=tuple(x.strip() for x in raw_query_ids),
        top_k=_require_positive_int(search_raw.get("top_k", 5), "test_search.top_k"),
        exclude_self=exclude_self,
        min_self_cosine_score=float(search_raw.get("min_self_cosine_score", 0.99)),
        max_self_distance=float(search_raw.get("max_self_distance", 0.001)),
        min_neighbor_cosine_score=float(search_raw.get("min_neighbor_cosine_score", 0.25)),
    )

    return VectorStoreConfig(
        provider=provider,
        embeddings_path=embeddings_path,
        connection=connection,
        collection=collection,
        artifacts=artifacts,
        validation=validation,
        test_search=test_search,
        raw_config=raw,
        config_path=path,
    )