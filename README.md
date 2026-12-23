# RAG Vector Store Indexing (Qdrant)

Проект реализует этап индексации готовых vector embeddings в vector store (**Qdrant**) с валидацией входных данных, проверкой целостности индекса, тестовым поиском (similarity search) и сохранением артефактов запуска.

> Предыдущие этапы RAG-пайплайна (подготовка данных, чанкинг и генерация embeddings) выполнены в отдельном проекте (`ДЗ RAG Embeddings и Векторизация`). В этом репозитории уже приложен готовый входной файл `data/embeddings/embeddings.jsonl` и скрипт для генерации тестового примера.

## Структура проекта

```text
config/
  vector_store.yaml             # конфигурация подключения, коллекции, валидации и поиска
data/
  embeddings/
    embeddings.jsonl            # реальные embeddings (4 записи, dim=768)
    embeddings.sample.jsonl     # тестовый пример (4 записи, dim=1536)
  vector_store/                 # артефакты проверки индекса (хранятся в Git)
    manifest.json               # метаданные запуска
    validation.json             # отчёт валидации индекса
    search_results.json         # результаты тестового поиска
  qdrant_storage/               # локальная база Qdrant (исключена через .gitignore)
rag_prep/
  vector_store/
    __init__.py
    __main__.py                 # точка входа: python -m rag_prep.vector_store
    config.py                   # загрузка и валидация YAML-конфига
    loader.py                   # чтение и строгая проверка JSONL
    store.py                    # обёртка над Qdrant (local / memory / server)
    pipeline.py                 # индексация, валидация, тестовый поиск, manifest
scripts/
  make_sample_embeddings.py     # генератор тестового data/embeddings/embeddings.sample.jsonl
.gitignore
main.py
pyproject.toml
README.md
requirements-vector-store.txt   # зависимости этапа индексации
```

## Почему выбран Qdrant

- Поддерживает локальный файловый режим (`data/qdrant_storage/`) без необходимости разворачивать Docker или внешний сервер для разработки.
- Хранит векторы вместе с произвольным `payload` (текст чанка, `id`, `chunk_id`, `document_id`, `source`, `section`, `embedding_model`, `embedding_dimensions` и любые дополнительные поля `metadata`).
- Позволяет переключиться на режим `memory` или серверный Qdrant / Docker / Cloud изменением только `connection.mode` и `connection.url` в `config/vector_store.yaml`.

## Требования и установка

Требуется Python 3.10+ (проверено в `.venv` на Python 3.14.0, `qdrant-client==1.21.0`, `PyYAML==6.0.5`).

**PowerShell (Windows):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-vector-store.txt
```

**Linux / macOS / Git Bash:**
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-vector-store.txt
```

Проверка установки:
```powershell
python -c "import yaml, qdrant_client; print('OK')"
```

## Входные данные

На вход подаётся файл `data/embeddings/embeddings.jsonl` (кодировка UTF-8, одна JSON-запись на строку). В проекте уже лежит готовый файл, полученный моделью `intfloat/multilingual-e5-base` (4 чанка, размерность `768`).

Обязательные поля каждой записи (проверяются в `rag_prep/vector_store/loader.py`):

- `text` — непустая строка с текстом чанка;
- `embedding` — непустой список конечных чисел (`NaN`, `Infinity`, `-Infinity` и булевы значения запрещены); длина должна совпадать с `collection.vector_size` и `metadata.embedding_dimensions`;
- `metadata` — JSON-объект;
- `metadata.id` — уникальный идентификатор чанка;
- `metadata.document_id` — идентификатор исходного документа;
- `metadata.embedding_model` — название модели embeddings;
- `metadata.embedding_dimensions` — размерность вектора.

Все дополнительные поля (`source`, `section`, `category` и др.) автоматически переносятся в `payload`.

### Генерация тестового файла (опционально)

Чтобы проверить работу пайплайна на синтетических данных без реального файла:

```powershell
python scripts/make_sample_embeddings.py
```

Скрипт создаст `data/embeddings/embeddings.sample.jsonl` (4 записи, размерность `1536`). Для запуска на нём временно укажите в `config/vector_store.yaml`: `embeddings_path: data/embeddings/embeddings.sample.jsonl` и `vector_size: 1536`.

## Конфигурация (`config/vector_store.yaml`)

Все параметры вынесены из кода в YAML-файл:

- `embeddings_path` — путь к входному файлу (`data/embeddings/embeddings.jsonl`);
- `connection.mode` — режим работы Qdrant (`local`, `memory` или `server`);
- `connection.storage_path` — каталог локального хранилища (`data/qdrant_storage`);
- `collection.name` — имя коллекции (`rag_chunks`);
- `collection.vector_size` — размерность векторов (`768` для `data/embeddings/embeddings.jsonl`, `1536` для `embeddings.sample.jsonl`);
- `collection.distance_metric` — метрика расстояния (`cosine`, `dot`, `euclid` или `manhattan`);
- `collection.recreate_collection` — пересоздавать ли коллекцию при повторном запуске (`true` / `false`);
- `collection.batch_size` — размер батча при загрузке (`128`);
- `artifacts.*` — пути к выходным JSON-артефактам в `data/vector_store/`;
- `validation.*` — режим проверки точек (`check_all_points: true`);
- `test_search.*` — число тестовых запросов (`num_queries`), `top_k`, флаг `exclude_self` и пороги релевантности.

## Запуск (создание индекса, загрузка, проверка, тестовый поиск)

Из корневой папки проекта при активном виртуальном окружении `.venv`:

```powershell
python -m rag_prep.vector_store --config config/vector_store.yaml
```

Скрипт последовательно выполняет:

1. чтение и строгую валидацию `data/embeddings/embeddings.jsonl`;
2. подключение к Qdrant и создание/пересоздание коллекции `rag_chunks` (или проверку параметров существующей при `recreate_collection: false`);
3. batch-загрузку векторов и полных `metadata` в `payload` (в качестве `point_id` используется детерминированный `uuid.uuid5` от `metadata.id`, исходные `id` и `chunk_id` сохраняются в `payload`);
4. проверку количества записей, размерности, метрики, полноты `payload`, корректности векторов и smoke-тест поиска;
5. тестовые запросы similarity search по существующим embeddings из входного файла;
6. сохранение отчётов и `manifest.json`.

## Выходные файлы

После запуска в проекте создаются:

| Путь | Назначение |
| --- | --- |
| `data/vector_store/validation.json` | Итог проверки целостности индекса (`status`, `counts_match`, `vector_dimensions_match`, `distance_metric_match`, `payload_checks`, `vectors_valid`, `search_smoke_test`, `errors`) |
| `data/vector_store/search_results.json` | Результаты тестовых поисковых запросов (`queries_count`, `all_queries_relevant`, список найденных чанков с `rank`, `chunk_id`, `score`, `text`, `metadata`, оценкой релевантности) |
| `data/vector_store/manifest.json` | Метаданные запуска (`run_id`, дата/время, копия конфига, имя коллекции, счётчики входных/загруженных/проиндексированных записей, базовые проверки и пути к артефактам) |
| `data/qdrant_storage/` | Локальное хранилище Qdrant (`collection/rag_chunks/storage.sqlite`, `meta.json`, `.lock`); в Git не коммитится |

## Как понять, что индекс работает корректно

1. Команда завершилась с кодом `0` и вывела в терминал:
   - `Записей: входных=4, загружено=4, в индексе=4`
   - `Статус проверки: passed`
   - `Все тестовые запросы релевантны: True`
2. В `data/vector_store/validation.json`: `status: "passed"`, `counts_match: true`, `vector_dimensions_match: true`, `distance_metric_match: true`, `payload_checks.payload_valid: true`, `vectors_valid: true`, `search_smoke_test.ok: true`, `errors: []`.
3. В `data/vector_store/search_results.json`: `all_queries_relevant: true`; при `exclude_self: false` для каждого запроса на `rank: 1` возвращается сам тестовый чанк с `score` около `1.0` для метрики `cosine`.
4. В `data/vector_store/manifest.json`: `embeddings_path` указывает на `data\embeddings\embeddings.jsonl`, `vector_size: 768`, а `input_embeddings_count == uploaded_records_count == indexed_points_count == 4`.

## Частые ошибки

- **`ModuleNotFoundError: No module named 'yaml'` (или `qdrant_client`)** — активируйте `.venv` и выполните `python -m pip install -r requirements-vector-store.txt`.
- **Ошибка парсинга JSONL в строке 1 (`'['`)** — в `embeddings.jsonl` попал многострочный JSON-массив вместо JSONL (одна запись на строку).
- **`could not broadcast input array from shape (768,) into shape (1536,)`** — после смены размерности в локальном Qdrant остались файлы старой коллекции. Удалите папку `data/qdrant_storage` и перезапустите индексацию.