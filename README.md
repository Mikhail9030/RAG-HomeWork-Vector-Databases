## Этап индексации в vector store (Qdrant)

### Что делает этот этап
Скрипт читает заранее вычисленные embeddings из `data/embeddings/embeddings.jsonl` (без повторного вычисления векторов), проверяет целостность записей, создаёт или пересоздаёт коллекцию в vector store, загружает векторы вместе с полными metadata батчами, выполняет автоматическую проверку индекса, прогоняет тестовые запросы similarity search и сохраняет артефакты запуска.

### Почему выбран Qdrant
- Поддерживает локальный файловый режим (`data/qdrant_storage/`) без необходимости разворачивать Docker или внешний сервер для разработки.
- Хранит векторы вместе с произвольным `payload` (текст чанка, `id`, `document_id`, `source`, `section` и любые дополнительные поля metadata).
- Позволяет в будущем переключиться на серверный Qdrant / Docker / Cloud изменением только `connection.mode` и `connection.url` в `config/vector_store.yaml`.

### Входные данные
Ожидается файл `data/embeddings/embeddings.jsonl` (UTF-8, одна JSON-запись на строку). Обязательные поля каждой записи:
- `text` — непустой текст чанка;
- `embedding` — непустой список конечных чисел (`NaN`, `Infinity`, `-Infinity` запрещены), длина совпадает с `collection.vector_size`;
- `metadata.id` — уникальный id чанка;
- `metadata.document_id` — id исходного документа;
- `metadata.embedding_model` — название модели embeddings;
- `metadata.embedding_dimensions` — размерность вектора.

Все дополнительные поля (`source`, `section`, `category` и др.) автоматически переносятся в payload.

Для быстрой проверки без боевого файла можно сгенерировать пример:
```bash
python scripts/make_sample_embeddings.py