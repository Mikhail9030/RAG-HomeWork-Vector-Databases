from __future__ import annotations

import json
import math
from pathlib import Path


def _norm(vec: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vec))
    return [round(x / length, 6) for x in vec]


def main() -> None:
    out_path = Path("data/embeddings/embeddings.sample.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dim = 1536

    samples = [
        ("chunk_001", "doc_001", "FAQ", "Срок возврата товара составляет 14 дней с момента покупки.", 0),
        ("chunk_002", "doc_001", "FAQ", "Для оформления возврата сохраните чек и упаковку товара.", 1),
        ("chunk_003", "doc_002", "Delivery", "Курьерская доставка по городу занимает 1-2 рабочих дня.", 40),
        ("chunk_004", "doc_002", "Delivery", "Стоимость доставки рассчитывается автоматически в корзине.", 41),
    ]

    with out_path.open("w", encoding="utf-8") as fh:
        for cid, doc_id, section, text, seed_idx in samples:
            raw = [0.001] * dim
            raw[seed_idx] = 1.0
            raw[seed_idx + 1] = 0.6
            record = {
                "text": text,
                "embedding": _norm(raw),
                "metadata": {
                    "id": cid,
                    "document_id": doc_id,
                    "source": f"data/raw/{doc_id}.txt",
                    "section": section,
                    "embedding_model": "text-embedding-3-small",
                    "embedding_dimensions": dim,
                },
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Создан тестовый файл: {out_path} ({len(samples)} записей, dim={dim})")


if __name__ == "__main__":
    main()