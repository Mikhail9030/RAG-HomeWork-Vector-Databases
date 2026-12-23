"""Этап индексации готовых embeddings в vector store (Qdrant)."""

from .pipeline import run_indexing_pipeline

__all__ = ["run_indexing_pipeline"]