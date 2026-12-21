"""Reusable RAG components. Importing this package performs no downloads."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """One source passage; IDs are preserved when producing corpus subsets."""

    id: str
    title: str
    text: str
    score: float | None = None


__all__ = ["Document"]
