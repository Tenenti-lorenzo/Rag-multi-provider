"""Tests for the ingestion deduplication logic."""
from src.ingestion import deduplicate
from llama_index.core import Document


def _make_doc(text: str) -> Document:
    return Document(text=text)


def test_dedup_removes_near_duplicates():
    docs = [
        _make_doc("The quick brown fox jumps over the lazy dog"),
        _make_doc("The quick brown fox jumps over the lazy dog"),  # exact dup
        _make_doc("Completely different content about machine learning"),
    ]
    result = deduplicate(docs, threshold=0.8)
    assert len(result) == 2


def test_dedup_keeps_unique():
    docs = [_make_doc(f"Document number {i} with unique content here") for i in range(5)]
    result = deduplicate(docs, threshold=0.9)
    assert len(result) == 5
