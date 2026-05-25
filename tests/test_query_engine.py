"""
Tests for Qwen3Reranker and HybridRetriever.

Il Qwen3Reranker viene testato con un modello tiny (ssd-1b o cpu-friendly)
oppure con un mock per evitare il download del modello completo in CI.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.query_engine import HybridRetriever, Qwen3Reranker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_node(text: str, node_id: str = "n1") -> NodeWithScore:
    node = TextNode(text=text, id_=node_id)
    return NodeWithScore(node=node, score=0.5)


# ---------------------------------------------------------------------------
# HybridRetriever — RRF fusion
# ---------------------------------------------------------------------------

class TestHybridRetriever:
    def _make_retriever(self, nodes: list[NodeWithScore]):
        r = MagicMock()
        r.retrieve.return_value = nodes
        return r

    def test_rrf_combines_dense_and_sparse(self):
        node_a = _make_node("doc A", "a")
        node_b = _make_node("doc B", "b")
        node_c = _make_node("doc C", "c")

        dense = self._make_retriever([node_a, node_b])
        sparse = self._make_retriever([node_b, node_c])

        retriever = HybridRetriever(dense, sparse, rrf_k=60)
        result = retriever._retrieve(QueryBundle("test query"))

        ids = [n.node.node_id for n in result]
        # node_b appare in entrambe le liste → deve avere score più alto
        assert ids[0] == "b"
        assert set(ids) == {"a", "b", "c"}

    def test_rrf_deduplicates(self):
        node_a = _make_node("doc A", "a")
        dense = self._make_retriever([node_a, node_a])
        sparse = self._make_retriever([node_a])

        retriever = HybridRetriever(dense, sparse, rrf_k=60)
        result = retriever._retrieve(QueryBundle("test"))
        # Deve apparire una sola volta
        assert len(result) == 1

    def test_rrf_score_decreases_with_rank(self):
        nodes = [_make_node(f"doc {i}", str(i)) for i in range(5)]
        dense = self._make_retriever(nodes)
        sparse = self._make_retriever([])

        retriever = HybridRetriever(dense, sparse, rrf_k=60)
        result = retriever._retrieve(QueryBundle("test"))

        scores = [n.score for n in result]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Qwen3Reranker — con mock del modello (evita download in test)
# ---------------------------------------------------------------------------

class TestQwen3Reranker:
    @pytest.fixture()
    def reranker(self):
        """Crea un Qwen3Reranker con _score mockato (nessuna chiamata Ollama)."""
        r = Qwen3Reranker(model_name="dengcao/Qwen3-Reranker-0.6B:Q8_0", top_n=2)
        r._score = MagicMock(return_value=0.9)
        return r

    def test_top_n_respected(self, reranker):
        nodes = [_make_node(f"doc {i}", str(i)) for i in range(5)]
        result = reranker._postprocess_nodes(nodes, QueryBundle("query"))
        assert len(result) == 2

    def test_scores_between_0_and_1(self, reranker):
        nodes = [_make_node("relevant document about the topic", "x")]
        result = reranker._postprocess_nodes(nodes, QueryBundle("topic"))
        assert 0.0 <= result[0].score <= 1.0

    def test_empty_nodes_returns_empty(self, reranker):
        result = reranker._postprocess_nodes([], QueryBundle("query"))
        assert result == []

    def test_no_query_bundle_returns_nodes_unchanged(self, reranker):
        nodes = [_make_node("doc", "x")]
        result = reranker._postprocess_nodes(nodes, query_bundle=None)
        assert len(result) == 1

    def test_score_yes_returns_1(self):
        r = Qwen3Reranker(model_name="fake", top_n=1)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "yes"}
        mock_resp.raise_for_status = MagicMock()
        with patch("src.query_engine.httpx.post", return_value=mock_resp):
            assert r._score("query", "doc") == pytest.approx(1.0)

    def test_score_no_returns_0(self):
        r = Qwen3Reranker(model_name="fake", top_n=1)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": "no"}
        mock_resp.raise_for_status = MagicMock()
        with patch("src.query_engine.httpx.post", return_value=mock_resp):
            assert r._score("query", "doc") == pytest.approx(0.0)

    def test_score_error_returns_05(self):
        r = Qwen3Reranker(model_name="fake", top_n=1)
        with patch("src.query_engine.httpx.post", side_effect=Exception("timeout")):
            assert r._score("query", "doc") == pytest.approx(0.5)
