"""
Hybrid query engine:
  Dense retrieval (Qdrant, BAAI/bge-large)
  + Sparse retrieval (BM25, in-memory)
  → Reciprocal Rank Fusion
  → Parent-chunk context replacement (hierarchical index walk-up)
  → Decoder-only reranking (Qwen3-Reranker via Ollama)
  → LLM answer generation (via LiteLLM → Ollama / Anthropic / OpenAI / …)
"""
from __future__ import annotations

import httpx
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.llms.litellm import LiteLLM
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from loguru import logger
from qdrant_client import QdrantClient

from src.config import Settings
from src.ingestion import get_embed_model, load_leaf_nodes

settings = Settings()


# ---------------------------------------------------------------------------
# Ollama Reranker (Qwen3-Reranker via Ollama API)
# ---------------------------------------------------------------------------

_RERANK_PROMPT = (
    "<Instruct>: Given a query and a document, determine if the document is "
    "relevant to the query. Answer with 'yes' or 'no'.\n"
    "<Query>: {query}\n"
    "<Document>: {document}\n"
    "<Response>:"
)


class Qwen3Reranker(BaseNodePostprocessor):
    """
    Reranker che usa dengcao/Qwen3-Reranker via Ollama API locale.

    Invia un prompt yes/no e interpreta la risposta come score:
      "yes" → 1.0  |  "no" → 0.0  |  altro → 0.5
    """

    def __init__(self, model_name: str, top_n: int = 5, api_base: str = "http://localhost:11434") -> None:
        super().__init__()
        self._model = model_name
        self._top_n = top_n
        self._api_base = api_base.rstrip("/")
        logger.info(f"Reranker Ollama: {model_name} @ {self._api_base}")

    def _score(self, query: str, document: str) -> float:
        prompt = _RERANK_PROMPT.format(query=query, document=document[:1500])
        try:
            resp = httpx.post(
                f"{self._api_base}/api/generate",
                json={"model": self._model, "prompt": prompt, "stream": False, "options": {"temperature": 0, "num_predict": 3}},
                timeout=30,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "").strip().lower()
            if text.startswith("yes"):
                return 1.0
            if text.startswith("no"):
                return 0.0
            return 0.5  # risposta ambigua
        except Exception as e:
            logger.warning(f"Reranker error: {e}")
            return 0.5

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if not nodes or query_bundle is None:
            return nodes

        query = query_bundle.query_str
        scored = []
        for nws in nodes:
            score = self._score(query, nws.node.get_content())
            scored.append(NodeWithScore(node=nws.node, score=score))
            logger.debug(f"Reranker score={score:.1f}  node={nws.node.node_id[:8]}")

        scored.sort(key=lambda x: x.score or 0.0, reverse=True)
        result = scored[: self._top_n]
        logger.info(f"Reranker: {len(nodes)} → {len(result)} nodi (top-{self._top_n})")
        return result


# ---------------------------------------------------------------------------
# Reranker factory — selects provider from Settings.rerank_provider
# ---------------------------------------------------------------------------
# Supported providers:
#   "ollama"   — Qwen3-Reranker via Ollama local API (yes/no prompt, no extra dep)
#   "cohere"   — Cohere Rerank API diretta (requires LLM_API_KEY=co-...)
#   "bedrock"  — Cohere Rerank su Amazon Bedrock (usa AWS credentials)
#   "flag"     — FlagEmbedding cross-encoder, fully local (requires FlagEmbedding pkg)

def build_reranker(
    provider: str | None = None,
    model: str | None = None,
    top_n: int | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
):
    """
    Factory that returns the configured reranker post-processor.

    Args:
        provider: Override ``Settings.rerank_provider``. One of ``ollama``,
            ``cohere``, ``bedrock``, ``flag``.
        model:    Override ``Settings.rerank_model``.
        top_n:    Override ``Settings.rerank_top_n``.
        api_base: Override ``Settings.llm_api_base`` (Ollama only).
        api_key:  Override ``Settings.llm_api_key`` (Cohere direct only).

    Returns:
        A ``BaseNodePostprocessor`` instance ready to use in the query engine.

    Raises:
        ValueError: If an unknown provider is requested.
    """
    provider = (provider or settings.rerank_provider).lower()
    model    = model   or settings.rerank_model
    top_n    = top_n   or settings.rerank_top_n

    if provider == "ollama":
        return Qwen3Reranker(
            model_name=model,
            top_n=top_n,
            api_base=api_base or settings.llm_api_base,
        )

    elif provider == "cohere":
        # Cohere API diretta — richiede LLM_API_KEY=co-...
        try:
            from llama_index.postprocessor.cohere_rerank import CohereRerank  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "Installa il pacchetto: uv add llama-index-postprocessor-cohere-rerank"
            ) from exc
        return CohereRerank(
            model=model,        # e.g. "rerank-multilingual-v3.0"
            top_n=top_n,
            api_key=api_key or settings.llm_api_key,
        )

    elif provider == "bedrock":
        # Cohere Rerank su Amazon Bedrock — usa AWS credentials (boto3)
        # Model ID Bedrock: "cohere.rerank-multilingual-v3-0:0"
        import boto3
        try:
            from llama_index.postprocessor.cohere_rerank import CohereRerank  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "Installa il pacchetto: uv add llama-index-postprocessor-cohere-rerank"
            ) from exc

        bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=settings.embed_aws_region,
        )
        # CohereRerank supporta un client boto3 custom tramite il parametro client
        return CohereRerank(
            model=model,        # e.g. "cohere.rerank-multilingual-v3-0:0"
            top_n=top_n,
            client=bedrock_client,
        )

    elif provider == "flag":
        # FlagEmbedding cross-encoder locale
        from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
        return FlagEmbeddingReranker(
            model=model,        # e.g. "BAAI/bge-reranker-v2-m3"
            top_n=top_n,
        )

    else:
        raise ValueError(
            f"Unknown rerank_provider '{provider}'. "
            "Choose one of: ollama, cohere, bedrock, flag."
        )


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

class HybridRetriever(BaseRetriever):
    """
    Fuses dense (vector) and sparse (BM25) results with Reciprocal Rank Fusion.

    RRF score:  sum_over_lists( 1 / (k + rank_i) )
    Higher k → smoother fusion, less sensitive to top-1 rank.
    """

    def __init__(
        self,
        dense_retriever: VectorIndexRetriever,
        sparse_retriever: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._rrf_k = rrf_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        dense_nodes = self._dense.retrieve(query_bundle)
        sparse_nodes = self._sparse.retrieve(query_bundle)

        # Build RRF score map: node_id → cumulative RRF score
        scores: dict[str, float] = {}
        node_map: dict[str, NodeWithScore] = {}

        for rank, nws in enumerate(dense_nodes):
            nid = nws.node.node_id
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (self._rrf_k + rank + 1)
            node_map[nid] = nws

        for rank, nws in enumerate(sparse_nodes):
            nid = nws.node.node_id
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (self._rrf_k + rank + 1)
            node_map[nid] = nws

        # Sort by fused score descending
        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result = []
        for nid, score in fused:
            nws = node_map[nid]
            result.append(NodeWithScore(node=nws.node, score=score))

        logger.debug(
            f"Hybrid retrieval — dense: {len(dense_nodes)}, "
            f"sparse: {len(sparse_nodes)}, fused: {len(result)}"
        )
        return result


# ---------------------------------------------------------------------------
# Query engine builder
# ---------------------------------------------------------------------------

def build_query_engine(index: VectorStoreIndex | None = None) -> RetrieverQueryEngine:
    """
    Build the full retrieval pipeline:
      1. Dense ANN (Qdrant, top-k)                   ─┐
      2. Sparse BM25 (in-memory, top-k)               ─┤→ RRF fusion
      3. Parent-chunk context replacement              │
      4. Decoder-only reranking (Qwen3, yes/no prob)  │
      5. LLM answer (LiteLLM → Ollama/Anthropic)     ─┘
    """
    embed_model = get_embed_model()

    if index is None:
        client = QdrantClient(url=settings.qdrant_url)
        vector_store = QdrantVectorStore(
            client=client, collection_name=settings.collection_name
        )
        index = VectorStoreIndex.from_vector_store(
            vector_store, embed_model=embed_model
        )

    # --- Dense retriever ---
    dense_retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=settings.similarity_top_k,
        embed_model=embed_model,
    )

    # --- Sparse BM25 retriever (uses persisted leaf nodes) ---
    leaf_nodes = load_leaf_nodes()
    sparse_retriever = BM25Retriever.from_defaults(
        nodes=leaf_nodes,
        similarity_top_k=settings.sparse_top_k,
    )

    # --- Hybrid = RRF(dense + sparse) ---
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        rrf_k=settings.rrf_k,
    )

    # --- Walk up the hierarchy: replace leaf chunk with its level-1 parent ---
    # This gives the LLM richer context (512-token section instead of 128-token paragraph)
    metadata_replacer = MetadataReplacementPostProcessor(target_metadata_key="window")

    # --- Reranker (provider selezionato da RERANK_PROVIDER in .env) ---
    reranker = build_reranker()

    llm = LiteLLM(model=settings.llm_model, api_key=settings.llm_api_key or None, api_base=settings.llm_api_base or None)

    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=[metadata_replacer, reranker],
        llm=llm,
    )
    logger.info("Hybrid query engine ready (dense + BM25 → RRF → reranker → LLM).")
    return query_engine
