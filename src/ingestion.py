"""
Ingestion pipeline:
  Load → Deduplicate → 3-level Hierarchical Chunking → Dense index (Qdrant)
                                                      → Sparse index (BM25, on-disk)

Hierarchy levels (configurable via chunk_sizes in Settings):
  Level 0 — 2048 tokens  (full section, used as context replacement)
  Level 1 —  512 tokens  (sub-section)
  Level 2 —  128 tokens  (paragraph, actually indexed & searched)
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

from datasketch import MinHash, MinHashLSH
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from loguru import logger
from qdrant_client import QdrantClient
from tqdm import tqdm

from src.config import Settings

settings = Settings()

# ---------------------------------------------------------------------------
# Embedding factory — selects provider from Settings.embed_provider
# ---------------------------------------------------------------------------
# Supported providers:
#   "ollama"       — local Ollama server  (default)
#   "huggingface"  — sentence-transformers via HuggingFace (CPU/GPU, no API key)
#   "openai"       — OpenAI text-embedding-* models
#   "cohere"       — Cohere embed-* models (requires COHERE_API_KEY in .env)
#   "bedrock"      — Amazon Bedrock (requires AWS credentials in env)

_embed_model = None


def get_embed_model(force_new: bool = False):
    """
    Lazy singleton factory: returns the embedding model configured in Settings.
    Set force_new=True to re-instantiate (e.g. in tests).
    """
    global _embed_model
    if _embed_model is not None and not force_new:
        return _embed_model

    provider = settings.embed_provider.lower()
    model_name = settings.embed_model

    if provider == "ollama":
        from llama_index.embeddings.ollama import OllamaEmbedding
        _embed_model = OllamaEmbedding(
            model_name=model_name,
            base_url=settings.llm_api_base,
        )

    elif provider == "huggingface":
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        _embed_model = HuggingFaceEmbedding(
            model_name=model_name,
            embed_batch_size=64,
        )

    elif provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding
        _embed_model = OpenAIEmbedding(
            model=model_name,                      # e.g. "text-embedding-3-small"
            api_key=settings.llm_api_key or None,
        )

    elif provider == "cohere":
        from llama_index.embeddings.cohere import CohereEmbedding
        _embed_model = CohereEmbedding(
            model_name=model_name,                 # e.g. "embed-multilingual-v3.0"
            api_key=settings.llm_api_key,
            input_type="search_document",          # switch to "search_query" at query time
        )

    elif provider == "bedrock":
        from llama_index.embeddings.bedrock import BedrockEmbedding
        _embed_model = BedrockEmbedding(
            model=model_name,                      # e.g. "amazon.titan-embed-text-v2:0"
            region_name=settings.embed_aws_region,
        )

    else:
        raise ValueError(
            f"Unknown embed_provider '{provider}'. "
            "Choose one of: ollama, huggingface, openai, cohere, bedrock."
        )

    logger.info(f"Embedding model: provider={provider}  model={model_name}")
    return _embed_model


# Keep old private name as alias for backward compatibility
_get_embed_model = get_embed_model

# Path where leaf nodes are persisted for BM25 re-use
BM25_NODES_PATH = Path("./storage/bm25_nodes.pkl")


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for word in text.lower().split():
        m.update(word.encode())
    return m


def deduplicate(documents, threshold: float = 0.85) -> list:
    """Remove near-duplicate documents using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    unique_docs = []
    for doc in tqdm(documents, desc="Deduplicating"):
        m = _minhash(doc.text)
        key = hashlib.md5(doc.text[:200].encode()).hexdigest()
        if not lsh.query(m):
            lsh.insert(key, m)
            unique_docs.append(doc)
    logger.info(f"Deduplication: {len(documents)} → {len(unique_docs)} docs")
    return unique_docs


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def build_hierarchical_nodes(documents) -> tuple[list[BaseNode], list[BaseNode]]:
    """
    Parse documents into a 3-level hierarchy.

    Returns:
        all_nodes   — every node at every level (stored in docstore for parent lookup)
        leaf_nodes  — smallest chunks (level 2) that are actually indexed
    """
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=settings.chunk_sizes  # e.g. [2048, 512, 128]
    )
    all_nodes = node_parser.get_nodes_from_documents(documents, show_progress=True)
    leaf_nodes = get_leaf_nodes(all_nodes)
    logger.info(
        f"Hierarchy: {len(all_nodes)} total nodes | {len(leaf_nodes)} leaf nodes "
        f"(chunk_sizes={settings.chunk_sizes})"
    )
    return all_nodes, leaf_nodes


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_index(data_dir: str | Path) -> VectorStoreIndex:
    """
    Full ingestion pipeline:
      1. Load documents from disk
      2. Deduplicate (MinHash LSH)
      3. Build 3-level hierarchical nodes
      4. Index leaf nodes into Qdrant (dense)
      5. Persist leaf nodes to disk for BM25 (sparse) at query time
    """
    logger.info(f"Loading documents from {data_dir}")
    documents = SimpleDirectoryReader(str(data_dir), recursive=True).load_data()
    logger.info(f"Loaded {len(documents)} raw documents")

    documents = deduplicate(documents, threshold=settings.dedup_threshold)

    all_nodes, leaf_nodes = build_hierarchical_nodes(documents)

    # --- Dense index: Qdrant ---
    client = QdrantClient(url=settings.qdrant_url)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.collection_name,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # Add ALL nodes to the docstore so parent chunks are retrievable
    storage_context.docstore.add_documents(all_nodes)

    index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        embed_model=_get_embed_model(),
        show_progress=True,
    )

    # --- Sparse index: persist leaf nodes for BM25 retriever ---
    BM25_NODES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_NODES_PATH, "wb") as f:
        pickle.dump(leaf_nodes, f)
    logger.info(f"Leaf nodes saved for BM25 → {BM25_NODES_PATH}")

    logger.success("Indexing complete (dense + sparse ready).")
    return index


def load_leaf_nodes() -> list[BaseNode]:
    """Load persisted leaf nodes for BM25 sparse retrieval."""
    if not BM25_NODES_PATH.exists():
        raise FileNotFoundError(
            f"BM25 nodes not found at {BM25_NODES_PATH}. Run ingestion first."
        )
    with open(BM25_NODES_PATH, "rb") as f:
        return pickle.load(f)
