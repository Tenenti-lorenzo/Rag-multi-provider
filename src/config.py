"""
Centralised settings loaded from .env or environment variables.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Embeddings
    # Provider: "ollama" | "huggingface" | "openai" | "cohere" | "bedrock"
    embed_provider: str = "ollama"
    embed_model: str = "BAAI/bge-large-en-v1.5"
    # Cohere / Bedrock specifics (ignored by other providers)
    embed_aws_region: str = "us-east-1"

    # Reranker
    # Provider: "ollama" | "cohere" | "bedrock" | "flag" (FlagEmbedding cross-encoder, local)
    rerank_provider: str = "ollama"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5

    # Hierarchical chunking — 3 levels: document → section → paragraph
    # Level 0 (root): full document context stored as metadata only
    # Level 1: large sections  (sent to LLM as context window)
    # Level 2: small paragraphs (indexed + searched)
    chunk_sizes: list[int] = [2048, 512, 256]

    # Retrieval
    similarity_top_k: int = 20     # dense first-stage recall
    sparse_top_k: int = 20         # BM25 first-stage recall
    rrf_k: int = 60                # RRF constant (higher = smoother fusion)

    # Deduplication
    dedup_threshold: float = 0.85

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "rag_docs"
    sparse_collection_name: str = "rag_docs_sparse"

    # LLM — usare prefisso LiteLLM: "ollama/llama3", "anthropic/claude-3-5-sonnet-20241022", "gpt-4o", ecc.
    llm_model: str = "ollama/llama3"
    llm_api_base: str = "http://localhost:11434"  # usato da Ollama; ignorato da Anthropic/OpenAI
    llm_api_key: str = ""  # API key per Anthropic / OpenAI (vuota per Ollama locale)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
