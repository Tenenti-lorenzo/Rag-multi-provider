# High-Precision RAG System — Copilot Instructions

## Project Overview
Python RAG (Retrieval-Augmented Generation) pipeline designed to ingest and query **100,000+ long, highly similar documents** with maximum retrieval precision.

## Stack
- **Ingestion**: LlamaIndex + sentence-transformers (embeddings)
- **Vector Store**: Qdrant (supports large-scale, high-precision ANN search)
- **Reranker**: cross-encoder (ms-marco) for precision boost
- **LLM**: OpenAI GPT-4o (swappable with local model via Ollama)
- **Chunking**: Hierarchical / semantic chunking to handle long docs
- **Deduplication**: Near-duplicate detection before indexing

## Key Design Decisions
- Use **small chunks with parent-document retrieval** to balance recall and precision
- Apply **MMR (Maximal Marginal Relevance)** to reduce redundancy among similar docs
- Use **cross-encoder reranking** as a second-stage filter
- Store metadata (doc_id, source, date) for filtered retrieval

## Checklist
- [x] copilot-instructions.md created
- [x] Project scaffolded (uv + pyproject.toml)
- [x] Dependencies installed (`uv sync` — 127 packages)
- [x] Core modules implemented (config, ingestion, query_engine, main, tests)
- [x] README complete
