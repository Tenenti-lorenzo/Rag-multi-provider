# High-Precision RAG System

Python pipeline for ingesting and querying **100,000+ long, highly similar documents** with maximum retrieval precision.

## Architecture

```
Documents → Deduplication (MinHash LSH)
          → 3-level Hierarchical Chunking
              Level 0: 2048 tokens  ← context sent to LLM
              Level 1:  512 tokens  ← sub-section
              Level 2:  128 tokens  ← paragraph, indexed & searched
          → Dense Embeddings (BAAI/bge-large-en-v1.5) → Qdrant
          → Sparse BM25 nodes  (persisted to disk)
                 ↓
Query → Dense ANN (Qdrant, top-20)  ─┐
      → BM25 sparse   (top-20)       ─┤ Reciprocal Rank Fusion
                                      ↓
      → Parent-chunk walk-up (128 → 2048 tokens for LLM context)
      → Cross-Encoder Reranking (ms-marco, top-5)
      → LLM Answer Generation (GPT-4o)
```

## Setup

### Prerequisites
- [uv](https://github.com/astral-sh/uv) ≥ 0.4
- [Docker](https://www.docker.com/) (for Qdrant)
- Python 3.11+

### Install dependencies

```bash
uv sync
```

### Configure environment

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI key |
| `QDRANT_URL` | Qdrant instance URL (default: `http://localhost:6333`) |
| `COLLECTION_NAME` | Qdrant collection name |

### Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Usage

### Ingest documents

Place your documents (PDF, DOCX, TXT, …) in `./data`, then:

```bash
uv run python -m src.main ingest --data-dir ./data
```

### Query

```bash
uv run python -m src.main query "What is the contract duration?"
```

## Run tests

```bash
uv run pytest
```

## Project Structure

```
src/
  config.py        # Pydantic settings (loaded from .env)
  ingestion.py     # Load → Deduplicate → Chunk → Index
  query_engine.py  # Retriever → Reranker → LLM
  main.py          # CLI entry point
tests/
  test_ingestion.py
data/              # Put your documents here
```

## Key Design Decisions

| Concern | Solution |
|---|---|
| 100k+ long docs | 3-level hierarchical chunking (2048 / 512 / 128 tokens) |
| High similarity | MinHash LSH deduplication before indexing |
| Recall | Hybrid search: dense (Qdrant HNSW) + sparse (BM25) |
| Fusion | Reciprocal Rank Fusion (RRF, k=60) |
| Precision | Cross-encoder reranking (ms-marco, top-5) |
| LLM context | Parent-chunk walk-up: leaf (128t) → root (2048t) |
| Scale | Qdrant with HNSW index |
