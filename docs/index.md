# High-Precision RAG System

Sistema RAG (Retrieval-Augmented Generation) ad alta precisione progettato per indicizzare e interrogare **100.000+ documenti lunghi e altamente simili**.

---

## Caratteristiche principali

| Feature | Dettaglio |
|---|---|
| **Ingestion** | LlamaIndex + sentence-transformers |
| **Vector Store** | Qdrant (ANN ad alta precisione) |
| **Chunking** | Gerarchico a 3 livelli (2048 → 512 → 256 token) |
| **Retrieval** | Dense (Qdrant) + Sparse (BM25) → RRF Fusion |
| **Reranker** | Qwen3-Reranker via Ollama (yes/no prob) |
| **LLM** | LiteLLM → Ollama / OpenAI / Anthropic (configurabile) |
| **Deduplication** | MinHash LSH (soglia configurabile) |

---

## Installazione rapida

```bash
# Clona e installa le dipendenze
git clone https://github.com/your-org/test_pz
cd test_pz
uv sync

# Configura le variabili d'ambiente
cp .env.example .env
# Modifica .env con i tuoi parametri

# Indicizza i documenti
uv run python -m src.main ingest --data-dir ./data

# Fai una query
uv run python -m src.main query "Qual è la durata del contratto?"
```

---

## Navigazione

- **[Architettura](architecture.md)** — Panoramica del sistema e diagramma dei componenti
- **[Guida Rapida](quickstart.md)** — Installazione e primo utilizzo
- **[Configurazione](configuration.md)** — Tutte le variabili configurabili via `.env`
- **[Pipeline](pipeline.md)** — Dettaglio delle fasi di ingestion e query
- **[API Reference](api/config.md)** — Documentazione auto-generata dai moduli Python
