# Architettura

## Panoramica

Il sistema è composto da due pipeline distinte: **Ingestion** e **Query**.

```mermaid
flowchart TD
    subgraph INGESTION["🗄️ Pipeline Ingestion"]
        A[Documenti su disco\n./data/] --> B[SimpleDirectoryReader\nPDF, DOCX, TXT]
        B --> C[Deduplicazione\nMinHash LSH]
        C --> D[Chunking Gerarchico\n3 livelli]
        D --> E[Leaf nodes → Qdrant\nDense Index]
        D --> F[Leaf nodes → disco\nBM25 Sparse Index]
    end

    subgraph QUERY["🔍 Pipeline Query"]
        G[Query utente] --> H[Dense Retriever\nQdrant ANN]
        G --> I[Sparse Retriever\nBM25 in-memory]
        H --> J[RRF Fusion\nReciprocal Rank Fusion]
        I --> J
        J --> K[Parent-chunk Replacement\ncontesto 512 token]
        K --> L[Qwen3 Reranker\nvia Ollama yes/no]
        L --> M[LLM Answer\nLiteLLM → Ollama/OpenAI/Anthropic]
    end

    E -.->|query time| H
    F -.->|query time| I
```

---

## Componenti

### `src/config.py` — Configurazione centralizzata

Gestisce tutti i parametri tramite `pydantic-settings`. I valori vengono letti da `.env` o variabili d'ambiente.

### `src/ingestion.py` — Pipeline di ingestion

Responsabile di:

1. **Caricamento** documenti da disco (PDF, DOCX, TXT, Markdown…)
2. **Deduplicazione** con MinHash LSH per evitare ridondanza
3. **Chunking gerarchico** a 3 livelli:
   - Livello 0: 2048 token — contesto radice (metadato)
   - Livello 1: 512 token — sezione (usata come contesto LLM)
   - Livello 2: 256 token — paragrafo (indicizzato e ricercato)
4. **Indicizzazione densa** in Qdrant (leaf nodes)
5. **Persistenza sparse** su disco (pickle) per BM25 a query time

### `src/query_engine.py` — Engine di interrogazione

Costruisce la pipeline di retrieval in 5 stadi:

| Stadio | Componente | Scopo |
|---|---|---|
| 1 | `VectorIndexRetriever` | Dense ANN top-k da Qdrant |
| 2 | `BM25Retriever` | Sparse keyword top-k da disco |
| 3 | `HybridRetriever` (RRF) | Fusione dei due ranking |
| 4 | `MetadataReplacementPostProcessor` | Sostituisce chunk piccolo con parent da 512 token |
| 5 | `Qwen3Reranker` | Reranking con LLM locale via Ollama |

### `src/main.py` — CLI

Espone due sottocomandi:

```
uv run python -m src.main ingest --data-dir ./data
uv run python -m src.main query "Domanda in linguaggio naturale"
```

---

## Scelte di design chiave

### Small-chunk + Parent retrieval
I chunk piccoli (256 token) garantiscono alta precisione nel retrieval; il parent da 512 token viene iniettato come contesto al LLM, bilanciando recall e qualità della risposta.

### Reciprocal Rank Fusion (RRF)
Combina i risultati di dense (semantico) e sparse (keyword) senza richiedere normalizzazione degli score. La costante `rrf_k=60` smussa la fusione evitando dipendenza eccessiva dal rank 1.

### Qwen3-Reranker via Ollama
Il reranker usa un prompt yes/no per determinare la rilevanza documento-query. Gira localmente tramite Ollama, eliminando dipendenze cloud nel secondo stadio di filtraggio.

### Embedding multi-provider
Il factory `get_embed_model()` supporta: Ollama, HuggingFace, OpenAI, Cohere, Amazon Bedrock — selezionabile da `.env` senza modificare il codice.
