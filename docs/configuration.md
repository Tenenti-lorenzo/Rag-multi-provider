# Configurazione

Tutti i parametri vengono letti da variabili d'ambiente o da un file `.env` nella root del progetto, tramite `pydantic-settings`.

---

## File `.env` di esempio

```dotenv
# ── Embedding ──────────────────────────────────────────────
# Provider: ollama | huggingface | openai | cohere | bedrock
EMBED_PROVIDER=ollama
EMBED_MODEL=BAAI/bge-large-en-v1.5

# Solo per Bedrock
EMBED_AWS_REGION=us-east-1

# ── Reranker ───────────────────────────────────────────────
RERANK_MODEL=dengcao/Qwen3-Reranker-0.6B
RERANK_TOP_N=5

# ── Chunking gerarchico ────────────────────────────────────
# Dimensioni in token dei 3 livelli: [radice, sezione, paragrafo]
CHUNK_SIZES=[2048,512,256]

# ── Retrieval ──────────────────────────────────────────────
SIMILARITY_TOP_K=20
SPARSE_TOP_K=20
RRF_K=60

# ── Deduplicazione ─────────────────────────────────────────
DEDUP_THRESHOLD=0.85

# ── Qdrant ─────────────────────────────────────────────────
QDRANT_URL=http://localhost:6333
COLLECTION_NAME=rag_docs
SPARSE_COLLECTION_NAME=rag_docs_sparse

# ── LLM ────────────────────────────────────────────────────
# Prefisso LiteLLM: "ollama/llama3", "gpt-4o", "anthropic/claude-3-5-sonnet-20241022", ecc.
LLM_MODEL=ollama/llama3
LLM_API_BASE=http://localhost:11434
LLM_API_KEY=
```

---

## Riferimento parametri

### Embedding

| Parametro | Default | Descrizione |
|---|---|---|
| `EMBED_PROVIDER` | `ollama` | Provider: `ollama`, `huggingface`, `openai`, `cohere`, `bedrock` |
| `EMBED_MODEL` | `BAAI/bge-large-en-v1.5` | Nome del modello per il provider scelto |
| `EMBED_AWS_REGION` | `us-east-1` | Regione AWS (solo per Bedrock) |

**Esempi modelli per provider:**

| Provider | Esempio modello |
|---|---|
| `ollama` | `BAAI/bge-large-en-v1.5` |
| `huggingface` | `sentence-transformers/all-MiniLM-L6-v2` |
| `openai` | `text-embedding-3-small` |
| `cohere` | `embed-multilingual-v3.0` |
| `bedrock` | `amazon.titan-embed-text-v2:0` |

### Reranker

| Parametro | Default | Descrizione |
|---|---|---|
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Modello Ollama usato come reranker yes/no |
| `RERANK_TOP_N` | `5` | Numero di documenti restituiti dopo il reranking |

### Chunking

| Parametro | Default | Descrizione |
|---|---|---|
| `CHUNK_SIZES` | `[2048, 512, 256]` | Token per i 3 livelli gerarchici (radice → sezione → paragrafo) |

### Retrieval

| Parametro | Default | Descrizione |
|---|---|---|
| `SIMILARITY_TOP_K` | `20` | Top-k per il retrieval denso (Qdrant) |
| `SPARSE_TOP_K` | `20` | Top-k per il retrieval sparso (BM25) |
| `RRF_K` | `60` | Costante RRF — valori più alti = fusione più uniforme |

### Deduplicazione

| Parametro | Default | Descrizione |
|---|---|---|
| `DEDUP_THRESHOLD` | `0.85` | Soglia Jaccard similarità per MinHash LSH (0–1) |

### Qdrant

| Parametro | Default | Descrizione |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | URL del server Qdrant |
| `COLLECTION_NAME` | `rag_docs` | Nome della collezione vettoriale |
| `SPARSE_COLLECTION_NAME` | `rag_docs_sparse` | Nome collezione per indice sparso |

### LLM

| Parametro | Default | Descrizione |
|---|---|---|
| `LLM_MODEL` | `ollama/llama3` | Modello LiteLLM (prefisso provider incluso) |
| `LLM_API_BASE` | `http://localhost:11434` | Base URL API (usato da Ollama) |
| `LLM_API_KEY` | *(vuoto)* | API key per OpenAI / Anthropic / Cohere |

!!! tip "LiteLLM model strings"
    LiteLLM accetta stringhe nel formato `provider/model`:
    
    - Ollama locale: `ollama/llama3`, `ollama/mistral`
    - OpenAI: `gpt-4o`, `gpt-4o-mini`
    - Anthropic: `anthropic/claude-3-5-sonnet-20241022`
    - Azure: `azure/gpt-4o`
