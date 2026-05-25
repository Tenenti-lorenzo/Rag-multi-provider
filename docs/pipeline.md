# Pipeline — Dettaglio tecnico

## Pipeline di Ingestion

```mermaid
sequenceDiagram
    participant CLI as CLI (src/main.py)
    participant ING as ingestion.py
    participant FS as File System
    participant QD as Qdrant
    participant BM as BM25 (disco)

    CLI->>ING: build_index(data_dir)
    ING->>FS: SimpleDirectoryReader.load_data()
    FS-->>ING: documenti raw
    ING->>ING: deduplicate() — MinHash LSH
    ING->>ING: build_hierarchical_nodes()
    Note over ING: 3 livelli: 2048→512→256 token
    ING->>QD: VectorStoreIndex(leaf_nodes)
    Note over QD: Embedding + inserimento vettori
    ING->>BM: pickle.dump(leaf_nodes)
    ING-->>CLI: VectorStoreIndex
```

### Fase 1 — Caricamento

`SimpleDirectoryReader` carica ricorsivamente tutti i file dalla directory specificata. Formati supportati: PDF, DOCX, TXT, Markdown, HTML e altri tramite plugin LlamaIndex.

### Fase 2 — Deduplicazione (MinHash LSH)

```python
lsh = MinHashLSH(threshold=0.85, num_perm=128)
```

- Ogni documento viene rappresentato da un **MinHash** a 128 permutazioni
- Se la similarità Jaccard con un documento già visto supera la soglia, il documento viene scartato
- Complessità: O(n) grazie all'LSH

### Fase 3 — Chunking Gerarchico

```
Documento
└── Livello 0 (2048 token) — radice / contesto completo
    ├── Livello 1 (512 token) — sezione
    │   ├── Livello 2 (256 token) — paragrafo ← indicizzato
    │   └── Livello 2 (256 token) — paragrafo ← indicizzato
    └── Livello 1 (512 token) — sezione
        └── Livello 2 (256 token) — paragrafo ← indicizzato
```

Solo i **leaf nodes** (livello 2) vengono indicizzati e cercati. Il livello 1 viene iniettato come contesto al LLM tramite `MetadataReplacementPostProcessor`.

### Fase 4 — Indicizzazione densa (Qdrant)

Ogni leaf node viene embedded e inserito nella collezione Qdrant. Tutti i nodi (tutti i livelli) vengono salvati nel docstore per il parent lookup a query time.

### Fase 5 — Persistenza BM25

I leaf nodes vengono serializzati su disco (`./storage/bm25_nodes.pkl`) per essere caricati a query time dal `BM25Retriever` senza re-embedding.

---

## Pipeline di Query

```mermaid
sequenceDiagram
    participant U as Utente
    participant QE as query_engine.py
    participant QD as Qdrant
    participant BM as BM25 (memoria)
    participant RRF as HybridRetriever (RRF)
    participant MR as MetadataReplacer
    participant RK as Qwen3Reranker
    participant LLM as LLM (LiteLLM)

    U->>QE: engine.query("domanda")
    QE->>QD: dense retrieve top-20
    QD-->>QE: nodi con score ANN
    QE->>BM: sparse retrieve top-20
    BM-->>QE: nodi con score BM25
    QE->>RRF: fusione con RRF (k=60)
    RRF-->>QE: lista fusa ordinata
    QE->>MR: sostituisci chunk con parent (512 token)
    MR-->>QE: nodi con contesto arricchito
    QE->>RK: reranking yes/no via Ollama
    RK-->>QE: top-5 nodi rilevanti
    QE->>LLM: genera risposta
    LLM-->>U: risposta in linguaggio naturale
```

### Stadio 1 & 2 — Retrieval ibrido

- **Dense**: embedding della query → ANN su Qdrant → top-20 per similarità coseno
- **Sparse**: tokenizzazione BM25 → top-20 per rilevanza keyword

### Stadio 3 — Reciprocal Rank Fusion

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

Dove $k=60$ è la costante di smoothing e $R$ è l'insieme dei ranking (dense + sparse).

### Stadio 4 — Parent-chunk Replacement

Il `MetadataReplacementPostProcessor` sostituisce ogni chunk da 256 token con il suo parent da 512 token memorizzato nei metadati. Il LLM riceve contesto più ampio senza penalizzare la precisione del retrieval.

### Stadio 5 — Reranking (Qwen3 via Ollama)

Il reranker invia per ogni nodo un prompt strutturato:

```
<Instruct>: Given a query and a document, determine if the document is
relevant to the query. Answer with 'yes' or 'no'.
<Query>: {query}
<Document>: {document}
<Response>:
```

- `yes` → score 1.0
- `no` → score 0.0
- risposta ambigua → score 0.5

I top-5 nodi per score vengono passati all'LLM.

### Stadio 6 — Generazione risposta

LiteLLM astrae il provider LLM: lo stesso codice funziona con Ollama, OpenAI, Anthropic, Azure e altri, cambiando solo la stringa `LLM_MODEL` in `.env`.
