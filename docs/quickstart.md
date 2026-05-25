# Guida Rapida

## Prerequisiti

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Qdrant](https://qdrant.tech/) in esecuzione localmente (o remoto)
- [Ollama](https://ollama.com/) (opzionale, per LLM e embedding locali)

---

## 1. Installazione

```bash
git clone https://github.com/your-org/test_pz
cd test_pz
uv sync
```

---

## 2. Configurazione

Crea il file `.env` nella root del progetto:

```bash
cp .env.example .env
```

Modifica `.env` con i tuoi parametri. Esempio minimo per uso locale con Ollama:

```dotenv
EMBED_PROVIDER=ollama
EMBED_MODEL=BAAI/bge-large-en-v1.5
LLM_MODEL=ollama/llama3
LLM_API_BASE=http://localhost:11434
QDRANT_URL=http://localhost:6333
```

Esempio con OpenAI:

```dotenv
EMBED_PROVIDER=openai
EMBED_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o
LLM_API_KEY=sk-...
QDRANT_URL=http://localhost:6333
```

Per tutte le opzioni di configurazione vedi la pagina [Configurazione](configuration.md).

---

## 3. Avvio di Qdrant

```bash
# Con Docker
docker run -p 6333:6333 -v $(pwd)/storage/qdrant:/qdrant/storage qdrant/qdrant
```

---

## 4. Indicizzazione dei documenti

Posiziona i documenti (PDF, DOCX, TXT, Markdown) nella cartella `./data/` ed esegui:

```bash
uv run python -m src.main ingest --data-dir ./data
```

L'ingestion:
- Rimuove i duplicati con MinHash LSH
- Crea chunks gerarchici a 3 livelli
- Indicizza i leaf nodes in Qdrant
- Salva i leaf nodes su disco per BM25

---

## 5. Query

```bash
uv run python -m src.main query "Qual è la durata del contratto?"
```

Output di esempio:

```
============================================================
La durata del contratto è di 36 mesi a partire dalla data
di firma, con possibilità di rinnovo tacito per ulteriori
12 mesi salvo disdetta scritta con 60 giorni di preavviso.
============================================================
```

---

## 6. Test

```bash
uv run pytest tests/ -v
```

---

## Uso programmatico

```python
from src.ingestion import build_index
from src.query_engine import build_query_engine

# Indicizza
index = build_index("./data")

# Costruisci l'engine (riusa l'indice appena creato)
engine = build_query_engine(index=index)

# Interroga
response = engine.query("Quali sono le penali previste?")
print(response)
```
