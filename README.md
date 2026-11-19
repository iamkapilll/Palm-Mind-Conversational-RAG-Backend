# Palm Mind RAG Backend

Palm Mind RAG is a backend-only conversational retrieval-augmented generation API. It accepts PDF and TXT knowledge documents, stores their embeddings in Qdrant, and answers questions with a configurable Groq LLM. SQLite stores document and interview-booking metadata; Redis stores conversation history.

## Architecture

```text
FastAPI
  |-- POST /documents/upload
  |     extraction -> chunking -> embeddings -> Qdrant + SQLite metadata
  |
  `-- POST /chat
        Redis history -> query embedding -> Qdrant retrieval -> Groq answer
        `-- optional booking extraction -> Pydantic validation -> SQLite
```

## Requirements

- Python 3.12 or newer
- A local Qdrant instance or a Qdrant Cloud cluster
- Redis running at the configured URL
- A Groq API key for chat and booking extraction

The default `QDRANT_URL` points to a local Qdrant instance at `http://localhost:6333`. To use Qdrant Cloud, set `QDRANT_URL` to your cluster URL and store its `QDRANT_API_KEY` only in your local `.env` file. Keep real API keys out of Git; `.env.example` contains placeholders only and is safe to commit.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `QDRANT_URL`, `QDRANT_API_KEY`, and `LLM_API_KEY` in `.env`. The default embedding model is downloaded by `sentence-transformers` on first use. Never copy real keys into `.env.example` or the README.

Start the API:

```powershell
uvicorn app.main:app --reload
```

Open Swagger at `http://127.0.0.1:8000/docs`.

## Configuration

| Variable | Purpose |
| --- | --- |
| `APP_NAME` / `APP_VERSION` | API title and version |
| `DEBUG` | Enable FastAPI debug responses; defaults to `False` |
| `DATABASE_URL` | SQLAlchemy database URL; defaults to local SQLite |
| `QDRANT_URL` | Hosted Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Qdrant Cloud API key stored locally in `.env` |
| `QDRANT_COLLECTION` | Vector collection name |
| `REDIS_URL` | Redis connection URL |
| `REDIS_CONVERSATION_TTL` | Conversation expiry in seconds |
| `LLM_PROVIDER` / `LLM_MODEL` / `LLM_API_KEY` | LLM selection and credentials; current Groq model is `openai/gpt-oss-20b` |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | Local embedding configuration |
| `RETRIEVAL_LIMIT` | Number of chunks returned per query |

Blank model values are normalized to the defaults shown in `.env.example`.

## API

### Health

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/health/dependencies
```

The dependency endpoint reports Qdrant and Redis readiness and whether an LLM key is configured. It never returns credential values.

### Upload a document

`POST /documents/upload` accepts `.pdf` or `.txt` and the `chunking_strategy` form value `recursive` or `fixed`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents/upload `
  -F "file=@test_document.txt" `
  -F "chunking_strategy=recursive"
```

The response contains the document ID, filename, file type, strategy, chunk count, and ingestion status message. Qdrant payloads include document ID, filename, chunk index, strategy, and chunk text.

### Ask a question

`POST /chat` requires a stable conversation ID so Redis can maintain multi-turn history.

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d '{"conversation_id":"demo","message":"What does the document say about RAG?"}'
```

The response includes the grounded answer and retrieved source metadata. If a message requests an interview, the LLM extracts name, email, date, and time; only complete valid bookings are stored in SQLite. Missing fields are returned to the user for completion.

## Testing

The tests use Python's built-in runner and do not require live external services for validation/error-path coverage:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

For a real end-to-end check, start Qdrant and Redis, configure `LLM_API_KEY`, start the API, upload `test_document.txt`, then call `/chat`. If Qdrant is unavailable, ingestion returns a 503. Missing LLM or Redis configuration returns a 503 from chat without exposing credentials or stack traces.

## Project layout

```text
app/
  api/          FastAPI routes
  core/         environment-backed settings
  database/     SQLAlchemy engine and sessions
  models/       document and booking tables
  schemas/      request and response models
  services/     extraction, chunking, embeddings, retrieval, memory, LLM
tests/          focused service and API tests
PRD.md         product requirements
```
