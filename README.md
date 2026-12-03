# Palm Mind RAG Backend

Palm Mind RAG is a backend-only conversational retrieval-augmented generation API. It accepts PDF and TXT knowledge documents, stores their embeddings in Qdrant, and answers questions with a configurable Groq LLM. SQLite stores document and interview-booking metadata; Redis stores conversation history.

See [ARCHITECTURE.md](ARCHITECTURE.md) for request flows, persistence behavior, and current limitations.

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
| `LLM_TIMEOUT_SECONDS` | Per-request Groq timeout in seconds; defaults to `30` |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | Local embedding configuration |
| `EMBEDDING_DIMENSION` | Expected vector width; defaults to `384` for `all-MiniLM-L6-v2` |
| `RETRIEVAL_LIMIT` | Number of chunks returned per query |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Character limits used by fixed and recursive chunking; overlap must be smaller than the chunk size |

Blank model values are normalized to the defaults shown in `.env.example`.
When selecting another embedding model, set `EMBEDDING_DIMENSION` to its output width and use a new or recreated Qdrant collection if the width differs from the collection's existing vectors.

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

The response contains the document ID, filename, file type, strategy, chunk count, and ingestion status message. Uploading identical bytes with the same file type returns the existing document instead of embedding it again. Qdrant payloads include document ID, filename, chunk index, strategy, and chunk text; PDF chunks also retain their original page number. Existing SQLite databases receive the fingerprint column and unique index when the API starts.

### Ask a question

`POST /chat` requires a stable conversation ID so Redis can maintain multi-turn history.

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d '{"conversation_id":"demo","message":"What does the document say about RAG?","document_ids":[12]}'
```

`document_ids` is optional. When present, it limits retrieval to those uploaded documents. The response includes the answer and source metadata, including PDF page numbers where available. The model must cite retrieved source markers; unknown or missing citations are replaced with an insufficient-evidence response. If retrieval returns no chunks, the API returns that response without calling the LLM. If a message requests an interview, the LLM extracts name, email, date, and time; only complete valid bookings are stored in SQLite. Missing fields are returned to the user for completion.

## Testing

The tests use Python's built-in runner and do not require live external services for validation/error-path coverage. To keep startup schema checks away from the configured application database, point this test run at in-memory SQLite:

```powershell
$env:DATABASE_URL = "sqlite://"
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
ARCHITECTURE.md runtime flows and operational limits
```
