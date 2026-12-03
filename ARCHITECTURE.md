# Architecture and Runtime Notes

Palm Mind keeps the existing FastAPI service layout. Routes coordinate requests, services own integrations and processing, Pydantic models validate API data, and SQLAlchemy models store document and booking metadata.

## Request flows

### Document upload

1. The API validates the filename, extension, and nonempty upload.
2. PDF text is extracted page by page. TXT and PDF text are normalized for Unicode and whitespace while paragraph breaks are retained.
3. Each page is chunked with the configured strategy, chunk size, and overlap. PDF chunks retain their original one-based page number.
4. A SHA-256 fingerprint of file type and uploaded bytes is checked in SQLite. If it already exists, the API returns the stored document metadata without regenerating embeddings.
5. New chunks are embedded in one batch and upserted to Qdrant. SQLite stores the document row and fingerprint.

The fingerprint column is nullable so older rows remain valid. On startup, the application adds the column and a unique index to an existing SQLite `documents` table. The migration is idempotent. Qdrant point IDs are stable for each document and chunk index.

### Chat

1. Redis provides the latest conversation history and any partially collected booking state.
2. Booking requests continue through the existing extraction and SQLite booking flow.
3. Other messages are embedded and searched in Qdrant using `RETRIEVAL_LIMIT`. An optional `document_ids` list filters results to selected documents.
4. The API builds source markers from retrieved document, chunk, and page metadata. Retrieved text is treated as untrusted input in the system prompt.
5. When no chunks are returned, the API responds with a fixed insufficient-evidence message and skips the LLM call. Otherwise, the answer must use at least one retrieved marker; unknown markers or missing citations are replaced with the same fallback.
6. The response returns source metadata separately so clients can show filenames, chunk indexes, scores, and PDF page numbers.

Redis keeps at most 20 history messages per conversation. The answer prompt uses the latest 10. Conversation and partial booking state expire according to `REDIS_CONVERSATION_TTL`.

## Persistence and failures

- SQLite stores document fingerprints and interview bookings.
- Qdrant stores vectors and chunk payloads.
- Redis stores conversation history and incomplete booking fields.
- Groq generates answers and extracts booking details; sentence-transformers generates embeddings locally.
- A vector write failure rolls back the pending SQLite document transaction. SQLite and Qdrant do not share a distributed transaction, so operators should use the dependency health endpoint to detect outages.
- `/health` checks that the API process responds. `/health/dependencies` reports Qdrant and Redis readiness and whether an LLM key is configured; it does not expose credentials.
- Chat dependency failures return HTTP 503 with a safe detail. Invalid requests and uploads return validation or client errors; embedding provider failures return HTTP 502.

## Configuration

`CHUNK_SIZE` and `CHUNK_OVERLAP` are character counts. The overlap must be smaller than the size. `RETRIEVAL_LIMIT` controls the number of Qdrant results. `LLM_TIMEOUT_SECONDS` controls the Groq request timeout. `EMBEDDING_DIMENSION` must match the selected model and the Qdrant collection's vector width. `.env.example` lists the supported variables and defaults.

## Current limits

- PDF processing extracts embedded text; scanned pages need OCR, which is not included.
- If the embedding dimension changes, use a new or recreated Qdrant collection. Existing vectors cannot be mixed with vectors from a different embedding space.
- Relevance is based on Qdrant's cosine ranking and configured top-k. There is no calibrated minimum score because no evaluation corpus currently supports a reliable threshold.
- Citation checks confirm that cited markers came from retrieved chunks. They cannot prove that every generated sentence is entailed by the cited text.
- The API has no user authentication or per-user document isolation. Document ID filtering is a retrieval option, not an authorization boundary.
- Unit and API tests mock external services. A live end-to-end run requires Qdrant, Redis, a Groq key, and the local embedding model.
