# Palm Mind RAG Backend — Product Requirements Document

## 1. Project Overview

Palm Mind RAG Backend is a backend-only AI application built for the Palm Mind AI/ML Intern technical assignment.

The system provides two main REST APIs:

1. Document Ingestion API
2. Conversational RAG API

The application allows users to upload PDF/TXT documents, process them into vector embeddings, store those embeddings in Qdrant, and ask questions against the uploaded knowledge.

The conversational API maintains multi-turn conversation history using Redis and also supports interview booking through structured LLM extraction.

---

## 2. Objectives

The system should:

* Provide clean REST APIs using FastAPI.
* Accept PDF and TXT documents.
* Extract text from uploaded documents.
* Support two selectable chunking strategies.
* Generate embeddings for document chunks.
* Store embeddings in Qdrant.
* Store document metadata in SQLite.
* Retrieve relevant document chunks for user questions.
* Generate answers using an LLM.
* Maintain multi-turn conversation memory using Redis.
* Extract interview booking information using an LLM.
* Validate booking information using Pydantic.
* Store interview bookings in SQLite.
* Provide API documentation through Swagger/OpenAPI.
* Follow clean, modular, typed Python code.

---

## 3. Functional Requirements

### 3.1 Document Ingestion API

The API must allow a user to upload a `.pdf` or `.txt` file.

The ingestion pipeline should:

```text
Upload File
    ↓
Validate File Type
    ↓
Extract Text
    ↓
Chunk Text
    ↓
Generate Embeddings
    ↓
Store Vectors in Qdrant
    ↓
Store Document Metadata in SQLite
    ↓
Return Ingestion Result
```

The user must be able to select one of two chunking strategies.

The ingestion response should provide useful information such as:

* document ID
* filename
* file type
* number of chunks
* chunking strategy
* ingestion status

---

### 3.2 Conversational RAG API

The API must accept a user's message and use the uploaded documents as the knowledge source.

The RAG pipeline should be custom-built and must not use `RetrievalQAChain`.

The expected flow is:

```text
User Message
    ↓
Load Conversation History from Redis
    ↓
Create/Search Query
    ↓
Generate Query Embedding
    ↓
Search Qdrant
    ↓
Retrieve Relevant Chunks
    ↓
Build LLM Prompt
    ↓
Generate Answer
    ↓
Store Conversation in Redis
    ↓
Return Answer
```

The API must support multiple messages within the same conversation.

---

### 3.3 Interview Booking

The conversational API should support interview booking requests.

When a user provides booking information, the LLM should extract:

* name
* email
* date
* time

The extracted information must be validated using Pydantic.

Expected flow:

```text
User Message
    ↓
LLM Structured Extraction
    ↓
Pydantic Validation
    ↓
Check Required Fields
    ↓
Store Booking in SQLite
    ↓
Return Booking Confirmation
```

If required information is missing or invalid, the API should ask the user for the missing information instead of creating an incomplete booking.

---

## 4. Non-Functional Requirements

### 4.1 Backend

* Python
* FastAPI
* REST API
* Pydantic
* Type hints throughout the application

### 4.2 Vector Database

Qdrant will be used for vector storage and similarity search.

FAISS and Chroma must not be used.

### 4.3 Database

SQLite will be used for relational application data.

SQLite will store:

* document metadata
* interview booking information

SQLAlchemy will be used for database interaction.

### 4.4 Conversation Memory

Redis will be used for conversational memory.

Conversation history should be associated with a conversation/session identifier.

### 4.5 Document Processing

Supported document formats:

* PDF
* TXT

PDF text extraction will use `pypdf`.

TXT files will be processed using Python file handling.

### 4.6 Embeddings

A configurable embedding model will be used to generate vector representations for:

* document chunks
* user queries

### 4.7 LLM

An LLM API will be used for:

* RAG answer generation
* interview information extraction

The LLM provider should be configurable through environment variables.

---

## 5. Chunking Strategies

The system must support two selectable chunking strategies.

### Strategy 1 — Recursive Character Chunking

Text is divided into chunks using recursive separators while attempting to preserve meaningful text boundaries.

Example:

```text
Document
   ↓
Paragraphs
   ↓
Sentences
   ↓
Smaller chunks
```

### Strategy 2 — Fixed-Size Chunking

Text is divided into chunks based on a configured character/token size with optional overlap.

The selected strategy should be provided when calling the document ingestion API.

---

## 6. API Requirements

### Document Ingestion

Example endpoint:

```text
POST /documents/upload
```

The endpoint should accept:

* document file
* chunking strategy

---

### Conversational RAG

Example endpoint:

```text
POST /chat
```

The endpoint should accept:

* conversation/session ID
* user message

The response should contain:

* generated answer
* relevant source/document information where appropriate
* booking information when a booking is successfully created

---

## 7. Data Storage

### SQLite

Document metadata should contain information such as:

* document ID
* filename
* file type
* chunking strategy
* number of chunks
* created timestamp

Booking records should contain:

* booking ID
* name
* email
* interview date
* interview time
* created timestamp

### Qdrant

Each document chunk should be stored as a vector with associated payload metadata such as:

* document ID
* filename
* chunk ID
* chunk text
* chunking strategy

### Redis

Conversation history should be stored using a conversation/session identifier.

---

## 8. Error Handling

The API should handle common errors including:

* unsupported file type
* empty document
* failed text extraction
* invalid chunking strategy
* embedding failures
* vector database failures
* invalid booking information
* missing booking fields
* LLM failures
* database failures

Responses should use appropriate HTTP status codes and clear error messages.

---

## 9. Security and Configuration

Secrets must not be hard-coded in the source code.

Environment variables should be used for:

* LLM API keys
* Qdrant configuration
* Redis configuration
* embedding configuration

A `.env.example` file should document the required environment variables without containing real credentials.

---

## 10. Project Constraints

The implementation must:

* use FastAPI or a similar REST framework
* use Qdrant, Pinecone, Weaviate, or Milvus
* use Redis for chat memory
* store metadata/bookings in SQL or NoSQL
* support two selectable chunking strategies
* implement custom RAG
* not use `RetrievalQAChain`
* not use FAISS
* not use Chroma
* remain backend-only
* use clean modular architecture
* use type hints and annotations

---

## 11. Success Criteria

The project is considered complete when:

1. A PDF/TXT document can be uploaded successfully.
2. Text can be extracted from the document.
3. Either chunking strategy can be selected.
4. Embeddings are generated.
5. Vectors are stored in Qdrant.
6. Document metadata is stored in SQLite.
7. Users can ask questions about uploaded documents.
8. Relevant chunks are retrieved from Qdrant.
9. The LLM generates an answer using retrieved context.
10. Conversation history is maintained using Redis.
11. Multiple messages can be handled within a conversation.
12. Interview details can be extracted from natural language.
13. Booking information is validated.
14. Valid bookings are stored in SQLite.
15. APIs are testable through Swagger/Postman.
16. The repository can be cloned and run by another developer using the README instructions.
