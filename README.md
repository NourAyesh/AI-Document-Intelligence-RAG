# AI Document Intelligence RAG

A multilingual AI-powered document assistant built
with Retrieval-Augmented Generation (RAG), local
LLM inference, FastAPI, and React.

## Features

- Arabic and English question answering
- Hybrid semantic and BM25 retrieval
- FAISS vector search
- Evidence-based source ranking
- Duplicate document filtering
- Local GGUF inference using llama.cpp
- Spatial numerical extraction
- Structured legal field extraction
- Document citations and page references
- Role-based access control
- Authentication and chat history
- React-based dashboard
- FastAPI backend

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, JavaScript, CSS |
| Backend | Python, FastAPI |
| LLM | Qwen 2.5 1.5B Instruct GGUF |
| Inference | llama.cpp |
| Embeddings | Multilingual E5 Base |
| Vector Database | FAISS |
| Keyword Search | BM25 |
| Database | SQLite |

## Architecture

User Question
    -> Query Expansion
    -> Hybrid Retrieval
    -> Evidence Ranking
    -> Answer Generation
    -> Source Citations

## Frontend Setup

```bash
cd frontend
npm ci
npm run build
```

## Python Dependencies

```bash
pip install -r requirements.txt
```

## Project Status

This project is a functional research prototype.

The frontend build has been tested successfully.
Standalone backend initialization and public demo
data integration are still under development.

## Privacy

This repository excludes private documents,
production databases, user credentials, chat
histories, vector indexes, and model weights.

## Roadmap

- Standalone initialization
- Permanent document upload
- Automatic vector indexing
- Word and Excel support
- Improved Arabic OCR
- Semantic answer verification
- Document-level access control
- Production deployment
