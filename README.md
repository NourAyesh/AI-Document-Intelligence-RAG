
# AI Document Intelligence RAG

### Multilingual AI-Powered Document Intelligence Platform

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)
![RAG](https://img.shields.io/badge/AI-RAG-purple)
![Qwen](https://img.shields.io/badge/LLM-Qwen_2.5-orange)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite)
![Status](https://img.shields.io/badge/Status-Prototype-yellow)

## Project Overview

AI Document Intelligence RAG is a multilingual
document question-answering platform designed to
transform unstructured documents into accessible,
searchable, and actionable knowledge.

The system combines Retrieval-Augmented Generation
(RAG), local Large Language Model inference,
semantic search, keyword retrieval, and structured
information extraction.

The platform is designed to improve information
access while maintaining document traceability
through source citations and page-level references.

## Key Features

- Multilingual question answering (Arabic & English)
- Retrieval-Augmented Generation (RAG)
- Hybrid semantic and keyword search
- FAISS vector similarity search
- BM25 keyword retrieval
- Multilingual query expansion
- Evidence-based retrieval ranking
- Duplicate passage and page filtering
- Local LLM inference
- Quantized GGUF model integration
- Spatial numerical information extraction
- Structured legal field extraction
- Document-level source citations
- Page numbers and supporting evidence
- Conservative handling of unsupported questions
- User authentication
- Role-based access control (RBAC)
- Persistent conversation history
- Audit logging
- Modern React dashboard
- REST API architecture

## System Architecture

```mermaid
flowchart TD
    A[User Interface - React] --> B[FastAPI Backend]
    B --> C[Authentication and Authorization]
    C --> D[Question Processing]
    D --> E[Multilingual Query Expansion]
    E --> F[Hybrid Retrieval]
    F --> G[FAISS Semantic Search]
    F --> H[BM25 Keyword Search]
    G --> I[Evidence Ranking]
    H --> I
    I --> J[Answer Routing]
    J --> K[Structured Field Extraction]
    J --> L[Local LLM Generation]
    K --> M[Evidence Consistency Checks]
    L --> M
    M --> N[Answer and Source Citations]
    N --> A
    B --> O[(SQLite Database)]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Frontend | React, JavaScript, CSS |
| Backend | FastAPI |
| API Server | Uvicorn |
| Large Language Model | Qwen 2.5 1.5B Instruct |
| Model Quantization | GGUF Q4_K_M |
| Inference Engine | llama.cpp |
| Embedding Model | Multilingual E5 Base |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| NLP | Sentence Transformers |
| Database | SQLite |
| Authentication | bcrypt |
| PDF Processing | PyMuPDF, PyPDF |
| OCR Technologies | Tesseract OCR |
| Development Environment | Google Colab |
| Version Control | Git & GitHub |

## RAG Pipeline

The retrieval and generation pipeline combines:

1. Question normalization
2. Multilingual query expansion
3. Semantic embedding generation
4. FAISS similarity search
5. BM25 keyword retrieval
6. Reciprocal rank fusion
7. Evidence-based ranking
8. Duplicate evidence filtering
9. Structured extraction or LLM generation
10. Evidence consistency checks
11. Source-linked response generation

## Intelligent Answer Routing

The system selects different processing strategies
depending on the question.

### Numerical Questions

Uses spatially extracted numerical information
to reduce incorrect associations between labels
and values.

### Structured Questions

Uses rule-based extraction for supported fields
such as registration numbers and dates.

### General Questions

Uses a local language model with retrieved
document evidence to generate concise answers.

## Security and Privacy

- Password hashing
- Role-based access control
- Session-based authentication
- Audit logging
- Local language model inference
- Private data separation
- Protected runtime files through .gitignore

This repository intentionally excludes:

- Private documents
- Production databases
- User credentials
- Conversation records
- Private vector indexes
- Document embeddings
- Model weights
- Confidential organizational information

## User Roles

| Role | Intended Access |
|---|---|
| Admin | System and user management |
| Operations | Document management |
| Employee | Knowledge search and question answering |

Document upload and document-level permissions
require further implementation.

## Project Structure

```text
AI-Document-Intelligence-RAG/
├── backend/
│   ├── api.py
│   └── rag_engine.py
├── frontend/
│   ├── src/
│   │   ├── main.jsx
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   └── package-lock.json
├── scripts/
│   ├── bootstrap.py
│   └── colab_start.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Clone the repository

```bash
git clone https://github.com/NourAyesh/AI-Document-Intelligence-RAG.git

cd AI-Document-Intelligence-RAG
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

### Build the React frontend

```bash
cd frontend

npm ci

npm run build
```

The frontend build has been tested successfully.

Standalone backend initialization, model setup,
database initialization, and public demo data
integration are still under development.

## Engineering Highlights

This project explores practical AI engineering
challenges including:

- Hallucination reduction
- Cross-language information retrieval
- Evidence-grounded question answering
- PDF layout-aware extraction
- Hybrid search optimization
- CPU-based LLM inference
- Quantized model deployment
- Persistent application architecture
- Full-stack AI integration
- Privacy-aware software development

## Project Status

Functional research prototype.

The original development environment demonstrated
document retrieval, local inference, authentication,
structured extraction, and source-linked responses.

The sanitized repository requires additional
standalone integration testing before production use.

## Future Improvements

- [ ] Standalone backend initialization
- [ ] Public synthetic demonstration dataset
- [ ] Automated document ingestion
- [ ] Real-time vector index updates
- [ ] Improved Arabic OCR
- [ ] Word and Excel support
- [ ] Conversational memory
- [ ] Semantic answer verification
- [ ] Document-level access control
- [ ] Automated testing
- [ ] Docker deployment
- [ ] Cloud deployment

## Author

**Nour Ayesh**

AI Engineering | Machine Learning | RAG Systems |
Full-Stack Development

GitHub: https://github.com/NourAyesh

---

Built to explore the intersection of artificial
intelligence, document understanding, information
retrieval, and modern software engineering.
