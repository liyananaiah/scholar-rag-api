# Research Paper RAG

A lightweight Retrieval-Augmented Generation (RAG) backend for querying research papers using semantic search, vector embeddings, and large language models.

## Features

* Upload and index research paper PDFs
* Automatic text extraction using PyMuPDF
* Semantic chunking and embedding generation
* ChromaDB vector storage
* Similarity-based retrieval
* GPT-4o-mini answer generation
* Source citations with page references
* FastAPI backend

## Tech Stack

* Python 3.12
* FastAPI
* PyMuPDF
* Sentence Transformers (`all-MiniLM-L6-v2`)
* ChromaDB
* OpenAI GPT-4o-mini

## Architecture

```text
PDF Upload
    ↓
Text Extraction
    ↓
Chunking
    ↓
Embeddings
    ↓
ChromaDB
    ↓
Retrieval
    ↓
GPT-4o-mini
    ↓
Answer + Citations
```

## Setup

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## API Endpoints

| Method | Endpoint  | Description           |
| ------ | --------- | --------------------- |
| POST   | `/upload` | Upload and index PDFs |
| POST   | `/query`  | Query indexed papers  |
| GET    | `/papers` | List uploaded papers  |
| DELETE | `/reset`  | Clear vector database |

## License

MIT License
