# AI Technical Support Assistant

An AI-powered technical support assistant that uses Retrieval-Augmented Generation (RAG) to answer troubleshooting questions from uploaded technical documents. It combines semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion, and Google Gemini to generate document-grounded answers with source citations.

## Features

- **Multi-format document ingestion:** Upload PDF, DOCX, and TXT technical documents.
- **Text extraction and chunking:** Extract document content and split it into searchable chunks.
- **Semantic search:** Generate embeddings using Sentence Transformers.
- **Hybrid retrieval:** Combine semantic search and BM25 keyword search.
- **Reciprocal Rank Fusion:** Merge retrieval rankings to improve relevant document retrieval.
- **Persistent vector storage:** Store document chunks and embeddings using ChromaDB.
- **AI-powered responses:** Generate answers using Google Gemini.
- **Source citations:** Display supporting document sources.
- **Confidence filtering:** Filter retrieved chunks using a configurable similarity threshold.
- **Abstention:** Avoid generating unsupported answers when relevant information is unavailable.
- **Document management:** View, replace, and delete indexed documents.
- **Interactive interface:** Use Streamlit to upload documents and ask troubleshooting questions.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Semantic Search | Sentence Transformers |
| Keyword Search | BM25 |
| Ranking | Reciprocal Rank Fusion |
| Document Processing | PyPDF, python-docx |
| Text Chunking | LangChain Text Splitters |
| Testing | Pytest |

## Architecture

1. **Document ingestion:** Upload PDF, DOCX, or TXT files.
2. **Text extraction:** Extract text from supported documents.
3. **Text chunking:** Divide extracted text into smaller chunks.
4. **Embedding generation:** Convert chunks into numerical embeddings.
5. **Vector storage:** Store chunks, metadata, and embeddings in ChromaDB.
6. **Hybrid retrieval:** Retrieve relevant passages using semantic and keyword search.
7. **Rank fusion:** Combine search results using Reciprocal Rank Fusion.
8. **Confidence filtering:** Filter retrieved passages using a similarity threshold.
9. **Answer generation:** Generate responses using Gemini and retrieved document context.
10. **Citation display:** Present source documents and supporting passages.

## Project Structure

```text
AI-Technical-Support-Assistant/
│
├── app/
│   ├── core/
│   │   ├── config.py
│   │   └── rag_engine.py
│   │
│   ├── ingestion/
│   │   ├── document_loader.py
│   │   ├── pipeline.py
│   │   └── text_chunker.py
│   │
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── hybrid_search.py
│   │   └── vector_store.py
│   │
│   └── ui/
│       ├── services.py
│       └── streamlit_app.py
│
├── data/
│   └── test_documents/
│
├── tests/
├── docs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sayandhana1234-gif/AI-Technical-Support-Assistant.git
cd AI-Technical-Support-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
RETRIEVAL_SIMILARITY_THRESHOLD=0.25
```

Use your own Gemini API key. Never commit your `.env` file.

### 5. Run the application

```bash
python -m streamlit run app/ui/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

**Current test result:** 23 tests passed.

## Limitations

- Scanned or image-only PDFs requiring OCR are not supported by the current text-extraction implementation.
- Answers depend on the information available in the uploaded documents.
- Gemini API access requires a valid API key and available API quota.

## Future Improvements

- Retrieval evaluation using Precision@K, Recall@K, and Mean Reciprocal Rank.
- Advanced reranking techniques.
- OCR support for scanned documents.
- More advanced multi-step troubleshooting workflows.
## Screenshots

### Home
![Home](screenshots/home.png)

### Knowledge Base
![Knowledge Base](screenshots/document-management.png)

### Question Answering
![Question Answering](screenshots/question-answering.png)