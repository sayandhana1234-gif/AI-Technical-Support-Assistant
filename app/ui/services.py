import tempfile
from pathlib import Path

from app.core.rag_engine import RAGEngine
from app.ingestion.document_loader import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import process_document
from app.retrieval.vector_store import VectorStore


def ingest_uploaded_file(
    file_name: str,
    file_bytes: bytes,
    vector_store: VectorStore,
) -> dict:
    """Validate, process, and replace or index an uploaded document safely."""
    safe_name = Path(file_name).name if file_name else ""
    if not safe_name:
        raise ValueError("Uploaded file must have a valid filename.")

    extension = Path(safe_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{extension or 'none'}' for '{safe_name}'. "
            "Supported formats: PDF, DOCX, TXT."
        )

    if not file_bytes:
        raise ValueError(f"The uploaded document '{safe_name}' is empty.")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / safe_name
        temp_path.write_bytes(file_bytes)

        try:
            chunks = process_document(temp_path)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Could not read '{safe_name}'. Please verify that it is a valid "
                f"{extension.lstrip('.').upper()} document."
            ) from exc

    replace_result = vector_store.replace_document(safe_name, chunks)

    return {
        "filename": safe_name,
        "chunk_count": replace_result["chunk_count"],
        "file_type": extension,
        "replaced": replace_result["replaced"],
        "removed_stale_chunks": replace_result["removed_stale_chunks"],
    }


def get_knowledge_base_summary(vector_store: VectorStore) -> dict:
    """Return indexed document metadata, document count, and total chunk count."""
    documents = vector_store.list_documents()
    total_chunks = sum(doc["chunk_count"] for doc in documents)

    return {
        "document_count": len(documents),
        "chunk_count": total_chunks,
        "documents": documents,
        "sources": [doc["source"] for doc in documents],
    }


def delete_indexed_document(source: str, vector_store: VectorStore) -> dict:
    """Delete a single indexed document and all of its chunks from ChromaDB."""
    deleted_chunks = vector_store.delete_document(source)
    return {
        "filename": source,
        "deleted_chunks": deleted_chunks,
    }


def ask_support_question(
    question: str,
    rag_engine: RAGEngine,
    top_k: int = 3,
    similarity_threshold: float | None = None,
) -> dict:
    """Answer a user question via RAGEngine, guarding against an empty index."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if rag_engine.vector_store.collection.count() == 0:
        return {
            "answer": (
                "No technical documents are indexed yet. "
                "Please upload and process a PDF, DOCX, or TXT document first."
            ),
            "sources": [],
            "citations": [],
            "abstained": True,
        }

    if similarity_threshold is None:
        result = rag_engine.answer_question(question, top_k=top_k)
    else:
        result = rag_engine.answer_question(
            question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    abstained = bool(result.get("abstained", False))
    if abstained:
        return {
            "answer": result["answer"],
            "sources": [],
            "citations": [],
            "abstained": True,
        }

    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "citations": result.get("citations", []),
        "abstained": False,
    }
