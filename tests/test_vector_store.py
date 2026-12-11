import pytest

from app.ingestion.pipeline import process_document
from app.retrieval.vector_store import VectorStore


def test_vector_store_add_and_search(tmp_path):
    file_path = "data/test_documents/sample_manual.txt"

    chunks = process_document(file_path)

    store = VectorStore(
        collection_name="test_technical_documents",
        persist_directory=str(tmp_path / "chroma_test"),
    )

    store.add_chunks(chunks)

    results = store.search(
        "How can I fix an internet connection problem?",
        top_k=3,
    )

    assert len(results) > 0
    assert results[0]["metadata"]["source"] == "sample_manual.txt"
    assert "similarity" in results[0]
    assert abs(results[0]["similarity"] - (1.0 - results[0]["distance"])) < 1e-6

    print("\nVector storage and search successful.")

    for result in results:
        print("\nRetrieved:", result["text"][:200])
        print("Source:", result["metadata"]["source"])
        print("Distance:", result["distance"])


def test_vector_store_empty_collection_returns_empty_list(tmp_path):
    store = VectorStore(
        collection_name="test_empty_collection",
        persist_directory=str(tmp_path / "chroma_empty"),
    )

    assert store.search("Any query", top_k=3) == []


def test_vector_store_list_delete_and_replace_documents(tmp_path):
    store = VectorStore(
        collection_name="test_doc_management",
        persist_directory=str(tmp_path / "chroma_doc_mgmt"),
    )

    doc_a_chunks = [
        {
            "chunk_id": "alpha.txt_0",
            "text": "Alpha chunk zero.",
            "metadata": {"source": "alpha.txt", "file_type": ".txt", "chunk_index": 0},
        },
        {
            "chunk_id": "alpha.txt_1",
            "text": "Alpha chunk one.",
            "metadata": {"source": "alpha.txt", "file_type": ".txt", "chunk_index": 1},
        },
    ]
    doc_b_chunks = [
        {
            "chunk_id": "beta.pdf_0",
            "text": "Beta PDF instructions.",
            "metadata": {"source": "beta.pdf", "file_type": ".pdf", "chunk_index": 0},
        },
    ]

    store.replace_document("alpha.txt", doc_a_chunks)
    store.replace_document("beta.pdf", doc_b_chunks)

    listed = store.list_documents()
    assert listed == [
        {"source": "alpha.txt", "file_type": ".txt", "chunk_count": 2},
        {"source": "beta.pdf", "file_type": ".pdf", "chunk_count": 1},
    ]

    # Replace alpha.txt with a shorter 1-chunk version and confirm stale chunk is removed
    updated_alpha = [
        {
            "chunk_id": "alpha.txt_0",
            "text": "Updated alpha single chunk.",
            "metadata": {"source": "alpha.txt", "file_type": ".txt", "chunk_index": 0},
        },
    ]
    replace_info = store.replace_document("alpha.txt", updated_alpha)
    assert replace_info["replaced"] is True
    assert replace_info["removed_stale_chunks"] == 1
    assert store.list_documents() == [
        {"source": "alpha.txt", "file_type": ".txt", "chunk_count": 1},
        {"source": "beta.pdf", "file_type": ".pdf", "chunk_count": 1},
    ]

    # Delete only alpha.txt and ensure beta.pdf remains untouched
    deleted_count = store.delete_document("alpha.txt")
    assert deleted_count == 1
    assert store.list_documents() == [
        {"source": "beta.pdf", "file_type": ".pdf", "chunk_count": 1},
    ]
    beta_hits = store.search("Beta PDF instructions", top_k=3)
    assert len(beta_hits) == 1
    assert beta_hits[0]["metadata"]["source"] == "beta.pdf"

    with pytest.raises(ValueError, match="not found"):
        store.delete_document("missing.txt")
