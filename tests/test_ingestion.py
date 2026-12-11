
from pathlib import Path

from app.ingestion.pipeline import process_document


def test_document_ingestion():
    file_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "test_documents"
        / "sample_manual.txt"
    )

    chunks = process_document(file_path)

    assert len(chunks) > 0
    assert "Network Troubleshooting Guide" in chunks[0]["text"]
    assert chunks[0]["metadata"]["source"] == "sample_manual.txt"

    print(f"\nSuccessfully processed {len(chunks)} chunks.")

    for chunk in chunks:
        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Text: {chunk['text'][:150]}")
