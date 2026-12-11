
from pathlib import Path

from app.ingestion.document_loader import load_document
from app.ingestion.text_chunker import split_text


def process_document(file_path: str | Path) -> list[dict]:
    """
    Load a document and split its text into searchable chunks.
    """

    path = Path(file_path)

    document_text = load_document(path)
    chunks = split_text(document_text)

    processed_chunks = []

    for index, chunk in enumerate(chunks):
        processed_chunks.append({
            "chunk_id": f"{path.name}_{index}",
            "text": chunk,
            "metadata": {
                "source": path.name,
                "file_type": path.suffix.lower(),
                "chunk_index": index,
            },
        })

    return processed_chunks
