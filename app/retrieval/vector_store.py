from pathlib import Path

import chromadb

from app.retrieval.embeddings import generate_embeddings


class VectorStore:
    def __init__(
        self,
        collection_name: str = "technical_documents",
        persist_directory: str = "data/chroma_db",
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("No chunks provided.")

        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        embeddings = generate_embeddings(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def list_documents(self) -> list[dict]:
        """Return indexed documents with their file type and chunk count."""
        if self.collection.count() == 0:
            return []

        records = self.collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []

        documents_by_source: dict[str, dict] = {}
        for meta in metadatas:
            if not isinstance(meta, dict):
                continue
            source = meta.get("source")
            if not source:
                continue

            if source not in documents_by_source:
                file_type = meta.get("file_type") or Path(source).suffix.lower()
                documents_by_source[source] = {
                    "source": source,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            documents_by_source[source]["chunk_count"] += 1

        return sorted(
            documents_by_source.values(),
            key=lambda item: item["source"].lower(),
        )

    def delete_document(self, source: str) -> int:
        """Delete all chunks belonging to a single source document."""
        if not source or not source.strip():
            raise ValueError("Document source name cannot be empty.")

        existing = self.collection.get(
            where={"source": source},
            include=[],
        )
        existing_ids = existing.get("ids") or []
        if not existing_ids:
            raise ValueError(
                f"Document '{source}' was not found in the knowledge base."
            )

        self.collection.delete(ids=existing_ids)
        return len(existing_ids)

    def replace_document(self, source: str, chunks: list[dict]) -> dict:
        """Safely replace all indexed chunks for a document without losing data on failure."""
        if not source or not source.strip():
            raise ValueError("Document source name cannot be empty.")

        if not chunks:
            raise ValueError("No chunks provided.")

        for chunk in chunks:
            chunk_source = (chunk.get("metadata") or {}).get("source")
            if chunk_source != source:
                raise ValueError(
                    f"Chunk source '{chunk_source}' does not match target '{source}'."
                )

        existing = self.collection.get(
            where={"source": source},
            include=[],
        )
        existing_ids = existing.get("ids") or []

        # Compute embeddings and upsert new chunks before removing stale IDs so
        # failures never leave the document missing from the index.
        self.add_chunks(chunks)

        new_ids = {chunk["chunk_id"] for chunk in chunks}
        stale_ids = [cid for cid in existing_ids if cid not in new_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)

        return {
            "source": source,
            "chunk_count": len(chunks),
            "replaced": bool(existing_ids),
            "removed_stale_chunks": len(stale_ids),
        }

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        total_chunks = self.collection.count()
        if total_chunks == 0:
            return []

        query_embedding = generate_embeddings([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
        )

        matches = []

        if not results["ids"] or not results["ids"][0]:
            return matches

        for i, document in enumerate(results["documents"][0]):
            distance = float(results["distances"][0][i])
            matches.append({
                "chunk_id": results["ids"][0][i],
                "text": document,
                "metadata": results["metadatas"][0][i],
                "distance": distance,
                "similarity": 1.0 - distance,
            })

        return matches
