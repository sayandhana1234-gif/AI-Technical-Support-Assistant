
import re

from rank_bm25 import BM25Okapi

from app.retrieval.embeddings import generate_embeddings


def tokenize(text: str) -> list[str]:
    """Split text into searchable terms while preserving technical tokens."""
    return re.findall(r"[a-z0-9_./:-]+", text.lower())


def reciprocal_rank_fusion(
    rankings: list[list[dict]],
    rrf_k: int = 60,
) -> list[dict]:
    """Combine ranked results using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    records: dict[str, dict] = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = (
                scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            )
            records[chunk_id] = item

    fused_results = []

    for chunk_id, score in scores.items():
        result = dict(records[chunk_id])
        result["rrf_score"] = score
        fused_results.append(result)

    return sorted(
        fused_results,
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


class HybridRetriever:
    """Retrieve technical document chunks using semantic and keyword search."""

    def __init__(self, vector_store):
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        collection = self.vector_store.collection

        stored = collection.get(
            include=["documents", "metadatas", "embeddings"]
        )

        ids = stored.get("ids") or []
        documents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []
        embeddings = stored.get("embeddings")

        if not ids:
            return []

        if embeddings is None:
            raise RuntimeError(
                "Stored document embeddings are unavailable."
            )

        total_chunks = len(ids)
        candidate_k = min(total_chunks, max(top_k * 4, 10))

        query_embedding = generate_embeddings([query])[0]

        # Semantic search.
        semantic_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        semantic_ranking = []

        for index, chunk_id in enumerate(semantic_results["ids"][0]):
            distance = float(
                semantic_results["distances"][0][index]
            )

            semantic_ranking.append({
                "chunk_id": chunk_id,
                "text": semantic_results["documents"][0][index],
                "metadata": (
                    semantic_results["metadatas"][0][index] or {}
                ),
                "distance": distance,
                "similarity": 1.0 - distance,
            })

        # BM25 keyword search.
        document_records = []

        for index, chunk_id in enumerate(ids):
            document = documents[index] or ""
            tokens = tokenize(document)

            if not tokens:
                continue

            document_records.append({
                "chunk_id": chunk_id,
                "text": document,
                "metadata": metadatas[index] or {},
                "tokens": tokens,
                "embedding": embeddings[index],
            })

        keyword_ranking = []
        query_tokens = tokenize(query)

        if query_tokens and document_records:
            bm25 = BM25Okapi(
                [record["tokens"] for record in document_records]
            )
            bm25_scores = bm25.get_scores(query_tokens)

            matching_indices = [
                index
                for index, score in enumerate(bm25_scores)
                if float(score) > 1e-12
            ]

            ranked_indices = sorted(
                matching_indices,
                key=lambda index: bm25_scores[index],
                reverse=True,
            )[:candidate_k]

            for index in ranked_indices:
                record = document_records[index]

                similarity = sum(
                    float(a) * float(b)
                    for a, b in zip(
                        query_embedding,
                        record["embedding"],
                    )
                )
                similarity = max(-1.0, min(1.0, similarity))

                keyword_ranking.append({
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "metadata": record["metadata"],
                    "similarity": similarity,
                    "distance": 1.0 - similarity,
                    "bm25_score": float(bm25_scores[index]),
                })

        # Combine rankings using Reciprocal Rank Fusion.
        fused_results = reciprocal_rank_fusion([
            semantic_ranking,
            keyword_ranking,
        ])

        return fused_results[:top_k]
