
from app.retrieval.hybrid_search import (
    HybridRetriever,
    reciprocal_rank_fusion,
)


def test_reciprocal_rank_fusion_combines_rankings():
    semantic_results = [
        {"chunk_id": "A", "text": "Semantic result A"},
        {"chunk_id": "B", "text": "Semantic result B"},
    ]

    keyword_results = [
        {"chunk_id": "B", "text": "Keyword result B"},
        {"chunk_id": "C", "text": "Keyword result C"},
    ]

    results = reciprocal_rank_fusion(
        [semantic_results, keyword_results]
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == "B"
    assert all("rrf_score" in item for item in results)


def test_hybrid_search_combines_semantic_and_keyword_results(monkeypatch):
    import app.retrieval.hybrid_search as hybrid_module

    class FakeCollection:
        def get(self, include):
            return {
                "ids": [
                    "semantic_chunk",
                    "keyword_chunk",
                    "unrelated_chunk",
                ],
                "documents": [
                    "General network connectivity troubleshooting.",
                    "ERR_CONNECTION_RESET indicates a connection problem.",
                    "Printer paper jam troubleshooting instructions.",
                ],
                "metadatas": [
                    {"source": "network.txt", "chunk_index": 0},
                    {"source": "network.txt", "chunk_index": 1},
                    {"source": "printer.txt", "chunk_index": 0},
                ],
                "embeddings": [
                    [0.99, 0.01],
                    [0.90, 0.10],
                    [0.10, 0.90],
                ],
            }

        def query(self, query_embeddings, n_results, include):
            return {
                "ids": [["semantic_chunk"]],
                "documents": [[
                    "General network connectivity troubleshooting."
                ]],
                "metadatas": [[
                    {"source": "network.txt", "chunk_index": 0}
                ]],
                "distances": [[0.01]],
            }

    class FakeVectorStore:
        collection = FakeCollection()

    monkeypatch.setattr(
        hybrid_module,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0]],
    )

    retriever = HybridRetriever(FakeVectorStore())

    results = retriever.search(
        "ERR_CONNECTION_RESET",
        top_k=3,
    )

    result_ids = [item["chunk_id"] for item in results]

    assert "semantic_chunk" in result_ids
    assert "keyword_chunk" in result_ids
    assert all("rrf_score" in item for item in results)
    assert all("similarity" in item for item in results)
