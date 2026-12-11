from types import SimpleNamespace

from app.core.rag_engine import INSUFFICIENT_INFORMATION_RESPONSE, RAGEngine
from app.ingestion.pipeline import process_document
from app.retrieval.vector_store import VectorStore


def _build_sample_store(persist_directory: str, collection_name: str) -> VectorStore:
    chunks = process_document("data/test_documents/sample_manual.txt")
    store = VectorStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
    )
    store.add_chunks(chunks)
    return store


def test_rag_question_answering():
    # Load and process the sample manual
    chunks = process_document(
        "data/test_documents/sample_manual.txt"
    )

    # Store chunks in the application's persistent database
    store = VectorStore()
    store.add_chunks(chunks)

    # Ask a question using the RAG engine
    engine = RAGEngine()

    result = engine.answer_question(
        "How can I troubleshoot an internet connection problem?"
    )

    assert result["answer"]
    assert result["abstained"] is False
    assert "sample_manual.txt" in result["sources"]
    assert len(result["citations"]) > 0
    assert result["citations"][0]["source"] == "sample_manual.txt"
    assert "Wi-Fi" in result["citations"][0]["text"]

    print("\nRAG answer generated successfully.")
    print("\nAnswer:")
    print(result["answer"])
    print("\nSources:")
    print(result["sources"])


def test_rag_unrelated_query_abstains_without_citations(tmp_path, monkeypatch):
    store = _build_sample_store(
        str(tmp_path / "chroma_unrelated"),
        "test_unrelated_query",
    )
    engine = RAGEngine(vector_store=store)

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Gemini should not be called when retrieval confidence is too low.")

    monkeypatch.setattr(engine.client.models, "generate_content", _fail_if_called)

    result = engine.answer_question("How do I bake chocolate chip cookies?")

    assert result["answer"] == INSUFFICIENT_INFORMATION_RESPONSE
    assert result["abstained"] is True
    assert result["sources"] == []
    assert result["citations"] == []


def test_rag_low_confidence_threshold_abstains(tmp_path, monkeypatch):
    store = _build_sample_store(
        str(tmp_path / "chroma_low_conf"),
        "test_low_confidence",
    )
    engine = RAGEngine(similarity_threshold=0.85, vector_store=store)

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Gemini should not be called below similarity_threshold.")

    monkeypatch.setattr(engine.client.models, "generate_content", _fail_if_called)

    result = engine.answer_question("How do I check DNS configuration?")

    assert result["answer"] == INSUFFICIENT_INFORMATION_RESPONSE
    assert result["abstained"] is True
    assert result["sources"] == []
    assert result["citations"] == []


def test_rag_llm_abstention_hides_sources_and_citations(tmp_path, monkeypatch):
    store = _build_sample_store(
        str(tmp_path / "chroma_llm_abstain"),
        "test_llm_abstain",
    )
    engine = RAGEngine(vector_store=store)

    monkeypatch.setattr(
        engine.client.models,
        "generate_content",
        lambda *args, **kwargs: SimpleNamespace(
            text=INSUFFICIENT_INFORMATION_RESPONSE
        ),
    )

    result = engine.answer_question(
        "What is the warranty period for my Wi-Fi router?"
    )

    assert result["answer"] == INSUFFICIENT_INFORMATION_RESPONSE
    assert result["abstained"] is True
    assert result["sources"] == []
    assert result["citations"] == []
