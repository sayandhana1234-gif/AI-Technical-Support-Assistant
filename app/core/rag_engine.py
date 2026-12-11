
from google import genai
from google.genai import types

from app.core.config import settings
from app.retrieval.vector_store import VectorStore
from app.retrieval.hybrid_search import HybridRetriever


INSUFFICIENT_INFORMATION_RESPONSE = (
    "I could not find sufficient information in the available documents."
)


class GeminiAPIError(Exception):
    """Raised when Gemini cannot generate an answer."""


SYSTEM_PROMPT = f"""
You are an AI Technical Support Assistant.

Answer questions using ONLY the retrieved document passages supplied in the prompt.

Rules:
1. Rely strictly on the retrieved passages as your primary and sole evidence.
2. Do NOT use outside knowledge, invent technical instructions, assume missing steps, or extrapolate unsupported facts.
3. If the retrieved passages do not contain enough information to answer the question, respond with exactly:
   "{INSUFFICIENT_INFORMATION_RESPONSE}"
4. Explain supported solutions in clear, numbered steps when appropriate.
5. Cite the source document names used in your answer.
6. If the retrieved passages contain conflicting instructions, mention the conflict.
"""


def _chunk_similarity(chunk: dict) -> float | None:
    """Derive cosine similarity from a retrieved ChromaDB chunk record."""
    if chunk.get("similarity") is not None:
        return float(chunk["similarity"])

    distance = chunk.get("distance")

    if distance is not None:
        return 1.0 - float(distance)

    return None


def _is_abstained_answer(answer: str) -> bool:
    """Return True when the model produced no answer or abstained."""
    normalized = answer.strip().lower()

    return (
        not normalized
        or INSUFFICIENT_INFORMATION_RESPONSE.lower() in normalized
    )


def _abstained_result() -> dict:
    """Build a standardized abstention payload with no citations."""
    return {
        "answer": INSUFFICIENT_INFORMATION_RESPONSE,
        "sources": [],
        "citations": [],
        "abstained": True,
    }


class RAGEngine:
    def __init__(
        self,
        similarity_threshold: float | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.client = genai.Client(
            api_key=settings.gemini_api_key
        )

        self.model = settings.gemini_model

        self.similarity_threshold = (
            settings.retrieval_similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )

        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between -1.0 and 1.0."
            )

        self.vector_store = vector_store or VectorStore()
        self.hybrid_retriever = HybridRetriever(self.vector_store)

    def filter_confident_chunks(
        self,
        retrieved_chunks: list[dict],
        similarity_threshold: float | None = None,
    ) -> list[dict]:
        """Keep only chunks whose cosine similarity meets the threshold."""

        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )

        if not -1.0 <= threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between -1.0 and 1.0."
            )

        confident_chunks = []

        for chunk in retrieved_chunks:
            similarity = _chunk_similarity(chunk)

            if similarity is not None and similarity >= threshold:
                confident_chunks.append({
                    **chunk,
                    "similarity": similarity,
                })

        return confident_chunks

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
        similarity_threshold: float | None = None,
    ) -> dict:
        """Retrieve document passages and generate a grounded answer."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if hasattr(self.vector_store, "collection"):
            retrieved_chunks = self.hybrid_retriever.search(
                question,
                top_k=top_k,
            )
        else:
            retrieved_chunks = self.vector_store.search(
                question,
                top_k=top_k,
            )

        relevant_chunks = self.filter_confident_chunks(
            retrieved_chunks,
            similarity_threshold=similarity_threshold,
        )

        if not relevant_chunks:
            return _abstained_result()

        context_parts = []
        source_numbers = {}

        for chunk in relevant_chunks:
            source = chunk["metadata"].get("source", "Unknown")

            if source not in source_numbers:
                source_numbers[source] = len(source_numbers) + 1

            source_number = source_numbers[source]

            context_parts.append(
                f"[Source {source_number}: {source}]\n{chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        # Generate an answer using Gemini.
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=(
                    f"Question: {question}\n\n"
                    f"Retrieved passages:\n{context}"
                ),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
        except Exception as exc:
            raise GeminiAPIError(
                "Gemini could not generate a response. "
                "Check your API key, quota, internet connection, "
                "and model availability, then try again."
            ) from exc

        answer = (response.text or "").strip()

        if _is_abstained_answer(answer):
            return _abstained_result()

        citations = [
            {
                "source": chunk["metadata"].get("source", "Unknown"),
                "text": chunk["text"],
                "chunk_id": chunk.get("chunk_id", ""),
                "chunk_index": chunk["metadata"].get("chunk_index"),
                "similarity": round(chunk["similarity"], 4),
                "distance": (
                    round(float(chunk["distance"]), 4)
                    if chunk.get("distance") is not None
                    else None
                ),
            }
            for chunk in relevant_chunks
        ]

        sources = list(
            dict.fromkeys(
                citation["source"] for citation in citations
            )
        )

        return {
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "abstained": False,
        }
