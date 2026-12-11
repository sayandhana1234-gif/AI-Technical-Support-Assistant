
from app.retrieval.embeddings import generate_embeddings


def test_embedding_generation():
    texts = [
        "The router is not connecting to the internet.",
        "Restart the router to restore network connectivity.",
    ]

    embeddings = generate_embeddings(texts)

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384
    assert len(embeddings[1]) == 384

    print("\nEmbedding generation successful.")
    print(f"Number of embeddings: {len(embeddings)}")
    print(f"Vector dimensions: {len(embeddings[0])}")
