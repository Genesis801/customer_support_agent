
from functools import lru_cache

from sentence_transformers import CrossEncoder


# Load the model only once per Python process.
@lru_cache(maxsize=1)
def load_reranker():

    print("Loading cross-encoder reranker...")

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    print("Reranker loaded successfully.")

    return model


def rerank_results(query: str, retrieved_chunks: list):

    if not retrieved_chunks:
        return []

    model = load_reranker()

    # Prepare question and chunk pairs.
    pairs = [
        (query, chunk["content"])
        for chunk in retrieved_chunks
    ]

    # Get relevance scores for all candidate chunks.
    scores = model.predict(pairs)

    # Attach scores to the retrieved chunks.
    reranked_chunks = []

    for chunk, score in zip(retrieved_chunks, scores):

        updated_chunk = chunk.copy()

        updated_chunk["rerank_score"] = float(score)

        reranked_chunks.append(updated_chunk)

    # Higher cross-encoder score means higher relevance.
    reranked_chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_chunks
