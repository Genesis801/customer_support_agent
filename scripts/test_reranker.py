from app.retrieval.retriever import search_policy
from app.retrieval.reranker import rerank_results


def main():

    query = input("Enter customer question: ")

    # Stage 1: Retrieve 10 candidate chunks from FAISS.
    candidates = search_policy(
        query=query,
        k=10
    )

    # Stage 2: Rerank the candidates.
    reranked = rerank_results(
        query=query,
        retrieved_chunks=candidates
    )

    print("\n========== BEFORE RERANKING ==========")

    for rank, chunk in enumerate(candidates, start=1):

        print(f"\nRank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"FAISS distance: {chunk['distance']:.4f}")
        print(f"Content: {chunk['content'][:350]}")

    print("\n========== AFTER RERANKING ==========")

    for rank, chunk in enumerate(reranked, start=1):

        print(f"\nRank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"Reranker score: {chunk['rerank_score']:.4f}")
        print(f"Content: {chunk['content'][:350]}")


if __name__ == "__main__":
    main()
