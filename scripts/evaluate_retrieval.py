from app.retrieval.retriever import search_policy
from app.retrieval.reranker import rerank_results
from tests.golden_questions import GOLDEN_QUESTIONS

# ---------------------------------------------------------
# 1. HELPER FUNCTIONS
# ---------------------------------------------------------
def get_page_number(result):
    """
    Extract page number from a retrieved chunk.

    Handles both:
    - A retrieved chunk dictionary
    - A page number directly
    """

    if isinstance(result, dict):
        return result.get("page_number")

    return result


def get_unique_page_ranking(results):
    """
    Convert chunk-level results into a unique page ranking.

    Multiple chunks may belong to the same page.
    We retain only the first occurrence of each page,
    preserving the original ranking order.
    """

    ranked_pages = []
    seen_pages = set()

    for result in results:

        page = get_page_number(result)

        if page is not None and page not in seen_pages:
            ranked_pages.append(page)
            seen_pages.add(page)

    return ranked_pages


# ---------------------------------------------------------
# 2. EVALUATION METRICS
# ---------------------------------------------------------

def calculate_recall_at_k(ranked_pages, relevant_pages, k):
    """
    Recall@K measures how many relevant pages were found
    within the top K retrieved pages.

    Formula:
    Relevant pages in top K / Total relevant pages
    """

    if not relevant_pages:
        return 0.0

    retrieved_top_k = set(ranked_pages[:k])
    relevant_pages = set(relevant_pages)

    relevant_found = len(retrieved_top_k.intersection(relevant_pages))

    return relevant_found / len(relevant_pages)


def calculate_reciprocal_rank(ranked_pages, relevant_pages):
    """
    MRR is the reciprocal rank of the first relevant page.

    Example:
    If the first relevant page is at rank 2:

    Reciprocal Rank = 1 / 2 = 0.5

    If no relevant page is found, score = 0.
    """

    relevant_pages = set(relevant_pages)

    for rank, page in enumerate(ranked_pages, start=1):

        if page in relevant_pages:
            return 1 / rank

    return 0.0


def calculate_ndcg_at_k(ranked_pages, relevant_pages, k):
    """
    Calculate nDCG@K using binary relevance.

    Relevant page = 1
    Irrelevant page = 0

    nDCG compares the actual ranking with an ideal ranking.
    A higher score indicates better ranking quality.
    """

    relevant_pages = set(relevant_pages)

    dcg = 0.0

    for rank, page in enumerate(ranked_pages[:k], start=1):

        relevance = 1 if page in relevant_pages else 0

        dcg += relevance / __import__("math").log2(rank + 1)

    # Ideal ranking: all relevant pages appear first.
    ideal_relevances = [
        1 if rank <= len(relevant_pages) else 0
        for rank in range(1, k + 1)
    ]

    idcg = sum(
        relevance / __import__("math").log2(rank + 1)
        for rank, relevance in enumerate(ideal_relevances, start=1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


# ---------------------------------------------------------
# 3. EVALUATE ONE RANKING
# ---------------------------------------------------------

def evaluate_ranking(ranked_pages, relevant_pages):
    """
    Calculate all evaluation metrics for one ranking.
    """

    return {
        "recall@1": calculate_recall_at_k(
            ranked_pages, relevant_pages, 1
        ),

        "recall@3": calculate_recall_at_k(
            ranked_pages, relevant_pages, 3
        ),

        "recall@5": calculate_recall_at_k(
            ranked_pages, relevant_pages, 5
        ),

        "MRR": calculate_reciprocal_rank(
            ranked_pages, relevant_pages
        ),

        "nDCG@5": calculate_ndcg_at_k(
            ranked_pages, relevant_pages, 5
        )
    }


# ---------------------------------------------------------
# 4. MAIN EVALUATION PIPELINE
# ---------------------------------------------------------

def main():

    print("\n==========================================")
    print("       RETRIEVAL EVALUATION")
    print("==========================================")

    # Store results separately for both experiments.
    results_summary = {
        "baseline": [],
        "reranked": []
    }

    # -----------------------------------------------------
    # STEP 1: Process every golden question
    # -----------------------------------------------------

    for item in GOLDEN_QUESTIONS:

        question_id = item["id"]
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        print(f"\nEvaluating {question_id}: {question}")

        # -------------------------------------------------
        # STEP 2: Retrieve top 10 candidates using FAISS
        # -------------------------------------------------

        candidates = search_policy(
            query=question,
            k=10
        )

        # Convert baseline chunks into unique page ranking.
        baseline_pages = get_unique_page_ranking(candidates)

        # -------------------------------------------------
        # STEP 3: Rerank the SAME candidates
        # -------------------------------------------------

        reranked_candidates = rerank_results(
            query=question,
            retrieved_chunks=candidates
        )

        # Convert reranked chunks into unique page ranking.
        reranked_pages = get_unique_page_ranking(
            reranked_candidates
        )

        # -------------------------------------------------
        # STEP 4: Calculate baseline metrics
        # -------------------------------------------------

        baseline_metrics = evaluate_ranking(
            baseline_pages,
            relevant_pages
        )

        # -------------------------------------------------
        # STEP 5: Calculate reranked metrics
        # -------------------------------------------------

        reranked_metrics = evaluate_ranking(
            reranked_pages,
            relevant_pages
        )

        # Store question-level results.
        results_summary["baseline"].append({
            "id": question_id,
            "question": question,
            "metrics": baseline_metrics,
            "retrieved_pages": baseline_pages[:5],
            "relevant_pages": relevant_pages
        })

        results_summary["reranked"].append({
            "id": question_id,
            "question": question,
            "metrics": reranked_metrics,
            "retrieved_pages": reranked_pages[:5],
            "relevant_pages": relevant_pages
        })

    # -----------------------------------------------------
    # STEP 6: Print question-level results
    # -----------------------------------------------------

    for experiment in ["baseline", "reranked"]:

        print("\n\n==========================================")
        print(f"       {experiment.upper()} RESULTS")
        print("==========================================")

        for result in results_summary[experiment]:

            print(f"\nQuestion ID: {result['id']}")
            print(f"Question: {result['question']}")

            print(f"Relevant pages: {result['relevant_pages']}")

            print(
                f"Retrieved top 5 pages: "
                f"{result['retrieved_pages']}"
            )

            for metric, score in result["metrics"].items():

                print(f"{metric:12s}: {score:.4f}")

    # -----------------------------------------------------
    # STEP 7: Calculate average metrics
    # -----------------------------------------------------

    print("\n\n==========================================")
    print("       EXPERIMENT COMPARISON")
    print("==========================================")

    metric_names = [
        "recall@1",
        "recall@3",
        "recall@5",
        "MRR",
        "nDCG@5"
    ]

    average_results = {}

    for experiment in ["baseline", "reranked"]:

        experiment_results = results_summary[experiment]

        average_results[experiment] = {}

        print(f"\n{experiment.upper()}")

        for metric in metric_names:

            average_score = sum(
                result["metrics"][metric]
                for result in experiment_results
            ) / len(experiment_results)

            average_results[experiment][metric] = average_score

            print(f"{metric:12s}: {average_score:.4f}")

    # -----------------------------------------------------
    # STEP 8: Calculate improvement
    # -----------------------------------------------------

    print("\n\n==========================================")
    print("       RERANKING IMPROVEMENT")
    print("==========================================")

    for metric in metric_names:

        baseline_score = average_results["baseline"][metric]
        reranked_score = average_results["reranked"][metric]

        difference = reranked_score - baseline_score

        print(
            f"{metric:12s}: "
            f"{baseline_score:.4f} -> {reranked_score:.4f} "
            f"(Change: {difference:+.4f})"
        )

    print("\nEvaluation completed successfully.")


# ---------------------------------------------------------
# 5. EXECUTION ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()