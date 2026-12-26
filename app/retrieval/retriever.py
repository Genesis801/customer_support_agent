
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS

from app.config.settings import settings


@lru_cache(maxsize=1)
def load_vector_store():

    index_path = settings.FAISS_INDEX_PATH

    # Check whether index exists
    if not (index_path / "index.faiss").exists():

        raise FileNotFoundError(
            "FAISS index not found. "
            "Run the document ingestion pipeline first."
        )

    print("Loading existing FAISS index...")

    # Initialize embedding model
    embeddings = OpenAIEmbeddings(

        model=settings.EMBEDDING_MODEL,

        api_key=settings.OPENAI_API_KEY
    )

    # Load previously saved index
    vector_store = FAISS.load_local(

        str(index_path),

        embeddings,

        allow_dangerous_deserialization=True
    )

    print("FAISS index loaded successfully.")

    return vector_store


def search_policy(query: str, k: int = 4):

    if not query or not query.strip():

        raise ValueError(
            "Customer query cannot be empty."
        )

    # Load cached vector store
    vector_store = load_vector_store()

    print(f"\nSearching policy for: {query}")

    # Search for relevant chunks
    results = vector_store.similarity_search_with_score(

        query=query,

        k=k
    )

    retrieved_chunks = []

    for document, score in results:

        result = {

            "content": document.page_content,

            "source": document.metadata.get(
                "source_file",
                document.metadata.get("source", "Unknown")
            ),

            "page_number": document.metadata.get(
                "page_number",
                document.metadata.get("page", "Unknown")
            ),

            "distance": float(score)

        }

        retrieved_chunks.append(result)

    return retrieved_chunks
