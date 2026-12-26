
from app.config.settings import settings

from app.ingestion.loader import load_policy_document

from app.ingestion.chunker import split_documents

from app.ingestion.index_manager import (
    index_needs_update,
    save_manifest
)

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS


def build_vector_index():

    print("\nChecking policy documents...")

    # Check whether indexing is actually required
    if not index_needs_update():

        print("No document changes detected.")

        print("Skipping embedding generation.")

        return

    print("Document changes detected.")

    print("Starting index generation...\n")

    # STEP 1: Find all PDFs
    policy_directory = settings.PDF_PATH.parent

    pdf_files = sorted(
        file for file in policy_directory.iterdir()
        if file.is_file() and file.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            "No policy PDFs found."
        )

    # STEP 2: Load all policy documents
    all_documents = []

    for pdf_path in pdf_files:

        documents = load_policy_document(pdf_path)

        # Add useful source metadata
        for document in documents:

            document.metadata["source_file"] = pdf_path.name

            document.metadata["page_number"] = (
                document.metadata.get("page", 0) + 1
            )

        all_documents.extend(documents)

    # STEP 3: Split documents into chunks
    chunks = split_documents(all_documents)

    # STEP 4: Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.OPENAI_API_KEY
    )

    # STEP 5: Generate embeddings and create FAISS
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # STEP 6: Save index locally
    settings.FAISS_INDEX_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(
        str(settings.FAISS_INDEX_PATH)
    )

    # STEP 7: Save document fingerprints
    save_manifest()

    print("\nIndex successfully created.")

    print(f"Total documents: {len(pdf_files)}")

    print(f"Total pages: {len(all_documents)}")

    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":

    build_vector_index()
