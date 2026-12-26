from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from app.config.settings import settings


def load_policy_document(pdf_path: Path = None):

    # Use configured path if no path is provided
    if pdf_path is None:
        pdf_path = settings.PDF_PATH

    # Check whether the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Policy document not found: {pdf_path}"
        )

    print(f"Loading PDF: {pdf_path.name}")

    # Load the PDF page by page
    loader = PyPDFLoader(str(pdf_path))

    documents = loader.load()

    # Remove empty pages
    documents = [
        doc for doc in documents
        if doc.page_content.strip()
    ]

    if not documents:
        raise ValueError(
            "No readable text found in the PDF. "
            "It may be a scanned document."
        )

    print(f"Successfully loaded {len(documents)} pages.")
    return documents