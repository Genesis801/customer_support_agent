from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config.settings import settings


def split_documents(documents):

    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=settings.CHUNK_SIZE,

        chunk_overlap=settings.CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    # Split documents into smaller chunks
    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    return chunks