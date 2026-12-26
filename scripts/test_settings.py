from app.config.settings import settings

print("Chat model:", settings.CHAT_MODEL)

print("Embedding model:", settings.EMBEDDING_MODEL)

print("PDF location:", settings.PDF_PATH)

print("FAISS location:", settings.FAISS_INDEX_PATH)

print("SQLite location:", settings.SQLITE_DB_PATH)