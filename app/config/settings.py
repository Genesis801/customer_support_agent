
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Find the root directory of our project
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    # OpenAI configuration
    OPENAI_API_KEY: str

    CHAT_MODEL: str = "gpt-6-luna"

    EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Document configuration
    PDF_PATH: Path = BASE_DIR / "data" / "raw" / "policy1.pdf"

    FAISS_INDEX_PATH: Path = (
        BASE_DIR / "data" / "vector_store"
    )

    # Chunking configuration
    CHUNK_SIZE: int = 800

    CHUNK_OVERLAP: int = 150

    # Application configuration
    ENVIRONMENT: str = "development"

    LOG_LEVEL: str = "INFO"

    # SQLite configuration
    SQLITE_DB_PATH: Path = BASE_DIR / "database" / "support.db"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()