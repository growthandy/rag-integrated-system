import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[3]


class Settings:
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-5-mini")
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "low")
    JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "openai")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/rag_db"
    )
    POLICY_COLLECTION: str = os.getenv("POLICY_COLLECTION", "policy_docs")
    PRODUCT_COLLECTION: str = os.getenv("PRODUCT_COLLECTION", "korean_products")
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))


settings = Settings()
