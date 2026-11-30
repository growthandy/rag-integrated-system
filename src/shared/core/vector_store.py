from functools import lru_cache
from typing import Any, Protocol

import psycopg
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

from shared.core.config import settings


class DBConnection(Protocol):
    def cursor(self, *args: Any, **kwargs: Any) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


def get_llm() -> BaseChatModel:
    options = {"reasoning_effort": settings.REASONING_EFFORT} if settings.LLM_PROVIDER == "openai" else {}
    return init_chat_model(settings.LLM_MODEL, model_provider=settings.LLM_PROVIDER, **options)


def get_judge_llm() -> BaseChatModel:
    return init_chat_model(settings.JUDGE_MODEL, model_provider=settings.LLM_PROVIDER, temperature=0)


def get_embeddings() -> Embeddings:
    return init_embeddings(settings.EMBEDDING_MODEL, provider=settings.EMBEDDING_PROVIDER)


@lru_cache
def get_vector_store(collection_name: str) -> VectorStore:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=settings.DATABASE_URL,
        distance_strategy=DistanceStrategy.COSINE,
        use_jsonb=True,
    )


def raw_dsn(url: str) -> str:
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def get_raw_db_connection() -> DBConnection:
    return psycopg.connect(raw_dsn(settings.DATABASE_URL))
