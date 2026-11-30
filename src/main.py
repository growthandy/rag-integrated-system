from contextlib import asynccontextmanager

from fastapi import FastAPI

from chatbot.router import router as chatbot_router
from evaluations.router import router as evaluations_router
from recommend.router import router as recommend_router
from samples import ensure_sample_files
from shared.core.config import settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store

logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("서버 시작: 샘플 데이터와 벡터 컬렉션을 준비합니다.")
    for name, state in ensure_sample_files(settings.DATA_DIR).items():
        logger.info("샘플 파일 %s: %s", name, state)

    conn = get_raw_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), version()")
            database, version = cur.fetchone()
        logger.info("DB 연결 확인: %s (%s)", database, version.split(",")[0])
    finally:
        conn.close()

    for collection in (settings.POLICY_COLLECTION, settings.PRODUCT_COLLECTION):
        get_vector_store(collection)
        logger.info("컬렉션 준비 완료: %s", collection)

    logger.info("준비 완료: LLM=%s (reasoning_effort=%s), 임베딩=%s", settings.LLM_MODEL, settings.REASONING_EFFORT, settings.EMBEDDING_MODEL)
    yield
    logger.info("서버 종료")


app = FastAPI(title="RAG 통합 시스템", version="1.0.0", lifespan=lifespan)
register_exception_handlers(app)
app.include_router(chatbot_router)
app.include_router(recommend_router)
app.include_router(evaluations_router)
