from fastapi import APIRouter

from chatbot import service
from chatbot.schemas import (
    AskRequest,
    AskResponse,
    ChunkPreviewRequest,
    ChunkPreviewResponse,
    IndexRequest,
    IndexResponse,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/chatbot", tags=["2. 사내 규정 챗봇"])


@router.post("/chunks/preview", response_model=APIResponse[ChunkPreviewResponse])
def preview_chunks(req: ChunkPreviewRequest):
    text = req.text or service.select_policies([req.doc_id])[0]["content"]
    result = service.preview_chunks(text, req.small_chunk_size, req.large_chunk_size, req.chunk_overlap, req.sample_size)
    return APIResponse.ok(result)


@router.post("/documents/index", response_model=APIResponse[IndexResponse])
def index_documents(req: IndexRequest):
    return APIResponse.ok(service.index_documents(req.doc_ids, req.chunk_size, req.chunk_overlap))


@router.post("/ask", response_model=APIResponse[AskResponse])
def ask(req: AskRequest):
    return APIResponse.ok(service.ask(req.question, req.department, req.k, req.score_threshold))
