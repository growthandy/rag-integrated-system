from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Department(str, Enum):
    HR = "인사팀"
    SECURITY = "보안팀"
    FINANCE = "재무팀"
    GENERAL_AFFAIRS = "총무팀"


class PolicyMetadata(BaseModel):
    doc_id: str
    title: str
    department: Department
    category: str
    version: str
    effective_date: str
    chunk_index: int
    content_hash: str


class ChunkPreviewRequest(BaseModel):
    doc_id: str | None = Field(None, examples=["HR-LV-2026"])
    text: str | None = Field(None, min_length=1)
    small_chunk_size: int = Field(100, ge=20, le=2000)
    large_chunk_size: int = Field(400, ge=50, le=4000)
    chunk_overlap: int = Field(0, ge=0, le=500)
    sample_size: int = Field(2, ge=1, le=5)

    @model_validator(mode="after")
    def check_sizes(self) -> "ChunkPreviewRequest":
        if not (self.doc_id or self.text):
            raise ValueError("doc_id 또는 text 중 하나가 필요합니다.")
        if self.small_chunk_size >= self.large_chunk_size:
            raise ValueError("small_chunk_size 는 large_chunk_size 보다 작아야 합니다.")
        if self.chunk_overlap >= self.small_chunk_size:
            raise ValueError("chunk_overlap 은 small_chunk_size 보다 작아야 합니다.")
        return self


class ChunkPreview(BaseModel):
    chunk_size: int
    chunk_count: int
    avg_length: float
    samples: list[str]


class ChunkPreviewResponse(BaseModel):
    separators: list[str]
    small: ChunkPreview
    large: ChunkPreview


class IndexRequest(BaseModel):
    doc_ids: list[str] | None = Field(None, description="비우면 전체 규정을 동기화합니다.")
    chunk_size: int = Field(200, ge=50, le=4000)
    chunk_overlap: int = Field(30, ge=0, le=500)


class IndexResponse(BaseModel):
    collection: str
    documents: int
    total_chunks: int
    indexed_chunks: int
    skipped_chunks: int
    deleted_chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500, examples=["연차는 최대 며칠까지 이월할 수 있나요?"])
    department: Department | None = None
    k: int = Field(4, ge=1, le=10)
    score_threshold: float = Field(0.4, ge=0.0, le=1.0, description="관련성 점수(1 - 코사인 거리) 하한")


class CitedAnswerOutput(BaseModel):
    answer: str = Field(description="각 문장 끝에 [1]처럼 근거 문서 번호를 붙인 답변. 근거가 없으면 지정된 거절 문구만 쓴다.")
    cited_numbers: list[int] = Field(description="답변에 실제로 인용한 문서 번호. 근거가 없으면 빈 리스트.")


class SourceItem(BaseModel):
    number: int
    doc_id: str
    title: str
    department: str
    version: str
    chunk_index: int
    excerpt: str


class AskResponse(BaseModel):
    question: str
    department: str | None
    answer: str
    cited_numbers: list[int]
    sources: list[SourceItem]
    retrieved_count: int
