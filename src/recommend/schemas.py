from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Category(str, Enum):
    LAPTOP = "노트북"
    DESKTOP = "데스크탑"
    MINI_PC = "미니PC"


class KoreanProductMetadata(BaseModel):
    product_id: str
    name: str
    brand: str
    category: Category
    model_code: str
    base_model: str
    cpu: str
    gpu: str
    ram_gb: int
    ssd: str
    price: int
    rating: float


class CatalogSyncRequest(BaseModel):
    batch_size: int = Field(100, ge=10, le=500)


class CatalogSyncResponse(BaseModel):
    collection: str
    total_in_file: int
    duplicates_in_file: int
    inserted: int
    skipped: int
    batches: int
    batch_size: int


class HybridSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200, examples=["NR-GAMER15-R7-4060-32-1T"])
    category: Category | None = None
    max_price: int | None = Field(None, gt=0)
    top_k: int = Field(5, ge=1, le=20)
    candidate_k: int = Field(20, ge=5, le=100)
    bm25_weight: float | None = Field(None, ge=0, le=1)
    vector_weight: float | None = Field(None, ge=0, le=1)

    @model_validator(mode="after")
    def check_weights(self) -> "HybridSearchRequest":
        if (self.bm25_weight is None) != (self.vector_weight is None):
            raise ValueError("bm25_weight 와 vector_weight 는 함께 지정해야 합니다.")
        return self


class HybridItem(BaseModel):
    rank: int
    product_id: str
    name: str
    model_code: str
    category: str
    price: int
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None


class HybridSearchResponse(BaseModel):
    query: str
    weights: dict[str, float]
    filters: dict
    results: list[HybridItem]


class UserActivityLog(BaseModel):
    action: Literal["search", "view", "cart", "purchase", "review"]
    keyword: str | None = None
    product_id: str | None = None
    detail: str | None = None


class PersonalizedRequest(BaseModel):
    user_id: str = Field(min_length=1)
    request: str = Field(min_length=2, max_length=300, examples=["영상 편집도 할 수 있는 게이밍 노트북 추천해 주세요"])
    activity_logs: list[UserActivityLog] = Field(default_factory=list, max_length=50)
    category: Category | None = None
    max_price: int | None = Field(None, gt=0)
    top_k: int = Field(3, ge=1, le=5)


class RewrittenQueryOutput(BaseModel):
    keyword_query: str = Field(description="BM25용. 모델코드·라인업·브랜드·CPU·GPU·RAM 같은 키워드만 공백으로 나열")
    semantic_query: str = Field(description="벡터 검색용. 용도·선호·피하고 싶은 점을 담은 자연어 한 문장")
    requirements: list[str] = Field(description="반드시 맞아야 하는 상세 조건 (예: 'RAM 32GB 이상'). 없으면 빈 목록")


class RerankItem(BaseModel):
    product_id: str = Field(description="후보 목록에 있는 product_id 그대로")
    spec_summary: str = Field(description="수식어 없이 'CPU · GPU · RAM · SSD · 가격' 한 줄")
    reason: str = Field(description="활동 로그와 리뷰 요약에 실제로 있는 내용을 근거로 한 추천 사유 1~2문장")


class RerankOutput(BaseModel):
    items: list[RerankItem] = Field(description="요구조건에 가장 잘 맞는 순서")


class Recommendation(BaseModel):
    rank: int
    product_id: str
    name: str
    model_code: str
    price: int
    spec_summary: str
    reason: str


class PersonalizedResponse(BaseModel):
    user_id: str
    keyword_query: str
    semantic_query: str
    requirements: list[str]
    candidates_considered: int
    recommendations: list[Recommendation]
