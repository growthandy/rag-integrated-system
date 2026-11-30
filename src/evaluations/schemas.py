from enum import Enum

from pydantic import BaseModel, Field


class QueryType(str, Enum):
    EXACT_KEYWORD = "exact_keyword"
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"


class PipelineMode(str, Enum):
    VECTOR_ONLY = "vector_only"
    HYBRID_RERANK = "hybrid_rerank"


class FailureType(str, Enum):
    PASS = "PASS"
    RETRIEVAL_FAILURE = "RETRIEVAL_FAILURE"
    RANKING_FAILURE = "RANKING_FAILURE"
    GENERATION_FAILURE = "GENERATION_FAILURE"
    RELEVANCE_FAILURE = "RELEVANCE_FAILURE"
    EVALUATION_ERROR = "EVALUATION_ERROR"


class Thresholds(BaseModel):
    context_recall: float = Field(0.7, ge=0, le=1)
    context_precision: float = Field(0.7, ge=0, le=1)
    faithfulness: float = Field(0.7, ge=0, le=1)
    answer_relevancy: float = Field(0.5, ge=0, le=1, description="한국어 답변은 0.5~0.7 이 흔해 다른 지표보다 낮게 둔다")


class GoldenItem(BaseModel):
    id: str
    query_type: QueryType
    question: str
    ground_truth: str
    reference_product_ids: list[str]


class DatasetResponse(BaseModel):
    total: int
    by_type: dict[str, int]
    items: list[GoldenItem]


class RelevantProductsOutput(BaseModel):
    product_ids: list[str] = Field(description="질문에 답하는 데 필요한 후보의 product_id, 관련도 순")


class Diagnosis(BaseModel):
    failure_type: FailureType
    failed_metrics: list[str]
    prescriptions: list[str]


class SampleResult(BaseModel):
    id: str
    query_type: QueryType
    question: str
    answer: str
    retrieved_product_ids: list[str]
    scores: dict[str, float | None]
    diagnosis: Diagnosis


class EvaluationRequest(BaseModel):
    mode: PipelineMode = PipelineMode.VECTOR_ONLY
    query_types: list[QueryType] | None = None
    limit: int | None = Field(None, ge=1, le=50)
    thresholds: Thresholds = Field(default_factory=Thresholds)


class EvaluationResponse(BaseModel):
    mode: PipelineMode
    sample_count: int
    mean_scores: dict[str, float | None]
    failure_counts: dict[str, int]
    samples: list[SampleResult]


class RegressionRequest(BaseModel):
    query_types: list[QueryType] | None = None
    limit: int | None = Field(None, ge=1, le=50)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    tolerance: float = Field(0.0, ge=0, le=0.2, description="지표별 허용 하락 폭")


class MetricDelta(BaseModel):
    baseline: float | None
    improved: float | None
    improvement_delta: float | None
    paired_samples: int


class RegressionResponse(BaseModel):
    baseline_mode: PipelineMode = PipelineMode.VECTOR_ONLY
    improved_mode: PipelineMode = PipelineMode.HYBRID_RERANK
    metrics: dict[str, MetricDelta]
    improvement_delta: dict[str, float | None]
    baseline_failures: dict[str, int]
    improved_failures: dict[str, int]
    regression_passed: bool
    criteria: str
