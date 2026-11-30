from collections import Counter

from fastapi import APIRouter, Query

from evaluations import service
from evaluations.schemas import (
    DatasetResponse,
    EvaluationRequest,
    EvaluationResponse,
    QueryType,
    RegressionRequest,
    RegressionResponse,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/evaluations", tags=["4. RAGAS 평가 · 회귀 검증"])


@router.get("/dataset", response_model=APIResponse[DatasetResponse])
def dataset(query_type: list[QueryType] | None = Query(None)):
    items = service.load_golden(query_type, None)
    by_type = dict(Counter(item.query_type.value for item in items))
    return APIResponse.ok(DatasetResponse(total=len(items), by_type=by_type, items=items))


@router.post("/run", response_model=APIResponse[EvaluationResponse])
def run(req: EvaluationRequest):
    return APIResponse.ok(service.evaluate_mode(req.mode, req.query_types, req.limit, req.thresholds))


@router.post("/regression", response_model=APIResponse[RegressionResponse])
def regression(req: RegressionRequest):
    return APIResponse.ok(service.run_regression(req.query_types, req.limit, req.thresholds, req.tolerance))
