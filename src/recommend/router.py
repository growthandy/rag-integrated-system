from fastapi import APIRouter

from recommend import service
from recommend.schemas import (
    CatalogSyncRequest,
    CatalogSyncResponse,
    HybridItem,
    HybridSearchRequest,
    HybridSearchResponse,
    PersonalizedRequest,
    PersonalizedResponse,
)
from shared.core.schemas import APIResponse

router = APIRouter(prefix="/v1/recommend", tags=["3. 하이브리드 상품 추천"])


@router.post("/catalog/sync", response_model=APIResponse[CatalogSyncResponse])
def sync_catalog(req: CatalogSyncRequest = CatalogSyncRequest()):
    return APIResponse.ok(service.sync_catalog(req.batch_size))


@router.post("/search/hybrid", response_model=APIResponse[HybridSearchResponse])
def search_hybrid(req: HybridSearchRequest):
    if req.bm25_weight is not None and req.vector_weight is not None:
        weights = (req.bm25_weight, req.vector_weight)
    else:
        weights = service.default_weights(req.query)
    category = req.category.value if req.category else None
    hits = service.hybrid_search(req.query, req.query, category, req.max_price, req.top_k, req.candidate_k, weights)
    results = [
        HybridItem(
            rank=rank,
            product_id=hit.product_id,
            name=hit.metadata["name"],
            model_code=hit.metadata["model_code"],
            category=hit.metadata["category"],
            price=hit.metadata["price"],
            rrf_score=hit.rrf_score,
            bm25_rank=hit.bm25_rank,
            vector_rank=hit.vector_rank,
        )
        for rank, hit in enumerate(hits, start=1)
    ]
    return APIResponse.ok(HybridSearchResponse(
        query=req.query,
        weights={"bm25": weights[0], "vector": weights[1]},
        filters=service.vector_filter(category, req.max_price) or {},
        results=results,
    ))


@router.post("/personalized", response_model=APIResponse[PersonalizedResponse])
def personalized(req: PersonalizedRequest):
    return APIResponse.ok(service.personalize(req))
