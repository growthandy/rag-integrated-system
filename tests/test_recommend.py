import pytest

from recommend.schemas import RerankItem, RerankOutput
from recommend.service import (
    Candidate,
    default_weights,
    finalize_recommendations,
    matches,
    tokenize,
    vector_filter,
    weighted_rrf,
)


def candidate(product_id: str) -> Candidate:
    meta = {
        "product_id": product_id, "name": f"상품 {product_id}", "model_code": f"AA-{product_id}",
        "cpu": "AMD 라이젠 7", "gpu": "지포스 RTX 4060", "ram_gb": 32, "ssd": "1TB", "price": 1_500_000,
    }
    return Candidate(product_id=product_id, rrf_score=0.01, bm25_rank=1, vector_rank=1, metadata=meta, content="")


def item(product_id: str, spec: str = "R7 · RTX 4060 · 32GB · 1TB · 1,500,000원") -> RerankItem:
    return RerankItem(product_id=product_id, spec_summary=spec, reason="최근 RTX 4060 모델을 여러 번 조회했어요.")


def test_tokenizer_keeps_full_code_base_model_and_parts():
    tokens = set(tokenize("NR-GAMER15-R7-4060-32-1T 문의"))
    assert {"nr-gamer15-r7-4060-32-1t", "nr-gamer15", "nr-gamer15-r7", "r7", "4060"} <= tokens


def test_tokenizer_strips_korean_particles():
    assert {"노트북", "4060"} <= set(tokenize("노트북을 4060으로 찾아요"))


def test_weighted_rrf_counts_ranks_from_one():
    fused = weighted_rrf([(["A", "B"], 0.8), (["B", "C"], 0.2)])
    scores = dict(fused)
    assert scores["A"] == pytest.approx(0.8 / 61)
    assert scores["B"] == pytest.approx(0.8 / 62 + 0.2 / 61)
    assert [item_id for item_id, _ in fused] == ["B", "A", "C"]


def test_metadata_filter_applies_category_and_budget():
    meta = {"category": "노트북", "price": 1_500_000}
    assert matches(meta, "노트북", 1_500_000)
    assert not matches(meta, "데스크탑", None)
    assert not matches(meta, None, 1_499_999)
    assert vector_filter("노트북", 2_000_000) == {"category": {"$eq": "노트북"}, "price": {"$lte": 2_000_000}}
    assert vector_filter(None, None) is None


def test_model_code_queries_lean_on_bm25():
    assert default_weights("NR-GAMER15-R7-4060-32-1T 가격") == (0.8, 0.2)
    assert default_weights("가벼운 사무용 노트북") == (0.5, 0.5)


def test_rerank_keeps_candidate_ids_once_with_one_line_specs():
    candidates = [candidate("P1"), candidate("P2"), candidate("P3")]
    output = RerankOutput(items=[item("P9"), item("P2", "R7 · RTX 4060\n추가 설명"), item("P2"), item("P1")])
    recs = finalize_recommendations(output, candidates, top_k=2)
    assert [r.product_id for r in recs] == ["P2", "P1"]
    assert [r.rank for r in recs] == [1, 2]
    assert recs[0].spec_summary == "R7 · RTX 4060"


def test_rerank_without_valid_ids_falls_back_to_search_order():
    candidates = [candidate("P1"), candidate("P2")]
    recs = finalize_recommendations(RerankOutput(items=[item("P9")]), candidates, top_k=2)
    assert [r.product_id for r in recs] == ["P1", "P2"]
    assert "1,500,000원" in recs[0].spec_summary
