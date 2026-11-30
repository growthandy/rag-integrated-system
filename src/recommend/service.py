import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from rank_bm25 import BM25Okapi

from recommend.schemas import (
    CatalogSyncResponse,
    KoreanProductMetadata,
    PersonalizedRequest,
    PersonalizedResponse,
    Recommendation,
    RerankOutput,
    RewrittenQueryOutput,
    UserActivityLog,
)
from samples import read_json
from shared.core.config import settings
from shared.core.exceptions import ConflictException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store

logger = get_logger(__name__)

RRF_K = 60
TOKEN_RE = re.compile(r"[0-9a-z가-힣]+(?:-[0-9a-z]+)*")
PARTICLE_RE = re.compile(r"(으로|에서|에게|까지|부터|은|는|이|가|을|를|의|에|로|와|과|도|만)$")
MODEL_CODE_RE = re.compile(r"[A-Za-z]{2,}-[A-Za-z0-9]+")
FALLBACK_REASON = "재정렬 결과를 확인하지 못해 검색 순위대로 추천합니다."

COLLECTION_ROWS_SQL = """
    SELECT e.id, e.document, e.cmetadata
    FROM langchain_pg_embedding e
    JOIN langchain_pg_collection c ON c.uuid = e.collection_id
    WHERE c.name = %s
    ORDER BY e.id
"""

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "너는 쇼핑몰 검색 질의 설계자다. 고객의 현재 요청과 최근 활동 로그를 보고 검색 질의를 두 갈래로 만든다.\n"
        "- keyword_query: BM25 키워드 검색용. 모델코드·라인업·브랜드·CPU·GPU·RAM 같은 키워드만 공백으로 나열한다.\n"
        "- semantic_query: 벡터 검색용. 용도·선호·피하고 싶은 점을 담은 자연어 한 문장.\n"
        "- requirements: 반드시 맞아야 하는 상세 조건 목록. 없으면 빈 목록.\n"
        "활동 로그에 없는 취향은 지어내지 않는다.",
    ),
    ("human", "현재 요청: {request}\n\n최근 활동 로그:\n{activity}"),
])

RERANK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "너는 상품 추천 재정렬 담당자다. [후보 상품] 안에서만 고객에게 맞는 순서로 최대 {top_k}개를 고른다.\n"
        "1. 같은 라인업의 파생 모델(CPU·GPU·RAM·SSD 차이)은 요구조건과 하나씩 대조해, 조건을 모두 만족하는 모델을 위에 둔다.\n"
        "2. spec_summary 는 수식어 없이 'CPU · GPU · RAM · SSD · 가격' 한 줄로 쓴다.\n"
        "3. reason 은 활동 로그(검색·조회·장바구니·리뷰)와 상품 리뷰 요약에 실제로 있는 내용만 근거로 1~2문장으로 쓴다.\n"
        "4. product_id 는 후보 목록의 값을 그대로 쓴다.",
    ),
    ("human", "고객 요청: {request}\n요구조건: {requirements}\n\n활동 로그:\n{activity}\n\n[후보 상품]\n{candidates}"),
])


@dataclass
class Candidate:
    product_id: str
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None
    metadata: dict
    content: str


@dataclass
class Bm25Index:
    ids: list[str]
    contents: list[str]
    metas: list[dict]
    bm25: BM25Okapi


# 프로세스 메모리 캐시: 워커가 여럿이면 sync 뒤 다른 워커의 색인은 재시작 전까지 갱신되지 않는다.
_index: Bm25Index | None = None


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN_RE.findall(text.lower()):
        tokens.append(token)
        if "-" in token:
            parts = token.split("-")
            tokens.extend(parts)
            tokens.extend("-".join(parts[:end]) for end in range(2, len(parts)))
        elif (stem := PARTICLE_RE.sub("", token)) and stem != token and re.search("[가-힣]", token):
            tokens.append(stem)
    return tokens


def weighted_rrf(rankings: list[tuple[list[str], float]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ids, weight in rankings:
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def matches(meta: dict, category: str | None, max_price: int | None) -> bool:
    return (category is None or meta["category"] == category) and (max_price is None or meta["price"] <= max_price)


def vector_filter(category: str | None, max_price: int | None) -> dict | None:
    conditions: dict = {}
    if category:
        conditions["category"] = {"$eq": category}
    if max_price:
        conditions["price"] = {"$lte": max_price}
    return conditions or None


def default_weights(query: str) -> tuple[float, float]:
    return (0.8, 0.2) if MODEL_CODE_RE.search(query) else (0.5, 0.5)


def spec_line(meta: dict) -> str:
    return f"{meta['cpu']} · {meta['gpu']} · RAM {meta['ram_gb']}GB · SSD {meta['ssd']} · {meta['price']:,}원"


def product_document(product: dict) -> Document:
    metadata = KoreanProductMetadata(**{field: product[field] for field in KoreanProductMetadata.model_fields})
    content = (
        f"상품명: {product['name']}\n"
        f"모델코드: {product['model_code']}\n"
        f"브랜드: {product['brand']} / 카테고리: {product['category']}\n"
        f"사양: {product['cpu']} · {product['gpu']} · RAM {product['ram_gb']}GB · SSD {product['ssd']}\n"
        f"가격: {product['price']:,}원 / 평점: {product['rating']}\n"
        f"설명: {product['description']}\n"
        f"리뷰 요약: {product['review_summary']}"
    )
    return Document(id=product["product_id"], page_content=content, metadata=metadata.model_dump(mode="json"))


def _fetch_collection_rows() -> list[tuple[str, str, dict]]:
    get_vector_store(settings.PRODUCT_COLLECTION)
    conn = get_raw_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(COLLECTION_ROWS_SQL, (settings.PRODUCT_COLLECTION,))
            return cur.fetchall()
    finally:
        conn.close()


def get_bm25_index() -> Bm25Index:
    global _index
    if _index is None:
        rows = _fetch_collection_rows()
        if not rows:
            raise ConflictException("상품 카탈로그가 비어 있습니다. /v1/recommend/catalog/sync 를 먼저 호출하세요.")
        _index = Bm25Index(
            ids=[row[0] for row in rows],
            contents=[row[1] for row in rows],
            metas=[row[2] for row in rows],
            bm25=BM25Okapi([tokenize(row[1]) for row in rows]),
        )
        logger.info("BM25 색인 생성 (%d건)", len(rows))
    return _index


def sync_catalog(batch_size: int) -> CatalogSyncResponse:
    global _index
    products = read_json("korean_products.json")
    unique: dict[str, dict] = {}
    for product in products:
        unique.setdefault(product["product_id"], product)
    existing = {row[0] for row in _fetch_collection_rows()}
    new_docs = [product_document(p) for pid, p in unique.items() if pid not in existing]

    store = get_vector_store(settings.PRODUCT_COLLECTION)
    batches = [new_docs[i : i + batch_size] for i in range(0, len(new_docs), batch_size)]
    for number, batch in enumerate(batches, start=1):
        store.add_documents(batch, ids=[doc.id for doc in batch])
        logger.info("카탈로그 배치 %d/%d 적재 (%d건)", number, len(batches), len(batch))
    if new_docs:
        _index = None

    skipped = len(unique) - len(new_docs)
    logger.info("카탈로그 동기화 완료: 신규 %d건 적재, 기존 %d건 스킵", len(new_docs), skipped)
    return CatalogSyncResponse(
        collection=settings.PRODUCT_COLLECTION,
        total_in_file=len(products),
        duplicates_in_file=len(products) - len(unique),
        inserted=len(new_docs),
        skipped=skipped,
        batches=len(batches),
        batch_size=batch_size,
    )


def hybrid_search(
    keyword_query: str,
    semantic_query: str,
    category: str | None,
    max_price: int | None,
    top_k: int,
    candidate_k: int,
    weights: tuple[float, float],
) -> list[Candidate]:
    index = get_bm25_index()
    scores = index.bm25.get_scores(tokenize(keyword_query))
    order = sorted(range(len(index.ids)), key=lambda i: scores[i], reverse=True)
    bm25_ids = [index.ids[i] for i in order if scores[i] > 0 and matches(index.metas[i], category, max_price)][:candidate_k]

    hits = get_vector_store(settings.PRODUCT_COLLECTION).similarity_search_with_score(
        semantic_query, k=candidate_k, filter=vector_filter(category, max_price)
    )
    hits.sort(key=lambda pair: pair[1])
    vector_ids = [doc.metadata["product_id"] for doc, _ in hits]

    sources = {pid: (meta, content) for pid, meta, content in zip(index.ids, index.metas, index.contents)}
    fused = weighted_rrf([(bm25_ids, weights[0]), (vector_ids, weights[1])])[:top_k]
    return [
        Candidate(
            product_id=pid,
            rrf_score=round(score, 6),
            bm25_rank=bm25_ids.index(pid) + 1 if pid in bm25_ids else None,
            vector_rank=vector_ids.index(pid) + 1 if pid in vector_ids else None,
            metadata=sources[pid][0],
            content=sources[pid][1],
        )
        for pid, score in fused
        if pid in sources
    ]


def describe_activity(logs: list[UserActivityLog], metas: dict[str, dict]) -> str:
    lines = []
    for log in logs:
        target = log.keyword or ""
        if log.product_id and (meta := metas.get(log.product_id)):
            target = f"{meta['name']} ({meta['model_code']}, {meta['price']:,}원)"
        lines.append(f"- {log.action}: {target}" + (f" — {log.detail}" if log.detail else ""))
    return "\n".join(lines) or "- 활동 이력 없음"


def finalize_recommendations(output: RerankOutput, candidates: list[Candidate], top_k: int) -> list[Recommendation]:
    by_id = {c.product_id: c for c in candidates}
    picked: dict[str, tuple[Candidate, str, str]] = {}
    for item in output.items:
        if item.product_id in by_id and item.product_id not in picked:
            candidate = by_id[item.product_id]
            spec = (item.spec_summary.strip().splitlines() or [spec_line(candidate.metadata)])[0]
            picked[item.product_id] = (candidate, spec, item.reason.strip())
    rows = list(picked.values()) or [(c, spec_line(c.metadata), FALLBACK_REASON) for c in candidates]
    return [
        Recommendation(
            rank=rank,
            product_id=c.product_id,
            name=c.metadata["name"],
            model_code=c.metadata["model_code"],
            price=c.metadata["price"],
            spec_summary=spec,
            reason=reason,
        )
        for rank, (c, spec, reason) in enumerate(rows[:top_k], start=1)
    ]


def personalize(req: PersonalizedRequest) -> PersonalizedResponse:
    index = get_bm25_index()
    activity = describe_activity(req.activity_logs, dict(zip(index.ids, index.metas)))
    rewritten = (REWRITE_PROMPT | get_llm().with_structured_output(RewrittenQueryOutput)).invoke(
        {"request": req.request, "activity": activity}
    )
    candidates = hybrid_search(
        rewritten.keyword_query,
        rewritten.semantic_query,
        req.category.value if req.category else None,
        req.max_price,
        top_k=10,
        candidate_k=30,
        weights=(0.5, 0.5),
    )
    recommendations: list[Recommendation] = []
    if candidates:
        reranked = (RERANK_PROMPT | get_llm().with_structured_output(RerankOutput)).invoke({
            "top_k": req.top_k,
            "request": req.request,
            "requirements": ", ".join(rewritten.requirements) or "없음",
            "activity": activity,
            "candidates": "\n\n".join(f"- product_id={c.product_id}\n{c.content}" for c in candidates),
        })
        recommendations = finalize_recommendations(reranked, candidates, req.top_k)
    logger.info(
        "개인화 추천 user=%s keyword=%r semantic=%r -> %s",
        req.user_id, rewritten.keyword_query, rewritten.semantic_query, [r.product_id for r in recommendations],
    )
    return PersonalizedResponse(
        user_id=req.user_id,
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        requirements=rewritten.requirements,
        candidates_considered=len(candidates),
        recommendations=recommendations,
    )
