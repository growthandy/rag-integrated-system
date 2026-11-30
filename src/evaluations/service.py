import importlib
import math
import sys
from collections import Counter
from statistics import fmean
from types import ModuleType


def _patch_vertexai() -> None:
    # langchain-community 0.4 에서 지워진 vertexai 모듈을 RAGAS 가 import 해도 깨지지 않게 빈 모듈로 채운다.
    for module_name, class_name in (
        ("langchain_community.chat_models.vertexai", "ChatVertexAI"),
        ("langchain_community.llms.vertexai", "VertexAI"),
    ):
        try:
            importlib.import_module(module_name)
        except ImportError:
            stub = ModuleType(module_name)
            setattr(stub, class_name, type(class_name, (), {}))
            sys.modules[module_name] = stub


_patch_vertexai()

from datasets import Dataset  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from ragas import evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness  # noqa: E402

from evaluations.schemas import (  # noqa: E402
    Diagnosis,
    EvaluationResponse,
    FailureType,
    GoldenItem,
    MetricDelta,
    PipelineMode,
    QueryType,
    RegressionResponse,
    RelevantProductsOutput,
    SampleResult,
    Thresholds,
)
from recommend.service import default_weights, hybrid_search  # noqa: E402
from samples import read_json  # noqa: E402
from shared.core.config import settings  # noqa: E402
from shared.core.logger import get_logger  # noqa: E402
from shared.core.vector_store import get_embeddings, get_judge_llm, get_llm, get_vector_store  # noqa: E402

logger = get_logger(__name__)

METRICS = ("context_recall", "context_precision", "faithfulness", "answer_relevancy")
CONTEXT_K = 4
FAILURE_BY_METRIC = {
    "context_recall": FailureType.RETRIEVAL_FAILURE,
    "context_precision": FailureType.RANKING_FAILURE,
    "faithfulness": FailureType.GENERATION_FAILURE,
    "answer_relevancy": FailureType.RELEVANCE_FAILURE,
}
PRESCRIPTIONS = {
    "context_recall": "Low Recall — 1차 검색에서 근거가 빠졌다: BM25 가중치를 올리고 카테고리·예산 Pre-filtering 으로 후보 범위를 좁힌다.",
    "context_precision": "Low Precision — 관련 근거가 하위 순위로 밀렸다: 2단계 Re-ranking 으로 상위 후보를 다시 정렬한다.",
    "faithfulness": "Low Faithfulness — 근거에 없는 내용(환각)이 섞였다: 시스템 프롬프트의 근거 제한 규칙과 출력 스키마 제약을 강화한다.",
    "answer_relevancy": "Low Relevancy — 질문 의도와 어긋난 답이다: 질의 재작성과 답변 형식 지시를 보강한다.",
}
NAN_PRESCRIPTION = "평가 오류 — 심사 호출이 점수를 내지 못했다(NaN): 로그를 확인하고 해당 문항만 다시 평가한다."

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "너는 상품 정보 질의응답 도우미다. 아래 [상품 정보]에 있는 내용만으로 질문에 답한다. "
        "모델코드와 숫자는 그대로 옮겨 쓴다. 정보가 없으면 '제공된 상품 정보에서 확인할 수 없습니다.'라고 답한다.\n\n"
        "[상품 정보]\n{context}",
    ),
    ("human", "{question}"),
])

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "너는 검색 결과 재정렬 담당자다. 질문에 답하는 데 필요한 상품만 관련도 순으로 최대 {top_n}개 고른다. "
        "질문에 모델코드가 있으면 그 모델코드와 정확히 일치하는 상품을 맨 위에 둔다. product_id 는 후보 목록 값을 그대로 쓴다.",
    ),
    ("human", "질문: {question}\n\n[후보 상품]\n{candidates}"),
])


def is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def clean(value: float | None) -> float | None:
    return None if is_missing(value) else round(float(value), 4)


def diagnose(scores: dict[str, float | None], thresholds: Thresholds) -> Diagnosis:
    missing = [m for m in METRICS if is_missing(scores.get(m))]
    failed = [m for m in METRICS if m not in missing and scores[m] < getattr(thresholds, m)]
    if failed:
        failure_type = FAILURE_BY_METRIC[failed[0]]
    elif missing:
        failure_type = FailureType.EVALUATION_ERROR
    else:
        failure_type = FailureType.PASS
    prescriptions = [PRESCRIPTIONS[m] for m in failed] + ([NAN_PRESCRIPTION] if missing else [])
    return Diagnosis(failure_type=failure_type, failed_metrics=failed + missing, prescriptions=prescriptions)


def compare_scores(
    baseline: dict[str, dict[str, float | None]],
    improved: dict[str, dict[str, float | None]],
    tolerance: float,
) -> tuple[dict[str, MetricDelta], bool]:
    shared_ids = baseline.keys() & improved.keys()
    metrics: dict[str, MetricDelta] = {}
    for metric in METRICS:
        pairs = [
            (baseline[sid][metric], improved[sid][metric])
            for sid in shared_ids
            if not is_missing(baseline[sid].get(metric)) and not is_missing(improved[sid].get(metric))
        ]
        if not pairs:
            metrics[metric] = MetricDelta(baseline=None, improved=None, improvement_delta=None, paired_samples=0)
            continue
        before, after = fmean(b for b, _ in pairs), fmean(a for _, a in pairs)
        metrics[metric] = MetricDelta(
            baseline=round(before, 4), improved=round(after, 4), improvement_delta=round(after - before, 4), paired_samples=len(pairs)
        )
    deltas = [m.improvement_delta for m in metrics.values() if m.improvement_delta is not None]
    passed = bool(deltas) and all(d >= -tolerance for d in deltas) and fmean(deltas) > 0
    return metrics, passed


def load_golden(query_types: list[QueryType] | None, limit: int | None) -> list[GoldenItem]:
    items = [GoldenItem(**row) for row in read_json("golden_qa.json")]
    if query_types:
        items = [item for item in items if item.query_type in query_types]
    return items[:limit] if limit else items


def build_ragas_dataset(records: list[dict]) -> Dataset:
    return Dataset.from_dict({
        "user_input": [r["question"] for r in records],
        "retrieved_contexts": [r["contexts"] for r in records],
        "response": [r["answer"] for r in records],
        "reference": [r["ground_truth"] for r in records],
    })


def retrieve(question: str, mode: PipelineMode) -> list[tuple[str, str]]:
    if mode == PipelineMode.VECTOR_ONLY:
        docs = get_vector_store(settings.PRODUCT_COLLECTION).similarity_search(question, k=CONTEXT_K)
        return [(doc.metadata["product_id"], doc.page_content) for doc in docs]

    candidates = hybrid_search(question, question, None, None, top_k=10, candidate_k=20, weights=default_weights(question))
    by_id = {c.product_id: c.content for c in candidates}
    picked = (RELEVANCE_PROMPT | get_llm().with_structured_output(RelevantProductsOutput)).invoke({
        "top_n": CONTEXT_K,
        "question": question,
        "candidates": "\n\n".join(f"- product_id={c.product_id}\n{c.content}" for c in candidates),
    })
    ordered = list(dict.fromkeys(pid for pid in picked.product_ids if pid in by_id)) or list(by_id)
    return [(pid, by_id[pid]) for pid in ordered[:CONTEXT_K]]


def collect(items: list[GoldenItem], mode: PipelineMode) -> list[dict]:
    answer_chain = ANSWER_PROMPT | get_llm() | StrOutputParser()
    records = []
    for item in items:
        hits = retrieve(item.question, mode)
        contexts = [content for _, content in hits]
        answer = answer_chain.invoke({"context": "\n\n".join(contexts), "question": item.question})
        records.append({
            "item": item,
            "question": item.question,
            "ground_truth": item.ground_truth,
            "product_ids": [pid for pid, _ in hits],
            "contexts": contexts,
            "answer": answer,
        })
    return records


def run_ragas(records: list[dict]) -> list[dict[str, float | None]]:
    result = evaluate(
        dataset=build_ragas_dataset(records),
        metrics=[ContextPrecision(), ContextRecall(), Faithfulness(), AnswerRelevancy()],
        llm=LangchainLLMWrapper(get_judge_llm()),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        raise_exceptions=False,
        show_progress=False,
    )
    return [{metric: clean(row.get(metric)) for metric in METRICS} for row in result.scores]


def evaluate_mode(mode: PipelineMode, query_types: list[QueryType] | None, limit: int | None, thresholds: Thresholds) -> EvaluationResponse:
    records = collect(load_golden(query_types, limit), mode)
    samples = []
    for record, scores in zip(records, run_ragas(records)):
        item: GoldenItem = record["item"]
        diagnosis = diagnose(scores, thresholds)
        logger.info("[%s] %s %s -> %s", mode.value, item.id, scores, diagnosis.failure_type.value)
        samples.append(SampleResult(
            id=item.id,
            query_type=item.query_type,
            question=item.question,
            answer=record["answer"],
            retrieved_product_ids=record["product_ids"],
            scores=scores,
            diagnosis=diagnosis,
        ))
    means = {
        metric: clean(fmean(values)) if (values := [s.scores[metric] for s in samples if s.scores[metric] is not None]) else None
        for metric in METRICS
    }
    return EvaluationResponse(
        mode=mode,
        sample_count=len(samples),
        mean_scores=means,
        failure_counts=dict(Counter(s.diagnosis.failure_type.value for s in samples)),
        samples=samples,
    )


def run_regression(query_types: list[QueryType] | None, limit: int | None, thresholds: Thresholds, tolerance: float) -> RegressionResponse:
    baseline = evaluate_mode(PipelineMode.VECTOR_ONLY, query_types, limit, thresholds)
    improved = evaluate_mode(PipelineMode.HYBRID_RERANK, query_types, limit, thresholds)
    metrics, passed = compare_scores(
        {s.id: s.scores for s in baseline.samples},
        {s.id: s.scores for s in improved.samples},
        tolerance,
    )
    logger.info("회귀 검증 passed=%s delta=%s", passed, {m: d.improvement_delta for m, d in metrics.items()})
    return RegressionResponse(
        metrics=metrics,
        improvement_delta={m: d.improvement_delta for m, d in metrics.items()},
        baseline_failures=baseline.failure_counts,
        improved_failures=improved.failure_counts,
        regression_passed=passed,
        criteria=f"같은 문항끼리 짝지은 4개 지표의 delta 가 모두 -{tolerance} 이상이고 평균 delta 가 0 보다 크면 통과",
    )
