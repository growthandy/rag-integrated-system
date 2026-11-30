import json
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import chatbot.service as chatbot_service
import evaluations.service as evaluation_service
import recommend.service as recommend_service
from chatbot.schemas import CitedAnswerOutput, Department
from evaluations.schemas import PipelineMode, RelevantProductsOutput
from recommend.schemas import PersonalizedRequest, RerankItem, RerankOutput, RewrittenQueryOutput, UserActivityLog
from shared.core import vector_store
from shared.core.config import settings

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL 이 없으면 pgvector 통합 테스트를 건너뛴다")
EXACT_CODE = "NR-GAMER15-R7-4060-32-1T"


class CountingEmbeddings(DeterministicFakeEmbedding):
    embedded: int = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded += len(texts)
        return super().embed_documents(texts)


def fake_structured(schema, text: str):
    ids = re.findall(r"product_id=(P\d{4})", text)
    if schema is RewrittenQueryOutput:
        return RewrittenQueryOutput(keyword_query="NR-GAMER15 4060 32GB", semantic_query="영상 편집용 게이밍 노트북", requirements=["RAM 32GB 이상"])
    if schema is RerankOutput:
        items = [RerankItem(product_id=pid, spec_summary="스펙 한 줄\n둘째 줄", reason="최근 NR-GAMER15 를 조회했어요.") for pid in ids[:3]]
        return RerankOutput(items=[RerankItem(product_id="P9999", spec_summary="x", reason="x"), *items])
    if schema is RelevantProductsOutput:
        return RelevantProductsOutput(product_ids=ids[:2])
    return CitedAnswerOutput(answer="연차는 최대 5일 이월할 수 있습니다 [1]. 근거 없는 번호 [9].", cited_numbers=[1, 9])


class FakeLLM(RunnableLambda):
    def __init__(self):
        super().__init__(lambda prompt: AIMessage(content="테스트 답변"))

    def with_structured_output(self, schema):
        return RunnableLambda(lambda prompt: fake_structured(schema, prompt.to_string()))


def drop_test_collections() -> None:
    conn = vector_store.get_raw_db_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.langchain_pg_collection')")
        if cur.fetchone()[0]:
            cur.execute(r"DELETE FROM langchain_pg_collection WHERE name LIKE 'test\_%'")
    conn.commit()
    conn.close()


@pytest.fixture
def env(tmp_path, monkeypatch):
    suffix = uuid.uuid4().hex[:8]
    monkeypatch.setattr(settings, "DATABASE_URL", TEST_DATABASE_URL)
    drop_test_collections()
    embeddings = CountingEmbeddings(size=64)
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(settings, "POLICY_COLLECTION", f"test_policy_{suffix}")
    monkeypatch.setattr(settings, "PRODUCT_COLLECTION", f"test_product_{suffix}")
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: embeddings)
    for module in (chatbot_service, recommend_service, evaluation_service):
        monkeypatch.setattr(module, "get_llm", FakeLLM)
    monkeypatch.setattr(recommend_service, "_index", None)
    vector_store.get_vector_store.cache_clear()
    from samples import ensure_sample_files
    ensure_sample_files(tmp_path)
    yield embeddings
    vector_store.get_vector_store.cache_clear()
    drop_test_collections()


def test_policy_index_skips_unchanged_and_replaces_changed(env, tmp_path):
    first = chatbot_service.index_documents(None, 400, 50)
    assert first.indexed_chunks == first.total_chunks > 0
    embedded_after_first = env.embedded

    second = chatbot_service.index_documents(None, 400, 50)
    assert (second.indexed_chunks, second.skipped_chunks, second.deleted_chunks) == (0, first.total_chunks, 0)
    assert env.embedded == embedded_after_first

    policies = json.loads((tmp_path / "policies.json").read_text(encoding="utf-8"))
    policies[0]["content"] = policies[0]["content"].replace("최대 5일", "최대 10일")
    (tmp_path / "policies.json").write_text(json.dumps(policies, ensure_ascii=False), encoding="utf-8")
    third = chatbot_service.index_documents([policies[0]["doc_id"]], 400, 50)
    assert third.indexed_chunks == third.deleted_chunks >= 1
    assert len(chatbot_service._fetch_existing_hashes(None)) == first.total_chunks


@pytest.mark.filterwarnings("ignore:Relevance scores must be between 0 and 1")
def test_ask_filters_department_and_returns_only_cited_sources(env):
    chatbot_service.index_documents(None, 400, 50)
    result = chatbot_service.ask("연차 이월은 며칠까지?", Department.HR, k=3, score_threshold=-1.0)
    assert result.retrieved_count == 3
    assert result.cited_numbers == [1]
    assert [s.department for s in result.sources] == ["인사팀"]
    assert "[9]" not in result.answer


def test_catalog_sync_batches_then_skips_every_existing_id(env):
    first = recommend_service.sync_catalog(100)
    assert (first.inserted, first.batches) == (1000, 10)
    embedded_after_first = env.embedded
    second = recommend_service.sync_catalog(100)
    assert (second.inserted, second.skipped, second.batches) == (0, 1000, 0)
    assert env.embedded == embedded_after_first


def test_hybrid_search_prefilters_both_retrievers(env):
    recommend_service.sync_catalog(100)
    hits = recommend_service.hybrid_search(EXACT_CODE, EXACT_CODE, "노트북", 2_500_000, 10, 20, (0.8, 0.2))
    assert hits and all(h.metadata["category"] == "노트북" and h.metadata["price"] <= 2_500_000 for h in hits)
    exact = next(h for h in hits if h.metadata["model_code"] == EXACT_CODE)
    assert exact.bm25_rank == 1


def test_personalized_keeps_valid_candidates_with_one_line_specs(env):
    recommend_service.sync_catalog(100)
    req = PersonalizedRequest(
        user_id="u1",
        request="영상 편집도 되는 게이밍 노트북",
        activity_logs=[UserActivityLog(action="view", product_id="P0013"), UserActivityLog(action="search", keyword="RTX 4060")],
        top_k=2,
    )
    result = recommend_service.personalize(req)
    assert len(result.recommendations) == 2
    assert all("\n" not in r.spec_summary and r.product_id != "P9999" for r in result.recommendations)


def test_collect_gathers_contexts_for_both_modes(env):
    recommend_service.sync_catalog(100)
    items = evaluation_service.load_golden(None, 2)
    for mode in PipelineMode:
        records = evaluation_service.collect(items, mode)
        assert all(r["contexts"] and r["answer"] == "테스트 답변" for r in records)


def test_lifespan_prepares_files_and_collections_and_422_uses_fail_format(env, tmp_path):
    from main import app

    with TestClient(app) as client:
        assert {"policies.json", "korean_products.json", "golden_qa.json"} <= {p.name for p in tmp_path.iterdir()}
        conn = vector_store.get_raw_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT name FROM langchain_pg_collection")
            names = {row[0] for row in cur.fetchall()}
        conn.close()
        assert {settings.POLICY_COLLECTION, settings.PRODUCT_COLLECTION} <= names

        res = client.post("/v1/chatbot/ask", json={"question": "", "k": 0})
        assert res.status_code == 422
        assert set(res.json()["errors"]) == {"question", "k"}
