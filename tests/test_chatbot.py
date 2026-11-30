import re

from langchain_core.documents import Document

from chatbot.schemas import CitedAnswerOutput
from chatbot.service import NO_ANSWER, build_chunks, preview_chunks, select_cited_sources

POLICY = {
    "doc_id": "HR-LV-2026",
    "title": "연차휴가 운영 규정",
    "department": "인사팀",
    "category": "근태",
    "version": "2026.1",
    "effective_date": "2026-01-01",
    "content": "제1조(목적) 이 규정은 연차휴가 기준을 정한다.\n\n"
    "제2조(부여) 1년간 80% 이상 출근한 직원에게 15일의 연차를 부여한다. 3년 이상 근속하면 2년마다 1일을 더한다.\n\n"
    "제3조(이월) 미사용 연차는 다음 해 3월 31일까지 최대 5일 이월할 수 있다.",
}


def make_doc(number: int) -> Document:
    return Document(
        page_content=f"규정 본문 {number}",
        metadata={"doc_id": f"D{number}", "title": f"규정 {number}", "department": "인사팀", "chunk_index": 0, "version": "1"},
    )


def test_chunk_ids_follow_doc_index_hash_format_and_are_stable():
    first, second = build_chunks(POLICY, 80, 0), build_chunks(POLICY, 80, 0)
    assert [d.id for d in first] == [d.id for d in second]
    for index, doc in enumerate(first):
        content_hash = doc.metadata["content_hash"]
        assert re.fullmatch(r"[0-9a-f]{64}", content_hash)
        assert doc.id == f"HR-LV-2026_{index}_{content_hash[:8]}"
        assert doc.metadata["chunk_index"] == index


def test_department_change_changes_every_hash():
    moved = {**POLICY, "department": "총무팀"}
    before = {d.metadata["content_hash"] for d in build_chunks(POLICY, 80, 0)}
    after = {d.metadata["content_hash"] for d in build_chunks(moved, 80, 0)}
    assert before.isdisjoint(after)


def test_preview_small_chunks_outnumber_large_chunks():
    result = preview_chunks(POLICY["content"], small=60, large=400, overlap=0, sample_size=2)
    assert result.small.chunk_count > result.large.chunk_count == 1
    assert len(result.small.samples) == 2


def test_only_cited_documents_become_sources():
    docs = [make_doc(1), make_doc(2), make_doc(3)]
    output = CitedAnswerOutput(answer="가 [2]. 나 [3]. 다 [5].", cited_numbers=[3, 2, 5, 2])
    answer, numbers, sources = select_cited_sources(output, docs)
    assert numbers == [2, 3]
    assert [s.doc_id for s in sources] == ["D2", "D3"]
    assert "[5]" not in answer


def test_no_valid_citation_returns_fixed_message_and_empty_list():
    docs = [make_doc(1)]
    for output in (
        CitedAnswerOutput(answer="추측한 답", cited_numbers=[]),
        CitedAnswerOutput(answer="엉뚱한 번호 [4]", cited_numbers=[4]),
    ):
        assert select_cited_sources(output, docs) == (NO_ANSWER, [], [])
    assert select_cited_sources(CitedAnswerOutput(answer="x [1]", cited_numbers=[1]), []) == (NO_ANSWER, [], [])
