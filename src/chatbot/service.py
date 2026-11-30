import hashlib
import json
import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chatbot.schemas import (
    AskResponse,
    ChunkPreview,
    ChunkPreviewResponse,
    CitedAnswerOutput,
    Department,
    IndexResponse,
    PolicyMetadata,
    SourceItem,
)
from samples import read_json
from shared.core.config import settings
from shared.core.exceptions import NotFoundException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm, get_raw_db_connection, get_vector_store

logger = get_logger(__name__)

SEPARATORS = ["\n\n", "\n", ".", " ", ""]
NO_ANSWER = "제공된 규정에서 확인할 수 없습니다."
HASH_FIELDS = ("doc_id", "title", "department", "category", "version", "effective_date")

EXISTING_HASHES_SQL = """
    SELECT e.id, e.cmetadata->>'content_hash'
    FROM langchain_pg_embedding e
    JOIN langchain_pg_collection c ON c.uuid = e.collection_id
    WHERE c.name = %(collection)s
      AND (%(doc_ids)s::text[] IS NULL OR e.cmetadata->>'doc_id' = ANY(%(doc_ids)s::text[]))
"""

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "당신은 사내 규정 안내 챗봇입니다. 아래 [문서]에 적힌 내용만 근거로 답합니다.\n"
        "1. 답변의 각 문장 끝에 근거 문서 번호를 [1] 형식으로 붙입니다.\n"
        "2. cited_numbers 에는 답변에서 실제로 인용한 번호만 넣습니다.\n"
        "3. 문서에 근거가 없으면 추측하지 말고 answer 에 '{no_answer}' 만 쓰고 cited_numbers 는 빈 리스트로 둡니다.\n\n"
        "[문서]\n{context}",
    ),
    ("human", "{question}"),
])


def make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS)


def preview_chunks(text: str, small: int, large: int, overlap: int, sample_size: int) -> ChunkPreviewResponse:
    previews = {}
    for label, size in (("small", small), ("large", large)):
        chunks = make_splitter(size, overlap).split_text(text)
        previews[label] = ChunkPreview(
            chunk_size=size,
            chunk_count=len(chunks),
            avg_length=round(sum(map(len, chunks)) / max(len(chunks), 1), 1),
            samples=chunks[:sample_size],
        )
    return ChunkPreviewResponse(separators=SEPARATORS, **previews)


def select_policies(doc_ids: list[str] | None) -> list[dict]:
    policies = read_json("policies.json")
    if doc_ids is None:
        return policies
    by_id = {p["doc_id"]: p for p in policies}
    missing = [doc_id for doc_id in doc_ids if doc_id not in by_id]
    if missing:
        raise NotFoundException("등록되지 않은 규정입니다.", errors={"doc_ids": missing})
    return [by_id[doc_id] for doc_id in doc_ids]


def build_chunks(policy: dict, chunk_size: int, chunk_overlap: int) -> list[Document]:
    base = {field: policy[field] for field in HASH_FIELDS}
    docs = []
    for index, text in enumerate(make_splitter(chunk_size, chunk_overlap).split_text(policy["content"])):
        payload = json.dumps({**base, "content": text}, ensure_ascii=False, sort_keys=True)
        content_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        metadata = PolicyMetadata(**base, chunk_index=index, content_hash=content_hash)
        docs.append(Document(
            id=f"{policy['doc_id']}_{index}_{content_hash[:8]}",
            page_content=text,
            metadata=metadata.model_dump(mode="json"),
        ))
    return docs


def _fetch_existing_hashes(doc_ids: list[str] | None) -> dict[str, str]:
    get_vector_store(settings.POLICY_COLLECTION)
    conn = get_raw_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(EXISTING_HASHES_SQL, {"collection": settings.POLICY_COLLECTION, "doc_ids": doc_ids})
            return dict(cur.fetchall())
    finally:
        conn.close()


def index_documents(doc_ids: list[str] | None, chunk_size: int, chunk_overlap: int) -> IndexResponse:
    policies = select_policies(doc_ids)
    chunks = [doc for policy in policies for doc in build_chunks(policy, chunk_size, chunk_overlap)]
    existing = _fetch_existing_hashes(doc_ids)
    new_chunks = [doc for doc in chunks if existing.get(doc.id) != doc.metadata["content_hash"]]
    stale_ids = sorted(existing.keys() - {doc.id for doc in chunks})

    store = get_vector_store(settings.POLICY_COLLECTION)
    if stale_ids:
        store.delete(ids=stale_ids)
    if new_chunks:
        store.add_documents(new_chunks, ids=[doc.id for doc in new_chunks])

    result = IndexResponse(
        collection=settings.POLICY_COLLECTION,
        documents=len(policies),
        total_chunks=len(chunks),
        indexed_chunks=len(new_chunks),
        skipped_chunks=len(chunks) - len(new_chunks),
        deleted_chunks=len(stale_ids),
    )
    logger.info("규정 증분 적재 %s", result.model_dump())
    return result


def build_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{number}] ({doc.metadata['title']} · {doc.metadata['department']} · v{doc.metadata['version']})\n{doc.page_content}"
        for number, doc in enumerate(docs, start=1)
    )


def select_cited_sources(output: CitedAnswerOutput, docs: list[Document]) -> tuple[str, list[int], list[SourceItem]]:
    numbers = sorted({n for n in output.cited_numbers if 1 <= n <= len(docs)})
    if not numbers:
        return NO_ANSWER, [], []
    answer = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in numbers else "", output.answer).strip()
    sources = [
        SourceItem(
            number=n,
            doc_id=docs[n - 1].metadata["doc_id"],
            title=docs[n - 1].metadata["title"],
            department=docs[n - 1].metadata["department"],
            version=docs[n - 1].metadata["version"],
            chunk_index=docs[n - 1].metadata["chunk_index"],
            excerpt=docs[n - 1].page_content[:120],
        )
        for n in numbers
    ]
    return answer, numbers, sources


def ask(question: str, department: Department | None, k: int, score_threshold: float) -> AskResponse:
    search_kwargs: dict = {"k": k, "score_threshold": score_threshold}
    if department:
        search_kwargs["filter"] = {"department": {"$eq": department.value}}
    retriever = get_vector_store(settings.POLICY_COLLECTION).as_retriever(
        search_type="similarity_score_threshold", search_kwargs=search_kwargs
    )
    docs = retriever.invoke(question)

    if docs:
        chain = PROMPT | get_llm().with_structured_output(CitedAnswerOutput)
        output = chain.invoke({"no_answer": NO_ANSWER, "context": build_context(docs), "question": question})
    else:
        output = CitedAnswerOutput(answer=NO_ANSWER, cited_numbers=[])

    answer, numbers, sources = select_cited_sources(output, docs)
    logger.info("규정 질의 retrieved=%d cited=%s department=%s", len(docs), numbers, department)
    return AskResponse(
        question=question,
        department=department.value if department else None,
        answer=answer,
        cited_numbers=numbers,
        sources=sources,
        retrieved_count=len(docs),
    )
