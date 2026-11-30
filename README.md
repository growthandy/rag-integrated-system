# RAG 통합 시스템 구축 및 정량 평가

FastAPI · LangChain · PGVector · rank_bm25 · RAGAS 로 만든 네 가지 과제를 한 서버에 담았다.

| 과제 | 엔드포인트 |
|---|---|
| 1. 공통 인프라 | `src/shared/core/*` · `src/main.py` (lifespan) |
| 2. 사내 규정 챗봇 | `POST /v1/chatbot/chunks/preview` · `POST /v1/chatbot/documents/index` · `POST /v1/chatbot/ask` |
| 3. 하이브리드 상품 추천 | `POST /v1/recommend/catalog/sync` · `POST /v1/recommend/search/hybrid` · `POST /v1/recommend/personalized` |
| 4. RAGAS 평가 · 회귀 검증 | `GET /v1/evaluations/dataset` · `POST /v1/evaluations/run` · `POST /v1/evaluations/regression` |

```text
src/
├── main.py                 # lifespan: 샘플 파일 생성 → DB 연결 확인 → 컬렉션 준비
├── samples.py              # 규정 5종 · 상품 1,000건 · Golden QA 12문항 (가상 데이터)
├── shared/core/            # config · logger · vector_store · schemas · exceptions · exception_handlers
├── chatbot/                # 과제 2 (schemas · service · router)
├── recommend/              # 과제 3
└── evaluations/            # 과제 4
tests/                      # 단위 29 + pgvector 통합 7
```

## 실행

```bash
docker compose up -d                          # 5432 를 쓰는 중이면: PG_PORT=5434 docker compose up -d
cp .env.example .env                          # OPENAI_API_KEY 입력, 포트를 바꿨다면 DATABASE_URL 도 수정
uv sync
uv run uvicorn main:app --app-dir src --reload --port 8000
```

Swagger: http://localhost:8000/docs

```bash
uv run pytest                                                                                   # 단위 테스트
TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5434/rag_db uv run pytest    # pgvector 통합 포함
```

통합 테스트는 가짜 임베딩 · 가짜 LLM 을 써서 OpenAI 를 호출하지 않는다.

---

## 1. 공통 인프라 및 애플리케이션 뼈대

- `pyproject.toml` 의 `[tool.uv] package = false` — `src/` 를 패키지로 설치하지 않고 `--app-dir src` 로 실행한다.
- `config.py` 가 LLM(`gpt-5-mini`, `reasoning_effort=low`) · 임베딩 · DB · 컬렉션 설정을 모으고, `logger.py` 는 `basicConfig(force=True)` 로 Uvicorn 보다 나중에 설정해도 포맷을 강제한다.
- `vector_store.py` 팩토리는 벤더 클래스가 아니라 추상 타입을 돌려준다.
  - `get_llm() -> BaseChatModel` — `init_chat_model(model, model_provider=LLM_PROVIDER)`
  - `get_embeddings() -> Embeddings` — `init_embeddings(model, provider=EMBEDDING_PROVIDER)`
  - `get_vector_store() -> VectorStore` — PGVector, `DistanceStrategy.COSINE`, `use_jsonb=True`
  - `get_raw_db_connection() -> DBConnection(Protocol)` — psycopg 는 `postgresql+psycopg://` 를 받지 못하므로 `postgresql://` 로 바꿔 연결
- `APIResponse[T]` 의 `ok()` / `fail()` 와 처리기 3단: `SharedException`(비즈니스) · `RequestValidationError`(필드별 오류 → 422) · `Exception`(500, 내부 메시지 숨김).

| 증거 | 재현 |
|---|---|
| ![lifespan 초기화 로그](docs/images/01-lifespan.png) | 서버 시작 |
| ![422 APIResponse.fail](docs/images/01-422.png) | 아래 요청 |

```bash
curl -s -X POST localhost:8000/v1/chatbot/ask -H 'Content-Type: application/json' \
  -d '{"question": "", "department": "마케팅팀", "k": 0}'
```

## 2. 임베딩을 이용한 사내 규정 챗봇

- **청킹 비교** — 같은 계층 구분자(`\n\n` → `\n` → `.` → 공백)로 small · large 크기만 바꿔 청크 수 · 평균 길이 · 샘플을 돌려준다.
- **증분 적재** — 청크마다 `PolicyMetadata` 를 붙이고, 본문 + 문서 메타데이터의 SHA-256 을 `content_hash` 로 둔다. ID 는 `{doc_id}_{chunk_index}_{content_hash[:8]}`. `_fetch_existing_hashes()` 가 원시 DB 연결로 저장된 해시를 한 번에 읽고, 신규 · 변경 청크만 임베딩해 넣으며, 바뀌어서 더 이상 없는 옛 청크는 지운다.
- **검색** — `as_retriever(search_type="similarity_score_threshold")` 에 부서 JSONB 필터(`{"department": {"$eq": ...}}`)와 `score_threshold`(관련성 = 1 − 코사인 거리)를 준다.
- **답변** — `with_structured_output(CitedAnswerOutput)` 로 문장 내 인용 번호와 `cited_numbers` 를 받고, 실제로 인용된 번호의 메타데이터만 출처로 돌려준다. 검색 결과가 없거나 유효한 인용이 없으면 `"제공된 규정에서 확인할 수 없습니다."` 와 `[]`.

```bash
curl -s -X POST localhost:8000/v1/chatbot/chunks/preview -H 'Content-Type: application/json' \
  -d '{"doc_id": "SEC-VPN-07", "small_chunk_size": 100, "large_chunk_size": 400}'
curl -s -X POST localhost:8000/v1/chatbot/documents/index -H 'Content-Type: application/json' -d '{}'   # 두 번 호출
curl -s -X POST localhost:8000/v1/chatbot/ask -H 'Content-Type: application/json' \
  -d '{"question": "남은 연차는 다음 해로 며칠까지 넘길 수 있나요?", "department": "인사팀"}'
```

| 증거 |
|---|
| ![chunks/preview](docs/images/02-preview.png) |
| ![documents/index 1차 · 2차 (skipped_chunks)](docs/images/02-index.png) |
| ![ask](docs/images/02-ask.png) |

## 3. 고객 활동 로그를 통한 하이브리드 상품 추천

- **배치 증분 적재** — `data/korean_products.json` 1,000건을 `KoreanProductMetadata` 로 바꾸고, 파일 안 중복 ID 와 이미 적재된 ID 를 건너뛴 뒤 100건씩 넣는다.
- **토크나이저** — `NR-GAMER15-R7-4060-32-1T` 를 전체 코드, 베이스 모델명 접두어(`nr-gamer15`, `nr-gamer15-r7` …), 조각(`r7`, `4060` …)으로 함께 색인해 완전 · 부분 일치를 모두 잡는다. 한글 토큰은 조사를 뗀 형태도 넣는다.
- **가중 RRF** — `score(d) = Σ w_i / (60 + rank_i(d))`, 순위는 1부터. 점수 0인 BM25 결과는 순위에서 뺀다. 가중치를 주지 않으면 모델코드가 있는 질의는 BM25 0.8 : 벡터 0.2, 나머지는 0.5 : 0.5.
- **Pre-filtering** — 카테고리 `$eq` · 최대 예산 `$lte` 를 PGVector JSONB 필터로 걸고, BM25 후보에도 같은 조건을 적용한다.
- **개인화** — 활동 로그로 `RewrittenQueryOutput`(키워드 질의 · 시맨틱 질의 · 요구조건)을 만들어 BM25 와 벡터에 각각 넣고, 융합 후보를 `RerankOutput` 으로 다시 정렬한다. LLM 이 돌려준 ID 중 후보에 있는 것만 남기고, 스펙은 한 줄로 자른다.

```bash
curl -s -X POST localhost:8000/v1/recommend/catalog/sync -H 'Content-Type: application/json' -d '{}'   # 두 번 호출
curl -s -X POST localhost:8000/v1/recommend/search/hybrid -H 'Content-Type: application/json' \
  -d '{"query": "NR-GAMER15-R7-4060-32-1T"}'
curl -s -X POST localhost:8000/v1/recommend/personalized -H 'Content-Type: application/json' -d '{
  "user_id": "u-1001",
  "request": "영상 편집도 할 수 있는 게이밍 노트북을 추천해 주세요",
  "category": "노트북",
  "max_price": 2500000,
  "activity_logs": [
    {"action": "search", "keyword": "RTX 4060 게이밍 노트북"},
    {"action": "view", "product_id": "P0077", "detail": "16GB 는 영상 편집에 부족하다는 후기를 봤어요"},
    {"action": "search", "keyword": "NR-GAMER15 32GB"}
  ]
}'
```

| 증거 |
|---|
| ![catalog/sync 1,000건 적재 → 2차 1,000건 스킵](docs/images/03-sync.png) |
| ![search/hybrid 모델코드 1위](docs/images/03-hybrid.png) |
| ![personalized](docs/images/03-personalized.png) |

## 4. RAGAS 기반 RAG 정량 평가 및 회귀 검증

- **Golden QA** — 상품 카탈로그에서 만든 12문항: `exact_keyword`(모델코드) · `single_hop`(사양 설명) · `multi_hop`(두 모델 비교) 각 4.
- **모드** — `vector_only`(Baseline): 벡터 상위 4건. `hybrid_rerank`(Improved): BM25 + 벡터 가중 RRF 상위 10건을 LLM 이 다시 골라 4건. 두 모드 모두 같은 답변 프롬프트를 쓴다.
- **측정** — `LangchainLLMWrapper`(심사 `gpt-4o-mini`, temperature 0) · `LangchainEmbeddingsWrapper` · HF `Dataset`(`user_input` · `retrieved_contexts` · `response` · `reference`)으로 context_precision · context_recall · faithfulness · answer_relevancy 를 잰다. `raise_exceptions=False`.
- **호환 패치** — langchain-community 0.4 에서 지워진 `vertexai` 모듈을 RAGAS 가 import 해도 깨지지 않도록, `ragas` import 전에 빈 모듈로 채운다 (`evaluations/service.py` 맨 위).
- **진단** — 지표가 임계치(재현율 · 정밀도 · 충실도 0.7, 관련성 0.5) 아래면 다음 순서로 판정한다. NaN 은 통과로 세지 않고 `EVALUATION_ERROR` 로 남긴다.

| 지표 | 실패 유형 | 처방 |
|---|---|---|
| context_recall | `RETRIEVAL_FAILURE` | BM25 가중치 상향 + 카테고리 · 예산 Pre-filtering |
| context_precision | `RANKING_FAILURE` | 2단계 Re-ranking |
| faithfulness | `GENERATION_FAILURE` | 근거 제한 시스템 프롬프트 + 출력 스키마 제약 |
| answer_relevancy | `RELEVANCE_FAILURE` | 질의 재작성 · 답변 형식 지시 |

- **회귀** — 같은 문항끼리 짝지어(어느 한쪽이 NaN 인 문항은 그 지표에서 제외) `improvement_delta = Improved 평균 − Baseline 평균` 을 낸다. 4개 지표 모두 `-tolerance` 이상이고 평균 delta 가 0 보다 크면 `regression_passed: true`.

```bash
curl -s localhost:8000/v1/evaluations/dataset
curl -s -X POST localhost:8000/v1/evaluations/run -H 'Content-Type: application/json' -d '{"mode": "vector_only"}'
curl -s -X POST localhost:8000/v1/evaluations/regression -H 'Content-Type: application/json' -d '{}'
```

| 증거 |
|---|
| ![evaluations/dataset](docs/images/04-dataset.png) |
| ![run vector_only — RETRIEVAL_FAILURE](docs/images/04-run.png) |
| ![regression — improvement_delta · regression_passed](docs/images/04-regression.png) |

## 알려진 한계

- PGVector 의 행 ID 는 컬렉션과 무관한 전역 키다. 규정 청크 ID 와 상품 ID 는 형식이 달라 겹치지 않지만, 같은 문서를 컬렉션 이름만 바꿔 다시 넣으면 앞 컬렉션의 행이 덮어써진다.
- BM25 색인은 프로세스 메모리에 둔다. 워커를 여럿 띄우면 sync 뒤 다른 워커는 재시작 전까지 옛 색인을 쓴다.
- RAGAS 0.4.4 는 `LangchainLLMWrapper` · `ragas.metrics` import 에 지원 중단 경고를 낸다. 과제 명세가 요구하는 방식이라 그대로 쓴다.
- 데이터는 lifespan 이 만드는 가상 샘플이다. 브랜드 · 제품은 실제와 관계없다.
