import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app import db
from app.ingest import UPLOAD_DIR, IngestError, ingest_pdf
from app.llm import LLMError, generate_answer, generate_exam, rewrite_query
from app.search import search


# 서버가 켜질 때 한 번 실행할 일: yield 앞 = 시작할 때, yield 뒤 = 꺼질 때.
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()  # documents, pages, queries 표가 없으면 만든다
    yield


# 서버의 "규칙표". uvicorn이 이 app 객체를 찾아서 실행한다.
app = FastAPI(title="Course QA", lifespan=lifespan)

INDEX_HTML = Path(__file__).with_name("static") / "index.html"


# GET /: 웹 화면(HTML 한 장). 화면 속 자바스크립트가 아래 API들을 부른다. API가 아니므로 /docs에서는 숨긴다.
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_HTML)


# GET /health 요청이 오면 이 함수를 실행해 결과를 JSON으로 돌려준다.
# 서버가 살아 있는지 확인하는 용도 (4일차 Docker 상태 확인에도 사용).
@app.get("/health")
def health():
    return {"status": "ok"}


# POST /ingest: PDF 한 개를 받아 처리한다. 실제 처리는 app/ingest.py(일괄 업로드 스크립트와 공유).
@app.post("/ingest")
def ingest(file: UploadFile):
    try:
        return ingest_pdf(file.filename, file.file.read())
    except IngestError as e:
        # 처리 담당이 정한 거절 이유를 HTTP 응답(상태 코드 + detail)으로 바꾼다.
        raise HTTPException(status_code=e.status_code, detail=e.detail)


# GET /documents: 기록된 문서 목록 (DB에 잘 들어갔는지 확인하는 용도)
@app.get("/documents")
def documents():
    return db.list_documents()


# GET /documents/{document_id}/pages: 한 문서의 페이지별 글자 (추출이 잘 됐는지 확인하는 용도)
# {document_id}는 주소의 일부를 변수로 받는 "경로 매개변수". 타입이 int라 숫자가 아니면 422.
@app.get("/documents/{document_id}/pages")
def document_pages(document_id: int):
    pages = db.get_pages(document_id)
    if pages is None:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return pages


# GET /documents/{document_id}/file: 원본 PDF. 근거 페이지를 눌러 직접 확인하는 용도.
# 주소 뒤에 #page=5를 붙이면 브라우저가 5쪽을 연다.
@app.get("/documents/{document_id}/file")
def document_file(document_id: int):
    doc = db.get_document(document_id)
    if doc is None or not (UPLOAD_DIR / doc["saved_as"]).is_file():
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return FileResponse(
        UPLOAD_DIR / doc["saved_as"],
        media_type="application/pdf",
        filename=doc["filename"],
        content_disposition_type="inline",  # 내려받지 않고 브라우저에서 바로 보기
    )


# POST /ask의 요청 본문 형식. FastAPI가 JSON을 이 모양으로 검사하고,
# 맞지 않으면(질문 없음, 빈 문자열, 너무 김) 함수 실행 전에 422로 거절한다.
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # 앞뒤 공백 제거 → "   "는 빈 질문으로 처리
    question: str = Field(min_length=1, max_length=1000)
    rewrite: bool = True  # 한글 질문을 영어 검색어로 바꿔 검색할지(끄면 원래 질문으로 검색)
    top_k: int = Field(default=10, ge=1, le=20)  # 근거 후보 페이지 수. 5-4 실험에서 5쪽보다 10쪽이 정답이 많았다


# 응답에 넣을 페이지 글자 미리보기 길이(전체 글자는 GET /documents/{id}/pages)
PREVIEW_CHARS = 200


def make_search_query(text: str) -> tuple[str, dict]:
    """한글이 있으면 영어 검색어로 재작성한다. (검색어, 측정값)을 돌려준다. /ask와 /exam이 함께 쓴다."""
    # 영어는 이미 슬라이드와 같은 언어라 재작성하지 않는다(예비 시험에서 R@1이 오히려 낮아짐).
    if not re.search("[가-힣]", text):
        return text, {}
    try:
        r = rewrite_query(text)
    except LLMError:
        return text, {}  # 재작성은 검색을 돕는 단계일 뿐이므로, 실패하면 원래 글로 검색한다
    return r["query"], {
        "search_query": r["query"],
        "rewrite_input_tokens": r["input_tokens"],
        "rewrite_output_tokens": r["output_tokens"],
        "rewrite_ms": r["ms"],
    }


# POST /ask: 질문 → (한글이면) 영어 검색어로 재작성 → 관련 페이지 상위 k개 검색 → 그 페이지를 근거로 LLM이 답변 → 기록 → 응답.
@app.post("/ask")
def ask(req: AskRequest):
    query, metrics = make_search_query(req.question) if req.rewrite else (req.question, {})
    start = time.perf_counter()
    hits = search(query, k=req.top_k)
    search_ms = round((time.perf_counter() - start) * 1000)
    if not hits:
        raise HTTPException(status_code=409, detail="먼저 강의 PDF를 올려 주세요.")

    try:
        result = generate_answer(req.question, hits)
    except LLMError as e:
        # 502: 우리 서버가 아니라 뒤에서 부른 외부 서비스(LLM)가 실패했다는 뜻
        raise HTTPException(status_code=502, detail=str(e))

    metrics |= {k: v for k, v in result.items() if k not in ("answer", "cited")}
    metrics["search_ms"] = search_ms
    # cited: 검색된 후보 중 LLM이 실제로 근거로 쓴 페이지인지
    sources = [
        {
            **{key: h[key] for key in ("document_id", "filename", "page_no", "score")},
            "cited": i in result["cited"],
        }
        for i, h in enumerate(hits, start=1)
    ]
    query_id = db.add_query(req.question, result["answer"], sources, metrics)
    return {
        "id": query_id,
        "question": req.question,
        "answer": result["answer"],
        "sources": [
            {**src, "preview": h["text"][:PREVIEW_CHARS]} for src, h in zip(sources, hits)
        ],
        "metrics": metrics,
    }


# GET /queries: 질문 기록 목록 (DB에 잘 들어갔는지 확인하는 용도)
@app.get("/queries")
def queries():
    return db.list_queries()


# POST /exam의 요청 본문: 주제(topic)나 강의(document_id) 중 하나만 고른다.
class ExamRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topic: str | None = Field(default=None, min_length=1, max_length=200)
    document_id: int | None = None
    count: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def exactly_one(self):
        if (self.topic is None) == (self.document_id is None):
            raise ValueError("topic과 document_id 중 하나만 보내 주세요.")
        return self


EXAM_TOP_K = 10  # 주제로 낼 때 읽을 페이지 수. 문제를 여러 개 만들어야 해서 넉넉하게


# POST /exam: 예상 시험문제. 주제 → 검색된 페이지로, 강의 → 그 강의 전체 페이지로 문제를 만든다.
@app.post("/exam")
def exam(req: ExamRequest):
    if req.topic:
        query, _ = make_search_query(req.topic)
        pages = search(query, k=EXAM_TOP_K)
        if not pages:
            raise HTTPException(status_code=409, detail="먼저 강의 PDF를 올려 주세요.")
    else:
        doc = db.get_document(req.document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
        pages = [
            {**p, "document_id": doc["id"], "filename": doc["filename"]}
            for p in db.get_pages(doc["id"])
        ]
    try:
        return generate_exam(pages, req.count, req.topic)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
