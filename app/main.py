import hashlib
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app import db, embedding
from app.search import search
from app.pdf_text import PdfTextError, extract_pages


# 서버가 켜질 때 한 번 실행할 일: yield 앞 = 시작할 때, yield 뒤 = 꺼질 때.
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()  # documents, queries 표가 없으면 만든다
    yield


# 서버의 "규칙표". uvicorn이 이 app 객체를 찾아서 실행한다.
app = FastAPI(title="Course QA", lifespan=lifespan)

# 업로드한 PDF를 저장할 폴더. data/는 .gitignore로 Git에서 제외된다(강의자료 저작권).
# 상대 경로이므로 프로젝트 루트에서 서버를 실행해야 한다.
UPLOAD_DIR = Path("data/uploads")


# GET /health 요청이 오면 이 함수를 실행해 결과를 JSON으로 돌려준다.
# 서버가 살아 있는지 확인하는 용도 (4일차 Docker 상태 확인에도 사용).
@app.get("/health")
def health():
    return {"status": "ok"}


# 글자가 이보다 적은 페이지는 "그림 위주 페이지"로 보고 응답에 알려 준다.
# (글자 추출만으로 정보가 빠지는지 판단하는 근거. 많으면 비전 LLM 페이지 설명을 검토)
FEW_TEXT_CHARS = 50


# POST /ingest: PDF 한 개를 받아 페이지별 글자를 뽑고, data/uploads/에 저장하고, DB에 기록한다.
@app.post("/ingest")
def ingest(file: UploadFile):
    # 1) 확장자 검사: 이름이 .pdf로 끝나지 않으면 거절
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드할 수 있습니다.")

    content = file.file.read()

    # 2) 내용 검사: 진짜 PDF는 "%PDF"로 시작한다. 이름만 .pdf로 바꾼 파일을 막는다.
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="PDF 형식이 아닌 파일입니다.")

    # 3) 중복 검사: 파일 이름이 아니라 내용의 지문(SHA-256)으로 비교한다.
    #    같은 PDF가 두 번 들어가면 2일차부터 같은 페이지가 검색 결과를 두 번 차지한다.
    sha256 = hashlib.sha256(content).hexdigest()
    existing = db.find_document_by_sha256(sha256)
    if existing:
        raise HTTPException(status_code=409, detail=_duplicate_detail(existing))

    # 4) 페이지별 글자 추출. 디스크에 저장하기 전에 해서, 읽을 수 없는 PDF는 저장 자체를 안 한다.
    try:
        pages = extract_pages(content)
    except PdfTextError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 5) 페이지마다 벡터(임베딩)를 만든다. 지금은 페이지 1장 = 청크 1개.
    #    (슬라이드 한 장이 약 100~200토큰이라 더 자를 필요가 없고, 근거 페이지와 바로 맞물린다)
    #    CPU로 페이지당 약 0.4초. 첫 업로드 때는 모델 로딩 시간이 더해진다.
    vectors = embedding.embed_passages(pages)
    blobs = [embedding.to_blob(v) for v in vectors]

    # 6) 원래 이름 대신 임의의 고유 이름(UUID)으로 저장: 같은 이름 덮어쓰기와
    #    "../" 같은 이름으로 다른 폴더에 쓰는 공격을 막는다.
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_as = f"{uuid.uuid4().hex}.pdf"
    saved_path = UPLOAD_DIR / saved_as
    saved_path.write_bytes(content)

    # 7) DB에 문서("원래 이름 ↔ 저장 이름")와 페이지들(글자+벡터)을 함께 기록. 기록에 실패하면 방금 저장한 파일도 지워서
    #    DB에 없는 파일(주인 없는 파일)이 남지 않게 한다.
    try:
        doc_id = db.add_document(file.filename, saved_as, len(content), sha256, pages, blobs)
    except db.DuplicateDocumentError:
        # 3)의 확인과 7)의 기록 사이에 같은 파일이 먼저 기록된 경우(동시 업로드)
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=409, detail=_duplicate_detail(db.find_document_by_sha256(sha256))
        )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return {
        "id": doc_id,
        "filename": file.filename,
        "saved_as": saved_as,
        "size": len(content),
        "page_count": len(pages),
        # 글자가 거의 없는 페이지 번호(1부터). 그림·도표 위주라 검색에서 놓칠 수 있는 페이지.
        "few_text_pages": [no for no, text in enumerate(pages, start=1) if len(text) < FEW_TEXT_CHARS],
    }


def _duplicate_detail(existing: dict | None) -> dict:
    """409 응답 본문: 어떤 기존 문서와 겹쳤는지 알려 준다."""
    detail = {"message": "이미 업로드된 파일입니다."}
    if existing:
        detail.update(existing_id=existing["id"], existing_filename=existing["filename"])
    return detail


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


# POST /ask의 요청 본문 형식. FastAPI가 JSON을 이 모양으로 검사하고,
# 맞지 않으면(질문 없음, 빈 문자열, 너무 김) 함수 실행 전에 422로 거절한다.
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # 앞뒤 공백 제거 → "   "는 빈 질문으로 처리
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)  # 근거 후보 페이지 수. 안 보내면 5


# 응답에 넣을 페이지 글자 미리보기 길이(전체 글자는 GET /documents/{id}/pages)
PREVIEW_CHARS = 200


# POST /ask: 질문 → 관련 페이지 상위 k개 검색 → 기록 → 응답.
# 답변 문장은 아직 임시. 3일차에 검색된 페이지를 LLM에 넣어 답변을 만든다.
@app.post("/ask")
def ask(req: AskRequest):
    hits = search(req.question, k=req.top_k)
    sources = [
        {key: h[key] for key in ("document_id", "filename", "page_no", "score")} for h in hits
    ]
    answer = "(임시) 3일차에 LLM 답변이 들어갑니다. 지금은 근거 후보 페이지만 보여 줍니다."
    query_id = db.add_query(req.question, answer, sources)
    return {
        "id": query_id,
        "question": req.question,
        "answer": answer,
        "sources": [
            {**src, "preview": h["text"][:PREVIEW_CHARS]} for src, h in zip(sources, hits)
        ],
    }


# GET /queries: 질문 기록 목록 (DB에 잘 들어갔는지 확인하는 용도)
@app.get("/queries")
def queries():
    return db.list_queries()
