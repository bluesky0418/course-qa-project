import hashlib
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app import db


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


# POST /ingest: PDF 한 개를 받아 data/uploads/에 저장하고 DB에 기록한다.
# (PDF 내용 읽기는 2일차)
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

    # 4) 원래 이름 대신 임의의 고유 이름(UUID)으로 저장: 같은 이름 덮어쓰기와
    #    "../" 같은 이름으로 다른 폴더에 쓰는 공격을 막는다.
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_as = f"{uuid.uuid4().hex}.pdf"
    saved_path = UPLOAD_DIR / saved_as
    saved_path.write_bytes(content)

    # 5) DB에 "원래 이름 ↔ 저장 이름" 기록. 기록에 실패하면 방금 저장한 파일도 지워서
    #    DB에 없는 파일(주인 없는 파일)이 남지 않게 한다.
    try:
        doc_id = db.add_document(file.filename, saved_as, len(content), sha256)
    except db.DuplicateDocumentError:
        # 3)의 확인과 기록 사이에 같은 파일이 먼저 기록된 경우(동시 업로드)
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=409, detail=_duplicate_detail(db.find_document_by_sha256(sha256))
        )
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return {"id": doc_id, "filename": file.filename, "saved_as": saved_as, "size": len(content)}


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


# POST /ask의 요청 본문 형식. FastAPI가 JSON을 이 모양으로 검사하고,
# 맞지 않으면(질문 없음, 빈 문자열, 너무 김) 함수 실행 전에 422로 거절한다.
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # 앞뒤 공백 제거 → "   "는 빈 질문으로 처리
    question: str = Field(min_length=1, max_length=1000)


# POST /ask: 질문을 받아 기록하고 답변을 돌려준다.
# 지금은 임시 답변. 2일차(검색), 3일차(LLM 생성)에 이 자리만 바꾼다.
@app.post("/ask")
def ask(req: AskRequest):
    answer = "(임시) 아직 답변 기능이 없습니다."
    query_id = db.add_query(req.question, answer)
    return {"id": query_id, "question": req.question, "answer": answer}


# GET /queries: 질문 기록 목록 (DB에 잘 들어갔는지 확인하는 용도)
@app.get("/queries")
def queries():
    return db.list_queries()
