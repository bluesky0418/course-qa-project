import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

# 서버의 "규칙표". uvicorn이 이 app 객체를 찾아서 실행한다.
app = FastAPI(title="Course QA")

# 업로드한 PDF를 저장할 폴더. data/는 .gitignore로 Git에서 제외된다(강의자료 저작권).
# 상대 경로이므로 프로젝트 루트에서 서버를 실행해야 한다.
UPLOAD_DIR = Path("data/uploads")


# GET /health 요청이 오면 이 함수를 실행해 결과를 JSON으로 돌려준다.
# 서버가 살아 있는지 확인하는 용도 (4일차 Docker 상태 확인에도 사용).
@app.get("/health")
def health():
    return {"status": "ok"}


# POST /ingest: PDF 한 개를 받아 data/uploads/에 저장한다.
# (DB 기록은 1-3, PDF 내용 읽기는 2일차)
@app.post("/ingest")
def ingest(file: UploadFile):
    # 1) 확장자 검사: 이름이 .pdf로 끝나지 않으면 거절
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드할 수 있습니다.")

    content = file.file.read()

    # 2) 내용 검사: 진짜 PDF는 "%PDF"로 시작한다. 이름만 .pdf로 바꾼 파일을 막는다.
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="PDF 형식이 아닌 파일입니다.")

    # 3) 원래 이름 대신 임의의 고유 이름(UUID)으로 저장: 같은 이름 덮어쓰기와
    #    "../" 같은 이름으로 다른 폴더에 쓰는 공격을 막는다. 원래 이름은 1-3에서 DB에 기록.
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_as = f"{uuid.uuid4().hex}.pdf"
    (UPLOAD_DIR / saved_as).write_bytes(content)

    return {"filename": file.filename, "saved_as": saved_as, "size": len(content)}
