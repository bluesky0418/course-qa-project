"""PDF 한 개를 받아 검사 → 글자 추출 → 임베딩 → 파일 저장 → DB 기록까지 하는 처리 담당.

웹 요청(main.py의 POST /ingest)과 폴더 일괄 업로드 스크립트(scripts/ingest_dir.py)가
같은 함수를 쓰도록 main.py에서 분리했다. 두 경로의 처리가 어긋나지 않는다.
"""

import hashlib
import uuid
from pathlib import Path

from app import db, embedding
from app.pdf_text import PdfTextError, extract_pages

# 업로드한 PDF를 저장할 폴더. data/는 .gitignore로 Git에서 제외된다(강의자료 저작권).
# 상대 경로이므로 프로젝트 루트에서 실행해야 한다.
UPLOAD_DIR = Path("data/uploads")

# 글자가 이보다 적은 페이지는 "그림 위주 페이지"로 보고 결과에 알려 준다.
# (글자 추출만으로 정보가 빠지는지 판단하는 근거. 많으면 비전 LLM 페이지 설명을 검토)
FEW_TEXT_CHARS = 50


class IngestError(Exception):
    """업로드를 거절해야 할 때. 웹에서는 status_code로, 스크립트에서는 메시지로 보여 준다."""

    def __init__(self, status_code: int, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def ingest_pdf(filename: str | None, content: bytes) -> dict:
    """PDF 하나를 처리하고 결과(문서 id, 페이지 수 등)를 돌려준다. 거절할 때는 IngestError."""
    # 1) 확장자 검사: 이름이 .pdf로 끝나지 않으면 거절
    if not filename or not filename.lower().endswith(".pdf"):
        raise IngestError(400, "PDF 파일만 업로드할 수 있습니다.")

    # 2) 내용 검사: 진짜 PDF는 "%PDF"로 시작한다. 이름만 .pdf로 바꾼 파일을 막는다.
    if not content.startswith(b"%PDF"):
        raise IngestError(400, "PDF 형식이 아닌 파일입니다.")

    # 3) 중복 검사: 파일 이름이 아니라 내용의 지문(SHA-256)으로 비교한다.
    #    같은 PDF가 두 번 들어가면 같은 페이지가 검색 결과를 두 번 차지한다.
    sha256 = hashlib.sha256(content).hexdigest()
    existing = db.find_document_by_sha256(sha256)
    if existing:
        raise IngestError(409, _duplicate_detail(existing))

    # 4) 페이지별 글자 추출. 디스크에 저장하기 전에 해서, 읽을 수 없는 PDF는 저장 자체를 안 한다.
    try:
        pages = extract_pages(content)
    except PdfTextError as e:
        raise IngestError(400, str(e)) from e

    # 5) 페이지마다 벡터(임베딩)를 만든다. 지금은 페이지 1장 = 청크 1개.
    #    (슬라이드 한 장이 약 100~200토큰이라 더 자를 필요가 없고, 근거 페이지와 바로 맞물린다)
    #    CPU로 페이지당 약 0.4초. 처음에는 모델 로딩 시간이 더해진다.
    vectors = embedding.embed_passages(pages)
    blobs = [embedding.to_blob(v) for v in vectors]

    # 6) 원래 이름 대신 임의의 고유 이름(UUID)으로 저장: 같은 이름 덮어쓰기와
    #    "../" 같은 이름으로 다른 폴더에 쓰는 공격을 막는다.
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_as = f"{uuid.uuid4().hex}.pdf"
    saved_path = UPLOAD_DIR / saved_as
    saved_path.write_bytes(content)

    # 7) DB에 문서("원래 이름 ↔ 저장 이름")와 페이지들(글자+벡터)을 한 트랜잭션으로 기록.
    #    기록에 실패하면 방금 저장한 파일도 지워서 DB에 없는 파일(주인 없는 파일)이 남지 않게 한다.
    try:
        doc_id = db.add_document(filename, saved_as, len(content), sha256, pages, blobs)
    except db.DuplicateDocumentError:
        # 3)의 확인과 7)의 기록 사이에 같은 파일이 먼저 기록된 경우(동시 업로드)
        saved_path.unlink(missing_ok=True)
        raise IngestError(409, _duplicate_detail(db.find_document_by_sha256(sha256)))
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return {
        "id": doc_id,
        "filename": filename,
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
