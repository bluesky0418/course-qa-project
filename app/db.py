"""SQLite 저장 담당. main.py(입구)는 여기 함수만 부르고 SQL은 이 파일에만 둔다."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

# DB 전체가 이 파일 하나. data/는 Git 제외. 프로젝트 루트 기준 상대 경로.
DB_PATH = Path("data/app.db")

# queries 표의 측정값 열(이름 → 타입). 값은 main.py의 ask()가 모아서 넘긴다.
QUERY_METRICS = {
    "answerable": "INTEGER",  # 자료에 답이 있었나(1/0)
    "model": "TEXT",
    "input_tokens": "INTEGER",
    "output_tokens": "INTEGER",
    "search_query": "TEXT",  # 재작성한 영어 검색어(재작성하지 않았으면 NULL)
    "rewrite_input_tokens": "INTEGER",
    "rewrite_output_tokens": "INTEGER",
    "rewrite_ms": "INTEGER",
    "search_ms": "INTEGER",  # 질문 임베딩 + 검색 시간
    "llm_ms": "INTEGER",  # LLM 응답 시간
}


class DuplicateDocumentError(Exception):
    """같은 내용(sha256)의 문서가 이미 있을 때. main.py가 sqlite3를 몰라도 되게 여기서 바꿔 던진다."""


@contextmanager
def connect():
    """DB 연결을 열고, 끝나면 저장(commit)하고 닫는다. 도중에 오류가 나면 되돌린다(rollback)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)  # data/ 폴더는 자동으로 안 생기므로
    conn = sqlite3.connect(DB_PATH)  # 파일이 없으면 SQLite가 자동으로 만든다
    conn.row_factory = sqlite3.Row  # 결과를 row["filename"]처럼 열 이름으로 꺼낼 수 있게
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite는 기본으로 외래 키 검사를 끄고 있어서 켠다
    try:
        yield conn  # with 블록 안의 코드가 여기서 실행된다
        conn.commit()  # 문제없이 끝났으면 저장
    except Exception:
        conn.rollback()  # 오류가 나면 이번 변경을 전부 취소(트랜잭션)
        raise
    finally:
        conn.close()  # 성공이든 실패든 연결은 닫는다


def init_db():
    """표가 없을 때만 만든다. 서버를 켤 때마다 실행해도 안전하다."""
    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,  -- 문서 번호 (2일차 청크가 가리킬 대상)
                filename    TEXT    NOT NULL,                   -- 사용자가 올린 원래 이름
                saved_as    TEXT    NOT NULL UNIQUE,            -- data/uploads/ 안의 UUID 이름
                size        INTEGER NOT NULL,                   -- 바이트
                sha256      TEXT    NOT NULL UNIQUE,            -- 파일 내용 지문. 같은 파일 중복 업로드 방지
                uploaded_at TEXT    NOT NULL DEFAULT (datetime('now'))  -- UTC 시각
            )
            """
        )
        # 페이지별 글자. 근거 페이지 표시와 Recall@k가 모두 페이지 단위라서 페이지를 기본 단위로 둔다.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,  -- 어느 문서의
                page_no     INTEGER NOT NULL,  -- 몇 페이지(1부터)
                text        TEXT    NOT NULL,  -- pypdf로 뽑은 글자(그림만 있으면 빈 문자열)
                embedding   BLOB    NOT NULL,  -- 이 페이지의 벡터(float32 1024개 = 4096바이트). 지금은 페이지 = 청크
                UNIQUE (document_id, page_no)
            )
            """
        )
        # 질문 기록. 토큰 수·응답 시간은 5일차 비교표에 쓴다(LLM을 부르지 않은 질문은 NULL).
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS queries (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                question   TEXT    NOT NULL,
                answer     TEXT    NOT NULL,
                sources    TEXT    NOT NULL DEFAULT '[]',  -- 검색된 근거 페이지 목록(JSON). 나중에 검색 결과를 분석하려고 남김
                created_at TEXT    NOT NULL DEFAULT (datetime('now'))  -- UTC 시각
            )
            """
        )
        # CREATE TABLE IF NOT EXISTS는 이미 있는 표를 고치지 않는다 → 없는 열만 골라 추가(기존 기록은 그대로).
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(queries)")}
        for name, sql_type in QUERY_METRICS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE queries ADD COLUMN {name} {sql_type}")


def add_document(
    filename: str,
    saved_as: str,
    size: int,
    sha256: str,
    pages: list[str],
    embeddings: list[bytes],
) -> int:
    """문서 한 건과 그 페이지들을 기록하고 새로 붙은 문서 id를 돌려준다.

    문서와 페이지를 한 트랜잭션(with 블록 하나)으로 넣는다 → 중간에 실패하면 둘 다 없던 일이 된다.
    "문서는 있는데 페이지가 반만 있는" 상태가 생기지 않는다.
    """
    try:
        with connect() as conn:
            # 값은 문자열로 이어 붙이지 않고 ? 자리에 따로 넘긴다(SQL 인젝션 방지).
            cur = conn.execute(
                "INSERT INTO documents (filename, saved_as, size, sha256) VALUES (?, ?, ?, ?)",
                (filename, saved_as, size, sha256),
            )
            doc_id = cur.lastrowid
            # executemany: 같은 문장을 여러 값으로 한 번에 실행. enumerate(..., start=1)로 1페이지부터 번호.
            conn.executemany(
                "INSERT INTO pages (document_id, page_no, text, embedding) VALUES (?, ?, ?, ?)",
                [
                    (doc_id, no, text, emb)
                    for no, (text, emb) in enumerate(zip(pages, embeddings, strict=True), start=1)
                ],
            )
            return doc_id
    except sqlite3.IntegrityError as e:
        # UNIQUE 위반 = 같은 파일이 동시에 두 번 들어와 앞의 확인을 둘 다 통과한 경우의 최종 방어선
        raise DuplicateDocumentError(sha256) from e


def find_document_by_sha256(sha256: str) -> dict | None:
    """같은 내용의 문서가 있으면 그 기록을, 없으면 None을 돌려준다."""
    with connect() as conn:
        row = conn.execute(
            "SELECT id, filename FROM documents WHERE sha256 = ?", (sha256,)
        ).fetchone()
    return dict(row) if row else None


def list_documents() -> list[dict]:
    """기록된 문서를 최신순으로 돌려준다."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.saved_as, d.size, d.sha256, d.uploaded_at,
                   (SELECT COUNT(*) FROM pages p WHERE p.document_id = d.id) AS page_count
            FROM documents d
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_document(document_id: int) -> dict | None:
    """문서 한 건. 없으면 None."""
    with connect() as conn:
        row = conn.execute(
            "SELECT id, filename, saved_as FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
    return dict(row) if row else None


def get_pages(document_id: int) -> list[dict] | None:
    """문서의 페이지들을 순서대로 돌려준다. 문서가 없으면 None."""
    with connect() as conn:
        if conn.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone() is None:
            return None
        rows = conn.execute(
            "SELECT page_no, text FROM pages WHERE document_id = ? ORDER BY page_no",
            (document_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def add_query(question: str, answer: str, sources: list[dict], metrics: dict) -> int:
    """질문·답변·근거 페이지·측정값을 기록하고 id를 돌려준다. 근거는 JSON 문자열로 저장한다."""
    columns = ["question", "answer", "sources", *QUERY_METRICS]
    values = [question, answer, json.dumps(sources, ensure_ascii=False)]
    values += [metrics.get(name) for name in QUERY_METRICS]
    # 열 이름은 위 상수에서만 오고(사용자 입력 아님), 값은 모두 ?로 넘긴다.
    marks = ", ".join("?" * len(columns))
    with connect() as conn:
        cur = conn.execute(
            f"INSERT INTO queries ({', '.join(columns)}) VALUES ({marks})", values
        )
        return cur.lastrowid


def list_queries() -> list[dict]:
    """질문 기록을 최신순으로 돌려준다."""
    with connect() as conn:
        rows = conn.execute("SELECT * FROM queries ORDER BY id DESC").fetchall()
    return [{**dict(row), "sources": json.loads(row["sources"])} for row in rows]


def get_all_page_vectors() -> list[dict]:
    """검색용: 모든 페이지의 (문서, 페이지 번호, 글자, 벡터)를 돌려준다."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT p.document_id, d.filename, p.page_no, p.text, p.embedding
            FROM pages p JOIN documents d ON d.id = p.document_id
            ORDER BY p.document_id, p.page_no
            """
        ).fetchall()
    return [dict(row) for row in rows]
