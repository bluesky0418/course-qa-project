"""SQLite 저장 담당. main.py(입구)는 여기 함수만 부르고 SQL은 이 파일에만 둔다."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

# DB 전체가 이 파일 하나. data/는 Git 제외. 프로젝트 루트 기준 상대 경로.
DB_PATH = Path("data/app.db")


@contextmanager
def connect():
    """DB 연결을 열고, 끝나면 저장(commit)하고 닫는다. 도중에 오류가 나면 되돌린다(rollback)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)  # data/ 폴더는 자동으로 안 생기므로
    conn = sqlite3.connect(DB_PATH)  # 파일이 없으면 SQLite가 자동으로 만든다
    conn.row_factory = sqlite3.Row  # 결과를 row["filename"]처럼 열 이름으로 꺼낼 수 있게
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
                uploaded_at TEXT    NOT NULL DEFAULT (datetime('now'))  -- UTC 시각
            )
            """
        )
        # 질문 기록. 3일차에 토큰 수·응답 시간 열을 추가해 5일차 비교표에 쓴다.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS queries (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                question   TEXT    NOT NULL,
                answer     TEXT    NOT NULL,
                created_at TEXT    NOT NULL DEFAULT (datetime('now'))  -- UTC 시각
            )
            """
        )


def add_document(filename: str, saved_as: str, size: int) -> int:
    """문서 한 건을 기록하고 새로 붙은 id를 돌려준다."""
    with connect() as conn:
        # 값은 문자열로 이어 붙이지 않고 ? 자리에 따로 넘긴다(SQL 인젝션 방지).
        cur = conn.execute(
            "INSERT INTO documents (filename, saved_as, size) VALUES (?, ?, ?)",
            (filename, saved_as, size),
        )
        return cur.lastrowid


def list_documents() -> list[dict]:
    """기록된 문서를 최신순으로 돌려준다."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, filename, saved_as, size, uploaded_at FROM documents ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def add_query(question: str, answer: str) -> int:
    """질문과 답변 한 쌍을 기록하고 id를 돌려준다."""
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO queries (question, answer) VALUES (?, ?)",
            (question, answer),
        )
        return cur.lastrowid


def list_queries() -> list[dict]:
    """질문 기록을 최신순으로 돌려준다."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, question, answer, created_at FROM queries ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]
