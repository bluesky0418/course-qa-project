"""PDF → 페이지별 글자. 추출 방식을 바꿔 실험할 수 있게(5일차) 한 파일로 분리한다."""

import io

from pypdf import PdfReader


class PdfTextError(Exception):
    """읽을 수 없는 PDF(손상, 암호). main.py가 400으로 바꿔 응답한다."""


def extract_pages(content: bytes) -> list[str]:
    """PDF 바이트를 받아 페이지 순서대로 글자 목록을 돌려준다. 목록의 0번 = 1페이지."""
    try:
        # 디스크에 쓰기 전에 검사하려고, 파일 대신 메모리의 바이트를 파일처럼 읽는다(BytesIO).
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise PdfTextError("암호가 걸린 PDF는 읽을 수 없습니다.")
        # 그림만 있는 페이지는 None이 나올 수 있어 빈 문자열로 바꾼다.
        return [(page.extract_text() or "").strip() for page in reader.pages]
    except PdfTextError:
        raise
    except Exception as e:  # 손상된 파일은 pypdf가 여러 종류의 오류를 낼 수 있다
        raise PdfTextError("PDF를 읽을 수 없습니다. 손상된 파일일 수 있습니다.") from e
