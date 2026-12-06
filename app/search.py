"""질문 → 관련 페이지 상위 k개. 검색 방식을 바꿔 비교할 수 있게(5일차) 한 파일로 분리한다."""

import numpy as np

from app import db, embedding


def search(question: str, k: int = 5) -> list[dict]:
    """질문과 의미가 가장 비슷한 페이지 k개를 점수 순으로 돌려준다.

    방법: 질문 벡터 q와 모든 페이지 벡터 M을 비교한다(전수 비교).
    벡터가 모두 길이 1로 정규화되어 있으므로 M @ q(행렬 곱) = 각 페이지와의 코사인 유사도.
    페이지가 수천 개라도 행렬 곱 한 번이면 끝나서 별도 벡터 DB가 필요 없다.
    """
    rows = db.get_all_page_vectors()
    if not rows:
        return []

    q = embedding.embed_query(question)  # (1024,)
    M = np.stack([embedding.from_blob(r["embedding"]) for r in rows])  # (페이지 수, 1024)
    scores = M @ q  # (페이지 수,) 클수록 비슷함. 범위 -1 ~ 1

    top = np.argsort(-scores)[:k]  # 점수가 큰 순서로 k개의 위치
    return [
        {
            "document_id": rows[i]["document_id"],
            "filename": rows[i]["filename"],
            "page_no": rows[i]["page_no"],
            "score": round(float(scores[i]), 4),
            "text": rows[i]["text"],
        }
        for i in top
    ]
