"""예비 시험: 검색 방식별로 정답 페이지를 얼마나 잘 찾는지 비교한다(LLM 없음, 무료).

사용법 (프로젝트 루트에서, 강의 PDF를 업로드한 뒤):
    python -m eval.pilot

비교 설정
  C  BM25        키워드 검색(단어가 겹치는 정도)
  D  dense       다국어 임베딩(bge-m3) 코사인 유사도
  H  hybrid      C와 D의 순위를 RRF로 합침
지표 (질문 유형 ko / mix / en 별로)
  R@1, R@5   정답 페이지가 상위 1개 / 5개 안에 있는 질문의 비율
  MRR        첫 정답 순위의 역수 평균(1위=1, 2위=0.5, ...). 순위까지 반영하는 지표
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app import db, embedding

QUESTIONS = Path(__file__).with_name("pilot_questions.json")
TYPES = ("ko", "mix", "en")
RRF_K = 60  # RRF 상수. 순위가 낮은 결과의 영향을 줄이는 값(관례적으로 60)


def tokenize(text: str) -> list[str]:
    """BM25용 단어 나누기: 영어·숫자 묶음과 한글 묶음을 소문자 단어로."""
    return re.findall(r"[a-z0-9]+|[가-힣]+", text.lower())


def lecture_no(filename: str) -> int:
    return int(filename[:2])


def rank_dense(M: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.argsort(-(M @ q))


def rank_bm25(bm25: BM25Okapi, question: str) -> np.ndarray:
    return np.argsort(-bm25.get_scores(tokenize(question)), kind="stable")


def rank_rrf(*rankings: np.ndarray) -> np.ndarray:
    """여러 순위를 합친다: 각 방식에서 r위인 페이지에 1/(RRF_K + r)점을 더한다."""
    score = np.zeros(len(rankings[0]))
    for ranking in rankings:
        score[ranking] += 1.0 / (RRF_K + np.arange(1, len(ranking) + 1))
    return np.argsort(-score)


def first_hit(ranking: np.ndarray, gold: set[int]) -> int | None:
    """정답 페이지가 처음 나온 순위(1부터). 없으면 None."""
    for r, idx in enumerate(ranking, start=1):
        if idx in gold:
            return r
    return None


def main():
    rows = db.get_all_page_vectors()
    if not rows:
        print("페이지가 없습니다. 먼저 강의 PDF를 업로드하세요.")
        return
    keys = [(lecture_no(r["filename"]), r["page_no"]) for r in rows]
    index_of = {k: i for i, k in enumerate(keys)}
    M = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
    bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])

    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))["items"]
    configs = ("C BM25", "D dense", "H hybrid")
    ranks = {(c, t): [] for c in configs for t in TYPES}  # 질문마다 첫 정답 순위
    misses = []

    for item in items:
        gold = {index_of[tuple(g)] for g in item["gold"]}
        for t in TYPES:
            q = item[t]
            r_c = rank_bm25(bm25, q)
            r_d = rank_dense(M, embedding.embed_query(q))
            r_h = rank_rrf(r_c, r_d)
            for c, ranking in zip(configs, (r_c, r_d, r_h)):
                hit = first_hit(ranking, gold)
                ranks[(c, t)].append(hit)
                if c == "D dense" and (hit is None or hit > 5):
                    top = [f"{keys[i][0]}-{keys[i][1]}" for i in ranking[:3]]
                    misses.append(f"  [{t}] {item['id']}: 정답 {item['gold']} → 순위 {hit}, 상위3 {top}")

    def metrics(hits):
        n = len(hits)
        r1 = sum(1 for h in hits if h == 1) / n
        r5 = sum(1 for h in hits if h and h <= 5) / n
        mrr = sum(1 / h for h in hits if h) / n
        return r1, r5, mrr

    print(f"페이지 {len(rows)}개, 질문 의도 {len(items)}개 × 유형 {len(TYPES)}개\n")
    print(f"{'설정':<10}" + "".join(f"| {t:^20}" for t in TYPES))
    print(f"{'':<10}" + "| R@1   R@5   MRR    " * len(TYPES))
    for c in configs:
        line = f"{c:<10}"
        for t in TYPES:
            r1, r5, mrr = metrics(ranks[(c, t)])
            line += f"| {r1:.2f}  {r5:.2f}  {mrr:.2f}   "
        print(line)
    print("\nD(dense)에서 정답이 상위 5위 밖인 질문:")
    print("\n".join(misses) if misses else "  없음")


if __name__ == "__main__":
    main()
