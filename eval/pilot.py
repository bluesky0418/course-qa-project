"""예비 시험: 검색 방식별로 정답 페이지를 얼마나 잘 찾는지 비교한다.

E·F는 LLM으로 질문을 재작성한다(유료, 전체 10원 미만). 결과를 pilot_rewrites.json에 저장해
다시 실행하면 같은 검색어를 무료로 쓴다. 프롬프트를 바꿨으면 그 파일을 지우고 실행한다.

사용법 (프로젝트 루트에서, 강의 PDF를 업로드한 뒤):
    python -m eval.pilot

비교 설정
  C  BM25        키워드 검색(단어가 겹치는 정도)
  D  dense       다국어 임베딩(bge-m3) 코사인 유사도
  H  hybrid      C와 D의 순위를 RRF로 합침
  E  rewrite     질문을 영어 검색어로 재작성한 뒤 D
  F  rewrite+H   질문을 영어 검색어로 재작성한 뒤 H
지표 (질문 유형 ko / mix / en 별로)
  R@1, R@5   정답 페이지가 상위 1개 / 5개 안에 있는 질문의 비율
  MRR        첫 정답 순위의 역수 평균(1위=1, 2위=0.5, ...). 순위까지 반영하는 지표
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app import db, embedding, llm

QUESTIONS = Path(__file__).with_name("pilot_questions.json")
REWRITES = Path(__file__).with_name("pilot_rewrites.json")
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
    """점수가 0보다 큰(단어가 하나라도 겹친) 페이지만 순위를 매긴다.

    0점 페이지까지 넣으면 동점이 그냥 쪽 순서로 줄을 서서, 의미 없는 순위가 하이브리드를 망친다.
    """
    scores = bm25.get_scores(tokenize(question))
    order = np.argsort(-scores, kind="stable")
    return order[scores[order] > 0]


def rank_rrf(*rankings: np.ndarray) -> np.ndarray:
    """여러 순위를 합친다: 각 방식에서 r위인 페이지에 1/(RRF_K + r)점을 더한다. 순위에 없는 페이지는 0점."""
    score = np.zeros(max(len(r) for r in rankings))  # 임베딩 순위에는 모든 페이지가 들어 있다
    for ranking in rankings:
        score[ranking] += 1.0 / (RRF_K + np.arange(1, len(ranking) + 1))
    return np.argsort(-score)


def first_hit(ranking: np.ndarray, gold: set[int]) -> int | None:
    """정답 페이지가 처음 나온 순위(1부터). 없으면 None."""
    for r, idx in enumerate(ranking, start=1):
        if idx in gold:
            return r
    return None


def load_rewrites(questions: list[str], path: Path = REWRITES) -> dict[str, str]:
    """질문 → 영어 검색어. 저장된 것은 그대로 쓰고 없는 것만 LLM에 묻는다."""
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    used = []
    try:
        for q in questions:
            if q not in cache:
                r = llm.rewrite_query(q)
                cache[q] = r["query"]
                used.append(r)
    finally:  # 중간에 실패해도 이미 돈을 낸 결과는 남긴다
        path.write_text(json.dumps(cache, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if used:
        avg = {k: sum(r[k] for r in used) / len(used) for k in ("input_tokens", "output_tokens", "ms")}
        print(f"질문 재작성 {len(used)}번, 평균 {avg}")
    return cache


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
    configs = ("C BM25", "D dense", "H hybrid", "E rewrite", "F rew+H")
    rewrites = load_rewrites([item[t] for item in items for t in TYPES])
    ranks = {(c, t): [] for c in configs for t in TYPES}  # 질문마다 첫 정답 순위
    misses = []

    for item in items:
        gold = {index_of[tuple(g)] for g in item["gold"]}
        for t in TYPES:
            q = item[t]
            r_c = rank_bm25(bm25, q)
            r_d = rank_dense(M, embedding.embed_query(q))
            r_h = rank_rrf(r_c, r_d)
            q_en = rewrites[q]
            r_e = rank_dense(M, embedding.embed_query(q_en))
            r_f = rank_rrf(rank_bm25(bm25, q_en), r_e)
            for c, ranking in zip(configs, (r_c, r_d, r_h, r_e, r_f)):
                hit = first_hit(ranking, gold)
                ranks[(c, t)].append(hit)
                if c in ("D dense", "E rewrite") and (hit is None or hit > 5):
                    top = [f"{keys[i][0]}-{keys[i][1]}" for i in ranking[:3]]
                    misses.append(f"  {c[0]} [{t}] {item['id']}: 정답 {item['gold']} → 순위 {hit}, 상위3 {top}")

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
    print("\nD·E에서 정답이 상위 5위 밖인 질문:")
    print("\n".join(misses) if misses else "  없음")


if __name__ == "__main__":
    main()
