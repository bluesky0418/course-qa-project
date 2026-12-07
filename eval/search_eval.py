"""5-2 검색 비교: 테스트셋에서 검색 방식별로 정답 페이지를 얼마나 잘 찾는지 잰다.

사용법: python -m eval.search_eval
질문 재작성만 유료(전체 약 20원)이고 결과를 저장해 다음부터는 무료다.

C BM25 / D 임베딩 / H 하이브리드(C+D) / E 재작성+임베딩 / F 재작성+하이브리드
재작성은 서비스와 똑같이 한글이 들어간 질문에만 한다 → 영어 질문에서는 E=D, F=H.
"""

import json
from math import comb
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app import db, embedding
from eval.pilot import TYPES, first_hit, lecture_no, load_rewrites, rank_bm25, rank_dense, rank_rrf, tokenize

TESTSET = Path(__file__).with_name("testset.json")
REWRITES = Path(__file__).with_name("testset_rewrites.json")
RESULTS = Path(__file__).with_name("results_search.json")
CONFIGS = ("C", "D", "H", "E", "F")
# 규모: 이름 → (검색할 강의 범위, 그 범위 안에 답이 있는 질문)
SCALES = {
    "small": (range(8, 11), {"small"}),
    "mid": (range(1, 13), {"small", "mid"}),
    "large": (range(1, 29), {"small", "mid", "large"}),
}


def metrics(hits: list) -> dict:
    n = len(hits)
    return {
        "n": n,
        "R@1": sum(h == 1 for h in hits if h) / n,
        "R@5": sum(h <= 5 for h in hits if h) / n,
        "MRR": sum(1 / h for h in hits if h) / n,
    }


def mcnemar(a: list, b: list) -> tuple[int, int, float]:
    """a만 맞힌 수, b만 맞힌 수, p값. 같은 질문을 두 방식으로 풀었을 때 차이가 우연인지 본다(정확 검정)."""
    ok_a, ok_b = ([bool(h and h <= 5) for h in x] for x in (a, b))
    only_a = sum(x and not y for x, y in zip(ok_a, ok_b))
    only_b = sum(y and not x for x, y in zip(ok_a, ok_b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)
    return only_a, only_b, p


def main():
    all_rows = db.get_all_page_vectors()
    items = [x for x in json.loads(TESTSET.read_text(encoding="utf-8"))["items"] if x["gold"]]
    rewrites = load_rewrites([x[t] for x in items for t in ("ko", "mix")], REWRITES)
    vec = {q: embedding.embed_query(q) for x in items for t in TYPES for q in (x[t], rewrites.get(x[t], x[t]))}

    ranks = {}  # (규모, 설정, 언어) → {질문 id: 첫 정답 순위}
    for scale, (lectures, groups) in SCALES.items():
        rows = [r for r in all_rows if lecture_no(r["filename"]) in lectures]
        index_of = {(lecture_no(r["filename"]), r["page_no"]): i for i, r in enumerate(rows)}
        M = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        for x in items:
            if x["scale"] not in groups:
                continue
            gold = {index_of[tuple(g)] for g in x["gold"] if tuple(g) in index_of}
            for t in TYPES:
                q, q_en = x[t], rewrites.get(x[t], x[t])
                c, d, e = rank_bm25(bm25, q), rank_dense(M, vec[q]), rank_dense(M, vec[q_en])
                found = (c, d, rank_rrf(c, d), e, rank_rrf(rank_bm25(bm25, q_en), e))
                for cfg, r in zip(CONFIGS, found):
                    ranks.setdefault((scale, cfg, t), {})[x["id"]] = first_hit(r, gold)
        print(f"\n[{scale}] {len(rows)}쪽, 질문 {len(ranks[(scale, 'D', 'ko')])}개")
        for cfg in CONFIGS:
            m = [metrics(list(ranks[(scale, cfg, t)].values())) for t in TYPES]
            print(f"  {cfg} " + "".join(f"| {t} {v['R@1']:.2f} {v['R@5']:.2f} {v['MRR']:.2f} " for t, v in zip(TYPES, m)))

    print("\n같은 16문제(8~10강)를 자료만 키워 가며, 한국어 R@5 / MRR")
    ids = {x["id"] for x in items if x["scale"] == "small"}
    for cfg in CONFIGS:
        m = [metrics([h for i, h in ranks[(s, cfg, "ko")].items() if i in ids]) for s in SCALES]
        print(f"  {cfg} " + " → ".join(f"{v['R@5']:.2f}/{v['MRR']:.2f}" for v in m))

    print("\n824쪽 R@5 차이 검정 (앞만 맞힘, 뒤만 맞힘, p)")
    get = lambda cfg, t: list(ranks[("large", cfg, t)].values())
    for t, a, b in (("ko", "D", "E"), ("ko", "E", "F"), ("ko", "D", "H"), ("mix", "D", "E"), ("mix", "D", "H"), ("en", "D", "H")):
        print(f"  {t} {a} vs {b}: {mcnemar(get(a, t), get(b, t))}")
    print(f"  D의 ko vs en: {mcnemar(get('D', 'ko'), get('D', 'en'))}")

    print("\n824쪽 한국어에서 D 또는 E가 5위 밖인 질문")
    for x in items:
        d, e = (ranks[("large", c, "ko")][x["id"]] for c in "DE")
        if d > 5 or e > 5:
            print(f"  #{x['id']} D {d}위 → E {e}위 | {x['ko']} | {rewrites[x['ko']]}")

    out = [{"scale": s, "config": c, "type": t, **metrics(list(h.values())), "ranks": h} for (s, c, t), h in ranks.items()]
    RESULTS.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
