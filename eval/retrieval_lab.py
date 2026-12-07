"""5-6 청킹·임베딩·리랭커 실험(무료, 노트북 CPU). 가설과 판정 기준은 HYPOTHESES.md.

사용법: python -m eval.retrieval_lab
페이지 벡터는 data/lab/에 저장해 다시 실행할 때 재사용한다. 서비스의 DB는 읽기만 한다.
"""

import json
import random
import re
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from app import db, embedding
from eval.pilot import first_hit, lecture_no, rank_dense
from eval.search_eval import REWRITES, TESTSET

LAB = Path("data/lab")
OUT = Path(__file__).with_name("results_lab.json")
# 이름 → (모델, 질문 앞에 붙일 글, 문서 앞에 붙일 글). 앞글은 모델 설명서에서 정한 것
MODELS = {
    "bge-small-en": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "e5-small(다국어)": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
}
RERANKER = "BAAI/bge-reranker-v2-m3"

rows = db.get_all_page_vectors()
texts = [r["text"] for r in rows]
keys = [(lecture_no(r["filename"]), r["page_no"]) for r in rows]
index_of = {k: i for i, k in enumerate(keys)}
items = [x for x in json.loads(TESTSET.read_text(encoding="utf-8"))["items"] if x["gold"]]
rewrites = json.loads(REWRITES.read_text(encoding="utf-8"))
golds = [{index_of[tuple(g)] for g in x["gold"]} for x in items]
KO = [x["ko"] for x in items]
EN = [rewrites[q] for q in KO]  # 재작성한 질문(서비스 방식)
results = {}


def cached(name: str, make) -> np.ndarray:
    path = LAB / f"{name}.npy"
    if not path.exists():
        LAB.mkdir(parents=True, exist_ok=True)
        np.save(path, make())
    return np.load(path)


def show(name: str, rankings: list, note: str = "") -> list:
    hits = [first_hit(r, g) or 999 for r, g in zip(rankings, golds)]
    m = {f"R@{k}": sum(h <= k for h in hits) for k in (1, 3, 5, 10)}
    m["MRR"] = round(sum(1 / h for h in hits) / len(hits), 3)
    results[name] = {**m, "ranks": hits}
    print(f"  {name:<24} " + " ".join(f"{k} {v}" for k, v in m.items()), note, flush=True)
    return hits


def perm_p(a: list, b: list) -> float:
    """MRR 차이의 순열 검정: 문제마다 두 방식의 이름표를 무작위로 바꿔도 이만한 차이가 나는 비율."""
    d = [1 / y - 1 / x for x, y in zip(a, b)]
    rng = random.Random(0)
    obs = abs(sum(d))
    return sum(abs(sum(x * rng.choice((1, -1)) for x in d)) >= obs - 1e-9 for _ in range(10000)) / 10000


def slide_title(text: str) -> str:
    """쪽 번호와 "POSTECH"를 뺀 첫 줄에서 (Cont.)를 떼어 낸다."""
    lines = [s.strip() for s in text.split("\n")]
    lines = [s for s in lines if s and s != "POSTECH" and not s.isdigit()]
    return re.sub(r"\(cont.*", "", lines[0], flags=re.I).strip() if lines else ""


def headers() -> tuple[list[str], list[str]]:
    """(강의 제목), (강의 제목 > 바로 앞의 다른 슬라이드 제목). 두 번째는 어떤 흐름에서 나온 쪽인지 알려 준다."""
    simple, path = [], []
    lecture = current = previous = ""
    for r in rows:
        name = re.sub(r"\(\d+\)", "", Path(r["filename"]).stem)
        name = re.sub(r"[-_]", " ", re.sub(r"^\d+-", "", name)).strip()
        if name != lecture:
            lecture, current, previous = name, "", ""
        title = slide_title(r["text"])
        if title != current:
            previous, current = current, title
        simple.append(name)
        path.append(f"{name} > {previous}" if previous else name)
    return simple, path


def main():
    base = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
    q_ko = np.stack([embedding.embed_query(q) for q in KO])
    q_en = np.stack([embedding.embed_query(q) for q in EN])
    rank = lambda M, Q: [rank_dense(M, q) for q in Q]

    print("\n기준 (bge-m3, 1쪽 그대로)")
    show("bge-m3 / 한국어", rank(base, q_ko))
    base_rank = rank(base, q_en)
    base_hits = show("bge-m3 / 재작성", base_rank)

    print("\n가설 4: 작은 모델")
    for name, (model_id, q_pre, p_pre) in MODELS.items():
        model = SentenceTransformer(model_id, device="cpu")
        size = sum(p.numel() for p in model.parameters()) * 4 / 1e6
        enc = lambda t: model.encode(t, normalize_embeddings=True, batch_size=16)
        start = time.perf_counter()
        M = enc([p_pre + t for t in texts])
        sec = time.perf_counter() - start
        show(f"{name} / 한국어", rank(M, enc([q_pre + q for q in KO])))
        hits = show(f"{name} / 재작성", rank(M, enc([q_pre + q for q in EN])), f"{size:.0f}MB, 824쪽 {sec:.0f}초")
        print(f"    bge-m3와 MRR 차이 p={perm_p(base_hits, hits):.3f}")

    print("\n가설 2: 똑같이 10쪽을 줄 때 정답 쪽이 들어온 문제 수")
    for name, offsets in {"상위 10쪽": (0,), "상위 쪽+다음 쪽": (0, 1), "상위 쪽+앞뒤 쪽": (0, -1, 1)}.items():
        some = full = 0
        for ranking, gold in zip(base_rank, golds):
            got = []
            for i in ranking:
                for o in offsets:
                    j = index_of.get((keys[i][0], keys[i][1] + o))
                    if j is not None and j not in got and len(got) < 10:
                        got.append(j)
                if len(got) >= 10:
                    break
            some += bool(gold & set(got))
            full += gold <= set(got)
        results[f"10쪽: {name}"] = {"하나라도": some, "모두": full}
        print(f"  {name:<16} 하나라도 {some}, 모두 {full}", flush=True)

    print("\n가설 1: 맥락 헤더")
    for name, hs in zip(("강의 제목", "강의 제목+앞 제목"), headers()):
        M = cached(f"bge-m3-{name}", lambda: embedding.embed_passages([f"{h}\n{t}" for h, t in zip(hs, texts)]))
        show(f"헤더({name}) / 한국어", rank(M, q_ko))
        hits = show(f"헤더({name}) / 재작성", rank(M, q_en))
        print(f"    헤더 없음과 MRR 차이 p={perm_p(base_hits, hits):.3f}")

    print("\n가설 3: 리랭커(상위 20쪽)")
    model = CrossEncoder(RERANKER, device="cpu", max_length=512)
    for name, questions in (("재작성 질문", EN), ("한국어 질문", KO)):
        ranked, start = [], time.perf_counter()
        for q, ranking in zip(questions, base_rank):
            top = ranking[:20]
            s = model.predict([(q, texts[i]) for i in top], batch_size=8)
            ranked.append(np.concatenate([top[np.argsort(-s)], ranking[20:]]))
        sec = (time.perf_counter() - start) / len(questions)
        hits = show(f"리랭커({name})", ranked, f"질문당 {sec:.1f}초")
        results[f"리랭커({name})"]["sec"] = round(sec, 2)
        print(f"    리랭커 없음과 MRR 차이 p={perm_p(base_hits, hits):.3f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
