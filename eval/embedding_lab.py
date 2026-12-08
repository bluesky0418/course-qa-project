"""5-7 임베딩 모델 실험: 모델 크기와 다국어 능력을 나눠서 비교한다(무료, 노트북 CPU).

가설과 판정 기준은 HYPOTHESES_EMBEDDING.md. 사용법: python -m eval.embedding_lab
페이지 벡터는 data/lab/에 저장해 다시 실행할 때 재사용한다.
"""

import gc
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app import embedding
from eval.pilot import rank_dense
from eval.retrieval_lab import EN, KO, cached, perm_p, results, rows, show, texts

OUT = Path(__file__).with_name("results_embedding_lab.json")
E5 = ("query: ", "passage: ")
BGE = ("Represent this sentence for searching relevant passages: ", "")
# 모델 → (질문 앞에 붙일 글, 문서 앞에 붙일 글). 앞글은 모델 설명서에서 정한 것
MODELS = {
    "intfloat/e5-small-v2": E5,
    "intfloat/multilingual-e5-small": E5,
    "intfloat/e5-large-v2": E5,
    "intfloat/multilingual-e5-large": E5,
    "BAAI/bge-small-en-v1.5": BGE,
    "BAAI/bge-large-en-v1.5": BGE,
}


def main():
    base = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
    rank = lambda M, Q: [rank_dense(M, q) for q in Q]
    # 메모리를 아끼려고 bge-m3는 질문 벡터만 구하고 저장해 둔다
    show("bge-m3 / 한국어", rank(base, cached("q-ko-bge-m3", lambda: np.stack([embedding.embed_query(q) for q in KO]))))
    base_hits = show("bge-m3 / 재작성", rank(base, cached("q-en-bge-m3", lambda: np.stack([embedding.embed_query(q) for q in EN]))))

    for model_id, (q_pre, p_pre) in MODELS.items():
        name = model_id.split("/")[1]
        model = SentenceTransformer(model_id, device="cpu")
        size = sum(p.numel() for p in model.parameters()) * 4 / 1e6
        enc = lambda t: model.encode(t, normalize_embeddings=True, batch_size=16)
        M = cached(f"p-{name}", lambda: enc([p_pre + t for t in texts]))
        show(f"{name} / 한국어", rank(M, enc([q_pre + q for q in KO])))
        hits = show(f"{name} / 재작성", rank(M, enc([q_pre + q for q in EN])), f"{size:.0f}MB")
        p = perm_p(base_hits, hits)
        results[f"{name} / 재작성"] |= {"MB": round(size), "p": p}
        print(f"    bge-m3와 MRR 차이 p={p:.3f}", flush=True)
        OUT.write_text(json.dumps(results, ensure_ascii=False) + "\n", encoding="utf-8")
        del model, enc
        gc.collect()


if __name__ == "__main__":
    main()
