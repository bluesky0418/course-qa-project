"""테스트셋 초안: 강의별 질문을 LLM으로 만들고, 정답 페이지를 다시 판정한다(유료, 전체 약 1달러).

사용법: python -m eval.draft_testset
결과: data/testset_draft.json (Git 제외). 사람이 고르고 고친 것이 eval/testset.json이 된다.
중간에 멈춰도 다시 실행하면 이어서 한다(이미 만든 것은 다시 만들지 않는다).

1) 강의 전체를 주고 질문을 만든다. 의도 하나를 ko(한국어)·mix(혼용)·en(영어)으로 쓴다.
2) 풀링(pooling): 여러 검색 방식의 상위 페이지를 모아 "이 페이지로 답할 수 있나"를 판정한다.
   출제할 때 본 페이지 말고도 답이 있는 페이지를 찾아, 맞은 검색을 틀렸다고 세지 않기 위해서다.
"""

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, create_model
from rank_bm25 import BM25Okapi

from app import db, embedding, llm
from eval.pilot import QUESTIONS, lecture_no, rank_bm25, rank_dense, tokenize

OUT = Path("data/testset_draft.json")
POOL_K = 8  # 검색 방식마다 후보로 모을 페이지 수
# 강의별 최종 문제 수. 8~10강(95쪽)은 가장 작은 규모 실험이라 많이 둔다. 초안은 하나씩 더 만든다.
COUNTS = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 1, 8: 5, 9: 6, 10: 5, 11: 2, 12: 1,
          13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 2, 19: 1, 20: 2, 21: 1, 22: 2, 23: 2,
          24: 2, 25: 1, 26: 1, 27: 1, 28: 1}  # fmt: skip

DRAFT_SYSTEM = """너는 운영체제 강의의 검색·질의응답 시스템을 평가할 질문을 만든다. 주어진 강의 <page>를 읽고 질문을 만든다.
- 학생이 복습하다가 실제로 물을 법한 한 문장 질문. 한 가지만 묻는다. 정답이 분명해서 채점할 수 있어야 한다.
- 질문은 강의 번호나 "이 자료" 없이도 무엇을 묻는지 분명해야 한다. 답은 페이지에 글로 적혀 있어야 한다(그림을 봐야 하는 것은 제외).
- 슬라이드 문장을 그대로 옮기지 말고 학생의 말로 바꾼다.
- 정의, 이유, 비교, 동작 과정, 강의의 구체적 수치·규칙을 골고루 낸다. 제목·목차·복습 페이지로는 내지 않는다.
- 같은 의도를 세 가지로 쓴다.
  ko: 영어 글자를 하나도 쓰지 않은 자연스러운 한국어. 용어는 한국 교재의 번역어나 한글 표기를 쓴다(교착 상태, 세마포어, 뮤텍스).
  mix: 한국어 문장에 전문 용어만 영어로.
  en: 영어.
- answer: 채점 기준이 될 정답을 한국어 1~3문장으로. 꼭 있어야 하는 내용만 쓴다.
- cited: 정답이 실제로 적힌 페이지의 id.
- <exclude>에 있는 질문과 같은 내용은 내지 않는다."""

JUDGE_SYSTEM = """주어진 질문과 모범 답안에 대해, 각 강의 <page>가 정답의 근거가 되는지 판정한다.
- true: 그 페이지의 글만 읽어도 모범 답안의 핵심을 말할 수 있다.
- false: 주제만 같거나, 용어만 나오거나, 핵심의 일부만 있다. 목차 페이지도 false다."""


class Draft(BaseModel):
    ko: str
    mix: str
    en: str
    answer: str
    cited: list[int]


def draft(pages: list[dict], count: int, exclude: list[str]) -> list[dict]:
    content = llm._page_blocks(pages) + "\n<exclude>\n" + "\n".join(exclude) + "\n</exclude>"
    content += f"\n\n질문 {count}개를 만들어라."
    # 목록으로 받으면 일찍 끝나는 일이 있어 칸을 개수만큼 고정한다(3-3에서 배운 것).
    slots = create_model("Drafts", **{f"q{i}": (Draft, ...) for i in range(1, count + 1)})
    out, res, _ = llm._parse(llm.ANSWER_MODEL, DRAFT_SYSTEM, content, slots, 12000)
    track(res)
    items = []
    for q in out.model_dump().values():
        ids = llm._valid_ids(q.pop("cited"), pages)
        items.append({**q, "cited": [[lecture_no(pages[0]["filename"]), pages[i - 1]["page_no"]] for i in ids]})
    return items


def judge(item: dict, pages: list[dict]) -> list[bool]:
    content = llm._page_blocks(pages)
    content += f"\n\n<question>{item['mix']}</question>\n<answer>{item['answer']}</answer>"
    slots = create_model("Judgement", **{f"p{i}": (bool, ...) for i in range(1, len(pages) + 1)})
    out, res, _ = llm._parse(llm.ANSWER_MODEL, JUDGE_SYSTEM, content, slots)
    track(res)
    return list(out.model_dump().values())


cost = 0.0


def track(res):
    global cost
    cost += res.usage.input_tokens * 2e-6 + res.usage.output_tokens * 10e-6  # Sonnet 5.5 요금


def main():
    rows = db.get_all_page_vectors()
    keys = [(lecture_no(r["filename"]), r["page_no"]) for r in rows]
    index_of = {k: i for i, k in enumerate(keys)}
    M = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
    bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
    exclude = [item["en"] for item in json.loads(QUESTIONS.read_text(encoding="utf-8"))["items"]]

    items = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    save = lambda: OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    for lecture, count in COUNTS.items():
        if any(it["lecture"] == lecture for it in items):
            continue
        pages = [r for r, k in zip(rows, keys) if k[0] == lecture]
        items += [{"lecture": lecture, **d} for d in draft(pages, count + 1, exclude)]
        save()
        print(f"{lecture}강 초안, 누적 ${cost:.2f}", flush=True)

    for n, item in enumerate(items):
        if "gold" in item:
            continue
        rankings = [rank_dense(M, embedding.embed_query(item[t])) for t in ("ko", "mix", "en")]
        rankings.append(rank_bm25(bm25, item["en"]))
        pool = {int(i) for r in rankings for i in r[:POOL_K]}
        for lec, page in item["cited"]:  # 출제 근거와 그 앞뒤 쪽(설명이 이어지는 경우)
            pool |= {index_of[(lec, p)] for p in (page - 1, page, page + 1) if (lec, p) in index_of}
        pool = sorted(pool)
        yes = judge(item, [rows[i] for i in pool])
        item["gold"] = [list(keys[i]) for i, ok in zip(pool, yes) if ok]
        save()
        if n % 10 == 0:
            print(f"판정 {n + 1}/{len(items)}, 누적 ${cost:.2f}", flush=True)
    print(f"완료: {len(items)}개, ${cost:.2f}")


if __name__ == "__main__":
    main()
