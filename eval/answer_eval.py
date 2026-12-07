"""5-3 답변 비교: 같은 질문을 다섯 방식으로 풀고 채점한다(유료, 전체 약 4~6달러).

사용법: python -m eval.answer_eval small        (규모 하나)
        python -m eval.answer_eval small mid large
결과: eval/results_answers.json. 중간에 멈춰도 다시 실행하면 이어서 한다.

A LLM만(사전 지식) / B 범위 전체 페이지를 통째로 / C BM25 / D 임베딩 / E 재작성+임베딩 (C~E는 상위 5쪽)
E10 E와 같지만 상위 10쪽(5-4, 824쪽에서만)
질문은 테스트셋의 type에 적힌 언어 하나로 묻는다(한국어 30, 혼용 14, 영어 10 + 답 없음 6).
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from app import db, embedding, llm
from eval.pilot import lecture_no, load_rewrites, rank_bm25, rank_dense, tokenize
from eval.search_eval import REWRITES, SCALES, TESTSET

OUT = Path(__file__).with_name("results_answers.json")
TOP_K = 5
WORKERS = 4
BUDGET = 6.7  # 달러. 넘으면 멈춘다
# Sonnet 5.5 요금(토큰당 달러): 일반 입력, 캐시 쓰기, 캐시 읽기, 출력
PRICE = {"input": 2e-6, "cache_write": 2.5e-6, "cache_read": 0.1e-6, "output": 10e-6}

CLOSED_SYSTEM = """너는 운영체제 과목의 조교다. 강의 자료 없이 네가 아는 지식만으로 답한다.
- 한국어로 간결하게 답한다. 전문 용어는 영어를 함께 쓴다.
- 답을 모르면 answerable을 false로 한다. cited는 항상 비운다."""

GRADE_SYSTEM = """운영체제 질문에 대한 학생의 답을 모범 답안과 비교해 채점한다.
- correct: 모범 답안의 핵심을 모두 담고 있고, 모범 답안과 어긋나는 내용이 없다. 표현이 다르거나 옳은 설명을 덧붙인 것은 괜찮다.
- partial: 핵심의 일부만 맞거나, 핵심은 맞지만 어긋나는 내용이 섞여 있다.
- incorrect: 핵심이 없거나 틀렸다.
질문이 묻지 않은 예시·세부 수치가 빠진 것은 감점하지 않는다. 답의 길이나 말투는 보지 않는다."""


class Grade(BaseModel):
    reason: str  # 판정보다 먼저 쓰게 해서 근거를 따져 본 뒤 판정하게 한다. 한 문장
    verdict: Literal["correct", "partial", "incorrect"]


lock = Lock()
results: dict[str, dict] = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def usage_of(res) -> dict:
    u = res.usage
    return {
        "input": u.input_tokens,
        "cache_write": u.cache_creation_input_tokens or 0,
        "cache_read": u.cache_read_input_tokens or 0,
        "output": u.output_tokens,
    }


def cost_of(usage: dict) -> float:
    return sum(usage[k] * PRICE[k] for k in PRICE)


def spent() -> float:
    return sum(cost_of(r["usage"]) + (cost_of(r["grade_usage"]) if r.get("grade_usage") else 0) for r in results.values())


def save():
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


def run_one(scale: str, cfg: str, x: dict, pages: list[dict]):
    """질문 하나를 한 방식으로 풀고 채점해서 저장한다."""
    key = f"{scale}/{cfg}/{x['id']}"
    r = results.get(key)
    if r is None:
        with lock:
            if spent() > BUDGET:
                raise SystemExit(f"예산 ${BUDGET}를 넘어 멈춥니다.")
        question = f"\n\n<question>\n{x[x['type']]}\n</question>"
        if cfg == "A":
            out, res, ms = llm._parse(llm.ANSWER_MODEL, CLOSED_SYSTEM, question.strip(), llm.Answer)
        else:
            # B만 캐시를 쓴다: 페이지가 매번 같아 두 번째 질문부터 싸고 빠르다(통째로 넣기에 가장 유리한 조건).
            block = {"type": "text", "text": llm._page_blocks(pages) or "(검색된 페이지 없음)"}
            if cfg == "B":
                block["cache_control"] = {"type": "ephemeral"}
            out, res, ms = llm._parse(
                llm.ANSWER_MODEL, llm.SYSTEM, [block, {"type": "text", "text": question}], llm.Answer
            )
        ids = llm._valid_ids(out.cited, pages) if out.answerable else []
        cited = [[lecture_no(pages[i - 1]["filename"]), pages[i - 1]["page_no"]] for i in ids]
        r = {"answerable": out.answerable, "answer": out.answer, "cited": cited, "usage": usage_of(res), "ms": ms}
        with lock:
            results[key] = r
            save()
    if "verdict" not in r:
        if not x["gold"]:  # 자료에 없는 질문: "없다"고 해야 정답
            r["verdict"] = "incorrect" if r["answerable"] else "correct"
        elif not r["answerable"]:
            r["verdict"] = "incorrect"
        else:
            # 어떤 방식의 답인지는 채점자에게 알려 주지 않는다.
            text = f"<question>{x['ko']}</question>\n<reference>{x['answer']}</reference>\n<student>{r['answer']}</student>"
            g, res, _ = llm._parse(llm.ANSWER_MODEL, GRADE_SYSTEM, text, Grade)
            r |= {"verdict": g.verdict, "reason": g.reason, "grade_usage": usage_of(res)}
        with lock:
            save()


def main(scales: list[str]):
    all_rows = db.get_all_page_vectors()
    items = json.loads(TESTSET.read_text(encoding="utf-8"))["items"]
    asked = [x[x["type"]] for x in items]
    rewrites = load_rewrites([q for q in asked if re.search("[가-힣]", q)], REWRITES)
    vec = {q: embedding.embed_query(q) for q in {*asked, *(rewrites.get(q, q) for q in asked)}}

    for scale in scales:
        lectures, groups = SCALES[scale]
        rows = [r for r in all_rows if lecture_no(r["filename"]) in lectures]
        M = np.stack([embedding.from_blob(r["embedding"]) for r in rows])
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        todo = [x for x in items if x["scale"] in groups | {"none"}]

        def pages_for(cfg, x):
            q = x[x["type"]]
            if cfg == "A":
                return []
            if cfg == "B":
                return rows
            if cfg == "C":
                ranking = rank_bm25(bm25, q)
            else:
                ranking = rank_dense(M, vec[rewrites.get(q, q) if cfg in ("E", "E10") else q])
            return [rows[i] for i in ranking[: 10 if cfg == "E10" else TOP_K]]

        for cfg in ("A", "B", "C", "D", "E", "E10"):
            # A는 자료를 안 쓰므로 규모와 무관 → large에서 한 번만, 자료에 있는 질문으로
            if cfg in ("A", "E10") and scale != "large":
                continue
            qs = [x for x in todo if cfg != "A" or x["gold"]]
            if cfg == "B":
                run_one(scale, cfg, qs[0], rows)  # 첫 질문이 캐시를 만든 뒤 나머지를 보낸다
            with ThreadPoolExecutor(WORKERS) as pool:
                list(pool.map(lambda x: run_one(scale, cfg, x, pages_for(cfg, x)), qs))
            report(scale, cfg, qs)


def report(scale: str, cfg: str, qs: list[dict]):
    r = {x["id"]: results[f"{scale}/{cfg}/{x['id']}"] for x in qs}
    has = [x for x in qs if x["gold"]]
    none = [x for x in qs if not x["gold"]]
    count = lambda v: sum(r[x["id"]]["verdict"] == v for x in has)
    hit = sum(any(c in x["gold"] for c in r[x["id"]]["cited"]) for x in has)
    ok_none = sum(not r[x["id"]]["answerable"] for x in none)
    avg = lambda f: sum(map(f, r.values())) / len(r)
    tokens = avg(lambda v: v["usage"]["input"] + v["usage"]["cache_write"] + v["usage"]["cache_read"])
    plain = avg(lambda v: (sum(v["usage"].values()) - v["usage"]["output"]) * PRICE["input"] + v["usage"]["output"] * PRICE["output"])
    print(
        f"[{scale}] {cfg}: 정답 {count('correct')}/{len(has)} (부분 {count('partial')}) | 근거 일치 {hit}/{len(has)}"
        f" | 없음 {ok_none}/{len(none)} | 입력 {tokens:,.0f}토큰, ${avg(lambda v: cost_of(v['usage'])):.4f}"
        f" (캐시 없으면 ${plain:.4f}) | 중앙값 {np.median([v['ms'] for v in r.values()]) / 1000:.1f}초 | 누적 ${spent():.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCALES))
