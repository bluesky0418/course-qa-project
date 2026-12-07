"""평가 결과 파일로 README용 그래프(docs/*.svg)를 그린다. 추가 패키지가 필요 없다.

사용법: python -m eval.make_charts
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
DOCS = HERE.parent / "docs"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
W = 720


def text(x, y, s, size=14, color=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def save(name, height, title, subtitle, body):
    # 흰 바탕을 깔아 GitHub 다크 모드에서도 글자가 보이게 한다.
    DOCS.mkdir(exist_ok=True)
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" '
        f'''aria-label="{title}" font-family="system-ui, 'Malgun Gothic', 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif">'''
        f'<rect width="{W}" height="{height}" rx="8" fill="#ffffff"/>'
    )
    parts = [head, text(24, 36, title, 18, weight=600), text(24, 60, subtitle, 13, SUB), *body, "</svg>"]
    (DOCS / name).write_text("\n".join(parts) + "\n", encoding="utf-8")


def bars(name, title, subtitle, rows, total):
    """rows: (이름, 값, 강조 여부). 가로 막대."""
    x0, full, body = 260, 380, []
    for i, (label, value, strong) in enumerate(rows):
        y, w = 84 + i * 36, full * value / total
        body.append(text(x0 - 12, y + 15, label, 14, anchor="end", weight=600 if strong else 400))
        r = min(4, w / 2)
        body.append(
            f'<path d="M{x0},{y} h{w - r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} v{20 - 2 * r:.1f} '
            f'a{r:.1f},{r:.1f} 0 0 1 -{r:.1f},{r:.1f} H{x0} z" fill="{BLUE if strong else GRAY}"/>'
        )
        body.append(text(x0 + w + 8, y + 15, str(value), 14, weight=600 if strong else 400))
    bottom = 84 + len(rows) * 36
    body.append(f'<line x1="{x0}" y1="76" x2="{x0}" y2="{bottom - 8}" stroke="{GRID}"/>')
    save(name, bottom + 12, title, subtitle, body)


def main():
    answers = json.loads((HERE / "results_answers.json").read_text(encoding="utf-8"))
    items = json.loads((HERE / "testset.json").read_text(encoding="utf-8"))["items"]
    gold = {str(x["id"]) for x in items if x["gold"]}

    def runs(scale, cfg):
        return {k.split("/")[2]: r for k, r in answers.items() if k.startswith(f"{scale}/{cfg}/")}

    def correct(cfg):
        return sum(r["verdict"] == "correct" for i, r in runs("large", cfg).items() if i in gold)

    def tokens(scale, cfg):
        u = [r["usage"] for r in runs(scale, cfg).values()]
        return sum(x["input"] + x["cache_write"] + x["cache_read"] for x in u) / len(u)

    bars(
        "answers.svg",
        "RAG에 10쪽을 주면 통째로 넣기와 정답 수가 비슷하다",
        f"824쪽, 답이 자료에 있는 {len(gold)}문제 중 정답 수 (LLM 채점)",
        [
            ("LLM만 (자료 없음)", correct("A"), False),
            ("PDF 통째로 넣기", correct("B"), False),
            ("RAG: 키워드 검색, 5쪽", correct("C"), False),
            ("RAG: 임베딩, 5쪽", correct("D"), False),
            ("RAG: 질문 재작성, 5쪽", correct("E"), False),
            ("RAG: 질문 재작성, 10쪽", correct("E10"), True),
        ],
        len(gold),
    )

    search = {(r["config"], r["type"]): r for r in json.loads((HERE / "results_search.json").read_text(encoding="utf-8")) if r["scale"] == "large"}
    found = lambda cfg, lang: round(search[cfg, lang]["R@5"] * search[cfg, lang]["n"])
    bars(
        "search.svg",
        "한국어 질문을 영어 검색어로 바꾸면 영어로 물은 만큼 찾는다",
        "824쪽, 54문제 중 상위 5쪽 안에 정답 쪽이 있는 문제 수",
        [
            ("한국어: 키워드 검색", found("C", "ko"), False),
            ("한국어: 임베딩", found("D", "ko"), False),
            ("한국어: 재작성 + 임베딩", found("E", "ko"), True),
            ("영어로 질문: 임베딩", found("D", "en"), False),
        ],
        54,
    )

    # 질문당 입력 토큰: 규모별 선 그래프
    pages = {"small": 95, "mid": 383, "large": 824}
    px = lambda p: 84 + p / 824 * 470
    py = lambda t: 330 - t / 200_000 * 230
    body = []
    for t in range(0, 200_001, 50_000):
        body.append(f'<line x1="84" y1="{py(t):.1f}" x2="{px(824):.1f}" y2="{py(t):.1f}" stroke="{GRID}"/>')
        body.append(text(74, py(t) + 4, f"{t // 1000}K" if t else "0", 12, SUB, "end"))
    for p in pages.values():
        body.append(text(px(p), 352, f"{p}쪽", 12, SUB, "middle"))
    for i, (label, cfg, color) in enumerate((("PDF 통째로 넣기", "B", ORANGE), ("RAG (5쪽)", "E", BLUE))):
        pts = [(px(p), py(tokens(s, cfg))) for s, p in pages.items()]
        body.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        body += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#fff" stroke-width="2"/>' for x, y in pts]
        x, y = pts[-1]
        body.append(text(x + 14, y - 18, label, 13, weight=600))
        body.append(text(x + 14, y, f"{tokens('large', cfg):,.0f}토큰", 13, SUB))
        body.append(f'<circle cx="{90 + i * 150}" cy="84" r="5" fill="{color}"/>' + text(102 + i * 150, 88, label, 12, SUB))
    save("tokens.svg", 372, "자료가 커져도 RAG가 읽는 양은 그대로다", "질문 하나에 LLM이 읽는 입력 토큰", body)


if __name__ == "__main__":
    main()
