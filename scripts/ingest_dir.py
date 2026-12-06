"""폴더 안의 PDF를 한 번에 업로드한다. 서버를 켜지 않고 app/ingest.py를 직접 부른다.

사용법 (프로젝트 루트에서):
    python -m scripts.ingest_dir <PDF 폴더 경로>
예:
    python -m scripts.ingest_dir /mnt/c/Users/me/Downloads/OS

이미 올린 파일은 중복 검사(409)에 걸려 "건너뜀"으로 표시되므로, 여러 번 실행해도 안전하다.
"""

import argparse
import re
import sys
import time
from pathlib import Path

from app import db
from app.ingest import IngestError, ingest_pdf


def natural_key(path: Path):
    """'2-xxx.pdf'가 '12-xxx.pdf'보다 앞에 오도록 숫자는 숫자로 비교한다."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def main() -> int:
    parser = argparse.ArgumentParser(description="폴더 안의 PDF를 한 번에 업로드")
    parser.add_argument("folder", type=Path, help="PDF가 들어 있는 폴더")
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"폴더가 아닙니다: {args.folder}", flush=True)
        return 1

    files = sorted(args.folder.glob("*.pdf"), key=natural_key)
    if not files:
        print(f"PDF가 없습니다: {args.folder}", flush=True)
        return 1

    db.init_db()  # 서버를 거치지 않으므로 표 준비를 직접 한다
    print(f"{len(files)}개 파일 처리 시작 (첫 파일은 모델 로딩 때문에 더 오래 걸림)", flush=True)

    ok = skipped = failed = total_pages = 0
    started = time.time()
    for path in files:
        t = time.time()
        try:
            r = ingest_pdf(path.name, path.read_bytes())
        except IngestError as e:
            if e.status_code == 409:
                skipped += 1
                print(f"  건너뜀  {path.name} (이미 있음: id {e.detail.get('existing_id')})", flush=True)
            else:
                failed += 1
                print(f"  실패    {path.name}: {e.detail}", flush=True)
            continue
        ok += 1
        total_pages += r["page_count"]
        few = f", 글자 적은 페이지 {r['few_text_pages']}" if r["few_text_pages"] else ""
        print(f"  완료    {path.name}: id {r['id']}, {r['page_count']}쪽, {time.time() - t:.1f}초{few}", flush=True)

    print(
        f"\n완료 {ok}개({total_pages}쪽) / 건너뜀 {skipped}개 / 실패 {failed}개, "
        f"총 {time.time() - started:.0f}초"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
