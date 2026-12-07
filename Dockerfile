# 실행 환경을 이미지로 묶는 설계도. 사용법: docker compose up --build
FROM python:3.12-slim

WORKDIR /srv

# 패키지 설치를 코드 복사보다 먼저: 코드만 고치면 이 층은 캐시를 재사용해 다시 설치하지 않는다.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# 관리자(root)가 아닌 일반 사용자로 실행. 1000은 보통 Linux·WSL의 첫 사용자 번호라 data/에 쓸 권한이 맞는다.
RUN useradd --uid 1000 --create-home appuser
USER appuser

ENV HF_HOME=/models PYTHONUNBUFFERED=1
EXPOSE 8000

# 컨테이너가 떠 있어도 서버가 멈췄을 수 있으므로 /health로 확인한다.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 컨테이너 안에서는 0.0.0.0으로 열어야 바깥(compose의 ports)에서 들어올 수 있다.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
