from fastapi import FastAPI

# 서버의 "규칙표". uvicorn이 이 app 객체를 찾아서 실행한다.
app = FastAPI(title="Course QA")


# GET /health 요청이 오면 이 함수를 실행해 결과를 JSON으로 돌려준다.
# 서버가 살아 있는지 확인하는 용도 (4일차 Docker 상태 확인에도 사용).
@app.get("/health")
def health():
    return {"status": "ok"}
