"""글자 → 벡터(임베딩). 모델을 바꿔 실험할 수 있게(5일차) 한 파일로 분리한다.

한국어 질문으로 영어 슬라이드를 찾아야 하므로 다국어 모델(BAAI/bge-m3)을 쓴다.
노트북 CPU에서 직접 돌린다(무료). 처음 한 번 약 2GB를 내려받아 ~/.cache/huggingface에 보관.
"""

from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-m3"
DIM = 1024  # 이 모델이 만드는 벡터의 길이
MAX_TOKENS = 512  # 슬라이드 한 장은 약 100~200토큰이라 충분. 길게 잡을수록 느려진다.


@lru_cache(maxsize=1)
def _model():
    """모델은 무거우니(로딩 수 초~수십 초) 처음 쓸 때 한 번만 불러 두고 재사용한다.

    서버 시작 때 불러오면 --reload로 코드를 고칠 때마다 기다려야 해서, 처음 쓰는 순간에 불러온다.
    """
    from sentence_transformers import SentenceTransformer  # 무거운 import도 필요할 때만

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = MAX_TOKENS
    return model


def embed_passages(texts: list[str]) -> np.ndarray:
    """여러 페이지 글자 → (페이지 수, 1024) 벡터 배열.

    normalize_embeddings=True: 벡터 길이를 1로 맞춘다 → 두 벡터의 내적 = 코사인 유사도.
    """
    vectors = _model().encode(texts, normalize_embeddings=True, batch_size=8)
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    """질문 하나 → (1024,) 벡터."""
    return embed_passages([text])[0]


def to_blob(vector: np.ndarray) -> bytes:
    """DB에 저장하려고 벡터를 바이트로 바꾼다. float32 1024개 = 4096바이트."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """DB의 바이트를 다시 벡터로."""
    return np.frombuffer(blob, dtype=np.float32)
