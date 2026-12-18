"""질문의 '종류'를 정한다. 학습 라우터는 종류별로 표를 가진다.

두 가지 방식:
  keyword  키워드 규칙 (router.detect_task). 단순하고 설명하기 쉽다. 기본값.
  cluster  의미로 묶기: 질문을 임베딩(bge-m3, Ollama 로컬)해 가장 가까운 묶음에 넣는다.
           묶음은 쌓인 질문에서 k-means 로 만든다 (라벨 불필요).
어느 쪽을 쓸지는 data/kinds.json 에 적혀 있고, feedback.py relearn 이 '보지 않은 답의 성공 여부를 더 잘 맞히는 쪽'으로 정한다.
"""
import json
import os

import numpy as np

PATH = os.path.join(os.path.dirname(__file__), "data", "kinds.json")
_state = None


def _load():
    global _state
    if _state is None:
        _state = {"mode": "keyword"}
        if os.path.exists(PATH):
            with open(PATH, encoding="utf-8") as f:
                _state = json.load(f)
            if _state.get("mode") == "cluster":
                _state["centroids"] = np.array(_state["centroids"])
    return _state


def embed_norm(texts):
    import predictors as P
    E = np.array([P.embed(t) for t in texts], dtype=float)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def fit_clusters(texts, k, seed=0):
    """질문들을 의미로 k 묶음으로 나눈다. (중심점, 각 질문의 묶음 이름) 을 돌려준다."""
    from sklearn.cluster import KMeans
    E = embed_norm(texts)
    km = KMeans(k, n_init=10, random_state=seed).fit(E)
    return km.cluster_centers_, [f"g{int(x)}" for x in km.labels_]


def assign(texts, centroids):
    E = embed_norm(texts)
    return [f"g{int(i)}" for i in np.argmax(E @ np.asarray(centroids).T, axis=1)]


def kind_of(question: str) -> str:
    st = _load()
    if st["mode"] == "cluster":
        try:
            return assign([question], st["centroids"])[0]
        except Exception:
            pass                       # 임베딩 서버가 꺼져 있으면 키워드 방식으로
    from router import detect_task
    return detect_task(question)


def mode() -> str:
    return _load()["mode"]


def save(mode_, centroids=None, info=None):
    global _state
    d = {"mode": mode_, **(info or {})}
    if mode_ == "cluster":
        d["centroids"] = np.asarray(centroids).round(6).tolist()
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(d, f)
    _state = None
