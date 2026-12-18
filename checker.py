"""답 점검기: (질문, 답, 답한 모델) → 이 답이 충분할 확률. 다른 LLM 을 부르지 않는 작은 분류기다.

쓰임: 사용자가 아무 반응 없이 넘어갔을 때(침묵), 그 침묵을 얼마나 '성공'으로 볼지 조정한다.
      사용자가 틀린 답을 못 알아채고 넘어가는 경우, 그것이 성공으로 쌓여 라우터가 약한 모델을 과신하는 것을 줄인다.
학습 자료: 심판이 판정한 모든 답 (data/*_judgments.jsonl). 입력: 질문 특징 + RouteLLM 출력 + 답의 모양 + 질문·답 임베딩(bge-m3).
검증(질문 단위 교차검증) AUC 는 모델에 따라 0.63~0.74 로, 약하지만 쓸모 있는 신호다.

  python checker.py train     data/checker.joblib 저장
"""
import glob
import json
import os
import re
import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "data", "checker.joblib")
_model = None


class Blocks(BaseEstimator, ClassifierMixin):
    """앞 nm 개 특징은 그대로, 뒤의 고차원 블록들은 각각 PCA(k) 로 줄여 로지스틱 회귀."""

    def __init__(self, nm, sizes, k=32, C=0.3):
        self.nm, self.sizes, self.k, self.C = nm, sizes, k, C

    def _z(self, X, fit=False):
        out, i = [X[:, :self.nm]], self.nm
        if fit:
            self.t = []
        for bi, s in enumerate(self.sizes):
            B = X[:, i:i + s]; i += s
            if fit:
                sc = StandardScaler().fit(B)
                self.t.append((sc, PCA(self.k, random_state=0).fit(sc.transform(B))))
            sc, p = self.t[bi]
            out.append(p.transform(sc.transform(B)))
        return np.hstack(out)

    def fit(self, X, y):
        Z = self._z(X, True)
        self.s = StandardScaler().fit(Z)
        self.m = LogisticRegression(C=self.C, max_iter=5000).fit(self.s.transform(Z), y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.s.transform(self._z(X)))


def answer_shape(q, a):
    return [np.log1p(len(a)), np.log1p(len(a)) - np.log1p(len(q)), float("```" in a), a.count("\n") / 10,
            len(re.findall(r"[.!?。]\s|다\.\s|\n", a)) / 10,
            float(bool(re.search(r"없습니다|알 수 없|제공되지|죄송|확인할 수 없|구체적으로 알려|정보가 필요", a))),
            sum(c.isdigit() for c in a) / max(len(a), 1), float(bool(re.search(r"[A-Za-z]{4,}", a))),
            float(bool(re.search(r"\d+\.\s|\*\*|- ", a)))]


def _features(Q, A, M, models):
    import predictors as P
    norm = lambda E: E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    Mq = np.array([P.meta(q) for q in Q])
    R = np.array([P.routellm_probs(q) for q in Q])
    Eq = norm(np.array([P.embed(q) for q in Q], dtype=float))
    Ea = norm(np.array([P.embed(a[:4000]) for a in A], dtype=float))
    Ma = np.array([answer_shape(q, a) for q, a in zip(Q, A)])
    cos = (Eq * Ea).sum(1, keepdims=True)
    OH = np.array([[float(m == x) for x in models] for m in M])
    return np.hstack([Mq, R, Ma, cos, OH, Ea, Ea - Eq]), Mq.shape[1] + 3 + Ma.shape[1] + 1 + len(models)


def train():
    import joblib
    pairs = {}
    for path in sorted(glob.glob(os.path.join(HERE, "data", "labeled_v2_judgments.jsonl"))
                       + glob.glob(os.path.join(HERE, "data", "extra*", "labeled_*_judgments.jsonl"))):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if d["model"] == "ref" or d["verdict"] == "(빈 답변)" or not d["answer"].strip():
                continue
            pairs[(d["question"], d["model"])] = (d["answer"], int(d["ok"]))
    keys = list(pairs)
    Q, M, A = [k[0] for k in keys], [k[1] for k in keys], [pairs[k][0] for k in keys]
    y = np.array([pairs[k][1] for k in keys])
    models = sorted(set(M))
    X, nm = _features(Q, A, M, models)
    clf = Blocks(nm, [1024, 1024]).fit(X, y)
    joblib.dump({"clf": clf, "models": models, "base": float(y.mean()), "n": len(y)}, PATH)
    print(f"답 {len(y)}개로 학습 (충분 {y.mean() * 100:.0f}%), 모델 {models} → {PATH}")


def p_sufficient(question: str, answer: str, model_id: str):
    """(충분할 확률, 학습 자료의 평균 충분 비율). 점검기가 없거나 임베딩 서버가 꺼져 있으면 (None, None)."""
    global _model
    try:
        if _model is None:
            import joblib
            _model = joblib.load(PATH)
        X, _ = _features([question], [answer], [model_id], _model["models"])
        return float(_model["clf"].predict_proba(X)[0, 1]), _model["base"]
    except Exception:
        return None, None


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        import checker            # 모듈 경로로 저장되도록 (그래야 다른 프로그램에서 불러올 수 있다)
        checker.train()
    else:
        print(__doc__)
