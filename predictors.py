"""품질 예측기: 질문 → 모델별 "이 모델로 충분할 확률".

네 가지 입력(feature) 중 하나를 고르고, 그 위에 모델마다 작은 로지스틱 회귀를 하나씩 올린다.
  ngram           문자 n-gram TF-IDF (사전 지식 없음, 기존 방식)
  embed           bge-m3 문장 임베딩 (Ollama 로컬, 다국어)
  routellm        RouteLLM BERT 라우터(routellm/bert_gpt4_augmented)의 3클래스 확률 (로컬 CPU)
  embed+routellm  둘을 이어 붙임
  meta            질문 유형(키워드), 길이, 구조(줄바꿈·숫자·코드·증명/계산 요청 여부) 같은 간단한 특징
  meta+routellm   위 특징 + RouteLLM 확률. 2026-12-02 비교에서 gpt-4o-mini 충분 여부 예측이 가장 좋았다
                  (검증 AUC 0.72, 데이터가 늘수록 상승: 25개 0.64 → 100개 0.70 → 199개 0.73)
임베딩·RouteLLM 점수는 질문별로 data/cache/ 에 저장해 다시 계산하지 않는다.
기준(대형) 모델은 정의상 1.0.
"""
import hashlib
import json
import os

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

KINDS = ["ngram", "embed", "routellm", "embed+routellm", "meta", "meta+routellm"]
CACHE = os.path.join(os.path.dirname(__file__), "data", "cache")
EMBED_MODEL = "bge-m3"
ROUTELLM_DIR = os.path.join(CACHE, "routellm_bert")


class _Cache:
    def __init__(self, name):
        self.path = os.path.join(CACHE, name + ".jsonl")
        self.d = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    j = json.loads(line)
                    self.d[j["k"]] = j["v"]

    @staticmethod
    def key(text):
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def get(self, text, compute):
        k = self.key(text)
        if k not in self.d:
            self.d[k] = compute(text)
            os.makedirs(CACHE, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": self.d[k]}) + "\n")
        return self.d[k]


_embed_cache = _routellm_cache = _bert = None


def embed(text: str) -> list:
    global _embed_cache
    _embed_cache = _embed_cache or _Cache("embed_" + EMBED_MODEL)

    def compute(t):
        r = requests.post(f"{config.OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": t}, timeout=120)
        r.raise_for_status()
        return [round(x, 6) for x in r.json()["embeddings"][0]]
    return _embed_cache.get(text, compute)


def routellm_probs(text: str) -> list:
    """RouteLLM BERT 라우터의 3클래스 확률. (학습 데이터의 승/무/패 구분에 해당; 해석은 위 분류기에 맡긴다.)"""
    global _routellm_cache
    _routellm_cache = _routellm_cache or _Cache("routellm_bert_probs")

    def compute(t):
        global _bert
        import torch
        if _bert is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            _bert = (AutoTokenizer.from_pretrained(ROUTELLM_DIR),
                     AutoModelForSequenceClassification.from_pretrained(ROUTELLM_DIR).eval())
        tok, model = _bert
        with torch.no_grad():
            out = model(**tok(t, return_tensors="pt", truncation=True, max_length=512))
        return [round(float(x), 6) for x in torch.softmax(out.logits[0], dim=-1)]
    return _routellm_cache.get(text, compute)


def meta(q: str) -> list:
    """모델 없이 계산하는 질문 특징: 유형, 길이, 구조."""
    import re
    from router import detect_task
    t = detect_task(q)
    return [float(t == k) for k in config.TASKS] + [
        float(np.log1p(len(q))), float("\n" in q), q.count("\n") / 10, sum(c.isdigit() for c in q) / max(len(q), 1),
        float(bool(re.search(r"증명|유도|풀이|계산|분석|설계|비교", q))), float(bool(re.search(r"def |class |SELECT|\{|;", q))),
        float(bool(re.search(r"[A-Za-z]{4,}", q))), float(q.count("?") + q.count("？"))]


def features(kind: str, texts: list) -> np.ndarray:
    cols = []
    if "meta" in kind:
        cols.append(np.array([meta(t) for t in texts]))
    if "embed" in kind:
        cols.append(np.array([embed(t) for t in texts]))
    if "routellm" in kind:
        cols.append(np.array([routellm_probs(t) for t in texts]))
    return np.hstack(cols)


class ModelPredictor:
    """모델별 '충분할 확률'. fit(texts, {model_id: [0/1,...]}) 후 p_sufficient(text) → {model_id: p}."""

    def __init__(self, kind: str = "embed+routellm"):
        assert kind in KINDS, kind
        self.kind = kind
        self.clf, self.const, self.vec, self._memo = {}, {}, None, {}

    def _x(self, texts, fit=False):
        if self.kind == "ngram":
            if fit:
                self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3)).fit(texts)
            return self.vec.transform(texts)
        return features(self.kind, texts)

    def fit(self, texts: list, labels: dict, weights: list | None = None):
        """labels: {model_id: [1/0/None, ...]}. None 은 그 모델에 대한 라벨이 없는 질문(건너뜀).
        weights: 질문별 가중치 (예: 재요청 없음 = 약한 긍정 신호는 낮게)."""
        x = self._x(texts, fit=True)
        w_all = np.ones(len(texts)) if weights is None else np.array(weights, dtype=float)
        self.n_labels = {}
        for mid, ys in labels.items():
            keep = np.array([y is not None and y != "" for y in ys])
            if not keep.any():
                continue                    # 라벨이 하나도 없는 모델: 예측 안 함 (p_sufficient 에서 빠진다)
            y = np.array([int(v) for v, k in zip(ys, keep) if k])
            xm, w = x[np.where(keep)[0]], w_all[keep]
            self.n_labels[mid] = int(keep.sum())
            if len(set(y)) < 2:            # 전부 통과 또는 전부 실패: 회귀 불가, 상수로
                self.const[mid] = float(y[0])
                continue
            if self.kind == "ngram":
                self.clf[mid] = LogisticRegression(max_iter=1000, C=5.0).fit(xm, y, sample_weight=w)
            else:                          # 표본이 적으므로 강하게 규제한다
                c = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, C=0.05 if "embed" in self.kind
                                                     else 0.3 if "meta" in self.kind else 1.0))
                self.clf[mid] = c.fit(xm, y, logisticregression__sample_weight=w)
        self.n_train = len(texts)
        return self

    def p_sufficient(self, text: str) -> dict:
        if text not in self._memo:
            x = self._x([text])
            p = {mid: float(c.predict_proba(x)[0][list(c.classes_).index(1)]) for mid, c in self.clf.items()}
            p.update(self.const)
            p[config.BASELINE_ID] = 1.0
            self._memo[text] = p
        return self._memo[text]
