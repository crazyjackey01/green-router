"""라우팅 핵심: 품질 예측 → 환경 비용 계산 → 기준을 넘는 모델 중 환경 비용 최소 선택."""
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import config
from energy import footprint, wh_for


def detect_task(text: str) -> str:
    """키워드 규칙으로 질문 유형을 정한다 (MVP용, 나중에 분류기로 교체)."""
    low = text.lower()
    for task, spec in config.TASKS.items():
        if any(k in low for k in spec["keywords"]):
            return task
    return "general"


class QualityPredictor:
    """질문이 필요로 하는 최소 등급(min_tier)을 예측한다.

    P(등급 t 모델로 충분) = P(min_tier <= t). 대형은 기준이라 항상 1.
    문자 n-gram TF-IDF + 로지스틱 회귀. 데이터가 늘면 임베딩 기반으로 교체한다.
    """

    def __init__(self, seed_path: str = config.SEED_PATH):
        texts, tiers = [], []
        with open(seed_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                texts.append(row["question"])
                tiers.append(int(row["min_tier"]))
        self.n_train = len(texts)
        self.pipe = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3)),
            LogisticRegression(max_iter=1000, C=5.0),
        )
        self.pipe.fit(texts, tiers)
        self.classes = list(self.pipe.classes_)

    def p_sufficient(self, text: str) -> dict:
        proba = dict(zip(self.classes, self.pipe.predict_proba([text])[0]))
        p1 = proba.get(1, 0.0)
        p2 = p1 + proba.get(2, 0.0)
        return {1: float(p1), 2: float(p2), 3: 1.0}


def env_score(fp: dict) -> float:
    return fp["carbon_g"] + config.WATER_WEIGHT * fp["water_ml"]


def decide(text: str, predictor: QualityPredictor, threshold: float | None = None) -> dict:
    """라우팅 결정을 돌려준다. 실제 모델 호출은 하지 않는다."""
    threshold = config.QUALITY_THRESHOLD if threshold is None else threshold
    task = detect_task(text)
    spec = config.TASKS[task]
    p = predictor.p_sufficient(text)

    candidates = []
    for m in config.MODELS:
        pm = p[m["id"]] if m["id"] in p else p[m["tier"]]   # 모델별 예측기 우선, 없으면 등급별(옛 방식)
        fp = footprint(wh_for(m, spec["max_tokens"]))
        candidates.append({
            "id": m["id"], "label": m["label"], "tier": m["tier"],
            "p_sufficient": round(pm, 3),
            "est_wh": round(fp["server_wh"], 4),
            "est_carbon_g": round(fp["carbon_g"], 4),
            "est_water_ml": round(fp["water_ml"], 4),
            "env_score": env_score(fp),
            "price_rel": m["price_rel"],
            "passes": bool(pm >= threshold),
        })

    passing = [c for c in candidates if c["passes"]]
    chosen = min(passing, key=lambda c: c["env_score"])
    cheapest = min(passing, key=lambda c: c["price_rel"])

    base_model = next(m for m in config.MODELS if m["id"] == config.BASELINE_ID)
    baseline_wh = wh_for(base_model, spec["baseline_tokens"])

    return {
        "task": task, "task_label": spec["label"],
        "max_tokens": spec["max_tokens"], "threshold": threshold,
        "chosen": chosen["id"], "chosen_label": chosen["label"],
        "price_router_would_choose": cheapest["id"],
        "baseline_wh_est": round(baseline_wh, 4),
        "candidates": candidates,
    }
