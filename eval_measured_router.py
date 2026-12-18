"""실측 데이터로 '품질 × 전력' 라우터를 학습·평가한다. (measure_answers.py 가 끝난 뒤에 실행할 것 — CPU 를 쓴다)

  python eval_measured_router.py

1) 모델별 "이 질문을 맞힐까" 예측: 입력 종류별 검증 AUC, 학습 곡선
2) 한 번만 답하는 라우터: 예측 정답 확률이 기준 이상인 모델 중 실측 평균 전력이 가장 낮은 모델
3) 사다리에서 시작 단계를 예측기로 정하기 (재요청 줄이기)
모든 전력은 이 노트북 실측값. 기준선은 가장 큰 모델을 모든 질문에 쓰는 경우.
"""
import csv
import json
import os
import random
import re
import statistics as st
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

import predictors as P

DIR = os.path.join(os.path.dirname(__file__), "data", "measured")
rows = [json.loads(l) for l in open(os.path.join(DIR, "answers.jsonl"), encoding="utf-8")]
qs = {q["id"]: q for q in json.load(open(os.path.join(DIR, "questions_en.json"), encoding="utf-8"))}
models = list(dict.fromkeys(r["model"] for r in rows))
by = {m: {r["id"]: r for r in rows if r["model"] == m} for m in models}
ids = [i for i in qs if all(i in by[m] for m in models)]
n = len(ids)
wh = lambda m, i: by[m][i]["gpu_wh"] + by[m][i]["cpu_wh"]
ok = lambda m, i: int(by[m][i]["correct"])
order = sorted(models, key=lambda m: sum(wh(m, i) for i in ids))
TOP = order[-1]
others = order[:-1]
Q = [qs[i]["prompt"] for i in ids]
base_wh = sum(wh(TOP, i) for i in ids)
print(f"질문 {n}개 · 모델(실측 전력 오름차순) {order} · 기준선 {TOP}")
print("정답률:", {m: f"{sum(ok(m, i) for i in ids) / n * 100:.0f}%" for m in order},
      "| mWh/답:", {m: round(sum(wh(m, i) for i in ids) / n * 1000, 1) for m in order})


def meta_en(q):
    body = q.split("\n\nExplain your reasoning")[0].split("\n\nShow your working")[0]
    words = re.findall(r"[A-Za-z']+", body)
    nums = re.findall(r"\d[\d,\.]*", body)
    return [np.log1p(len(body)), float("\nA. " in q), len(words) / 50, len(nums) / 5, sum(c.isdigit() for c in body) / max(len(body), 1),
            (sum(len(w) for w in words) / max(len(words), 1)) / 5, float(bool(re.search(r"\$|%|percent", body))),
            float(bool(re.search(r"how many|how much|total|each|per |altogether|left", body, re.I))),
            float(bool(re.search(r"which of the following|EXCEPT|NOT ", body))), body.count("?"),
            len(set(w.lower() for w in words)) / max(len(words), 1)]


def hidden(texts):
    cache = os.path.join(P.CACHE, "routellm_hidden_en.json")
    d = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [t for t in texts if P._Cache.key(t) not in d]
    if todo:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(P.ROUTELLM_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(P.ROUTELLM_DIR).eval()
        with torch.no_grad():
            for t in todo:
                h = model.roberta(**tok(t, return_tensors="pt", truncation=True, max_length=512)).last_hidden_state[0]
                d[P._Cache.key(t)] = [round(float(x), 5) for x in h[0]]
        json.dump(d, open(cache, "w"))
    return np.array([d[P._Cache.key(t)] for t in texts])


class Blocks(BaseEstimator, ClassifierMixin):
    """앞 nm 개 특징은 그대로, 뒤의 고차원 블록은 PCA(k) 로 줄여 로지스틱 회귀."""

    def __init__(self, nm, k=16, C=0.3):
        self.nm, self.k, self.C = nm, k, C

    def _z(self, X, fit=False):
        A, B = X[:, :self.nm], X[:, self.nm:]
        if fit:
            self.s1 = StandardScaler().fit(B)
            self.p = PCA(min(self.k, B.shape[0] - 1), random_state=0).fit(self.s1.transform(B))
        return np.hstack([A, self.p.transform(self.s1.transform(B))])

    def fit(self, X, y):
        Z = self._z(X, True)
        self.s2 = StandardScaler().fit(Z)
        self.m = LogisticRegression(C=self.C, max_iter=5000).fit(self.s2.transform(Z), y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.s2.transform(self._z(X)))


Mt = np.array([meta_en(q) for q in Q])
R3 = np.array([P.routellm_probs(q) for q in Q])
E = normalize(np.array([P.embed(q) for q in Q]))
H = hidden(Q)
sc = lambda C: (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)))
SETS = {
    "simple features": (Mt, sc(0.3)),
    "RouteLLM 3 outputs": (R3, sc(1.0)),
    "simple + RouteLLM outputs": (np.hstack([Mt, R3]), sc(0.3)),
    "RouteLLM internal layer": (H, sc(0.001)),
    "bge-m3 embedding": (E, lambda: LogisticRegression(C=1, max_iter=5000)),
    "simple + embedding (PCA16)": (np.hstack([Mt, E]), lambda: Blocks(Mt.shape[1])),
    "simple + RouteLLM layer (PCA16)": (np.hstack([Mt, H]), lambda: Blocks(Mt.shape[1])),
}
Y = {m: np.array([ok(m, i) for i in ids]) for m in models}

print(f"\n1) 검증 AUC (0.5 = 찍기), 5겹 × 4회. 열 = '이 모델이 맞힐까'")
print(f"{'inputs':<34}" + "".join(f"{m:>17}" for m in models) + f"{'mean':>8}")
auc = {}
for name, (X, mk) in SETS.items():
    vals = []
    for m in models:
        a = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0).split(X, Y[m]):
            a.append(roc_auc_score(Y[m][te], mk().fit(X[tr], Y[m][tr]).predict_proba(X[te])[:, 1]))
        vals.append(np.mean(a))
    auc[name] = vals
    print(f"{name:<34}" + "".join(f"{v:>17.3f}" for v in vals) + f"{np.mean(vals):>8.3f}")
best = max(auc, key=lambda k: np.mean(auc[k]))
print("가장 좋은 입력:", best)

print(f"\n   학습 곡선 ({best}; 모델별 AUC 평균, 20% 검증, 30회)")
Xb, mkb = SETS[best]
sizes = [s for s in (25, 50, 100, 150, 200) if s <= int(n * 0.8)]
for size in sizes:
    vals = []
    for m in models:
        a = []
        for k, (tr, te) in enumerate(StratifiedShuffleSplit(n_splits=30, test_size=0.2, random_state=1).split(Xb, Y[m])):
            sub = np.random.default_rng(k).choice(tr, size=min(size, len(tr)), replace=False)
            if len(set(Y[m][sub])) < 2:
                continue
            try:
                a.append(roc_auc_score(Y[m][te], mkb().fit(Xb[sub], Y[m][sub]).predict_proba(Xb[te])[:, 1]))
            except Exception:
                pass
        vals.append(np.mean(a))
    print(f"   {size:>4}개: " + "  ".join(f"{m} {v:.3f}" for m, v in zip(models, vals)) + f"  | 평균 {np.mean(vals):.3f}")

# ---------------------------------------------------------------- 2) 한 번만 답하는 라우터
def run_router(X, mk, target_ratio):
    accs, savs, shares = [], [], []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=6, random_state=0).split(ids):
        clf = {m: mk().fit(X[tr], Y[m][tr]) for m in others if len(set(Y[m][tr])) > 1}
        mean_wh = {m: np.mean([wh(m, ids[j]) for j in tr]) for m in models}
        def probs(idx):
            return {m: c.predict_proba(X[idx])[:, 1] for m, c in clf.items()}
        def choose(pr, k, t):
            cand = [m for m in others if m in pr and pr[m][k] >= t] + [TOP]
            return min(cand, key=lambda m: mean_wh[m])
        ptr, pte = probs(tr), probs(te)
        target = Y[TOP][tr].mean() * target_ratio
        best_t = 1.01
        for t in [x / 100 for x in range(30, 100, 2)]:      # 품질 목표를 지키는 가장 느슨한 기준 (학습 쪽에서만 고른다)
            if np.mean([ok(choose(ptr, k, t), ids[j]) for k, j in enumerate(tr)]) >= target:
                best_t = t
                break
        ch = [choose(pte, k, best_t) for k in range(len(te))]
        accs.append(np.mean([ok(m, ids[j]) for m, j in zip(ch, te)]) * 100)
        savs.append((1 - sum(wh(m, ids[j]) for m, j in zip(ch, te)) / sum(wh(TOP, ids[j]) for j in te)) * 100)
        shares.append({m: ch.count(m) / len(ch) for m in models})
    share = {m: np.mean([s[m] for s in shares]) for m in models}
    ra, rs = [], []
    for seed in range(300):
        rng = random.Random(seed)
        ch = rng.choices(list(share), weights=list(share.values()), k=n)
        ra.append(np.mean([ok(m, i) for m, i in zip(ch, ids)]) * 100)
        rs.append((1 - sum(wh(m, i) for m, i in zip(ch, ids)) / base_wh) * 100)
    return accs, savs, share, np.mean(ra), np.mean(rs)


print(f"\n2) 한 번만 답하는 품질×전력 라우터 (5겹 × 6회, 기준은 학습 쪽에서 선택). 기준선 정답률 {Y[TOP].mean() * 100:.0f}%")
print(f"{'inputs / quality target':<46}{'correct':>16}{'saved':>16}{'random: correct':>17}{'saved':>8}   share")
out = []
for name in dict.fromkeys([best, "simple features", "RouteLLM 3 outputs"]):
    for ratio in (1.0, 0.95):
        a, s, share, ra, rs = run_router(*SETS[name], ratio)
        print(f"{name + f' / {ratio:.0%} of top':<46}{np.mean(a):>7.1f}% [{min(a):.0f}~{max(a):.0f}]{np.mean(s):>7.1f}% [{min(s):.0f}~{max(s):.0f}]"
              f"{ra:>16.1f}%{rs:>7.1f}%   " + " ".join(f"{m.split(':')[0][:6]}{m.split(':')[1][:3]} {v * 100:.0f}%" for m, v in share.items()))
        out.append([name, ratio, round(np.mean(a), 1), round(np.mean(s), 1), round(ra, 1), round(rs, 1)] + [round(share[m] * 100, 1) for m in models])
print("   참고(실측):", "; ".join(f"always {m}: {Y[m].mean() * 100:.0f}% correct, {(1 - sum(wh(m, i) for i in ids) / base_wh) * 100:.0f}% saved" for m in order))

# ---------------------------------------------------------------- 3) 사다리 시작 단계를 예측기로
print(f"\n3) 사다리(틀리면 재요청) — 시작 단계: 항상 맨 아래 vs 예측기가 정함 (교차검증 예측)")
Xb, mkb = SETS[best]
oof = {m: np.zeros(n) for m in others}
for tr, te in RepeatedKFold(n_splits=5, n_repeats=1, random_state=0).split(ids):
    for m in others:
        if len(set(Y[m][tr])) > 1:
            oof[m][te] = mkb().fit(Xb[tr], Y[m][tr]).predict_proba(Xb[te])[:, 1]
def ladder_run(lad, skip_t=None):
    tot = c = rt = 0
    for k, i in enumerate(ids):
        s = 0
        if skip_t is not None:
            while s < len(lad) - 1 and oof[lad[s]][k] < skip_t:
                s += 1
        for m in lad[s:]:
            tot += wh(m, i)
            if ok(m, i) or m == lad[-1]:
                c += ok(m, i)
                break
            rt += 1
    return c / n * 100, (1 - tot / base_wh) * 100, rt / n * 100
print(f"{'ladder / start rule':<64}{'correct':>9}{'saved':>8}{'retries/100':>13}")
for lad in (order, order[1:]):
    c, s, r = ladder_run(lad); print(f"{' → '.join(lad) + ' / always bottom':<64}{c:>8.1f}%{s:>7.1f}%{r:>13.1f}")
    out.append(["ladder " + " → ".join(lad), "always bottom", round(c, 1), round(s, 1), "", "", round(r, 1)])
    for t in (0.4, 0.5, 0.6, 0.7):
        c, s, r = ladder_run(lad, t); print(f"{' → '.join(lad) + f' / skip if P<{t}':<64}{c:>8.1f}%{s:>7.1f}%{r:>13.1f}")
        out.append(["ladder " + " → ".join(lad), f"skip if P<{t}", round(c, 1), round(s, 1), "", "", round(r, 1)])

with open(os.path.join(os.path.dirname(__file__), "results", "measured_router.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["what", "setting", "correct_pct", "saved_pct", "random_correct_pct", "random_saved_pct_or_retries"] + [f"share_{m}_pct" for m in models])
    w.writerows(out)
    w.writerow([])
    w.writerow(["AUC by inputs"] + models)
    for k, v in auc.items():
        w.writerow([k] + [round(x, 3) for x in v])
print("\n저장: results/measured_router.csv")
