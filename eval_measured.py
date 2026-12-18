"""실측 실험 분석: data/measured/answers.jsonl → 모델별 표, 전략 비교, '토큰×상수'와 실측의 차이.

  python eval_measured.py [기준선 모델, 기본 gemma3:12b]

전력은 이 노트북에서 답 하나하나를 실측한 값(GPU + CPU 패키지, 유휴 차감). 품질은 정답 키와의 일치.
한계: 노트북(한 번에 한 요청), RAM·화면·어댑터 손실 제외, 벤치마크 질문, 표본이 작다.
"""
import csv
import json
import os
import random
import statistics as st
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from energy import footprint

DIR = os.path.join(os.path.dirname(__file__), "data", "measured")
OUT = os.path.join(os.path.dirname(__file__), "results")
BASE = sys.argv[1] if len(sys.argv) > 1 else "gemma3:12b"

rows = [json.loads(l) for l in open(os.path.join(DIR, "answers.jsonl"), encoding="utf-8")]
qs = {q["id"]: q for q in json.load(open(os.path.join(DIR, "questions_en.json"), encoding="utf-8"))}
models = list(dict.fromkeys(r["model"] for r in rows))
by = {m: {r["id"]: r for r in rows if r["model"] == m} for m in models}
ids = [i for i in qs if all(i in by[m] for m in models)]      # 모든 모델이 답한 질문만
wh = lambda m, i: by[m][i]["gpu_wh"] + by[m][i]["cpu_wh"]
ok = lambda m, i: int(by[m][i]["correct"])
n = len(ids)
base_wh = sum(wh(BASE, i) for i in ids)
print(f"모델 {models} · 공통 질문 {n}개 · 기준선 {BASE}\n")

# ---------------------------------------------------------------- 1) 모델별
print(f"{'model':<17}{'correct':>8}{'mmlu':>7}{'gsm8k':>7}{'in tok':>8}{'out tok':>9}{'sec':>7}{'tok/s':>7}{'mWh/answer':>12}{'GPU':>7}{'CPU':>7}{'Wh/1k out':>11}")
mrows = []
for m in models:
    R = [by[m][i] for i in ids]
    acc = lambda src=None: (lambda x: sum(r["correct"] for r in x) / len(x) * 100 if x else float("nan"))([r for r in R if src in (None, r["source"])])
    it, ot, sec = (st.mean(r[k] for r in R) for k in ("in_tokens", "out_tokens", "seconds"))
    g, c = st.mean(r["gpu_wh"] for r in R) * 1000, st.mean(r["cpu_wh"] for r in R) * 1000
    per1k = sum(r["gpu_wh"] + r["cpu_wh"] for r in R) / sum(r["out_tokens"] for r in R) * 1000
    print(f"{m:<17}{acc():>7.0f}%{acc('mmlu'):>6.0f}%{acc('gsm8k'):>6.0f}%{it:>8.0f}{ot:>9.0f}{sec:>7.1f}{ot / sec:>7.0f}{g + c:>12.2f}{g:>7.2f}{c:>7.2f}{per1k:>11.3f}")
    mrows.append([m, n, round(acc(), 1), round(acc("mmlu"), 1), round(acc("gsm8k"), 1), round(it), round(ot), round(sec, 2), round(ot / sec, 1),
                  round(g + c, 3), round(g, 3), round(c, 3), round(per1k, 4), sum(r["truncated"] for r in R)])
order = sorted(models, key=lambda m: sum(wh(m, i) for i in ids))      # 실측 전력 오름차순
print("\n실측 전력 오름차순:", " < ".join(order))

# ---------------------------------------------------------------- 2) 전략
def strat(name, pick):
    """pick(i) → [시도한 모델들] (마지막이 최종 답)."""
    tot = c = rt = 0
    for i in ids:
        ms = pick(i)
        tot += sum(wh(m, i) for m in ms); c += ok(ms[-1], i); rt += len(ms) - 1
    return [name, round(c / n * 100, 1), round(tot / n * 1000, 3), round((1 - tot / base_wh) * 100, 1), round(rt / n * 100, 1)]

def ladder(lad):
    def pick(i):
        out = []
        for m in lad:
            out.append(m)
            if ok(m, i):
                break
        return out
    return pick

def oracle(i):
    good = [m for m in models if ok(m, i)]
    return [min(good, key=lambda m: wh(m, i))] if good else [order[0]]

S = [strat(f"always {m}", lambda i, m=m: [m]) for m in models]
S.append(strat("ladder: " + " → ".join(order), ladder(order)))
for k in range(1, len(order) - 1):
    if True:
        S.append(strat("ladder: " + " → ".join(order[k:]), ladder(order[k:])))
if len(order) >= 3:
    S.append(strat(f"ladder: {order[0]} → {order[-1]}", ladder([order[0], order[-1]])))
S.append(strat("perfect choice (upper bound)", oracle))

# ---------------------------------------------------------------- 3) 품질×전력 라우터 (한 번만 답함, 교차검증)
router_note = ""
try:
    import predictors as P
    from sklearn.model_selection import RepeatedKFold
    Q = [qs[i]["prompt"] for i in ids]
    others = [m for m in order if m != order[-1]]
    top = order[-1]
    res = {}
    for kind in ("meta+routellm", "embed"):
        accs, savs, share = [], [], {m: [] for m in models}
        for tr, te in RepeatedKFold(n_splits=5, n_repeats=4, random_state=0).split(ids):
            pred = P.ModelPredictor(kind).fit([Q[j] for j in tr], {m: [ok(m, ids[j]) for j in tr] for m in others})
            mean_wh = {m: st.mean(wh(m, ids[j]) for j in tr) for m in models}
            def choose(j, t):
                p = pred.p_sufficient(Q[j])
                cand = [m for m in others if p.get(m, 0) >= t] + [top]
                return min(cand, key=lambda m: mean_wh[m])
            target = sum(ok(top, ids[j]) for j in tr) / len(tr) * 0.95       # 학습 쪽에서 최상위 모델 정답률의 95%
            best_t = 1.01
            for t in [x / 100 for x in range(30, 100, 5)]:                    # 낮은 기준부터: 품질 목표를 지키는 가장 느슨한 값
                if sum(ok(choose(j, t), ids[j]) for j in tr) / len(tr) >= target:
                    best_t = t
                    break
            ch = [choose(j, best_t) for j in te]
            accs.append(sum(ok(m, ids[j]) for m, j in zip(ch, te)) / len(te) * 100)
            savs.append((1 - sum(wh(m, ids[j]) for m, j in zip(ch, te)) / sum(wh(BASE, ids[j]) for j in te)) * 100)
            for m in models:
                share[m].append(ch.count(m) / len(ch) * 100)
        res[kind] = (accs, savs, share)
        S.append([f"quality × energy router, one answer ({kind})", round(st.mean(accs), 1), "", round(st.mean(savs), 1), 0])
        router_note += (f"\n  router {kind}: correct {st.mean(accs):.1f}% [{min(accs):.0f}~{max(accs):.0f}], saved {st.mean(savs):.1f}% "
                        f"[{min(savs):.0f}~{max(savs):.0f}], share " + ", ".join(f"{m} {st.mean(v):.0f}%" for m, v in share.items()))
    # 같은 비율로 무작위 배정 (비교용)
    sh = {m: st.mean(v) / 100 for m, v in res["meta+routellm"][2].items()}
    ra, rs = [], []
    for seed in range(200):
        rng = random.Random(seed)
        ch = rng.choices(list(sh), weights=list(sh.values()), k=n)
        ra.append(sum(ok(m, i) for m, i in zip(ch, ids)) / n * 100); rs.append((1 - sum(wh(m, i) for m, i in zip(ch, ids)) / base_wh) * 100)
    S.append(["random choice with the router's model shares", round(st.mean(ra), 1), "", round(st.mean(rs), 1), 0])
except Exception as e:      # 예측기를 못 쓰는 환경이어도 나머지 표는 나온다
    router_note = f"\n  (router 평가 생략: {type(e).__name__}: {e})"

print(f"\n{'strategy':<58}{'correct':>8}{'mWh/q':>9}{'saved':>8}{'retries/100':>13}")
for s in S:
    print(f"{s[0]:<58}{s[1]:>7}%{str(s[2]):>9}{s[3]:>7}%{s[4]:>13}")
print(router_note)
b = footprint(base_wh / n * 100); bl = S[len(models)]
print(f"\n100문항당 기준선({BASE}): {base_wh / n * 100:.2f} Wh, CO2 {b['carbon_g']:.2f} g, 물 {b['water_ml']:.2f} mL  (실측 전력 × energy.py 계수)")

# ---------------------------------------------------------------- 4) '토큰 × 상수'가 실측을 얼마나 설명하나
print(f"\n{'model':<17}{'R² out-tokens only':>20}{'R² in+out tokens':>18}{'median err of tokens×constant':>31}{'worst':>8}")
erows = []
for m in models:
    R = [by[m][i] for i in ids]
    y = np.array([r["gpu_wh"] + r["cpu_wh"] for r in R]); o = np.array([r["out_tokens"] for r in R], float); it = np.array([r["in_tokens"] for r in R], float)
    k = y.sum() / o.sum(); pred = k * o                                    # 토큰당 상수 하나 (지금 제품이 쓰는 방식)
    r2a = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    A = np.c_[np.ones(len(y)), it, o]; coef, *_ = np.linalg.lstsq(A, y, rcond=None); r2b = 1 - ((y - A @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    err = np.abs(pred - y) / np.maximum(y, 1e-9) * 100
    print(f"{m:<17}{r2a:>20.2f}{r2b:>18.2f}{np.median(err):>30.0f}%{err.max():>7.0f}%")
    erows.append([m, round(k * 1000, 4), round(r2a, 3), round(r2b, 3), round(float(np.median(err)), 1), round(float(coef[0]) * 1000, 3),
                  round(float(coef[1]) * 1e6, 3), round(float(coef[2]) * 1e6, 3)])

os.makedirs(OUT, exist_ok=True)
def w(name, header, data):
    with open(os.path.join(OUT, name), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(header); cw.writerows(data)
w("measured_models.csv", ["model", "questions", "correct_pct", "correct_mmlu_pct", "correct_gsm8k_pct", "mean_in_tokens", "mean_out_tokens", "mean_seconds",
                          "tokens_per_second", "measured_mwh_per_answer", "gpu_mwh", "cpu_mwh", "measured_wh_per_1k_out_tokens", "truncated_answers"], mrows)
w("measured_strategies.csv", ["strategy", "correct_pct", "measured_mwh_per_question", "saved_pct_vs_" + BASE, "retries_per_100"], S)
w("measured_energy_model.csv", ["model", "wh_per_1k_out_tokens_constant", "r2_out_tokens_only", "r2_in_plus_out_tokens", "median_abs_err_pct_of_constant",
                                "fit_fixed_mwh", "fit_uwh_per_in_token", "fit_uwh_per_out_token"], erows)
print("\n저장: results/measured_models.csv, measured_strategies.csv, measured_energy_model.csv")
