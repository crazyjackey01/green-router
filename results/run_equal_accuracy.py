"""시험: '정확도 동급 대체' 규칙. 가격 라우터가 고른 모델과 정확도가 같거나 더 높은 모델 중에서 전력이 가장 낮은 것을 고른다 (비용 상한 안에서).
실서비스 규칙은 바꾸지 않는다. 절반으로 표를 만들고 나머지 절반에서 평가한다 (50번 무작위 분할).
  python results/run_equal_accuracy.py
"""
import os, random, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import simulate_learning as S


class PlanFirst(S.FixedFirst):
    def __init__(self, ln, plan, fallback):
        self.ln, self.plan_, self.fb, self.ids = ln, plan, fallback, ln.ids
    def choose(self, kind, level=None, allow_explore=True):
        return self.plan_.get(kind, self.fb), False


def swap_plan(kl, price_plan, band, cap):
    out = {}
    for k, p in price_plan.items():
        c0, e0 = kl.expected_totals(k, p, 0)
        best, be = p, e0
        for m in kl.ids:
            c, e = kl.expected_totals(k, m, 0)
            if kl.acc(k, m) >= kl.acc(k, p) - band and c <= c0 * (1 + cap) and e < be:
                best, be = m, e
        out[k] = best
    return out


def go(ds, seeds=range(500, 550)):
    items = ds["items"]
    rules = [("price setting (level 0)", None), ("Auto (level 2), current rule", "auto"),
             ("equal accuracy, cost cap +20%", (0.0, 0.2)), ("equal accuracy, cost cap +100%", (0.0, 1.0)), ("equal accuracy, no cost cap", (0.0, 9e9)),
             ("within 1 pt, cost cap +20%", (0.01, 0.2)), ("within 2 pts, cost cap +20%", (0.02, 0.2))]
    acc = {r[0]: [] for r in rules}; diff = {r[0]: [] for r in rules}
    for s in seeds:
        rng = random.Random(s); idx = list(range(len(items))); rng.shuffle(idx)
        tr, te = [items[i] for i in idx[:len(idx) // 2]], [items[i] for i in idx[len(idx) // 2:]]
        kl = S.knowledge(ds, 0, items=tr); price = dict(kl.plan(0)[0]); fb = max(set(price.values()), key=list(price.values()).count)
        for name, r in rules:
            if r is None: plan, ln = price, kl
            elif r == "auto": ln = S.knowledge(ds, 2, items=tr); plan = dict(ln.plan(2)[0])
            else: plan, ln = swap_plan(kl, price, *r), kl
            t = S.summarize(S.play(ds, te, PlanFirst(ln, plan, fb), rng=random.Random(s), learn=False))
            acc[name].append([t["first"], t["final"], t["retries"], t["energy"], t["cost"]])
            w = sum(1 for it in te if plan.get(it["kind"], fb) != price.get(it["kind"], fb)) / len(te) * 100
            diff[name].append(w)
    base = np.mean(acc[rules[0][0]], 0)
    print(f"\n[{ds['name']}] {len(items)} questions, tables from half, evaluated on the other half, {len(list(seeds))} splits, per 100 questions with retries ({ds['unit']} energy)")
    print(f"{'rule':<34}{'first':>7}{'final':>7}{'retries':>8}{'Wh':>8}{'cost $':>10}{'energy':>8}{'cost':>7}{'acc':>7}{'differs on':>12}")
    for name, _ in rules:
        m = np.mean(acc[name], 0)
        print(f"{name:<34}{m[0]:>6.1f}%{m[1]:>6.1f}%{m[2]:>8.1f}{m[3]:>8.2f}{m[4]:>10.5f}{(m[3] / base[3] - 1) * 100:>+7.0f}%{(m[4] / base[4] - 1) * 100:>+6.0f}%{m[0] - base[0]:>+7.1f}{np.mean(diff[name]):>10.0f}%")


go(S.local_dataset(k=6, models=S.PRICED_LOCAL, name="local_priced"))
go(S.api_dataset())
