"""실측 전력으로 '가격 라우터 vs 에코 라우터'를 비교한다. 가격표와 전력이 엇갈리는 로컬 모델 조합 (호스팅 공개 가격 × 이 노트북 실측 전력).

  python results/run_measured_price.py

1) 모델별: 정답률, 답 하나의 실측 전력, 답 하나의 가격(공개 가격표 × 실제 토큰 수), 가격 순위 vs 전력 순위
2) 모든 답을 아는 경우의 고정 계획: 가격 설정(0단계) vs 자동(2단계) vs 4단계 — 재요청 포함 실제 전력·비용·정확도
3) 학습 라우터 재생: 웜 스타트에서 0단계 vs 자동, 콜드 스타트 1,000건
"""
import csv, json, os, random, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import simulate_learning as S
from energy import footprint

ds = S.local_dataset(k=6, models=S.PRICED_LOCAL, name="local_priced")
items, ids = ds["items"], [m["id"] for m in ds["models"]]
n = len(items)
print(f"질문 {n}개 (영어 벤치마크, 정답 키), 모델 {ids}, 기준 모델 {ds['reference']}\n")

# ---- 1) 모델별
rows = []
for m in ids:
    acc = sum(it["m"][m][0] for it in items) / n * 100
    cost = sum(it["m"][m][1] for it in items) / n
    wh = sum(it["m"][m][2] for it in items) / n
    rows.append([m, round(acc, 1), round(wh * 1000, 2), round(cost * 1e6, 2), S.LOCAL_PRICE[m][1]])
by_price = [r[0] for r in sorted(rows, key=lambda r: r[3])]
by_energy = [r[0] for r in sorted(rows, key=lambda r: r[2])]
print(f"{'model':<14}{'correct':>9}{'measured mWh/answer':>21}{'price per 1M answers $':>24}{'list $/1M out':>15}{'price rank':>12}{'energy rank':>13}")
for r in rows:
    print(f"{r[0]:<14}{r[1]:>8.1f}%{r[2]:>21.2f}{r[3]:>24.2f}{r[4]:>15.2f}{by_price.index(r[0]) + 1:>12}{by_energy.index(r[0]) + 1:>13}")
    r += [by_price.index(r[0]) + 1, by_energy.index(r[0]) + 1]
print("cheapest → dearest:", " < ".join(by_price)); print("lowest → highest measured energy:", " < ".join(by_energy))

# ---- 2) 모든 답을 아는 경우의 고정 계획 (재요청까지 재생)
print(f"\n{'fixed plan (knows every answer)':<34}{'first':>7}{'final':>7}{'retries':>9}{'Wh/100':>8}{'$ per 100':>11}   plan")
plans = []
for name, level, first in (("reference model first", 0, ds["reference"]), ("price setting (level 0)", 0, None), ("level 1", 1, None),
                           ("Auto (level 2)", 2, None), ("level 3", 3, None), ("level 4", 4, None)):
    kl = S.knowledge(ds, level)
    rr = S.play(ds, items, S.FixedFirst(kl, first) if first else kl, rng=random.Random(0), learn=False)
    t = S.summarize(rr)
    plan = kl.plan()[0] if not first else {}
    used = {}
    for x in rr:
        used[x[6]] = used.get(x[6], 0) + 1
    print(f"{name:<34}{t['first']:>6.1f}%{t['final']:>6.1f}%{t['retries']:>9.1f}{t['energy']:>8.2f}{t['cost']:>11.5f}   starts: " + ", ".join(f"{k} {v * 100 // n}%" for k, v in sorted(used.items(), key=lambda kv: -kv[1])))
    plans.append([name, round(t["first"], 1), round(t["final"], 1), round(t["retries"], 1), round(t["energy"], 3), round(t["cost"], 6), json.dumps(used)])
p0 = next(p for p in plans if p[0].startswith("price"))
for p in plans:
    if p[0].startswith(("Auto", "level")):
        print(f"  {p[0]} vs price setting: measured energy {(p[4] / p0[4] - 1) * 100:+.0f}%, cost {(p[5] / p0[5] - 1) * 100:+.0f}%, first-answer accuracy {p[1] - p0[1]:+.1f} pts")

# ---- 3) 학습 라우터 재생
seeds = list(range(400, 450))
out = {}
print()
for level in (0, 2):
    out[f"warm_level{level}"] = S.run(ds, seeds, "warm", level=level)
a, b = out["warm_level0"]["total"], out["warm_level2"]["total"]
ref = out["warm_level2"]["base"]["always_ref"]["total"]
print("learning router, started from half the questions, run on the other half (50 random orders, per 100 questions, retries included):")
for nm, t in (("reference model first", ref), ("learning router, level 0 (price)", a), ("learning router, Auto", b)):
    print(f"  {nm:<34} first {t['first']:5.1f}%  final {t['final']:5.1f}%  retries {t['retries']:5.1f}  measured {t['energy']:6.2f} Wh  cost ${t['cost']:.5f}")
print(f"  Auto vs level 0: measured energy {(b['energy'] / a['energy'] - 1) * 100:+.0f}%, cost {(b['cost'] / a['cost'] - 1) * 100:+.0f}%, first-answer accuracy {b['first'] - a['first']:+.1f} pts")
print(f"  Auto vs reference first: measured energy {(b['energy'] / ref['energy'] - 1) * 100:+.0f}%, cost {(b['cost'] / ref['cost'] - 1) * 100:+.0f}%")
res = S.run(ds, seeds[:20], "cold", bins=10, length=1000)
out["cold_long"] = res
S.show("[local_priced] cold start, 1,000 interactions (resampled), Auto", res)
g0, g1, pct = S.gap_closed(res)
print(f"  accuracy gap to best fixed plan: first tenth {g0:.1f} → last tenth {g1:.1f} pts | energy {res['curve'][0]['energy']:.1f} → {res['curve'][-1]['energy']:.1f} Wh per 100")

def w(name, header, data):
    with open(os.path.join(HERE, name), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(header); cw.writerows(data)
w("measured_price_models.csv", ["model", "correct_pct", "measured_mwh_per_answer", "usd_per_1m_answers", "list_usd_per_1m_output_tokens", "price_rank", "energy_rank"], rows)
w("measured_price_plans.csv", ["plan", "first_correct_pct", "final_correct_pct", "retries_per_100", "measured_wh_per_100", "cost_usd_per_100", "start_model_counts"], plans)
json.dump(out, open(os.path.join(HERE, "measured_price_learning.json"), "w"), ensure_ascii=False, indent=1)
print("\n저장: results/measured_price_models.csv, measured_price_plans.csv, measured_price_learning.json")
