"""학습하는 라우터를 기존 데이터로 '재생'해 본다: 질문이 하나씩 들어오고, 라우터는 자기가 고른 모델에 대한
반응만 본다 (심판 판정 또는 정답 키가 사용자 반응을 대신한다). 비용은 0.

  python simulate_learning.py [tune|final]

두 데이터:
  api    한국어 249문항 · API 모델 6개 · 전력은 추정(EcoLogits) · 품질은 AI 심판
  local  영어 250문항 · 로컬 모델 4개 · 전력은 이 노트북 실측 · 품질은 정답 키
시나리오: 콜드 스타트, 웜 스타트, 부주의한 사용자, 중간에 새 모델 추가, 에코 단계 0(가격) vs 자동.
"""
import csv
import json
import os
import random
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import config
from energy import footprint, wh_for
from learner import LEVELS, Learner

HERE = os.path.dirname(os.path.abspath(__file__))
AUTO = 2


# ---------------------------------------------------------------- 데이터
def _checker_preds():
    """답 점검기(질문+답 → 충분?)의 교차검증 예측. 재생 실험에서 '침묵'을 해석하는 데 쓴다 (없으면 빈 사전)."""
    try:
        keys = json.load(open(os.path.join(HERE, "data", "cache", "checker_oof_keys.json"), encoding="utf-8"))
        pr = np.load(os.path.join(HERE, "data", "cache", "checker_oof_preds.npz"))["poolid"]
        return {(q, m): float(p) for q, m, p in zip(keys["Q"], keys["Mdl"], pr)}
    except Exception:
        return {}


CHK = _checker_preds()
USE_CHECKER = False


def api_dataset(kind_mode="keyword", k=8):
    from router import detect_task
    pool = ["mid_api", "gptoss120", "flashlite", "luna", "large", "terra"]
    M = {m["id"]: m for m in config.MODELS}
    rows = [r for f in ("data/labeled_v2.csv", "data/extra/labeled_public.csv")
            for r in csv.DictReader(open(os.path.join(HERE, f), encoding="utf-8"))]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "data", "cache", "routellm_bert"))
    kinds = [detect_task(r["question"]) for r in rows]
    if kind_mode == "cluster":
        kinds = cluster_kinds([r["question"] for r in rows], k)
    items = []
    for r, kind in zip(rows, kinds):
        n_in = len(tok(r["question"])["input_ids"]) + 30          # 입력 토큰 추정 (+지시문)
        d = {}
        for mid in pool:
            out = int(r[f"{mid}_tokens"])
            d[mid] = (int(r[f"{mid}_ok"]), (n_in * M[mid]["price_in"] + out * M[mid]["price_rel"]) / 1e6, wh_for(M[mid], out))
        items.append({"id": r["question"], "kind": kind, "m": d, "chk": {mid: CHK.get((r["question"], mid)) for mid in pool}})
    models = [{"id": i, "price_in": M[i]["price_in"], "price_out": M[i]["price_rel"], "wh_per_1k_out": M[i]["wh_per_1k_out"]} for i in pool]
    return {"name": "api", "items": items, "models": models, "reference": "large", "unit": "estimated"}


LOCAL_PRICE = {"gemma3:1b": (0.01, 0.04), "exaone3.5:2.4b": (0.05, 0.10), "llama3.1:8b": (0.05, 0.08), "gemma3:12b": (0.05, 0.15),
               "llama3.2:3b": (0.05, 0.33), "gemma3:4b": (0.05, 0.10), "mistral-nemo": (0.03, 0.03)}
# 호스팅 공개 가격 (OpenRouter, 2026-12-03 조회, USD/100만 토큰, 입력·출력).
# 실제 가격이 있는 모델: Llama 3.2 3B, Gemma 3 4B, Llama 3.1 8B, Mistral Nemo(12B), Gemma 3 12B.
# Gemma 3 1B 는 solar-mini, EXAONE 2.4B 는 Gemma 3 4B 가격을 대용으로 썼다 (호스팅 가격이 없음).
PRICED_LOCAL = ["llama3.2:3b", "gemma3:4b", "llama3.1:8b", "mistral-nemo", "gemma3:12b"]   # 가격과 전력이 엇갈리는 조합


def local_dataset(k=6, models=None, name="local"):
    """models: 쓸 모델 목록 (없으면 처음 측정한 네 모델). name 은 결과 표시용."""
    rows = [json.loads(l) for l in open(os.path.join(HERE, "data", "measured", "answers.jsonl"), encoding="utf-8")]
    qs = {q["id"]: q for q in json.load(open(os.path.join(HERE, "data", "measured", "questions_en.json"), encoding="utf-8"))}
    models = models or ["gemma3:1b", "exaone3.5:2.4b", "llama3.1:8b", "gemma3:12b"]
    rows = [r for r in rows if r["model"] in models]
    ms = [m for m in models if any(r["model"] == m for r in rows)]
    by = {m: {r["id"]: r for r in rows if r["model"] == m} for m in ms}
    ids = [i for i in qs if all(i in by[m] for m in ms)]
    kinds = cluster_kinds([qs[i]["prompt"] for i in ids], k)
    items = []
    for i, kind in zip(ids, kinds):
        d = {}
        for m in ms:
            r = by[m][i]
            pin, pout = LOCAL_PRICE[m]
            d[m] = (int(r["correct"]), (r["in_tokens"] * pin + r["out_tokens"] * pout) / 1e6, r["gpu_wh"] + r["cpu_wh"])
        items.append({"id": i, "kind": kind, "m": d})
    wh1k = {m: sum(by[m][i]["gpu_wh"] + by[m][i]["cpu_wh"] for i in ids) / sum(by[m][i]["out_tokens"] for i in ids) * 1000 for m in ms}
    specs = [{"id": m, "price_in": LOCAL_PRICE[m][0], "price_out": LOCAL_PRICE[m][1], "wh_per_1k_out": wh1k[m]} for m in ms]
    return {"name": name, "items": items, "models": specs, "reference": "gemma3:12b", "unit": "measured"}


def cluster_kinds(texts, k, seed=0):
    """질문을 의미(임베딩)로 묶어 종류를 만든다. 라벨은 쓰지 않는다."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import normalize

    import predictors as P
    E = normalize(np.array([P.embed(t) for t in texts]))
    lab = KMeans(k, n_init=10, random_state=seed).fit_predict(E)
    return [f"g{int(x)}" for x in lab]


# ---------------------------------------------------------------- 재생
SETTINGS = {"caution": 0.1, "weak": 0.9, "count_retries": True, "kind_guard": 0.0}     # 재생 실험에서 고른 일반 설정 (tune 시드로만 조정)


def new_learner(ds, level, explore, seed, without=None, prior=6.0):
    models = [m for m in ds["models"] if m["id"] != without]
    ln = Learner(models, ds["reference"], eco_level=level, explore=explore, prior_strength=prior, seed=seed,
                 caution=SETTINGS["caution"], weak=SETTINGS["weak"])
    ln.count_retries = SETTINGS["count_retries"]
    ln.kind_guard = SETTINGS["kind_guard"]
    ln.replan_every = 2
    return ln


def seed_from(ln, items):
    for it in items:
        ln.saw(it["kind"])
        for mid in ln.ids:
            okk, c, e = it["m"][mid]
            ln.seed(it["kind"], mid, okk, 1.0, c, e)


def play(ds, stream, ln, notice=1.0, false_retry=0.0, click=0.3, add=None, rng=None, learn=True):
    """질문 스트림을 흘려보낸다. 반환: 질문별 (첫 답 정답, 최종 정답, 비용, 전력, 재요청 수, 탐색 여부, 고른 모델)."""
    rng = rng or random.Random(0)
    out = []
    for pos, it in enumerate(stream):
        if add and pos == add[1]:
            ln.add_model(add[0])
        kind = it["kind"]
        ln.saw(kind)
        mid, explored = ln.choose(kind, allow_explore=learn)
        okk, cost, energy = it["m"][mid]
        if learn:
            ln.observe_usage(kind, mid, cost, energy)
        retry = (rng.random() < notice) if not okk else (rng.random() < false_retry)
        if learn:
            sig = "retry" if retry else ("ok" if rng.random() < click else "silent")
            cp = it.get("chk", {}).get(mid) if (USE_CHECKER and sig == "silent") else None
            ln.feedback(kind, mid, sig, checker_p=cp)
        first, final, retries, tried = okk, okk, 0, [mid]
        c_first, e_first = cost, energy
        while retry:
            chain = [m for m in ln.escalation(kind, tried[-1]) if m not in tried]
            if not chain:
                rest = [m for m in ln.ids if m not in tried]
                if not rest:
                    break
                chain = [max(rest, key=lambda m: ln._p_model(m))]
            nxt = chain[0]
            tried.append(nxt)
            ok2, c2, e2 = it["m"][nxt]
            cost += c2; energy += e2; retries += 1; final = ok2
            if learn:
                ln.observe_usage(kind, nxt, c2, e2)      # 비용·전력은 배운다. 정확도 표에는 넣지 않는다
            retry = (rng.random() < notice) if not ok2 else False   # (어려운 질문만 올라오므로 치우친 표본이기 때문)
        out.append((first, final, cost, energy, retries, int(explored), mid, c_first, e_first, kind))
    return out


def knowledge(ds, level, items=None):
    """모든 답을 다 아는 경우의 고정 계획 (학습 없음, 탐색 없음, 조심성 없음)."""
    ln = new_learner(ds, level, 0.0, 0)
    ln.caution = 0.0
    seed_from(ln, items or ds["items"])
    return ln


def knowledge_cost(ds, mid):
    return sum(it["m"][mid][1] for it in ds["items"])


class FixedFirst:
    """첫 답은 항상 같은 모델, 재요청 순서는 지식 있는 라우터를 따른다 (기준선용)."""

    def __init__(self, ln, first):
        self.ln, self.first, self.ids = ln, first, ln.ids

    def saw(self, kind):
        pass

    def choose(self, kind, level=None, allow_explore=True):
        return self.first, False

    def escalation(self, kind, current):
        return self.ln.escalation(kind, current)

    def _p_model(self, m):
        return self.ln._p_model(m)

    def add_model(self, m):
        pass


def summarize(recs, sl=slice(None)):
    r = recs[sl]
    n = len(r)
    return {"first": sum(x[0] for x in r) / n * 100, "final": sum(x[1] for x in r) / n * 100, "cost": sum(x[2] for x in r) / n * 100,
            "energy": sum(x[3] for x in r) / n * 100, "retries": sum(x[4] for x in r) / n * 100, "explore": sum(x[5] for x in r) / n * 100,
            "cost_first": sum(x[7] for x in r) / n * 100, "energy_first": sum(x[8] for x in r) / n * 100}


def avg(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def run(ds, seeds, scenario, level=AUTO, explore=0.05, prior=6.0, bins=6, length=None):
    """scenario: cold | warm | noisy | newmodel. 반환: 구간별 곡선과 전체 요약, 그리고 같은 스트림에서의 기준선들."""
    items = ds["items"]
    curves, tot, base = [], [], {k: [] for k in ("best_plan", "price_plan", "always_ref", "ladder_from_cheapest")}
    extra = []
    for s in seeds:
        rng = random.Random(s)
        order = items[:]
        rng.shuffle(order)
        if length and length > len(order):
            # 더 긴 사용 기간을 흉내 내기 위해 같은 질문 집합에서 복원 추출한다.
            # (라우터는 개별 질문을 외우지 않고 종류별 통계만 배우므로, 반복 추출이 결과를 부풀리지 않는다.)
            order = [rng.choice(items) for _ in range(length)]
        notice, false_retry = (0.5, 0.05) if scenario == "noisy" else (1.0, 0.0)
        add = None
        if scenario == "warm":
            half = len(order) // 2
            ln = new_learner(ds, level, explore, s, prior=prior)
            seed_from(ln, order[:half])
            stream = order[half:]
        elif scenario == "newmodel":
            new_id = "flashlite" if ds["name"] == "api" else "llama3.1:8b"   # 최선 계획이 실제로 쓰는 모델을 뺀다
            ln = new_learner(ds, level, explore, s, without=new_id, prior=prior)
            stream = order
            add = (next(m for m in ds["models"] if m["id"] == new_id), len(order) // 2)
        else:
            ln = new_learner(ds, level, explore, s, prior=prior)
            stream = order
        recs = play(ds, stream, ln, notice, false_retry, add=add, rng=random.Random(s + 1))
        n = len(stream)
        edges = [round(i * n / bins) for i in range(bins + 1)]
        curves.append([summarize(recs, slice(a, b)) for a, b in zip(edges, edges[1:])])
        tot.append(summarize(recs))
        # 같은 스트림에서의 기준선: 모든 답을 아는 고정 계획들. 같은 사용자 반응 모형으로 재요청까지 재생한다 (공정 비교).
        kb, kp = knowledge(ds, level), knowledge(ds, 0)
        ref, cheapest = ds["reference"], min(ds["models"], key=lambda m: knowledge_cost(ds, m["id"]))["id"]
        for name, kl, fixed in (("best_plan", kb, None), ("price_plan", kp, None), ("always_ref", kb, ref), ("ladder_from_cheapest", kb, cheapest)):
            rr = play(ds, stream, FixedFirst(kl, fixed) if fixed else kl, notice, false_retry, rng=random.Random(s + 1), learn=False)
            base[name].append([summarize(rr, slice(a_, b_)) for a_, b_ in zip(edges, edges[1:])] + [summarize(rr)])
        if scenario == "newmodel":
            h = len(stream) // 2
            new_id = add[0]["id"]
            share = lambda a, b: sum(1 for x in recs[a:b] if x[6] == new_id) / max(1, b - a) * 100
            q = (len(stream) - h) // 3
            extra.append({"share_first_third": share(h, h + q), "share_last_third": share(len(stream) - q, len(stream)),
                          "first_before": summarize(recs, slice(0, h))["first"], "first_after_last_third": summarize(recs, slice(len(stream) - q, None))["first"],
                          "energy_before": summarize(recs, slice(0, h))["energy"], "energy_after_last_third": summarize(recs, slice(len(stream) - q, None))["energy"]})
    curve = [avg([c[i] for c in curves]) for i in range(bins)]
    b = {k: {"curve": [avg([x[i] for x in v]) for i in range(bins)], "total": avg([x[-1] for x in v])} for k, v in base.items()}
    return {"curve": curve, "total": avg(tot), "base": b, "extra": avg(extra) if extra else None, "n_stream": len(stream), "bins": bins}


def show(title, res):
    b = res["base"]
    print(f"\n{title}  (stream of {res['n_stream']} questions, in {res['bins']} equal parts; per 100 questions, retries included)")
    print(f"{'part':>5}{'first right':>13}{'best plan':>11}{'gap':>7}{'final right':>13}{'retries':>9}{'energy Wh':>11}{'best plan':>11}{'cost $':>9}{'explored':>10}")
    for i, c in enumerate(res["curve"], 1):
        bp = b["best_plan"]["curve"][i - 1]
        print(f"{i:>5}{c['first']:>12.1f}%{bp['first']:>10.1f}%{bp['first'] - c['first']:>7.1f}{c['final']:>12.1f}%{c['retries']:>9.1f}{c['energy']:>11.2f}{bp['energy']:>11.2f}{c['cost']:>9.4f}{c['explore']:>9.1f}%")
    rows = [("learning router", res["total"])] + [(n, b[k]["total"]) for k, n in (("best_plan", "best fixed plan (knows all)"), ("price_plan", "price router (knows all)"),
            ("always_ref", "reference model first"), ("ladder_from_cheapest", "cheapest model first"))]
    for name, x in rows:
        print(f"  {name:<28} first {x['first']:5.1f}%  final {x['final']:5.1f}%  retries {x['retries']:5.1f}  energy {x['energy']:6.2f} Wh  cost ${x['cost']:.4f}")


def gap_closed(res):
    g = [b["first"] - c["first"] for b, c in zip(res["base"]["best_plan"]["curve"], res["curve"])]
    return g[0], g[-1], (1 - g[-1] / g[0]) * 100 if g[0] > 0 else float("nan")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    seeds = list(range(8)) if mode == "tune" else list(range(100, 150))
    out = {}
    for ds in (api_dataset(), local_dataset()):
        print(f"\n================ {ds['name']} ({len(ds['items'])} questions, energy {ds['unit']}) ================")
        for sc in ("cold", "noisy", "warm", "newmodel"):
            res = run(ds, seeds, sc)
            show(f"[{ds['name']}] {sc}, eco level Auto ({AUTO})", res)
            g0, g1, pct = gap_closed(res)
            print(f"  gap to best fixed plan: first part {g0:.1f} pts → last part {g1:.1f} pts  (closed {pct:.0f}%)")
            if res["extra"]:
                e = res["extra"]
                print(f"  new model: share of traffic {e['share_first_third']:.0f}% just after it appears → {e['share_last_third']:.0f}% at the end; "
                      f"first answers right {e['first_before']:.1f}% before → {e['first_after_last_third']:.1f}% at the end")
            out[f"{ds['name']}_{sc}"] = res
        r0 = run(ds, seeds, "warm", level=0)
        r2 = out[f"{ds['name']}_warm"]
        a, b = r0["total"], r2["total"]
        print(f"\n[{ds['name']}] warm start, level 0 (price) vs Auto, learned router, first answers only + retries:")
        print(f"  level 0: first {a['first']:.1f}%  final {a['final']:.1f}%  energy {a['energy']:.2f} Wh  cost ${a['cost']:.4f}  retries {a['retries']:.1f}")
        print(f"  Auto   : first {b['first']:.1f}%  final {b['final']:.1f}%  energy {b['energy']:.2f} Wh  cost ${b['cost']:.4f}  retries {b['retries']:.1f}")
        print(f"  Auto vs level 0: energy {(b['energy'] / a['energy'] - 1) * 100:+.0f}%  cost {(b['cost'] / a['cost'] - 1) * 100:+.0f}%  first-answer accuracy {b['first'] - a['first']:+.1f} pts")
        out[f"{ds['name']}_warm_level0"] = r0
        # 더 긴 사용 기간 (복원 추출 1,000건): 콜드 스타트가 어디까지 가는지
        long_seeds = seeds[:20]
        for sc in ("cold", "noisy"):
            res = run(ds, long_seeds, sc, bins=10, length=1000)
            show(f"[{ds['name']}] {sc}, 1,000 interactions (resampled), eco level Auto", res)
            g0, g1, pct = gap_closed(res)
            print(f"  accuracy gap to best fixed plan: first tenth {g0:.1f} pts → last tenth {g1:.1f} pts")
            e0, e1, eb = res["curve"][0]["energy"], res["curve"][-1]["energy"], res["base"]["best_plan"]["curve"][-1]["energy"]
            print(f"  energy per 100: first tenth {e0:.1f} Wh → last tenth {e1:.1f} Wh  (best fixed plan {eb:.1f}, price router {res['base']['price_plan']['curve'][-1]['energy']:.1f}, reference first {res['base']['always_ref']['curve'][-1]['energy']:.1f})")
            out[f"{ds['name']}_{sc}_long"] = res
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"learning_{mode}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n저장: results/learning_{mode}.json")
