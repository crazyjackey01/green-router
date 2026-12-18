"""사용 로그를 예측기 학습에 되돌려 넣는다 (학습 단계).

  python feedback.py retrain [kind]   라벨 데이터 + 재요청 신호로 모델별 예측기를 다시 학습하고,
                                      사다리에서 단계를 건너뛸 기준(skip_below)을 정해 저장한다.
                                      → data/predictor.joblib, data/calibration.json (다음 실행부터 적용)
  python feedback.py relearn          학습 라우터 갱신: 종류 나누기 재평가 → 표 다시 만들기 → 더 나을 때만 새 버전으로
  python feedback.py export           로그의 질문을 data/questions_usage.csv 로 (eval.py prepare/add 입력용)
  python feedback.py stats            로그 요약

학습 데이터:
  - 심판 라벨: data/labeled_v2.csv, data/extra/labeled_*.csv (모델별 정답 여부. 일부 모델만 있어도 된다)
  - 실사용 신호 (로그의 단계 기록):
      재요청된 단계의 모델 → 그 질문에 '부족' (강한 신호, 가중치 1.0)
      마지막 단계의 모델   → '충분'. 사용자가 '충분해요'를 눌렀으면 강한 신호(1.0),
                            아무것도 안 눌렀으면 약한 신호(WEAK). 그냥 포기했을 수도 있기 때문.
주의: 재요청은 '사용자가 불만족했다'는 신호이지 '답이 틀렸다'는 검증은 아니다.
"""
import csv
import datetime
import glob
import json
import os
import sys

import config
import db
import ladder

DATA = os.path.join(os.path.dirname(__file__), "data")
WEAK = 0.3
SKIP_GRID = [0.0] + [round(x / 100, 2) for x in range(20, 86, 5)]
# 건너뛰기는 재요청을 줄이는 대신 절감을 조금 깎는다. 깎이는 절감이 이 값(비율) 이하인 범위에서 재요청이 가장 적은 기준을 고른다.
MAX_SAVING_LOSS = float(os.environ.get("GR_MAX_SAVING_LOSS", "0.015"))
OTHERS = [m["id"] for m in config.MODELS if m["id"] != config.BASELINE_ID]


def labelled_rows():
    files = [os.path.join(DATA, "labeled_v2.csv")] + sorted(glob.glob(os.path.join(DATA, "extra*", "labeled_*.csv")))
    rows, seen = [], set()
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["question"] not in seen:
                    seen.add(r["question"])
                    rows.append(r)
    return rows


def usage_examples():
    """로그 → [(질문, {모델: 0/1}, 가중치)]. 재요청된 단계 = 0, 마지막 단계 = 1(약하게)."""
    by_req = {}
    for s in db.steps():
        by_req.setdefault(s["request_id"], []).append(s)
    out = []
    for st in by_req.values():
        q = st[0]["question"]
        for s in st[:-1]:
            if s["model"] in OTHERS:
                out.append((q, {s["model"]: 0}, 1.0))
        if st[-1]["model"] in OTHERS:
            out.append((q, {st[-1]["model"]: 1}, 1.0 if st[-1].get("satisfied") else WEAK))
    return out


def build(rows, usage, kind):
    from predictors import ModelPredictor
    texts = [r["question"] for r in rows] + [q for q, _, _ in usage]
    labels = {mid: [r.get(f"{mid}_ok") if r.get(f"{mid}_ok") not in (None, "") else None for r in rows]
              + [lab.get(mid) for _, lab, _ in usage] for mid in OTHERS}
    weights = [1.0] * len(rows) + [w for _, _, w in usage]
    return ModelPredictor(kind).fit(texts, labels, weights)


def has_ladder(r):
    return all(r.get(f"{m}_ok") not in (None, "") for m in config.LADDER)


def choose_skip(rows, kind, k=5, seed=0):
    """교차검증(OOF)으로 건너뛰기 기준을 고른다: 절감 손실이 MAX_SAVING_LOSS 이내인 값 중 재요청이 가장 적은 값."""
    import random
    from eval import FixedPredictor
    rows = [r for r in rows if has_ladder(r)]
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    probs = {}
    for fold in range(k):
        held = set(idx[fold::k])
        pred = build([rows[i] for i in idx if i not in held], [], kind)
        for i in held:
            probs[rows[i]["question"]] = pred.p_sufficient(rows[i]["question"])
    oof = FixedPredictor(probs)
    res = [(s, ladder.simulate(rows, oof, s)) for s in SKIP_GRID]
    floor = res[0][1]["energy_saving"] - MAX_SAVING_LOSS
    ok = [x for x in res if x[1]["energy_saving"] >= floor]
    best = min(ok, key=lambda x: (round(x[1]["retries_per_100"], 2), x[0]))
    return best[0], dict(res)


def retrain(kind="meta+routellm"):
    import joblib
    rows, usage = labelled_rows(), usage_examples()
    skip, res = choose_skip(rows, kind)
    pred = build(rows, usage, kind)
    joblib.dump(pred, config.PREDICTOR_PATH)
    cal = {"date": datetime.date.today().isoformat(), "predictor": kind, "ladder": config.LADDER,
           "skip_below": skip, "judge": config.JUDGE["model"],
           "n_judge_labelled": len(rows), "n_usage_examples": len(usage),
           "n_usage_retries": sum(1 for _, lab, _ in usage if 0 in lab.values()),
           "labels_per_model": pred.n_labels,
           "oof_no_skip": res[0.0], "oof_chosen": res[skip],
           "note": "oof_* 는 심판 라벨에 대한 교차검증 재생 결과(사용자가 틀린 답마다 재요청한다고 가정). "
                   "전력은 EcoLogits 추정값."}
    with open(config.CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(cal, f, ensure_ascii=False, indent=1)
    a, b = res[0.0], res[skip]
    print(f"학습: 심판 라벨 {len(rows)}개 + 실사용 신호 {len(usage)}개 (재요청 {cal['n_usage_retries']}개), 예측기 {kind}")
    print(f"건너뛰기 기준 skip_below = {skip}")
    print(f"  건너뛰기 없음: 절감 {a['energy_saving'] * 100:.1f}%, 재요청 {a['retries_per_100']:.1f}/100건")
    print(f"  선택한 기준  : 절감 {b['energy_saving'] * 100:.1f}%, 재요청 {b['retries_per_100']:.1f}/100건, "
          f"건너뛴 질문 {b['skipped_share'] * 100:.0f}%")
    print(f"저장: {config.PREDICTOR_PATH}, {config.CALIBRATION_PATH}")


def export():
    seen, out = set(), os.path.join(DATA, "questions_usage.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "origin"])
        for r in reversed(db.rows(1000000)):
            if r["question"] and r["question"] not in seen:
                seen.add(r["question"])
                w.writerow([r["question"], "usage"])
    print(f"저장: {out} ({len(seen)}개, 중복 제거)")


def stats():
    rs = db.rows(1000000)
    print(f"로그 {len(rs)}건, 재요청한 질문 {sum(r['escalated'] > 0 for r in rs)}건, "
          f"재요청 횟수 {sum(r['escalated'] for r in rs)}회")
    first, retried = {}, {}
    by_req = {}
    for s in db.steps():
        by_req.setdefault(s["request_id"], []).append(s)
    for st in by_req.values():
        for i, s in enumerate(st):
            first[s["model"]] = first.get(s["model"], 0) + 1
            if i < len(st) - 1:
                retried[s["model"]] = retried.get(s["model"], 0) + 1
    for mid, n in first.items():
        print(f"  {mid:<10} 답 {n:>4}건, 그중 재요청 {retried.get(mid, 0):>3}건 ({retried.get(mid, 0) / n * 100:.0f}%)")


if __name__ == "__main__":
    a = sys.argv
    cmd = a[1] if len(a) > 1 else ""
    if cmd == "retrain":
        retrain(*a[2:3])
    elif cmd == "relearn":
        relearn(allow_cluster="--cluster" in a)
    elif cmd == "export":
        export()
    elif cmd == "stats":
        stats()
    else:
        print(__doc__)


# ================================================================ 학습 라우터의 주기적 갱신
def _events():
    """심판 라벨 + 사용 로그 → [(질문, 모델, 성공 가중치(0~1), 비용, 전력, 출처)]. 첫 답에 대한 것만."""
    import learning
    from energy import wh_for
    ev = []
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.path.join(DATA, "cache", "routellm_bert"))
        n_in = lambda q: len(tok(q)["input_ids"]) + 30
    except Exception:
        n_in = lambda q: len(q) // 2 + 30
    for r in labelled_rows():
        nin = n_in(r["question"])
        for mid in config.LEARN_POOL:
            if r.get(f"{mid}_ok") not in (None, ""):
                out = int(r[f"{mid}_tokens"])
                ev.append((r["question"], mid, float(r[f"{mid}_ok"]), 1.0, learning.cost_of(mid, nin, out),
                           wh_for(learning.MODEL[mid], out), "label"))
    for r in db.rows(1000000):
        if r.get("fb") and r["chosen"] in config.LEARN_POOL:
            s, w = {"retry": (0.0, 1.0), "ok": (1.0, 1.0), "silent": (1.0, 0.9)}[r["fb"]]
            ev.append((r["question"], r["chosen"], s, w, None, None, "usage"))
    return ev


def _kind_loss(ev, kind_fn_factory, folds=5, lam=6.0, seed=0):
    """교차검증: 그 종류 나누기로 만든 (종류, 모델)별 성공률이, 보지 않은 답의 성공 여부를 얼마나 잘 맞히나 (로그 손실, 낮을수록 좋다)."""
    import math
    import random
    qs = sorted({e[0] for e in ev})
    random.Random(seed).shuffle(qs)
    tot = n = 0.0
    for f in range(folds):
        test_q = set(qs[f::folds])
        kind_fn = kind_fn_factory([q for q in qs if q not in test_q])
        kq = {q: kind_fn(q) for q in qs}
        cell, over = {}, {}
        for q, mid, s, w, *_ in ev:
            if q in test_q:
                continue
            c = cell.setdefault((kq[q], mid), [0.0, 0.0]); c[0] += w * s; c[1] += w * (1 - s)
            o = over.setdefault(mid, [0.0, 0.0]); o[0] += w * s; o[1] += w * (1 - s)
        for q, mid, s, w, *_ in ev:
            if q not in test_q:
                continue
            o = over.get(mid, [0, 0]); pm = (o[0] + 1) / (o[0] + o[1] + 2)
            c = cell.get((kq[q], mid), [0, 0]); p = (c[0] + lam * pm) / (c[0] + c[1] + lam)
            p = min(max(p, 1e-4), 1 - 1e-4)
            tot += -w * (s * math.log(p) + (1 - s) * math.log(1 - p)); n += w
    return tot / n


def relearn(ks=(6, 8, 10, 12), allow_cluster=False):
    """학습 라우터 갱신: (1) 종류 나누기를 다시 평가해 더 나은 쪽을 고르고 (2) 라벨과 사용 로그로 표를 다시 만들고
    (3) 지금 버전보다 보지 않은 답을 더 잘 맞힐 때만 새 버전으로 올린다. 이전 버전은 보관한다 (되돌리기용)."""
    import shutil

    import kinds
    import learning
    from router import detect_task
    ev = _events()
    n_usage = sum(1 for e in ev if e[-1] == "usage")
    print(f"학습 자료: 심판 라벨 {len(ev) - n_usage}건 + 사용자 반응 {n_usage}건 (질문 {len({e[0] for e in ev})}개)")
    scores = {"keyword": _kind_loss(ev, lambda train: detect_task)}
    cents = {}
    for k in ks:
        def factory(train, k=k):
            c, _ = kinds.fit_clusters(train, k)
            cache = {}
            def fn(q):
                if q not in cache:
                    cache[q] = kinds.assign([q], c)[0]
                return cache[q]
            return fn
        scores[f"cluster{k}"] = _kind_loss(ev, factory)
    for name, v in scores.items():
        print(f"  종류 나누기 {name:<10} 검증 로그 손실 {v:.4f}")
    best = min(scores, key=scores.get)
    current = kinds.mode() if kinds.mode() == "keyword" else f"cluster{len(kinds._load()['centroids'])}"
    cur_score = scores.get(current, scores["keyword"])
    # 의미 묶기는 임베딩 서버가 필요하고 설명이 어려우므로, 뚜렷이(1% 이상) 나을 때만 바꾼다
    chosen = best if scores[best] < cur_score * 0.99 else current
    if chosen.startswith("cluster") and not allow_cluster and current == "keyword":
        print(f"  (의미 묶기 {chosen} 가 더 낫지만 바꾸지 않음: 요청마다 임베딩 서버가 필요하다. 바꾸려면 relearn --cluster)")
        chosen = current
    if chosen != current:
        if chosen == "keyword":
            kinds.save("keyword", info={"scores": scores})
        else:
            k = int(chosen.replace("cluster", ""))
            c, _ = kinds.fit_clusters(sorted({e[0] for e in ev}), k)
            kinds.save("cluster", c, {"k": k, "scores": scores})
    print(f"  선택: {chosen} (이전: {current})" + ("" if chosen != current else " — 바꾸지 않음"))

    # 표 다시 만들기 (선택한 종류 나누기로) → 새 버전
    old = learning.get()
    cand = learning.Learner(learning.specs(), config.BASELINE_ID, eco_level=config.ECO_LEVEL, explore=config.EXPLORE)
    seen = set()
    for q, mid, s, w, c, e, src in ev:
        kind = kinds.kind_of(q)
        if q not in seen:
            seen.add(q); cand.saw(kind)
        cand.seed(kind, mid, s, w, c, e)
    cand.t = old.t
    cand.version = old.version + 1
    os.makedirs(os.path.join(DATA, "router_versions"), exist_ok=True)
    if os.path.exists(config.ROUTER_STATE_PATH):
        shutil.copy(config.ROUTER_STATE_PATH, os.path.join(DATA, "router_versions", f"state_v{old.version}.json"))
    cand.save(config.ROUTER_STATE_PATH)
    learning._learner = None
    print(f"새 버전 v{cand.version} 저장 (이전 v{old.version} 은 data/router_versions/ 에 보관). 지금 계획:")
    for k, m in cand.plan()[0].items():
        print(f"    {k:<10} → {m:<10} (가격 라우터라면 {cand.plan(0)[0][k]})")
