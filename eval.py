"""품질 기준(임계값)을 데이터로 정하는 실험.

1) label : 질문마다 대형 모델의 '제한 없는' 답(기준 A)을 만들고, 모든 모델(대형 포함)의 '운영 설정' 답
           (간결 지시, 길이는 자르지 않음)을 만든 뒤, 다른 회사 모델인 심판(config.JUDGE)이 정확·완결 여부를 판정한다.
           모델별 판정·출력 토큰을 기록하고, 등급별 기본 모델(등급 내 전력 최소)의 판정으로 min_tier 를 만든다.
           판정 원문은 <dst>_judgments.jsonl 에 남는다 (사람 검수용).
2) sweep : 라벨을 학습/검증으로 반씩 나눈다(시드별 반복). 임계값은 학습 절반 안의 교차검증(OOF)으로만
           고르고, 검증 절반에서 성능을 잰다. 절감은 '간결 지시(길이) 효과'와 '모델 선택 효과'로 나눈다.
3) plot  : sweep 결과를 PNG 로 그린다.
4) audit : 판정 n개를 무작위로 뽑아 표(markdown)로 출력한다.

  python eval.py label data/seed_questions.csv data/labeled.csv
  python eval.py add data/labeled.csv                  config.MODELS 에 새로 넣은 모델만 추가 라벨링
  python eval.py sweep data/labeled.csv curve.csv [ngram|embed|routellm|embed+routellm]
  python eval.py compare data/labeled.csv             예측기 네 종류를 같은 시드로 비교
  python eval.py ladder                               사다리 + 학습된 건너뛰기 평가 (라벨 전체)
  python eval.py plot curve.csv curve.png
  python eval.py audit data/labeled_judgments.jsonl 25

GR_MOCK=1 에서는 label 이 의미 없는 값을 만든다. sweep 은 라벨만 있으면 모델 없이 돈다.
"""
import csv
import json
import os
import random
import statistics as st
import sys
import tempfile

import backends
import config
from energy import wh_for
from router import decide, detect_task

JUDGE = ("당신은 답변 품질 심사자입니다. 아래 질문에 대한 '평가 대상 답변'이 (1) 내용이 정확하고 "
         "(2) 질문이 요구한 것을 빠짐없이 해결했는지 판정하세요.\n"
         "'참고 답변'은 정확성을 확인하는 용도로만 쓰세요. 평가 대상 답변이 참고 답변보다 짧거나 덜 자세하다는 "
         "이유만으로 부족하다고 하지 마세요.\n"
         "다만 질문이 명시적으로 요구한 것(예: 증명, 풀이 과정, 코드, 예시, 요청한 개수)이 빠졌거나, "
         "답이 중간에 끊겼거나, 사실·계산·코드가 틀렸으면 부족입니다.\n"
         "첫 줄에 YES(충분) 또는 NO(부족) 한 단어만 쓰고, 둘째 줄에 이유를 한 문장으로 쓰세요.\n\n"
         "질문: {q}\n\n참고 답변: {a}\n\n평가 대상 답변: {b}")
REF_MAX_TOKENS = 2000   # 기준 답은 사실상 제한 없이 (잘리면 ref_truncated=1 로 표시)
THRESHOLDS = [round(x / 100, 2) for x in range(5, 100, 5)] + [0.99, 1.0]
TARGET_QUALITY = 0.95
MODEL = {m["id"]: m for m in config.MODELS}
LARGE = MODEL[config.BASELINE_ID]


def tier_defaults():
    """등급마다 전력이 가장 낮은 모델 = 그 등급이 통과했을 때 라우터가 실제로 고르는 모델."""
    out = {}
    for m in sorted(config.MODELS, key=lambda m: m["wh_per_1k_out"]):
        out.setdefault(m["tier"], m)
    return out


# ---------------------------------------------------------------- label
def judge(q: str, ref: str, ans: str, tries: int = 4):
    """(충분 여부, 심판 원문). 첫 단어가 YES/NO 가 아니면 다시 묻고, 끝내 못 읽으면 멈춘다 (부족으로 치지 않는다)."""
    msg = [{"role": "user", "content": JUDGE.format(q=q, a=ref, b=ans)}]
    for _ in range(tries):
        # 심판 모델은 답하기 전에 추론을 하고, 그 추론도 max_tokens 에 포함된다. 넉넉히 준다.
        text = backends.call(config.JUDGE, msg, 5000, concise=False)["text"].strip()
        head = text.upper().lstrip("*\"'` \n")
        if head.startswith("YES"):
            return True, text
        if head.startswith("NO"):
            return False, text
    raise RuntimeError(f"심판 응답을 읽을 수 없음: {text[:80]!r} | 질문: {q[:40]}")


def label(src: str, dst: str):
    jpath = dst.rsplit(".", 1)[0] + "_judgments.jsonl"
    with open(src, encoding="utf-8") as f:
        qs = [r["question"] for r in csv.DictReader(f)]
    done = set()
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as f:
            done = {r["question"] for r in csv.DictReader(f)}
    fields = ["question", "task", "min_tier", "ref_tokens", "ref_truncated"]
    for m in config.MODELS:
        fields += [f"{m['id']}_tokens", f"{m['id']}_ok", f"{m['id']}_trunc"]
    defaults = tier_defaults()

    # 기준 답(대형·제한 없음)은 질문별로 캐시해 다시 만들지 않는다.
    rpath = os.path.join(os.path.dirname(dst) or ".", "refs.jsonl")
    refs = {}
    if os.path.exists(rpath):
        with open(rpath, encoding="utf-8") as f:
            refs = {j["question"]: j for j in map(json.loads, f)}

    new = not os.path.exists(dst)
    with open(dst, "a", encoding="utf-8", newline="") as f, open(jpath, "a", encoding="utf-8") as jf, \
            open(rpath, "a", encoding="utf-8") as rf:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for i, q in enumerate(qs, 1):
            if q in done:
                continue
            task = detect_task(q)
            cap = config.SAFETY_MAX_TOKENS   # 자르지 않는다. 간결 지시만 한다.
            msgs = [{"role": "user", "content": q}]
            ref = refs.get(q)
            if ref is None:
                ref = backends.call(LARGE, msgs, REF_MAX_TOKENS, concise=False)
                rf.write(json.dumps({"question": q, **{k: ref[k] for k in ("text", "out_tokens", "truncated")}},
                                    ensure_ascii=False) + "\n")
                rf.flush()
            row = {"question": q, "task": task, "ref_tokens": ref["out_tokens"],
                   "ref_truncated": int(ref["truncated"])}
            for m in config.MODELS:
                ans = backends.call(m, msgs, cap)
                ok, verdict = judge(q, ref["text"], ans["text"])
                row.update({f"{m['id']}_tokens": ans["out_tokens"], f"{m['id']}_ok": int(ok),
                            f"{m['id']}_trunc": int(ans["truncated"])})
                jf.write(json.dumps({"question": q, "task": task, "model": m["id"], "cap": cap,
                                     "ref": ref["text"], "answer": ans["text"], "verdict": verdict,
                                     "judge": config.JUDGE["model"],
                                     "ok": ok}, ensure_ascii=False) + "\n")
            row["min_tier"] = next((t for t in (1, 2) if row[f"{defaults[t]['id']}_ok"]), 3)
            w.writerow(row)
            f.flush()
            jf.flush()
            oks = " ".join(f"{m['id']}={row[m['id'] + '_ok']}" for m in config.MODELS)
            print(f"{i}/{len(qs)} min_tier={row['min_tier']} ref={ref['out_tokens']}tok {oks} | {q[:30]}",
                  flush=True)

    # 기준선 보정용: 유형별 대형 모델의 실제(제한 없는) 출력 토큰
    with open(dst, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("\n유형별 대형 모델 실제 출력 토큰 (baseline_tokens 보정용)")
    for task in config.TASKS:
        toks = [int(r["ref_tokens"]) for r in rows if r["task"] == task]
        if toks:
            print(f"  {task:<10} n={len(toks):>2}  평균 {st.mean(toks):>6.0f}  중앙 {st.median(toks):>6.0f}"
                  f"  (현재 baseline_tokens {config.TASKS[task]['baseline_tokens']})")
    print("사람이 20~30개는 직접 확인해서 심판 판정이 믿을 만한지 볼 것: python eval.py audit", jpath)


def prepare(src: str, dst: str, workers: int = 6):
    """질문 파일로 라벨 파일의 뼈대를 만든다: 유형 판별 + 기준 답(대형·제한 없음) 생성. 모델별 답·판정은 add 로 채운다."""
    from concurrent.futures import ThreadPoolExecutor
    with open(src, encoding="utf-8") as f:
        qs = [r["question"] for r in csv.DictReader(f)]
    rpath = os.path.join(os.path.dirname(dst) or ".", "refs.jsonl")
    refs = {}
    if os.path.exists(rpath):
        with open(rpath, encoding="utf-8") as f:
            refs = {j["question"]: j for j in map(json.loads, f)}

    def one(q):
        if q not in refs:
            r = backends.call(LARGE, [{"role": "user", "content": q}], REF_MAX_TOKENS, concise=False)
            refs[q] = {"question": q, **{k: r[k] for k in ("text", "out_tokens", "truncated")}}
        return refs[q]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, qs))
    with open(rpath, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(refs[q], ensure_ascii=False) + "\n")
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "task", "min_tier", "ref_tokens", "ref_truncated"])
        for q in qs:
            w.writerow([q, detect_task(q), "", refs[q]["out_tokens"], int(refs[q]["truncated"])])
    print(f"기준 답 {len(qs)}개 준비: {dst}. 이어서: python eval.py add {dst}")


NO_REF = "(참고 답변 없음. 당신의 지식으로 정확성과 완결성을 판단하세요.)"


def judge_refs(dst: str):
    """기준 답(대형·제한 없음) 자체를 심판이 채점해 ref_ok 열로 넣는다. 상대 품질의 분모가 된다.
    기준 답은 자기 자신이 참고 답변이므로, 참고 답변 없이 심판의 지식만으로 채점한다."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    jpath = dst.rsplit(".", 1)[0] + "_judgments.jsonl"
    with open(dst, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        fields, rows = list(rd.fieldnames), list(rd)
    if "ref_ok" not in fields:
        fields.insert(fields.index("ref_truncated") + 1, "ref_ok")
    with open(os.path.join(os.path.dirname(dst) or ".", "refs.jsonl"), encoding="utf-8") as f:
        refs = {j["question"]: j for j in map(json.loads, f)}
    lock = threading.Lock()

    def one(row):
        if row.get("ref_ok") not in (None, ""):
            return
        q = row["question"]
        ok, verdict = judge(q, NO_REF, refs[q]["text"])
        with lock:
            row["ref_ok"] = int(ok)
            jf.write(json.dumps({"question": q, "task": row["task"], "model": "ref", "ref": NO_REF,
                                 "answer": refs[q]["text"], "verdict": verdict, "judge": config.JUDGE["model"],
                                 "ok": ok}, ensure_ascii=False) + "\n")
            jf.flush()

    with open(jpath, "a", encoding="utf-8") as jf, ThreadPoolExecutor(4) as ex:
        list(ex.map(one, rows))
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dst)
    print(f"기준 답(대형·제한 없음) 통과: {sum(int(r['ref_ok']) for r in rows)}/{len(rows)}")


def add_models(dst: str):
    """이미 라벨링된 파일에, config.MODELS 에 새로 추가된 모델의 답·판정만 채워 넣는다 (기존 모델은 다시 하지 않는다)."""
    jpath = dst.rsplit(".", 1)[0] + "_judgments.jsonl"
    with open(dst, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(os.path.dirname(dst) or ".", "refs.jsonl"), encoding="utf-8") as f:
        refs = {j["question"]: j for j in map(json.loads, f)}
    fields = ["question", "task", "min_tier", "ref_tokens", "ref_truncated"] + (["ref_ok"] if "ref_ok" in rows[0] else [])
    for m in config.MODELS:
        fields += [f"{m['id']}_tokens", f"{m['id']}_ok", f"{m['id']}_trunc"]
    defaults = tier_defaults()
    todo = [m for m in config.MODELS if any(not r.get(f"{m['id']}_ok") for r in rows)]
    only = [x for x in os.environ.get("GR_ONLY", "").split(",") if x]   # 예: GR_ONLY=mid_api,gptoss120,large
    if only:
        todo = [m for m in todo if m["id"] in only]
    print("채울 모델:", [m["id"] for m in todo] or "없음")

    def write():
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, dst)

    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock, done = threading.Lock(), [0]

    def fill(row):
        q = row["question"]
        for m in todo:
            if row.get(f"{m['id']}_ok"):
                continue
            ans = backends.call(m, [{"role": "user", "content": q}], m.get("max_out", config.SAFETY_MAX_TOKENS))
            if not ans["text"].strip():   # 추론만 하다 끝난 경우: 답이 없으므로 부족
                ok, verdict = False, "(빈 답변)"
            else:
                ok, verdict = judge(q, refs[q]["text"], ans["text"])
            with lock:
                row.update({f"{m['id']}_tokens": ans["out_tokens"], f"{m['id']}_ok": int(ok),
                            f"{m['id']}_trunc": int(ans["truncated"])})
                jf.write(json.dumps({"question": q, "task": row["task"], "model": m["id"],
                                     "cap": config.SAFETY_MAX_TOKENS, "ref": refs[q]["text"],
                                     "answer": ans["text"], "verdict": verdict, "judge": config.JUDGE["model"],
                                     "ok": ok}, ensure_ascii=False) + "\n")
                jf.flush()
        with lock:
            if all(row.get(f"{defaults[t]['id']}_ok") not in (None, "") for t in (1, 2)):
                row["min_tier"] = next((t for t in (1, 2) if int(row[f"{defaults[t]['id']}_ok"])), 3)
            write()
            done[0] += 1
            print(f"{done[0]}/{len(rows)} " + " ".join(f"{m['id']}={row[m['id'] + '_ok']}" for m in todo)
                  + f" | {q[:30]}", flush=True)

    # API 모델은 동시에 여러 질문을 처리해도 된다. 로컬(Ollama) 모델이 섞여 있으면 하나씩.
    workers = 1 if any(m["backend"] == "ollama" for m in todo) else 4
    with open(jpath, "a", encoding="utf-8") as jf, ThreadPoolExecutor(workers) as ex:
        list(ex.map(fill, rows))


# ---------------------------------------------------------------- sweep
class FixedPredictor:
    """미리 계산한 확률을 돌려주는 예측기 (교차검증 OOF 용). decide() 에 그대로 넣는다."""

    def __init__(self, probs):
        self.probs = probs

    def p_sufficient(self, text):
        return self.probs[text]


OTHERS = [m["id"] for m in config.MODELS if m["id"] != config.BASELINE_ID]


def fit(rows, kind="ngram"):
    """모델별 예측기 학습. 라벨은 각 모델 자신의 판정(_ok) 열."""
    from predictors import ModelPredictor
    return ModelPredictor(kind).fit([r["question"] for r in rows],
                                    {mid: [int(r[f"{mid}_ok"]) for r in rows] for mid in OTHERS})


def oof_predictor(rows, kind="ngram", k=5, seed=0):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    probs = {}
    for fold in range(k):
        held = set(idx[fold::k])
        pred = fit([rows[i] for i in idx if i not in held], kind)
        for i in held:
            probs[rows[i]["question"]] = pred.p_sufficient(rows[i]["question"])
    return FixedPredictor(probs)


def wh(model_id, tokens):
    return wh_for(MODEL[model_id], int(tokens))


def evaluate(rows, pred, t):
    """한 임계값에서 라우터·가격 라우터·간결 지시만 적용한 경우를 비교한다."""
    base = cap = rt = pr = 0.0
    ok_rt = ok_pr = ok_cap = diff = 0
    picks, share = [], {}
    L = LARGE["id"]
    for r in rows:
        d = decide(r["question"], pred, t)
        c, p = d["chosen"], d["price_router_would_choose"]
        base += wh(L, r["ref_tokens"])                 # 대형, 제한 없음 (전력 기준선)
        cap += wh(L, r[f"{L}_tokens"])                 # 대형, 간결 지시만
        rt += wh(c, r[f"{c}_tokens"])                  # 그린 라우터 (선택 + 간결)
        pr += wh(p, r[f"{p}_tokens"])                  # 가격 라우터 (선택 + 간결)
        ok_rt += int(r[f"{c}_ok"])
        ok_pr += int(r[f"{p}_ok"])
        ok_cap += int(r[f"{L}_ok"])
        diff += c != p
        share[c] = share.get(c, 0) + 1
        picks.append((r, c, p))
    n = len(rows)
    return {
        "quality_abs": ok_rt / n,                    # 고른 모델의 답이 '정확·완결'로 판정된 비율
        "quality_kept": ok_rt / max(ok_cap, 1),      # 상대 품질 = 위 비율 / 대형 모델(간결)의 같은 비율
        "energy_saving": (base - rt) / base,         # 전체 절감 = 간결 지시 + 모델 선택
        "saving_length_cap": (base - cap) / base,    # 대형 모델에 간결 지시만 했을 때
        "saving_model_select": (cap - rt) / base,    # 그 위에 모델 선택이 더한 절감 (기준선 대비 %p)
        "quality_cap_only": ok_cap / n,              # 대형 모델(간결)의 절대 통과율
        "price_quality_kept": ok_pr / max(ok_cap, 1),
        "price_energy_saving": (base - pr) / base,
        "differs_from_price": diff / n,
        "picks": picks, "share": {k: v / n for k, v in share.items()},
    }


KEYS = ["quality_kept", "quality_abs", "energy_saving", "saving_length_cap", "saving_model_select",
        "quality_cap_only", "price_quality_kept", "price_energy_saving", "differs_from_price"]


def choose_threshold(curve):
    ok = [(t, m) for t, m in curve if m["quality_kept"] >= TARGET_QUALITY]
    if not ok:
        return None
    return max(ok, key=lambda x: (x[1]["energy_saving"], x[0]))[0]


def run_splits(rows, kind, n_seeds=20):
    """시드별로 반씩 나눠: 학습 절반의 OOF 로 임계값 선택 → 검증 절반에서 측정."""
    per_t = {t: {k: [] for k in KEYS} for t in THRESHOLDS}
    ops, examples = [], []
    for seed in range(n_seeds):
        rs = rows[:]
        random.Random(seed).shuffle(rs)
        half = len(rs) // 2
        train, test = rs[:half], rs[half:]
        oof = oof_predictor(train, kind, seed=seed)
        t_star = choose_threshold([(t, evaluate(train, oof, t)) for t in THRESHOLDS])
        pred = fit(train, kind)
        for t in THRESHOLDS:
            m = evaluate(test, pred, t)
            for k in KEYS:
                per_t[t][k].append(m[k])
            if t == t_star:
                ops.append({"seed": seed, "threshold": t, **{k: m[k] for k in KEYS}, "share": m["share"]})
                examples += [(seed, r, c, p) for r, c, p in m["picks"] if c != p]
        if t_star is None:
            ops.append({"seed": seed, "threshold": None})
    return per_t, ops, examples


def sweep(src: str, dst: str, kind: str = "ngram", n_seeds: int = 20):
    with open(src, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    per_t, ops, examples = run_splits(rows, kind, n_seeds)

    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold"] + [f"{k}_{s}" for k in KEYS for s in ("mean", "min", "max")])
        for t in THRESHOLDS:
            w.writerow([t] + [round(fn(per_t[t][k]), 4) for k in KEYS for fn in (st.mean, min, max)])
    opath = dst.rsplit(".", 1)[0] + "_operating.csv"
    with open(opath, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "threshold"] + KEYS + ["share"])
        w.writeheader()
        for o in ops:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
    xpath = dst.rsplit(".", 1)[0] + "_price_diff.csv"
    with open(xpath, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "question", "task", "green_choice", "green_ok", "green_wh",
                    "price_choice", "price_ok", "price_wh"])
        for seed, r, c, p in examples:
            w.writerow([seed, r["question"], r["task"], c, r[f"{c}_ok"], round(wh(c, r[f"{c}_tokens"]), 4),
                        p, r[f"{p}_ok"], round(wh(p, r[f"{p}_tokens"]), 4)])

    print(f"예측기 {kind} · 데이터 {len(rows)}개 · 시드 {n_seeds}개 (학습 {len(rows) // 2} / 검증 {len(rows) - len(rows) // 2})")
    print("검증 절반 성능, 시드 평균 [최소~최대]. 상대품질 = 라우터 통과율 / 대형 모델(간결) 통과율")
    print(f"{'기준':>5} {'상대품질':>18} {'전력절감':>18} {'간결지시':>7} {'모델선택':>7} {'가격라우터와다름':>8}")
    for t in THRESHOLDS:
        a = per_t[t]
        print(f"{t:>5.2f} {st.mean(a['quality_kept']) * 100:>6.1f}% [{min(a['quality_kept']) * 100:>3.0f}~"
              f"{max(a['quality_kept']) * 100:>3.0f}] {st.mean(a['energy_saving']) * 100:>6.1f}% "
              f"[{min(a['energy_saving']) * 100:>3.0f}~{max(a['energy_saving']) * 100:>3.0f}] "
              f"{st.mean(a['saving_length_cap']) * 100:>6.1f}% {st.mean(a['saving_model_select']) * 100:>6.1f}%"
              f" {st.mean(a['differs_from_price']) * 100:>8.1f}%")
    summarize(kind, ops)
    print(f"\n저장: {dst}, {opath}, {xpath}")
    return ops


def summarize(kind, ops):
    chosen = [o for o in ops if o["threshold"] is not None]
    print(f"\n[{kind}] 시드별 선택 임계값 (학습 OOF 로 선택, 목표 상대품질 {TARGET_QUALITY:.0%}): "
          f"{[o['threshold'] for o in ops]}")
    if not chosen:
        return
    for k in ("quality_kept", "quality_abs", "energy_saving", "saving_length_cap", "saving_model_select",
              "price_quality_kept", "price_energy_saving", "differs_from_price"):
        v = [o[k] for o in chosen]
        print(f"  운영 지점 {k:<22} 평균 {st.mean(v) * 100:6.1f}%  [{min(v) * 100:.1f} ~ {max(v) * 100:.1f}]")
    print(f"  검증에서 목표 미달인 시드: {sum(o['quality_kept'] < TARGET_QUALITY for o in chosen)}/{len(chosen)}")
    ids = [m["id"] for m in config.MODELS]
    print("  모델별 선택 비율: " + ", ".join(
        f"{i} {st.mean(o['share'].get(i, 0) for o in chosen) * 100:.0f}%" for i in ids))


def compare(src: str, n_seeds: int = 20):
    """예측기 네 종류를 같은 시드로 비교한다."""
    from predictors import KINDS
    with open(src, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for kind in KINDS:
        _, ops, _ = run_splits(rows, kind, n_seeds)
        out[kind] = ops
        summarize(kind, ops)
    print(f"\n{'예측기':<16}{'선택됨':>7}{'상대품질':>10}{'범위':>14}{'전력절감':>10}{'범위':>14}{'목표미달':>9}")
    for kind, ops in out.items():
        ch = [o for o in ops if o["threshold"] is not None]
        if not ch:
            print(f"{kind:<16}{0:>7}")
            continue
        q = [o["quality_kept"] * 100 for o in ch]
        e = [o["energy_saving"] * 100 for o in ch]
        print(f"{kind:<16}{len(ch):>4}/{len(ops):<3}{st.mean(q):>9.1f}%{f'[{min(q):.0f}~{max(q):.0f}]':>14}"
              f"{st.mean(e):>9.1f}%{f'[{min(e):.0f}~{max(e):.0f}]':>14}{sum(x < TARGET_QUALITY * 100 for x in q):>6}/{len(ch)}")


def ladder_eval(n_seeds: int = 20):
    """사다리 + 학습된 건너뛰기를 반반 나눠 평가한다. 건너뛰기 기준은 학습 절반의 OOF 로만 고른다."""
    import feedback
    import ladder
    from predictors import KINDS
    rows = [r for r in feedback.labelled_rows() if feedback.has_ladder(r)]
    print(f"사다리 {config.LADDER} · 라벨 {len(rows)}개 · 시드 {n_seeds}개 · 검증 절반 성능 (평균 [최소~최대])")
    print("가정: 사용자는 틀린 답마다 재요청. 전력에는 실패한 시도 포함. 상대품질 = 정답 수 / 대형 모델(간결) 정답 수")
    hdr = f"{'':<24}{'전력절감':>18}{'재요청/100건':>18}{'상대품질':>10}{'건너뜀':>8}"
    print(hdr)

    def line(name, ms):
        e = [m["energy_saving"] * 100 for m in ms]
        rt = [m["retries_per_100"] for m in ms]
        print(f"{name:<24}{st.mean(e):>7.1f}% [{min(e):>3.0f}~{max(e):>3.0f}]{st.mean(rt):>8.1f} [{min(rt):>3.0f}~{max(rt):>3.0f}]"
              f"{st.mean(m['quality_kept'] for m in ms) * 100:>9.1f}%{st.mean(m['skipped_share'] for m in ms) * 100:>7.0f}%")

    splits = []
    for seed in range(n_seeds):
        rs = rows[:]
        random.Random(seed).shuffle(rs)
        splits.append((rs[:len(rs) // 2], rs[len(rs) // 2:]))
    line("건너뛰기 없음", [ladder.simulate(te) for _, te in splits])
    line("항상 대형부터(비교)", [ladder.simulate(te, ladder=[config.LADDER[-1]]) for _, te in splits])
    for kind in KINDS:
        ms, skips = [], []
        for seed, (tr, te) in enumerate(splits):
            skip, _ = feedback.choose_skip(tr, kind, seed=seed)
            pred = feedback.build(tr, [], kind)
            ms.append(ladder.simulate(te, pred, skip))
            skips.append(skip)
        line(f"학습된 건너뛰기 {kind}", ms)
        print(f"{'':<24}선택된 기준: {sorted(set(skips))} (0 = 건너뛰지 않음이 최선이었던 시드 {skips.count(0.0)}/{n_seeds})")
    half = [ladder.simulate(te, notice=0.5, seed=i) for i, (_, te) in enumerate(splits)]
    line("없음, 절반만 재요청", half)


# ---------------------------------------------------------------- plot / audit
def plot(src: str, png: str, op_src: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    with open(src, encoding="utf-8") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    op_src = op_src or src.rsplit(".", 1)[0] + "_operating.csv"
    with open(op_src, encoding="utf-8") as f:
        ops = [r for r in csv.DictReader(f) if r["threshold"]]

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=160)
    x = [r["quality_kept_mean"] * 100 for r in rows]
    y = [r["energy_saving_mean"] * 100 for r in rows]
    ax.plot(x, y, "-o", color="#1F6B4A", ms=4, lw=1.6, label="Green Router (validation half, mean of seeds)")
    for r, xi, yi in zip(rows, x, y):
        if r["threshold"] in (0.5, 0.8, 0.9, 0.95, 1.0):
            ax.annotate(f"t={r['threshold']:g}", (xi, yi), textcoords="offset points", xytext=(5, 4),
                        fontsize=7, color="#555")
    capq = st.mean(r["quality_cap_only_mean"] for r in rows) * 100
    caps = st.mean(r["saving_length_cap_mean"] for r in rows) * 100
    ax.plot([capq], [caps], "s", color="#888", ms=7, label="Concise instruction only (large model)")
    if ops:
        oq = [float(o["quality_kept"]) * 100 for o in ops]
        os_ = [float(o["energy_saving"]) * 100 for o in ops]
        ax.scatter(oq, os_, s=14, color="#D9822B", alpha=0.45, label="Operating point per seed")
        ax.plot([st.mean(oq)], [st.mean(os_)], "*", color="#D9822B", ms=16, mec="#7a4310",
                label=f"Operating point mean ({st.mean(oq):.1f}%, {st.mean(os_):.1f}%)")
    ax.axvline(TARGET_QUALITY * 100, color="#B03A2E", ls="--", lw=1, label="95% quality target")
    ax.set_xlabel("Quality kept vs. unrestricted large model (%)")
    ax.set_ylabel("Energy saving vs. large-model baseline (%)")
    ax.set_title("Green Router: quality vs. energy saving (n=50, 20 random splits)", fontsize=10)
    ax.set_xlim(min(min(x), capq, 50) - 3, 101)
    ax.set_ylim(min(0, min(y)) - 2, 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(png)
    print("저장:", png)


def audit(jpath: str, n: int = 25, seed: int = 42):
    with open(jpath, encoding="utf-8") as f:
        js = [json.loads(l) for l in f]
    pick = random.Random(seed).sample(js, min(n, len(js)))
    cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
    print("| # | 질문 | 모델 | 답변 A (기준, 대형·제한 없음) | 답변 B (판정 대상) | 판정 |")
    print("|---|---|---|---|---|---|")
    for i, j in enumerate(pick, 1):
        print(f"| {i} | {cell(j['question'])} | {j['model']} | {cell(j['ref'])} | {cell(j['answer'])} | {j['verdict']} |")


if __name__ == "__main__":
    a = sys.argv
    if len(a) == 4 and a[1] == "label":
        label(a[2], a[3])
    elif len(a) == 4 and a[1] == "prepare":
        prepare(a[2], a[3])
    elif len(a) == 3 and a[1] == "judge_ref":
        judge_refs(a[2])
    elif len(a) == 3 and a[1] == "add":
        add_models(a[2])
    elif len(a) in (4, 5) and a[1] == "sweep":
        sweep(a[2], a[3], a[4] if len(a) == 5 else "ngram")
    elif len(a) == 2 and a[1] == "ladder":
        ladder_eval()
    elif len(a) == 3 and a[1] == "compare":
        compare(a[2])
    elif len(a) in (4, 5) and a[1] == "plot":
        plot(a[2], a[3], a[4] if len(a) == 5 else None)
    elif len(a) in (3, 4) and a[1] == "audit":
        audit(a[2], int(a[3]) if len(a) == 4 else 25)
    else:
        print(__doc__)
