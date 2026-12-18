"""웹 프레임워크와 무관한 서비스 로직. app.py(FastAPI)와 demo.py(CLI)가 함께 쓴다."""
import random

import backends
import checker
import config
import db
import kinds
import ladder
import learning
from energy import footprint, saving, wh_for
from router import QualityPredictor, decide, detect_task

_predictor = None


def predictor():
    """보정된 모델별 예측기(feedback.py retrain 이 저장)가 있으면 그것을, 없으면 옛 등급 예측기를 쓴다."""
    global _predictor
    if _predictor is None:
        import os
        if os.path.exists(config.PREDICTOR_PATH):
            import joblib
            _predictor = joblib.load(config.PREDICTOR_PATH)
        else:
            _predictor = QualityPredictor(config.TRAIN_PATH if os.path.exists(config.TRAIN_PATH)
                                          else config.SEED_PATH)
    return _predictor


def _calibrated() -> bool:
    return hasattr(predictor(), "kind")      # 모델별 예측기인지 (옛 예측기는 사다리 건너뛰기에 쓰지 않는다)


def _model(model_id: str) -> dict:
    return next(m for m in config.MODELS if m["id"] == model_id)


def route_only(question: str, threshold: float | None = None) -> dict:
    return decide(question, predictor(), threshold)


def _resolve_silent(ln, user):
    """이 사용자의 이전 질문 중 아무 반응이 없던 것은 '침묵'으로 반영한다 (다음 질문으로 넘어갔다는 뜻)."""
    for r in db.pending(user):
        cp = base = None
        if config.USE_CHECKER and r.get("answer"):
            cp, base = checker.p_sufficient(r["question"], r["answer"], r["chosen"])
        if r["chosen"] in ln.ids:
            ln.feedback(r["kind"], r["chosen"], "silent", checker_p=cp, checker_base=base or 0.75)
        db.set_fields(r["id"], fb="silent", checker_p=cp)


def chat(messages: list, threshold: float | None = None, user: str | None = None) -> dict:
    """결정 → 모델 호출 → 비용·전력 계산 → 로그 (학습 모드에서는 표도 갱신)."""
    question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    learn = config.MODE == "learn"
    kind, explored, ln = None, False, None
    if learn:
        ln = learning.get()
        kind = kinds.kind_of(question)
        _resolve_silent(ln, user)
        ln.saw(kind)
        mid, explored = ln.choose(kind)
        table_choice, pref_p = mid, None
        if config.USE_PREFERENCE and not explored:      # 질문별 선호 분류기. 실패하면 표의 선택을 그대로 쓴다
            import preference
            pm, pref_p = preference.pick(question, kind, ln)
            mid = pm or mid
        d = decide(question, predictor(), 0.0)          # 후보 표(예상 전력·가격) 표시용
        d.update({"router": "preference" if pref_p else "table", "table_would_choose": table_choice,
                  "predicted_acceptance": {m: round(v, 3) for m, v in (pref_p or {}).items()},
                  "mode": "learn", "kind": kind, "eco_level": ln.eco_level, "explore": explored,
                  "chosen": mid, "chosen_label": _model(mid)["label"], "threshold": 0.0,
                  "ladder": [mid] + ln.escalation(kind, mid), "learner_version": ln.version,
                  "price_router_would_choose": ln.price_router_choice(kind)})
    elif config.MODE == "ladder":
        # 후보 표(예상 전력·가격)는 decide 로 만들고, 고르는 것은 사다리 규칙이 한다.
        d = decide(question, predictor(), 0.0)
        k = ladder.start_step(question, predictor() if _calibrated() else None, config.SKIP_BELOW)
        d.update({"mode": "ladder", "ladder": config.LADDER, "step": k, "skip_below": config.SKIP_BELOW,
                  "chosen": config.LADDER[k], "threshold": config.SKIP_BELOW,
                  "chosen_label": _model(config.LADDER[k])["label"]})
    else:
        d = decide(question, predictor(), threshold)
    d["style"] = random.choice(["concise", "sufficient"]) if config.STYLE == "ab" else config.STYLE
    m = _model(d["chosen"])
    out = backends.call(m, messages, m.get("max_out", config.SAFETY_MAX_TOKENS), style=d["style"])
    model_wh = wh_for(m, out["out_tokens"])
    # 라우팅 자체의 전력도 사용량에 넣는다 (실측값, config.ROUTER_OVERHEAD_WH).
    oh = config.ROUTER_OVERHEAD_WH
    router_wh = (oh["table"] + (oh["preference"] if d.get("router") == "preference" else 0.0)
                 + (oh["checker"] if config.USE_CHECKER else 0.0)) if learn else 0.0
    d["router_overhead_wh"] = router_wh
    actual_wh = model_wh + router_wh
    cost = learning.cost_of(m["id"], out["in_tokens"], out["out_tokens"])
    base_cost = learning.baseline_cost(out["in_tokens"], config.TASKS[d["task"]]["baseline_tokens"])
    source = "measured" if m["measured"] else "estimated"
    rid = db.log(question, d, out["in_tokens"], out["out_tokens"], actual_wh, source, user)
    db.set_fields(rid, kind=kind, explore=int(explored), cost_usd=cost, baseline_cost_usd=base_cost,
                  learner_version=ln.version if ln else None, answer=out["text"] if learn else None)
    if learn:
        ln.observe_usage(kind, m["id"], cost, model_wh)     # 표에는 모델의 전력만 (라우팅 전력은 모델과 무관)
        learning.save()
    return {"request_id": rid, "text": out["text"], "decision": d,
            "usage": {"in_tokens": out["in_tokens"], "out_tokens": out["out_tokens"]},
            "actual": footprint(actual_wh), "saved": saving(d["baseline_wh_est"], actual_wh),
            "wh_source": source, "cost_usd": cost, "baseline_cost_usd": base_cost}


def escalate(request_id: int, messages: list) -> dict | None:
    """사용자가 답이 부족하다고 했을 때 한 단계 올라가 다시 답한다. 이 신호로 라우터가 배운다.
    더 올라갈 모델이 없으면 None."""
    req = db.request(request_id) or {}
    st = db.steps(request_id)
    current = st[-1]["model"] if st else req.get("chosen")
    if current is None:
        return None
    tried = [x["model"] for x in st] or [current]
    learn = config.MODE == "learn" and req.get("kind")
    if learn:
        ln, kind = learning.get(), req["kind"]
        if req.get("fb") is None and len(tried) == 1 and current in ln.ids:
            ln.feedback(kind, current, "retry")          # 첫 답에 대한 반응만 정확도 표에 넣는다
            db.set_fields(request_id, fb="retry")
        chain = [x for x in ln.escalation(kind, current) if x not in tried]
        if not chain:
            learning.save()
            return None
        nxt = chain[0]
        at_top = not [x for x in ln.escalation(kind, nxt) if x not in tried + [nxt]]
    else:
        lad = config.LADDER
        if current == lad[-1]:
            return None
        nxt = lad[lad.index(current) + 1] if current in lad and config.MODE == "ladder" else lad[-1]
        at_top = nxt == lad[-1]
    m = _model(nxt)
    style = req.get("style")                             # 재요청도 첫 답과 같은 지시로
    out = backends.call(m, messages, m.get("max_out", config.SAFETY_MAX_TOKENS), style=style)
    extra = wh_for(m, out["out_tokens"])
    cost = learning.cost_of(nxt, out["in_tokens"], out["out_tokens"])
    step = db.add_step(request_id, nxt, out["in_tokens"], out["out_tokens"], extra)
    db.add_cost(request_id, cost)
    if learn:
        ln.observe_usage(kind, nxt, cost, extra)
        learning.save()
    return {"text": out["text"], "extra_wh": extra, "extra_cost_usd": cost, "model": nxt, "model_label": m["label"],
            "step": step, "at_top": at_top, "usage": {"in_tokens": out["in_tokens"], "out_tokens": out["out_tokens"]}}


def mark_ok(request_id: int):
    """'충분해요': 첫 답에 대한 것이면 그 (종류, 모델)의 성공으로 배운다."""
    db.mark_ok(request_id)
    req = db.request(request_id) or {}
    if config.MODE == "learn" and req.get("kind") and req.get("fb") is None and not req.get("escalated"):
        ln = learning.get()
        if req["chosen"] in ln.ids:
            ln.feedback(req["kind"], req["chosen"], "ok")
            learning.save()
        db.set_fields(request_id, fb="ok")


def report() -> dict:
    """ESG 리포트용 집계."""
    rs = db.rows(100000)
    n = len(rs)
    if n == 0:
        return {"requests": 0}
    base = sum(r["baseline_wh"] for r in rs)
    act = sum(r["actual_wh"] for r in rs)
    by_model = {}
    for r in rs:
        by_model[r["chosen"]] = by_model.get(r["chosen"], 0) + 1
    return {
        "requests": n,
        "baseline": footprint(base), "actual": footprint(act), "saved": saving(base, act),
        "saving_rate": (base - act) / base if base else 0.0,
        "escalation_rate": sum(r["escalated"] > 0 for r in rs) / n,      # 한 번이라도 재요청한 질문의 비율
        "retries_per_100": sum(r["escalated"] for r in rs) / n * 100,     # 재요청 횟수 (질문 100건당)
        "satisfied_rate": sum(bool(r.get("satisfied")) for r in rs) / n,   # '충분해요'를 누른 질문의 비율
        "by_style": {sty: {"requests": len(x), "retried_share": sum(r["escalated"] > 0 for r in x) / len(x),
                           "satisfied_share": sum(bool(r.get("satisfied")) for r in x) / len(x),
                           "mean_out_tokens": sum(r["out_tokens"] for r in x) / len(x),
                           "saving_rate": 1 - sum(r["actual_wh"] for r in x) / max(sum(r["baseline_wh"] for r in x), 1e-9)}
                     for sty in ("concise", "sufficient") for x in [[r for r in rs if r.get("style") == sty]] if x},
        "cost_usd": sum(r.get("cost_usd") or 0 for r in rs),
        "baseline_cost_usd": sum(r.get("baseline_cost_usd") or 0 for r in rs),
        "cost_saving_rate": 1 - sum(r.get("cost_usd") or 0 for r in rs) / max(sum(r.get("baseline_cost_usd") or 0 for r in rs), 1e-12),
        "explored_share": sum(bool(r.get("explore")) for r in rs) / n,
        "learning": learning.get().summary() if config.MODE == "learn" else None,
        "eco_level": config.ECO_LEVEL,
        "mode": config.MODE, "ladder": config.LADDER, "skip_below": config.SKIP_BELOW,
        "differs_from_price_router": sum(r["chosen"] != r["price_choice"] for r in rs) / n,
        "share_by_model": {k: v / n for k, v in by_model.items()},
        "estimated_share": sum(r["wh_source"] == "estimated" for r in rs) / n,
        "coefficients": config.COEF,
        "note": "baseline 은 대형 모델이 제한 없이 답했을 때의 추정값. actual 에는 재요청으로 쓴 전력이 모두 포함된다.",
    }
