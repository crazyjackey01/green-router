"""학습 라우터(learner.Learner)를 제품에 붙이는 부분: 모델 사양, 비용 계산, 라벨로 초기화, 저장·불러오기.

  python learning.py build     라벨 데이터로 초기 상태를 만들어 data/router_state.json 에 저장 (웜 스타트)
  python learning.py show      지금 상태: 종류별로 어떤 모델을 고르는지, 가격 라우터라면 무엇을 골랐을지
"""
import csv
import os
import sys
import threading

import config
from energy import wh_for
from learner import Learner

_lock = threading.Lock()
_learner = None
MODEL = {m["id"]: m for m in config.MODELS}


def specs(pool=None):
    return [{"id": i, "price_in": MODEL[i]["price_in"], "price_out": MODEL[i]["price_rel"],
             "wh_per_1k_out": MODEL[i]["wh_per_1k_out"]} for i in (pool or config.LEARN_POOL)]


def cost_of(mid: str, in_tokens: int, out_tokens: int) -> float:
    m = MODEL[mid]
    return (in_tokens * m.get("price_in", 0.0) + out_tokens * m["price_rel"]) / 1e6


def baseline_cost(in_tokens: int, baseline_out_tokens: int) -> float:
    return cost_of(config.BASELINE_ID, in_tokens, baseline_out_tokens)


def build_seeded(save_path=None) -> Learner:
    """라벨 데이터(심판 판정)로 표를 미리 채운다. 입력 토큰은 디스크에 있는 토크나이저로 추정한다."""
    import feedback
    import kinds
    ln = Learner(specs(), config.BASELINE_ID, eco_level=config.ECO_LEVEL, explore=config.EXPLORE)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(__file__), "data", "cache", "routellm_bert"))
        n_in = lambda q: len(tok(q)["input_ids"]) + 30
    except Exception:
        n_in = lambda q: len(q) // 2 + 30
    n = 0
    for r in feedback.labelled_rows():
        kind = kinds.kind_of(r["question"])
        ln.saw(kind)
        nin = n_in(r["question"])
        for mid in ln.ids:
            if r.get(f"{mid}_ok") in (None, ""):
                continue
            out = int(r[f"{mid}_tokens"])
            ln.seed(kind, mid, int(r[f"{mid}_ok"]), 1.0, cost_of(mid, nin, out), wh_for(MODEL[mid], out))
        n += 1
    ln.seeded_from = n
    if save_path:
        ln.save(save_path)
    return ln


def get() -> Learner:
    """실행 중인 학습 라우터 (없으면 저장된 상태를 읽고, 그것도 없으면 라벨로 만든다)."""
    global _learner
    with _lock:
        if _learner is None:
            if os.path.exists(config.ROUTER_STATE_PATH):
                _learner = Learner.load(config.ROUTER_STATE_PATH, eco_level=config.ECO_LEVEL, explore=config.EXPLORE)
                for sp in specs():                       # config 에 새로 넣은 모델은 빈 칸으로 추가된다
                    if sp["id"] not in _learner.ids:
                        _learner.add_model(sp)
            else:
                _learner = build_seeded(config.ROUTER_STATE_PATH)
        return _learner


def save():
    with _lock:
        if _learner is not None:
            _learner.save(config.ROUTER_STATE_PATH)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "build":
        ln = build_seeded(config.ROUTER_STATE_PATH)
        print(f"라벨 {ln.seeded_from}문항으로 초기화 → {config.ROUTER_STATE_PATH}")
    ln = get()
    s = ln.summary()
    print(f"버전 {s['version']} · 반영한 사용자 반응 {s['interactions_learned']}건 · 에코 단계 {s['eco_level']}")
    print(f"{'종류':<11}{'요청':>5}  {'고르는 모델':<12}{'가격 라우터라면':<16}" + "".join(f"{m:>11}" for m in ln.ids))
    for k, v in s["kinds"].items():
        print(f"{k:<11}{v['requests']:>5}  {s['plan'].get(k, ''):<12}{s['price_router_plan'].get(k, ''):<16}"
              + "".join(f"{v['accuracy'][m] * 100:>10.0f}%" for m in ln.ids))
    e = s["expected"]
    print(f"예상(재요청 포함, 질문 하나당): 첫 답 정확도 {e['accuracy'] * 100:.1f}% · 비용 ${e['cost']:.6f} · 전력 {e['energy']:.4f} Wh")
