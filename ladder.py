"""사다리: 환경 비용이 낮은 모델부터 답하고, 재요청마다 한 단계씩 올라간다.

시작 단계는 기본이 맨 아래. 예측기가 "이 모델은 이 질문에 부족할 것"이라고 확신하면
(충분할 확률 < skip_below) 그 단계를 건너뛴다. 마지막 단계(기준선 모델)는 항상 허용된다.
"""
import random

import config
from energy import wh_for

MODEL = {m["id"]: m for m in config.MODELS}


def start_step(question: str, predictor, skip_below: float, ladder=None) -> int:
    ladder = ladder or config.LADDER
    if predictor is None or skip_below <= 0:
        return 0
    p = predictor.p_sufficient(question)
    for k, mid in enumerate(ladder[:-1]):
        if p.get(mid, 1.0) >= skip_below:      # 라벨이 없어 예측이 없는 모델은 건너뛰지 않는다
            return k
    return len(ladder) - 1


def simulate(rows, predictor=None, skip_below: float = 0.0, notice: float = 1.0, ladder=None, seed: int = 0):
    """라벨 데이터로 사다리를 재생한다. 사용자는 답이 틀렸을 때 notice 확률로 재요청한다고 가정.
    전력에는 실패한 시도까지 모두 더한다. 기준선은 대형 모델의 제한 없는 답."""
    ladder = ladder or config.LADDER
    top = config.BASELINE_ID        # 전력·품질 기준은 사다리 구성과 무관하게 항상 기준선 모델
    rng = random.Random(seed)
    base = tot = wasted = 0.0
    ok = ok_top = retries = skipped = first_ok = 0
    for r in rows:
        base += wh_for(MODEL[top], int(r["ref_tokens"]))
        ok_top += int(r[f"{top}_ok"])
        k = start_step(r["question"], predictor, skip_below, ladder)
        skipped += k > 0
        first = True
        while True:
            mid = ladder[k]
            e = wh_for(MODEL[mid], int(r[f"{mid}_tokens"]))
            good = int(r[f"{mid}_ok"])
            tot += e
            if first:
                first_ok += good
                first = False
            if good or k == len(ladder) - 1 or rng.random() > notice:
                ok += good
                break
            wasted += e
            retries += 1
            k += 1
    n = len(rows)
    return {"n": n, "correct": ok / n, "quality_kept": ok / max(ok_top, 1), "energy_saving": (base - tot) / base,
            "retries_per_100": retries / n * 100, "first_answer_correct": first_ok / n,
            "skipped_share": skipped / n, "wasted_share_of_used": wasted / tot if tot else 0.0}
