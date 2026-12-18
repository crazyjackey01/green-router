"""질문 하나에 대해 라우터가 무엇을 고르는지 보여준다 (모델은 부르지 않는다).

  python route_demo.py "√2가 무리수임을 증명해줘"

종류, 가격 라우터(에코 단계 0)라면 고를 모델, 각 에코 단계가 고르는 모델, 그 모델의 이 종류 정확도·비용·전력 추정치.
"""
import sys

import kinds
import learning

LABEL = {0: "0 (가격만 = 일반 가격 라우터)", 1: "1", 2: "2 (자동)", 3: "3", 4: "4 (전력 최우선)"}


def show(question: str):
    ln = learning.get()
    kind = kinds.kind_of(question)
    print(f"\n질문: {question[:70]}")
    print(f"종류: {kind}  (종류 나누기: {kinds.mode()}, 이 종류의 요청 {ln.kinds.get(kind, {}).get('n', 0)}건에서 배움)")
    print(f"{'에코 단계':<30}{'고르는 모델':<12}{'정확도':>8}{'비용 $':>11}{'전력 Wh':>10}   재요청 순서")
    for lv in (0, 1, 2, 3, 4):
        m = ln.plan(lv)[0].get(kind) or ln.ids[0]
        c, e = ln.cost_energy(kind, m)
        print(f"{LABEL[lv]:<30}{m:<12}{ln.acc(kind, m) * 100:>7.0f}%{c:>11.6f}{e:>10.4f}   {' → '.join(ln.escalation(kind, m, lv)) or '-'}")
    print("이 종류에서 모델별 추정:", "  ".join(f"{m} {ln.acc(kind, m) * 100:.0f}%" for m in ln.ids))


if __name__ == "__main__":
    for q in sys.argv[1:] or ["이 문장 영어로 번역해줘: 오늘 날씨가 좋네요", "√2가 무리수임을 증명해줘", "탄소중립이 뭐야"]:
        show(q)
