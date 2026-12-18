"""서버 없이 흐름을 확인하는 CLI.

  GR_MOCK=1 python demo.py                  예시 질문 몇 개를 돌리고 집계를 출력
  GR_MOCK=1 python demo.py "질문 내용"       질문 하나의 결정 표를 출력
"""
import sys

import service


def show(question: str):
    r = service.chat([{"role": "user", "content": question}])
    d = r["decision"]
    print(f"\n질문: {question}")
    print(f"유형: {d['task_label']} · 예상 길이 {d['max_tokens']}토큰 · 품질 기준 {d['threshold']}")
    print(f"{'모델':<22}{'품질예측':>8}{'전력Wh':>9}{'탄소g':>8}{'물mL':>8}{"$/1M":>6}  판정")
    for c in d["candidates"]:
        mark = "선택" if c["id"] == d["chosen"] else ("통과" if c["passes"] else "탈락")
        print(f"{c['label']:<22}{c['p_sufficient']:>8.2f}{c['est_wh']:>9.3f}"
              f"{c['est_carbon_g']:>8.3f}{c['est_water_ml']:>8.3f}{c["price_rel"]:>6.2f}  {mark}")
    if d["chosen"] != d["price_router_would_choose"]:
        print(f"  가격 기준 라우터였다면: {d['price_router_would_choose']}")
    s = r["saved"]
    print(f"  절감: {s['server_wh']:.3f} Wh · 탄소 {s['carbon_g']:.3f} g · 물 {s['water_ml']:.3f} mL ({r['wh_source']})")


if __name__ == "__main__":
    qs = sys.argv[1:] or [
        "아래 글을 세 줄로 요약해줘",
        "이 문장 영어로 번역해줘: 내일 회의는 3시입니다",
        "다익스트라 알고리즘 파이썬으로 구현하고 시간복잡도 증명해줘",
        "레포트 서론 문장 좀 다듬어줘",
    ]
    for q in qs:
        show(q)
    rep = service.report()
    print(f"\n누적 {rep['requests']}건 · 전력 절감률 {rep['saving_rate'] * 100:.1f}% · "
          f"탄소 {rep['saved']['carbon_g']:.2f} g · 물 {rep['saved']['water_ml']:.2f} mL")
