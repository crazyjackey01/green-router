"""터미널 채팅. 환경 비용이 가장 낮은 모델이 먼저 답하고(사다리), 답과 절감량을 보여주고, 전부 로그에 남긴다.

  python chat.py

  한 줄 질문은 그냥 입력하고 Enter.
  여러 줄(글·코드 붙여넣기)은 첫 줄에 \"\"\" 만 입력 → 내용 붙여넣기 → 마지막 줄에 \"\"\" 만 입력.
  /retry   방금 답이 부족하면 한 단계 위 모델로 다시 답변 (이 신호가 예측기 재학습 라벨이 된다)
  /report  지금까지의 절감 집계
  /quit    종료

질문 하나가 독립된 요청이다 (이전 대화를 기억하지 않는다). 실제 사용 기록과 /retry 신호를 모으는 용도.
모은 뒤: python feedback.py retrain   (재학습)   /   python feedback.py export   (질문 내보내기)
"""
import service


def read_question() -> str | None:
    try:
        line = input("\n질문> ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if line != '"""':
        return line
    lines = []
    while True:
        try:
            nxt = input()
        except EOFError:
            break
        if nxt.strip() == '"""':
            break
        lines.append(nxt)
    return "\n".join(lines).strip()


def main():
    print(__doc__.split("\n\n")[1])
    last = None  # (request_id, messages, 이미 재요청했는지)
    while True:
        q = read_question()
        if q is None or q == "/quit":
            break
        if not q:
            continue
        if q == "/report":
            r = service.report()
            if not r["requests"]:
                print("아직 기록이 없습니다.")
            else:
                print(f"질문 {r['requests']}건 · 전력 절감률 {r['saving_rate'] * 100:.1f}% · "
                      f"탄소 {r['saved']['carbon_g']:.2f} g · 물 {r['saved']['water_ml']:.2f} mL · "
                      f"재요청률 {r['escalation_rate'] * 100:.1f}%")
            continue
        if q == "/retry":
            if last is None:
                print("다시 답할 질문이 없습니다.")
            elif last[2]:
                print("이미 가장 높은 단계(기준선 모델)의 답입니다.")
            else:
                try:
                    r = service.escalate(last[0], last[1])
                except Exception as e:
                    print(f"[오류] {type(e).__name__}: {e}")
                    continue
                if r is None:
                    print("이미 가장 높은 단계(기준선 모델)의 답입니다.")
                    last = (last[0], last[1], True)
                    continue
                more = "" if r["at_top"] else " · 아직 부족하면 /retry"
                print(f"\n{r['text']}\n\n  [{r['model_label']} 재답변 · 추가 전력 {r['extra_wh']:.3f} Wh · "
                      f"재요청으로 기록됨{more}]")
                last = (last[0], last[1], r["at_top"])
            continue
        if q.startswith("/"):
            print("명령: /retry  /report  /quit")
            continue

        msgs = [{"role": "user", "content": q}]
        try:
            r = service.chat(msgs)
        except Exception as e:
            print(f"[오류] {type(e).__name__}: {e}")
            continue
        d, s = r["decision"], r["saved"]
        print(f"\n{r['text']}\n")
        print(f"  [{d['chosen_label']} · {d['task_label']} · 출력 {r['usage']['out_tokens']}토큰 · "
              f"절감 {s['server_wh']:.3f} Wh, 탄소 {s['carbon_g']:.3f} g, 물 {s['water_ml']:.3f} mL "
              f"({'실측' if r['wh_source'] == 'measured' else '추정'} 계수) · 부족하면 /retry]")
        last = (r["request_id"], msgs, d["chosen"] == service.config.BASELINE_ID)


if __name__ == "__main__":
    main()
