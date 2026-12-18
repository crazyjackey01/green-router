"""로컬 모델이 질문에 답하는 동안, 답 하나하나의 실제 전력(GPU + CPU 패키지)을 잰다.

  python measure_answers.py --models gemma3:1b,exaone3.5:2.4b,llama3.1:8b,gemma3:12b --n 100

질문: data/measured/questions_en.json (정답 키가 있는 영어 벤치마크: MMLU 객관식, GSM8K 수학).
결과: data/measured/answers.jsonl 에 (모델, 질문)마다 한 줄 — 정답 여부, 토큰, 시간, GPU Wh, CPU Wh.
이미 있는 (모델, 질문)은 건너뛴다. 로딩 전력은 제외(워밍업 후 측정), 유휴 전력은 뺀다.
측정 범위: GPU(nvidia-smi) + CPU 패키지(Intel RAPL). RAM·화면·어댑터 손실은 포함되지 않는다.
"""
import argparse
import json
import os
import re
import shutil
import time

import numpy as np

import backends
from measure import PS_LOOP, Stream

DIR = os.path.join(os.path.dirname(__file__), "data", "measured")


def parse(source: str, text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if source == "mmlu":
        m = re.findall(r"Answer\s*[:：]\s*[\*\(\[\s]*([A-D])\b", text)
        return m[-1] if m else None
    m = re.findall(r"Answer\s*[:：]\s*[\*\$\s]*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", text)
    return m[-1].replace(",", "") if m else None


def is_correct(source: str, got, key: str) -> bool:
    if got is None:
        return False
    if source == "mmlu":
        return got == key
    try:
        return abs(float(got) - float(key)) < 1e-6
    except ValueError:
        return False


def gpu_wh(gpu: Stream, t0: float, t1: float, idle_w: float) -> float:
    s = [x for x in gpu.samples if t0 - 1 <= x[0] <= t1 + 1]
    if len(s) < 2:
        return 0.0
    grid = np.arange(t0, t1, 0.05)
    w = np.interp(grid, [x[0] for x in s], [x[1] for x in s])
    return float(np.maximum(w - idle_w, 0).mean() * (t1 - t0) / 3600) if len(grid) else 0.0


def cpu_cum_wh(cpu: Stream, t: float) -> float:
    """누적 에너지 카운터(pWh)를 시각 t 에서 보간해 Wh 로."""
    s = cpu.samples[-4000:]
    return float(np.interp(t, [x[0] for x in s], [x[1] for x in s]) * 1e-12)


def cpu_wh(cpu: Stream, t0: float, t1: float, idle_w: float) -> float:
    return max(0.0, cpu_cum_wh(cpu, t1) - cpu_cum_wh(cpu, t0) - idle_w * (t1 - t0) / 3600)


def idle(gpu: Stream, cpu: Stream, seconds: float):
    t0 = time.time()
    time.sleep(seconds)
    t1 = time.time()
    time.sleep(1.2)   # 마지막 CPU 샘플이 들어오도록
    g = [w for t, w in gpu.samples if t0 <= t <= t1]
    return sum(g) / len(g), (cpu_cum_wh(cpu, t1) - cpu_cum_wh(cpu, t0)) * 3600 / (t1 - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(DIR, "answers.jsonl"))
    ap.add_argument("--deadline-min", type=float, default=0, help="이 시간(분)이 지나면 남은 질문을 건너뛴다. 0 = 제한 없음")
    a = ap.parse_args()
    qs = json.load(open(os.path.join(DIR, "questions_en.json"), encoding="utf-8"))[:a.n]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {(j["model"], j["id"]) for j in map(json.loads, f)}
    start = time.time()
    gpu = Stream(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "200"])
    cpu = Stream([shutil.which("powershell.exe") or "powershell.exe", "-NoProfile", "-Command", PS_LOOP])
    time.sleep(5)
    with open(a.out, "a", encoding="utf-8") as out:
        for name in a.models.split(","):
            todo = [q for q in qs if (name, q["id"]) not in done]
            if not todo:
                print(f"{name}: 이미 완료", flush=True)
                continue
            model = {"id": name, "backend": "ollama", "model": name, "tier": 0}
            t = time.time()
            # 로딩 + 첫 생성의 초기화 비용을 측정에서 빼기 위해, 실제와 비슷한 길이로 두 번 미리 돌린다.
            for _ in range(2):
                backends.call(model, [{"role": "user", "content": "Explain briefly why the sky is blue, then finish with a line 'Answer: A'."}], 120, concise=False)
            idle_g, idle_c = idle(gpu, cpu, 15)
            print(f"{name}: 로딩·워밍업 {time.time() - t - 16:.0f}s, 유휴 GPU {idle_g:.1f} W / CPU {idle_c:.1f} W, 질문 {len(todo)}개", flush=True)
            ok = tok = 0
            wh = 0.0
            for i, q in enumerate(todo, 1):
                if a.deadline_min and (time.time() - start) / 60 > a.deadline_min:
                    print(f"{name}: 시간 제한으로 {i - 1}개에서 중단", flush=True)
                    break
                t0 = time.time()
                r = backends.call(model, [{"role": "user", "content": q["prompt"]}], a.max_tokens, concise=False)
                t1 = time.time()
                time.sleep(0.7)   # CPU 누적 카운터의 다음 샘플을 기다린다 (보간용)
                got = parse(q["source"], r["text"])
                row = {"model": name, "id": q["id"], "source": q["source"], "subject": q["subject"],
                       "correct": is_correct(q["source"], got, q["answer"]), "parsed": got, "key": q["answer"],
                       "in_tokens": r["in_tokens"], "out_tokens": r["out_tokens"], "truncated": r["truncated"],
                       "seconds": round(t1 - t0, 3), "gpu_wh": round(gpu_wh(gpu, t0, t1, idle_g), 6),
                       "cpu_wh": round(cpu_wh(cpu, t0, t1, idle_c), 6), "idle_gpu_w": round(idle_g, 2),
                       "idle_cpu_w": round(idle_c, 2), "text": r["text"]}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                ok += row["correct"]; tok += row["out_tokens"]; wh += row["gpu_wh"] + row["cpu_wh"]
                if i % 10 == 0 or i == len(todo):
                    print(f"  {name} {i}/{len(todo)}  정답 {ok}/{i}  평균 {tok / i:.0f}토큰  {wh / i * 1000:.2f} mWh/답  "
                          f"{(time.time() - start) / 60:.1f}분 경과", flush=True)
    gpu.stop(); cpu.stop()
    print("끝", flush=True)


if __name__ == "__main__":
    main()
