"""로컬 모델 전력 실측. config.MODELS 의 wh_per_1k_out 을 실측값으로 바꾸는 데 쓴다.

  python measure.py small                 config.MODELS 의 id 로 측정
  python measure.py ollama:gemma3:27b     config 에 없는 Ollama 모델도 참고용으로 측정

측정 대상 (둘 다 '유휴 대비 증가분'만 센다):
  - GPU: nvidia-smi power.draw 를 200ms 마다 읽어 적분
  - CPU: Windows 'Energy Meter' 카운터(Intel RAPL package, 누적 pWh). WSL 에서 powershell.exe 로 읽는다.
    Ollama 가 Windows 에서 돌고, 큰 모델은 일부 레이어를 CPU 로 넘기므로 CPU 몫도 세야 한다.
빠지는 것: DRAM, 메인보드·SSD·디스플레이, 전원 어댑터 손실. 그래서 실제 벽 전력보다 낮게 나온다.
유휴 기준은 모델을 VRAM 에 올린 뒤(워밍업 후) 같은 측정 프로세스가 돌고 있는 상태에서 잰다.
"""
import shutil
import subprocess
import sys
import threading
import time

import backends
import config

PROMPTS = ["대한민국의 수도와 그 역사에 대해 설명해줘", "파이썬 리스트와 튜플의 차이를 설명해줘",
           "기후변화의 원인을 정리해줘", "좋은 발표 자료를 만드는 방법을 알려줘"]

PS_LOOP = ("while($true){$v=(Get-Counter '\\Energy Meter(rapl_package0_pkg)\\Energy')"
           ".CounterSamples[0].RawValue; [Console]::Out.WriteLine($v); [Console]::Out.Flush();"
           " Start-Sleep -Milliseconds 500}")


class Stream:
    """외부 프로세스가 한 줄씩 내는 숫자를 (도착 시각, 값) 으로 모은다."""

    def __init__(self, cmd):
        self.samples = []
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                self.samples.append((time.time(), sum(float(x) for x in line.split(",") if x.strip())))
            except ValueError:
                pass

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s[0] <= t1]

    def stop(self):
        self.p.kill()


def gpu_joules(samples, idle_w):
    return sum((t2 - t1) * max(0.0, (w1 + w2) / 2 - idle_w)
               for (t1, w1), (t2, w2) in zip(samples, samples[1:]))


def cpu_rate_w(samples):
    """누적 pWh 카운터 → 평균 전력(W)."""
    (t0, e0), (t1, e1) = samples[0], samples[-1]
    return (e1 - e0) * 1e-12 * 3600 / (t1 - t0)


def resolve(arg):
    if arg.startswith("ollama:"):
        return {"id": arg, "backend": "ollama", "model": arg.split(":", 1)[1], "tier": 0}
    return next(m for m in config.MODELS if m["id"] == arg)


def measure(arg: str, rounds: int = 3, idle_s: float = 20.0):
    model = resolve(arg)
    assert model["backend"] == "ollama", "API 모델은 실측할 수 없다 (EcoLogits 추정값 사용)"
    print(f"모델 {model['model']} 워밍업 (로딩 전력은 제외)")
    backends.call(model, [{"role": "user", "content": "안녕"}], 10)

    gpu = Stream(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "200"])
    cpu = Stream([shutil.which("powershell.exe") or "powershell.exe", "-NoProfile", "-Command", PS_LOOP])
    time.sleep(4)  # 두 스트림이 안정될 때까지
    t0 = time.time()
    time.sleep(idle_s)
    t1 = time.time()
    g_idle = gpu.window(t0, t1)
    idle_gpu_w = sum(w for _, w in g_idle) / len(g_idle)
    idle_cpu_w = cpu_rate_w(cpu.window(t0, t1))
    print(f"유휴: GPU {idle_gpu_w:.1f} W, CPU 패키지 {idle_cpu_w:.1f} W")

    results = []
    for r in range(rounds):
        tokens, a = 0, time.time()
        for p in PROMPTS:
            tokens += backends.call(model, [{"role": "user", "content": p}], 300)["out_tokens"]
        time.sleep(1.5)  # 마지막 CPU 샘플이 들어오도록
        b = time.time()
        g = gpu_joules(gpu.window(a, b), idle_gpu_w)
        cs = cpu.window(a - 0.6, b)
        c = max(0.0, (cpu_rate_w(cs) - idle_cpu_w) * (cs[-1][0] - cs[0][0]))
        gwh, cwh = g / 3600, c / 3600
        results.append((tokens, gwh, cwh, b - a))
        print(f"  라운드 {r + 1}: {tokens} 토큰, {b - a:.1f}s, GPU {gwh / tokens * 1000:.3f} + "
              f"CPU {cwh / tokens * 1000:.3f} = {(gwh + cwh) / tokens * 1000:.3f} Wh/1k")
    gpu.stop()
    cpu.stop()

    tok = sum(x[0] for x in results)
    g = sum(x[1] for x in results) / tok * 1000
    c = sum(x[2] for x in results) / tok * 1000
    per = [(x[1] + x[2]) / x[0] * 1000 for x in results]
    print(f"합계: {tok} 토큰, {tok / sum(x[3] for x in results):.1f} tok/s")
    print(f"wh_per_1k_out = {g + c:.3f}  (GPU {g:.3f} + CPU {c:.3f}; 라운드 범위 {min(per):.3f}~{max(per):.3f})")
    print("config.py 에 넣고 measured=True 로")


if __name__ == "__main__":
    measure(sys.argv[1] if len(sys.argv) > 1 else "small")
