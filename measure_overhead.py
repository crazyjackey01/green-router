"""How much energy does routing itself use? Meters this laptop (GPU via nvidia-smi, CPU package via RAPL, idle
subtracted) while it does only the router's own work, with caches bypassed:

  A  table router: find the kind (keywords) and look up the plan
  B  question embedding (bge-m3 on the local GPU) - what the preference classifier adds per question
  C  classifier arithmetic after the embedding (features, prediction, choosing)
  D  answer embedding - what the answer-checker adds per answer
  E  RouteLLM BERT forward pass on CPU - the other input of the answer-checker

  python measure_overhead.py            -> results/routing_overhead.csv
"""
import csv, json, os, shutil, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import requests

import config, kinds, learning, preference
import predictors as P
from measure import PS_LOOP, Stream
from measure_answers import cpu_wh, gpu_wh, idle

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS = 25


def embed_raw(text):
    r = requests.post(f"{config.OLLAMA_URL}/api/embed", json={"model": P.EMBED_MODEL, "input": text}, timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"][0]


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "labeled_v2.csv"), encoding="utf-8")))
    qs = [r["question"] for r in rows]
    answers = [json.loads(l)["answer"] for l in open(os.path.join(HERE, "data", "labeled_v2_judgments.jsonl"), encoding="utf-8")][:400]
    answers = [a for a in answers if a.strip()]
    ln = learning.get(); clf = preference.load()
    ks = [kinds.kind_of(q) for q in qs]
    E, M = preference.question_features(qs)              # cached; used for stage C only
    embed_raw(qs[0]); P.routellm_probs("warm up " + str(time.time()))     # load both models before metering
    import torch
    tok, bert = P._bert

    def table(i):
        ln.choose(kinds.kind_of(qs[i % len(qs)]), allow_explore=False)

    def q_embed(i):
        embed_raw(qs[i % len(qs)])

    def classify(i):
        j = i % len(qs)
        p = dict(zip(clf.models, clf.proba(E[j:j + 1], M[j:j + 1], [ks[j]])[0]))
        P.meta(qs[j]); preference.route(p, ks[j], ln, clf.la, clf.lc)

    def a_embed(i):
        embed_raw(answers[i % len(answers)][:4000])

    def bert_fwd(i):
        with torch.no_grad():
            bert(**tok(qs[i % len(qs)], return_tensors="pt", truncation=True, max_length=512))

    gpu = Stream(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "200"])
    cpu = Stream([shutil.which("powershell.exe") or "powershell.exe", "-NoProfile", "-Command", PS_LOOP])
    time.sleep(6)
    out = []
    try:
        for name, fn in (("A table router (kind + plan lookup)", table), ("B question embedding (bge-m3, GPU)", q_embed),
                         ("C classifier arithmetic", classify), ("D answer embedding (bge-m3, GPU)", a_embed), ("E RouteLLM BERT forward (CPU)", bert_fwd)):
            ig, ic = idle(gpu, cpu, 12)
            t0, n = time.time(), 0
            while time.time() - t0 < SECONDS:
                fn(n); n += 1
            t1 = time.time(); time.sleep(1.5)
            g, c = gpu_wh(gpu, t0, t1, ig), cpu_wh(cpu, t0, t1, ic)
            out.append([name, n, round((t1 - t0) / n * 1000, 3), round(g / n * 1e6, 3), round(c / n * 1e6, 3), round((g + c) / n * 1e6, 3), round(ig, 1), round(ic, 1)])
            print(f"{name:<38} {n:>7} runs  {(t1 - t0) / n * 1000:>8.3f} ms each  GPU {g / n * 1e6:>9.3f} + CPU {c / n * 1e6:>9.3f} = {(g + c) / n * 1e6:>9.3f} microWh each   (idle {ig:.1f} W / {ic:.1f} W)", flush=True)
    finally:
        gpu.stop(); cpu.stop()
    with open(os.path.join(HERE, "results", "routing_overhead.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["step", "runs", "ms_each", "gpu_microwh_each", "cpu_microwh_each", "total_microwh_each", "idle_gpu_w", "idle_cpu_w"]); cw.writerows(out)


if __name__ == "__main__":
    main()
