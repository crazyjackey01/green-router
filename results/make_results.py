"""결과 표(CSV)와 그래프(PNG)를 라벨 데이터에서 다시 만든다.   python results/make_results.py
전력은 모두 EcoLogits 추정값(측정 아님). 품질은 심판(Claude Sonnet) 판정. 사다리 수치는 라벨 재생(시뮬레이션)."""
import csv, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import config, ladder
from energy import wh_for, footprint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results"
M = {m["id"]: m for m in config.MODELS}
mine = list(csv.DictReader(open("data/labeled_v2.csv")))
pub = list(csv.DictReader(open("data/extra/labeled_public.csv")))
pub2 = list(csv.DictReader(open("data/extra2/labeled_public2.csv")))
full = mine + pub                      # 사다리 4단계 모두 라벨된 249문항
NAME = {"small": "EXAONE 3.5 2.4B", "mid_local": "EXAONE 3.5 7.8B", "gemma27": "Gemma 3 27B", "mid_api": "gpt-4o-mini",
        "gptoss120": "gpt-oss-120b", "flashlite": "Gemini 3.1 Flash-Lite", "luna": "GPT-5.6 Luna", "terra": "GPT-5.6 Terra",
        "large": "gpt-4o (concise)"}
RANGE = {"mid_api": (0.055, 0.066), "large": (1.21, 2.01), "flashlite": (0.06, 0.43), "luna": (0.47, 0.66), "terra": (1.21, 2.17),
         "small": (0.069, 0.069), "mid_local": (0.074, 0.074), "gemma27": (0.094, 0.094), "gptoss120": (0.285, 0.285)}
SIZE_KNOWN = {"small", "mid_local", "gemma27", "gptoss120"}


def w(name, header, rows):
    with open(os.path.join(OUT, name), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(header); cw.writerows(rows)
    print("wrote", name, len(rows), "rows")


base_wh = sum(wh_for(M["large"], int(r["ref_tokens"])) for r in full) / len(full)

# 1) 모델별 표
rows = []
for mid in ["small", "mid_local", "gemma27", "mid_api", "gptoss120", "flashlite", "luna", "large", "terra"]:
    rs = [r for r in mine + pub + pub2 if r.get(f"{mid}_ok") not in (None, "")]
    tok = sum(int(r[f"{mid}_tokens"]) for r in rs) / len(rs)
    rows.append([NAME[mid], len(rs), round(sum(int(r[f"{mid}_ok"]) for r in rs) / len(rs) * 100, 1), round(tok),
                 M[mid]["wh_per_1k_out"], RANGE[mid][0], RANGE[mid][1], round(M[mid]["wh_per_1k_out"] * tok / 1000, 4),
                 "published" if mid in SIZE_KNOWN else "guessed by EcoLogits", M[mid]["price_rel"],
                 "yes" if mid in config.LADDER else ("baseline" if mid == "large" else "no")])
rows.append(["gpt-4o (no instruction) = baseline", len(full), "", round(sum(int(r["ref_tokens"]) for r in full) / len(full)),
             1.61, 1.21, 2.01, round(base_wh, 4), "guessed by EcoLogits", 10.0, "baseline"])
w("models.csv", ["model", "questions_labelled", "correct_pct", "mean_output_tokens", "est_wh_per_1k_tokens", "est_low", "est_high",
                 "est_wh_per_answer", "model_size", "usd_per_1m_output_tokens", "in_live_ladder"], rows)

# 2) 사다리·단일 모델 전략 비교 (249문항)
STRATS = [("gpt-4o-mini only", ["mid_api"]), ("Flash-Lite only", ["flashlite"]), ("Luna only", ["luna"]),
          ("gpt-4o only (concise)", ["large"]), ("Terra only", ["terra"]),
          ("mini → gpt-4o", ["mid_api", "large"]), ("Flash-Lite → Luna", ["flashlite", "luna"]),
          ("Flash-Lite → Luna → Terra", ["flashlite", "luna", "terra"]), ("mini → Flash-Lite → Luna", ["mid_api", "flashlite", "luna"]),
          ("mini → Flash-Lite → Luna → Terra (live)", ["mid_api", "flashlite", "luna", "terra"])]
srows, pts = [], []
for name, lad in STRATS:
    a = ladder.simulate(full, ladder=lad)
    b = ladder.simulate(full, ladder=lad, notice=0.5)
    m_ = ladder.simulate(mine, ladder=lad); p_ = ladder.simulate(pub, ladder=lad)
    srows.append([name, len(lad), round(a["energy_saving"] * 100, 1), round(a["correct"] * 100, 1), round(a["retries_per_100"], 1),
                  round(b["energy_saving"] * 100, 1), round(b["correct"] * 100, 1), round(b["retries_per_100"], 1),
                  round(m_["energy_saving"] * 100, 1), round(m_["correct"] * 100, 1), round(p_["energy_saving"] * 100, 1), round(p_["correct"] * 100, 1)])
    pts.append((name, len(lad), a["correct"] * 100, a["energy_saving"] * 100))
w("ladders.csv", ["strategy", "levels", "saved_pct", "correct_pct", "retries_per_100", "saved_pct_if_half_retry", "correct_pct_if_half_retry",
                  "retries_per_100_if_half_retry", "saved_pct_claude_written_100", "correct_pct_claude_written_100",
                  "saved_pct_public_149", "correct_pct_public_149"], srows)

# 3) 4단 사다리: 전력이 어디에 쓰였나 (100문항당)
L = config.LADDER; n = len(full); stop = [0] * len(L); given = [0] * len(L); e = [0.0] * len(L); wasted = tot = 0.0
for r in full:
    for k, mid in enumerate(L):
        x = wh_for(M[mid], int(r[f"{mid}_tokens"])); e[k] += x; tot += x; given[k] += 1
        if int(r[f"{mid}_ok"]) or k == len(L) - 1:
            stop[k] += 1; break
        wasted += x
s = 100 / n
w("energy_breakdown_per_100_questions.csv", ["level", "model", "answers_given", "stopped_here", "est_wh"],
  [[k + 1, NAME[mid], round(given[k] * s, 1), round(stop[k] * s, 1), round(e[k] * s, 2)] for k, mid in enumerate(L)]
  + [["", "ladder total", round(sum(given) * s, 1), 100, round(tot * s, 2)], ["", "of which answers later retried", "", "", round(wasted * s, 2)],
     ["", "baseline: gpt-4o, no instruction", 100, 100, round(base_wh * 100, 2)]])
fb, fa = footprint(base_wh * 100), footprint(tot * s)
w("headline_per_100_questions.csv", ["measure", "baseline_gpt4o", "four_level_ladder", "reduction_pct"],
  [["electricity_wh (server)", round(base_wh * 100, 1), round(tot * s, 1), round((1 - tot * s / (base_wh * 100)) * 100, 1)],
   ["co2_g", round(fb["carbon_g"], 1), round(fa["carbon_g"], 1), round((1 - fa["carbon_g"] / fb["carbon_g"]) * 100, 1)],
   ["water_ml", round(fb["water_ml"], 1), round(fa["water_ml"], 1), round((1 - fa["water_ml"] / fb["water_ml"]) * 100, 1)],
   ["answers_correct_pct (baseline column: gpt-4o WITH concise instruction; its no-instruction answers were the judge's reference and were not graded the same way)", round(sum(int(r["large_ok"]) for r in full) / n * 100, 1), round(ladder.simulate(full)["correct"] * 100, 1), ""]])

# 4) 질문 유형별: 어느 단계에서 끝나나
trows = []
for t in list(config.TASKS) + ["ALL"]:
    rs = [r for r in full if t == "ALL" or r["task"] == t]; st_ = [0] * (len(L) + 1)
    for r in rs:
        for k, mid in enumerate(L):
            if int(r[f"{mid}_ok"]): st_[k] += 1; break
        else: st_[len(L)] += 1
    trows.append([config.TASKS[t]["label"] if t != "ALL" else "전체", t, len(rs)] + [round(x / len(rs) * 100) for x in st_])
w("where_questions_stop_by_type.csv", ["type_ko", "type", "questions"] + [f"stops_at_{NAME[m]}_pct" for m in L] + ["never_correct_pct"], trows)

# 5) 예측기: 학습 곡선과 건너뛰기 효과 (2026-12-02 실험에서 측정한 값. 재현: scratch 실험 스크립트 → README 참고)
LC = [(25, 0.623, None), (50, 0.666, 0.650), (100, 0.677, 0.678), (200, 0.699, 0.715), (300, 0.709, 0.742), (439, 0.711, 0.748)]
w("predictor_learning_curve.csv", ["training_questions", "auc_question_only_live", "auc_question_plus_answer"], LC)
w("predictor_skip_effect.csv", ["rule", "skipped_pct", "saved_pct", "user_retries_per_100"],
  [["never skip", 0, 79.1, 46.2], ["predictor: skip lowest 20%", 20, 77.8, 35.4], ["random: skip 20%", 20, 77.2, 42.0],
   ["predictor: skip lowest 35%", 35, 76.6, 30.5], ["random: skip 35%", 35, 76.2, 37.9],
   ["predictor: skip lowest 50%", 50, 74.4, 27.9], ["random: skip 50%", 50, 74.6, 35.1]])
w("predictor_inputs_compared.csv", ["inputs", "auc_mini_sufficient_n549", "auc_flashlite_sufficient_n549"],
  [["RouteLLM 3 outputs only (n=249)", 0.671, 0.604], ["simple features + RouteLLM outputs (live)", 0.706, 0.622],
   ["RouteLLM internal layer (768)", 0.700, 0.668], ["simple features + bge-m3 embedding", 0.709, 0.607],
   ["question + answer (answer-aware)", 0.742, 0.657]])

# 6) 가격과 전력이 엇갈리는 예 (파일럿 40~44문항의 토큰 수 기준)
w("price_vs_energy_examples.csv", ["model", "usd_per_1m_output_tokens", "mean_tokens_per_answer", "est_wh_per_answer", "note"],
  [["Claude Haiku 5.5", 0.50, 1281, 0.115, "cheapest per token, but reasons at length"],
   ["Gemini 3.1 Flash-Lite", 1.50, 234, 0.057, "3x the price of Haiku 5.5, about half the energy per answer"],
   ["GPT-5.6 Terra", 12.00, 686, 1.158, ""], ["Gemini 3.1 Pro", 12.00, 1297, 15.4, "same price as Terra, >10x the estimated energy"],
   ["gpt-oss-120b", 0.25, 365, 0.104, "cheaper than gpt-4o-mini ($0.60), ~10x its energy per answer"]])

# ---------------------------------------------------------------- 그래프
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})

# (a) 품질 vs 절감
fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=170)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for series, col, mk in (("single", ORANGE, "s"), ("ladder", BLUE, "o")):
    xs = [(c, e_) for _, lv, c, e_ in pts if (lv == 1) == (series == "single")]
    ax.scatter([a for a, _ in xs], [b for _, b in xs], s=62, color=col, marker=mk, edgecolor="white", linewidth=1.5, zorder=3,
               label="One model for every question" if series == "single" else "Ladder: lowest energy first, retry moves up")
OFF = {"gpt-4o-mini only": (8, -3, "left"), "Flash-Lite only": (8, -3, "left"), "Luna only": (-8, -12, "right"), "gpt-4o only (concise)": (-8, -12, "right"),
       "Terra only": (-8, 6, "right"), "mini → gpt-4o": (-8, 6, "right"), "Flash-Lite → Luna": (-4, -14, "right"),
       "Flash-Lite → Luna → Terra": (9, -3, "left"), "mini → Flash-Lite → Luna": (9, -3, "left"),
       "mini → Flash-Lite → Luna → Terra (live)": (9, -3, "left")}
for name, lv, c, e_ in pts:
    dx, dy, ha = OFF[name]
    ax.annotate(name, (c, e_), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8, color=INK,
                fontweight="bold" if "(live)" in name else "normal")
ax.axhline(0, color=MUTE, lw=1); ax.annotate("baseline: gpt-4o, no instruction (0% saved)", (62, 0), xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=MUTE)
ax.set_xlim(62, 119); ax.set_ylim(-52, 104); ax.set_xticks(range(65, 101, 5))
ax.set_xlabel("Answers judged correct and complete (%)"); ax.set_ylabel("Estimated electricity saved vs. baseline (%)")
ax.set_title("Quality vs. estimated energy saving, 249 questions", loc="left", color=INK, fontsize=11, fontweight="bold")
ax.legend(loc="lower left", frameon=False, fontsize=8)
fig.text(0.01, 0.01, "Energy: EcoLogits estimates (not measured), failed attempts included. Quality: Claude Sonnet as judge. Ladders assume a retry after every wrong answer.",
         fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(OUT, "fig1_quality_vs_saving.png")); plt.close(fig)

# (b) 학습 곡선
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=170)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
xs = [a for a, _, _ in LC]
ax.plot(xs, [b for _, b, _ in LC], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="Question only (live)")
ax.plot([a for a, _, c in LC if c], [c for _, _, c in LC if c], color=ORANGE, lw=2, marker="s", ms=6, mec="white", mew=1.5, label="Question + first answer")
ax.axhline(0.5, color=MUTE, lw=1, ls=(0, (4, 3))); ax.annotate("guessing (0.5)", (439, 0.5), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=MUTE)
ax.annotate("0.71", (439, 0.711), xytext=(6, -3), textcoords="offset points", fontsize=8.5, color=INK)
ax.annotate("0.75", (439, 0.748), xytext=(6, -3), textcoords="offset points", fontsize=8.5, color=INK)
ax.annotate("0.62", (25, 0.623), xytext=(-4, -13), textcoords="offset points", fontsize=8.5, color=INK)
ax.set_xlim(0, 480); ax.set_ylim(0.45, 0.8)
ax.set_xlabel("Labelled questions used for training"); ax.set_ylabel("Skill on unseen questions (AUC)")
ax.set_title("Router skill grows with training data, then levels off", loc="left", color=INK, fontsize=11, fontweight="bold")
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.text(0.01, 0.01, "Target: will gpt-4o-mini's answer be judged correct? 549 labelled questions, 20% held out, 30–40 random splits per point.", fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(OUT, "fig2_learning_curve.png")); plt.close(fig)

# (c) 네 단계: 품질과 전력 (축이 다르므로 그래프 두 개)
lv = [(NAME[m], sum(int(r[f"{m}_ok"]) for r in full) / n * 100, sum(wh_for(M[m], int(r[f"{m}_tokens"])) for r in full) / n) for m in L]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=170)
labels = [f"L{i + 1}  {a}" for i, (a, _, _) in enumerate(lv)][::-1]
for ax, vals, title, fmt, lim in ((axes[0], [b for _, b, _ in lv][::-1], "Answers correct (%)", "{:.0f}%", 110),
                                  (axes[1], [c for _, _, c in lv][::-1], "Estimated Wh per answer", "{:.3f}", None)):
    bars = ax.barh(labels, vals, color=BLUE, height=0.55)
    for b_, v in zip(bars, vals):
        ax.annotate(fmt.format(v), (v, b_.get_y() + b_.get_height() / 2), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold")
    ax.set_xlim(0, lim or max(vals) * 1.25); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ("left",): ax.spines[sp].set_visible(False)
axes[1].set_yticklabels([])
axes[1].axvline(base_wh, color=MUTE, lw=1, ls=(0, (4, 3)))
axes[1].annotate(f"baseline gpt-4o\n{base_wh:.2f} Wh", (base_wh, 1.5), xytext=(5, 0), textcoords="offset points", fontsize=7.5, color=MUTE, va="center")
fig.text(0.01, 0.01, "249 questions. Energy: EcoLogits estimates incl. reasoning tokens; model sizes for all four are EcoLogits' guesses.", fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, "fig3_four_levels.png")); plt.close(fig)
print("wrote 3 figures")
