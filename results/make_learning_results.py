"""학습 라우터 재생 실험(results/learning_final.json) → 표(CSV)와 그래프(PNG).   python results/make_learning_results.py"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "learning_final.json"), encoding="utf-8"))
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
NAME = {"api": "API models, Korean questions (energy estimated)", "local": "Local models, English benchmark (energy measured)"}


def w(name, header, rows):
    with open(os.path.join(HERE, name), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(header); cw.writerows(rows)
    print("wrote", name, len(rows))


# ---- 표: 시나리오별 요약
rows = []
for key, res in R.items():
    ds, sc = key.split("_", 1)
    t, b = res["total"], res["base"]
    c0, c1 = res["curve"][0], res["curve"][-1]
    rows.append([ds, sc, res["n_stream"], round(t["first"], 1), round(t["final"], 1), round(t["retries"], 1), round(t["energy"], 2), round(t["cost"], 4),
                 round(c0["first"], 1), round(c1["first"], 1), round(c0["energy"], 2), round(c1["energy"], 2),
                 round(b["best_plan"]["total"]["first"], 1), round(b["best_plan"]["total"]["energy"], 2),
                 round(b["price_plan"]["total"]["first"], 1), round(b["price_plan"]["total"]["energy"], 2), round(b["price_plan"]["total"]["cost"], 4),
                 round(b["always_ref"]["total"]["first"], 1), round(b["always_ref"]["total"]["energy"], 2), round(b["always_ref"]["total"]["cost"], 4)])
w("learning_summary.csv", ["data", "scenario", "stream_length", "first_answer_correct_pct", "final_correct_pct", "retries_per_100", "energy_wh_per_100",
                           "cost_usd_per_100", "first_correct_first_part", "first_correct_last_part", "energy_first_part", "energy_last_part",
                           "best_fixed_plan_first_correct", "best_fixed_plan_energy", "price_router_first_correct", "price_router_energy", "price_router_cost",
                           "reference_first_correct", "reference_energy", "reference_cost"], rows)

# ---- 표: 곡선
rows = []
for key, res in R.items():
    ds, sc = key.split("_", 1)
    n, bins = res["n_stream"], res["bins"]
    for i, c in enumerate(res["curve"]):
        mid = round((i + 0.5) * n / bins)
        b = res["base"]
        rows.append([ds, sc, mid, round(c["first"], 1), round(c["final"], 1), round(c["retries"], 1), round(c["energy"], 2), round(c["cost"], 4), round(c["explore"], 1),
                     round(b["best_plan"]["curve"][i]["first"], 1), round(b["best_plan"]["curve"][i]["energy"], 2),
                     round(b["price_plan"]["curve"][i]["energy"], 2), round(b["always_ref"]["curve"][i]["energy"], 2)])
w("learning_curves.csv", ["data", "scenario", "interactions_midpoint", "first_answer_correct_pct", "final_correct_pct", "retries_per_100", "energy_wh_per_100",
                          "cost_usd_per_100", "explored_pct", "best_plan_first_correct", "best_plan_energy", "price_router_energy", "reference_energy"], rows)


# ---- 그래프: 콜드 스타트에서 1,000건 (정확도와 전력, 데이터별)
def curves(ax, res, field, base_fields, ylabel, title, pct=False):
    n, bins = res["n_stream"], res["bins"]
    x = [(i + 0.5) * n / bins for i in range(bins)]
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for name, col, ls, lab in base_fields:
        y = [c[field] for c in res["base"][name]["curve"]]
        ax.plot(x, y, color=col, lw=1.6, ls=ls, label=lab)
        ax.annotate(f"{y[-1]:.0f}{'%' if pct else ''}", (x[-1], y[-1]), xytext=(5, -3), textcoords="offset points", fontsize=7.5, color=MUTE)
    y = [c[field] for c in res["curve"]]
    ax.plot(x, y, color=BLUE, lw=2.2, marker="o", ms=5, mec="white", mew=1.2, label="Learning router")
    ax.annotate(f"{y[0]:.0f}{'%' if pct else ''}", (x[0], y[0]), xytext=(-4, 7), textcoords="offset points", fontsize=8, color=INK, ha="center")
    ax.annotate(f"{y[-1]:.0f}{'%' if pct else ''}", (x[-1], y[-1]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(0, n * 1.08); ax.set_xlabel("User interactions so far"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=9.5, fontweight="bold")


for tag, fname in (("cold_long", "fig4_learning_cold_start.png"), ("noisy_long", "fig5_learning_careless_users.png")):
    if f"api_{tag}" not in R:
        continue
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), dpi=160)
    for j, ds in enumerate(("api", "local")):
        res = R[f"{ds}_{tag}"]
        curves(axes[0][j], res, "first", [("best_plan", AQUA, "-", "Best fixed plan (knows every answer)"), ("always_ref", MUTE, (0, (4, 3)), "Reference model for everything")],
               "First answer correct (%)", NAME[ds], pct=True)
        curves(axes[1][j], res, "energy", [("always_ref", MUTE, (0, (4, 3)), "Reference model first"), ("price_plan", ORANGE, "-", "Price router (knows every answer)"),
                                           ("best_plan", AQUA, "-", "Best fixed plan (knows every answer)")],
               "Energy per 100 questions (Wh), retries included", "")
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[1][0].legend(frameon=False, fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
    who = "users retry every wrong answer" if tag == "cold_long" else "users retry only half of wrong answers, and 5% of good ones"
    fig.suptitle(f"Router starting from nothing, learning from feedback ({who})", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Replay of labelled questions, resampled to 1,000 interactions, mean of 20 random orders. The router sees feedback only for the model it chose. "
                          "Quality: AI judge (API) / answer keys (local).", fontsize=6.5, color=MUTE)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); fig.savefig(os.path.join(HERE, fname)); plt.close(fig)
    print("wrote", fname)
