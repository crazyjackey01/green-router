"""results/measured_price_*.csv → fig6_measured_price_vs_energy.png.   python results/make_measured_price_fig.py"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
rd = lambda n: list(csv.DictReader(open(os.path.join(HERE, n), encoding="utf-8-sig")))
M, P = rd("measured_price_models.csv"), rd("measured_price_plans.csv")
LAB = {"llama3.2:3b": "Llama 3.2 3B", "gemma3:4b": "Gemma 3 4B", "llama3.1:8b": "Llama 3.1 8B", "mistral-nemo": "Mistral Nemo 12B", "gemma3:12b": "Gemma 3 12B"}
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
for r in M:
    x, y = float(r["usd_per_1m_answers"]), float(r["measured_mwh_per_answer"])
    a.scatter(x, y, s=70, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    a.annotate(f"{LAB[r['model']]}\n{float(r['correct_pct']):.0f}% correct", (x, y), xytext=(7, -4), textcoords="offset points", fontsize=7.5, color=INK)
a.set_xlim(0, 62); a.set_ylim(0, 235)
a.set_xlabel("Price per 1M answers ($, hosted list price × real tokens)"); a.set_ylabel("Measured energy per answer (mWh)")
a.set_title("Cheapest is not lowest-energy", loc="left", color=INK, fontsize=9.5, fontweight="bold")
b.grid(color=GRID, lw=0.8, axis="y"); b.set_axisbelow(True)
rows = [r for r in P if not r["plan"].startswith("level 1")]
names = [r["plan"].replace(" (level 0)", "").replace(" (level 2)", "").replace("reference model first", "Largest model\nfirst").replace("price setting", "Price\nsetting").replace("level", "Level") for r in rows]
e = [float(r["measured_wh_per_100"]) for r in rows]
bars = b.bar(names, e, color=[MUTE, ORANGE, BLUE, BLUE, BLUE], width=0.6)
for r, v, bar in zip(rows, e, bars):
    b.annotate(f"{v:.1f} Wh\n{float(r['first_correct_pct']):.0f}% first\n${float(r['cost_usd_per_100']):.4f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
b.set_ylim(0, 30); b.set_ylabel("Measured Wh per 100 questions, with retries")
b.set_title("Eco levels against a price-only setting", loc="left", color=INK, fontsize=9.5, fontweight="bold")
fig.text(0.01, 0.005, "250 English benchmark questions, answer keys. Energy: GPU + CPU measured on an 8 GB laptop GPU. Prices: OpenRouter list, 3 Dec 2026. Plans assume every answer is known; final accuracy is 94.8% for all.", fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(HERE, "fig6_measured_price_vs_energy.png")); print("wrote fig6")
