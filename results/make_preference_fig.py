"""18 Dec results -> fig7_preference_classifier.png.   python results/make_preference_fig.py"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTE, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
rd = lambda n: list(csv.DictReader(open(os.path.join(HERE, n), encoding="utf-8-sig")))
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=160)

# (a) held-out AUC by source of the estimate
R = {r["estimates_from"]: r for r in rd("routellm_adapt.csv") if r["auc_mean"]}
names = ["table", "bge-m3", "RouteLLM frozen", "both", "RouteLLM fine-tuned"]
lab = ["Table\n(per kind)", "bge-m3\nembedding", "RouteLLM\nfrozen (live)", "Both", "RouteLLM\nfine-tuned"]
v = [float(R[n]["auc_mean"]) for n in names]
bars = a.bar(lab, [x - 0.5 for x in v], bottom=0.5, color=[MUTE, BLUE, BLUE, BLUE, BLUE], width=0.62)      # height = skill above guessing
a.axhline(0.5, color=MUTE, lw=1, ls=(0, (4, 3))); a.text(-0.42, 0.487, "0.50 = guessing", fontsize=7.5, color=MUTE, ha="left")
for x, bar in zip(v, bars):
    a.annotate(f"{x:.2f}", (bar.get_x() + bar.get_width() / 2, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
a.set_ylim(0.46, 0.78); a.grid(color=GRID, lw=0.8, axis="y"); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=7.5)
a.set_ylabel("Mean AUC over six models, unseen questions")
a.set_title("Predicting whether an answer is accepted", loc="left", color=INK, fontsize=9.5, fontweight="bold")

# (b) learning curve
L = rd("preference_learning_curve.csv")
x = [int(r["labelled_answers"]) for r in L]
b.grid(color=GRID, lw=0.8); b.set_axisbelow(True)
b.plot(x, [float(r["table_mean_auc"]) for r in L], color=MUTE, lw=1.8, marker="o", ms=4, label="Table (per kind)")
b.plot(x, [float(r["classifier_mean_auc"]) for r in L], color=BLUE, lw=2.2, marker="o", ms=5, mec="white", mew=1.2, label="Preference classifier")
b.annotate(f"{float(L[-1]['classifier_mean_auc']):.2f}", (x[-1], float(L[-1]["classifier_mean_auc"])), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK)
b.annotate(f"{float(L[-1]['table_mean_auc']):.2f}", (x[-1], float(L[-1]["table_mean_auc"])), xytext=(4, -10), textcoords="offset points", fontsize=8, color=MUTE)
b.set_xlabel("Labelled answers used for training"); b.set_ylabel("Mean AUC, unseen questions"); b.set_ylim(0.4, 0.78); b.set_xlim(500, 1950)
b.legend(frameon=False, fontsize=7.5, loc="upper left")
b.set_title("More labels help, then level off", loc="left", color=INK, fontsize=9.5, fontweight="bold")

# (c) routing result vs price-only plan
P = {r["router"]: r for r in rd("preference_plan_routellm_oof.csv") if r["data"] == "api"}
order = ["price-only plan (table)", "live Auto plan (table)", "table, per-question objective", "preference classifier, per-question objective"]
lab = ["Price-only\nrouter", "Earlier version\n(plan per kind)", "Table +\nenergy objective", "Classifier +\nenergy objective\n(live)"]
e = [float(P[n]["wh_per_100"]) for n in order]
bars = c.bar(lab, e, color=[ORANGE, MUTE, MUTE, BLUE], width=0.62)
for n, x, bar in zip(order, e, bars):
    c.annotate(f"{x:.1f} Wh\n{float(P[n]['first_ok_pct']):.1f}% first\n${float(P[n]['usd_per_100']):.3f}", (bar.get_x() + bar.get_width() / 2, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
c.set_ylim(0, 23); c.grid(color=GRID, lw=0.8, axis="y"); c.set_axisbelow(True); c.tick_params(axis="x", labelsize=7.5)
c.set_ylabel("Estimated Wh per 100 questions, with retries")
c.set_title("Routing result (API models)", loc="left", color=INK, fontsize=9.5, fontweight="bold")
fig.text(0.01, 0.005, "249 Korean questions, six hosted models, AI-judged, energy estimated (EcoLogits). Every router is fitted on four fifths of the questions and scored on the rest; simulated users retry every wrong answer. "
                      "Final accuracy after retries is 98.4% for all.", fontsize=6.5, color=MUTE)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(HERE, "fig7_preference_classifier.png")); print("wrote fig7")
