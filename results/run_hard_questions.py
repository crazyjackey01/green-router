"""Does the classifier learn more from harder questions? (A professor's suggestion.)

The labelled API questions come from two sources: 100 written for the project (easier: gpt-4o-mini's answer is accepted
83% of the time) and 449 sampled from public Korean question sets (harder: 60% pooled). Target: will gpt-4o-mini's answer be
accepted? (the one model labelled on all 549).

For each training-set size, train on (a) easy questions only, (b) hard questions only, (c) a mix in the natural proportion,
and measure AUC on held-out easy questions and held-out hard questions separately. 30 random draws per cell.
A fixed 30 easy + 120 hard questions are never trained on.

  python results/run_hard_questions.py
"""
import csv, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from sklearn.metrics import roc_auc_score
from preference import PreferenceClassifier, question_features
from router import detect_task

M_ID = "mid_api"
rows = []
for f, src in (("data/labeled_v2.csv", "easy"), ("data/extra/labeled_public.csv", "hard"), ("data/extra2/labeled_public2.csv", "hard")):
    for r in csv.DictReader(open(os.path.join(HERE, "..", f), encoding="utf-8")):
        if r.get(f"{M_ID}_ok") not in (None, ""):
            rows.append((r["question"], src, int(r[f"{M_ID}_ok"])))
Q = [r[0] for r in rows]; src = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
kinds = [detect_task(q) for q in Q]
E, M = question_features(Q)
print(f"easy {sum(src == 'easy')} questions ({y[src == 'easy'].mean() * 100:.0f}% accepted), hard {sum(src == 'hard')} ({y[src == 'hard'].mean() * 100:.0f}% accepted)")
rng = np.random.default_rng(0)
te_e = rng.choice(np.where(src == "easy")[0], 30, replace=False); te_h = rng.choice(np.where(src == "hard")[0], 120, replace=False)
pool_e = np.setdiff1d(np.where(src == "easy")[0], te_e); pool_h = np.setdiff1d(np.where(src == "hard")[0], te_h)
print(f"held-out hard: {len(te_h)} questions, {int((1 - y[te_h]).sum())} rejected | held-out easy: {len(te_e)} questions, {int((1 - y[te_e]).sum())} rejected")
print(f"training pools: easy {len(pool_e)}, hard {len(pool_h)}  (a cell whose n equals its pool size has one distinct training set, so its spread is not a spread)")


def auc(tr, te):
    if len(set(y[tr])) < 2:
        return np.nan
    c = PreferenceClassifier([M_ID], k=12, C=0.1).fit(E[tr], M[tr], [kinds[i] for i in tr], [{M_ID: int(y[i])} for i in tr])
    return roc_auc_score(y[te], c.proba(E[te], M[te], [kinds[i] for i in te])[:, 0])


out = []
print(f"\n{'train on':<10}{'n':>5} | {'AUC on held-out hard':>22}{'AUC on held-out easy':>22}")
for n in (35, 70, 140, 280):
    for name in ("easy", "hard", "mix"):
        if name == "easy" and n > len(pool_e): continue
        a_h, a_e = [], []
        for s in range(30):
            r2 = np.random.default_rng(100 + s)
            if name == "easy": tr = r2.choice(pool_e, n, replace=False)
            elif name == "hard": tr = r2.choice(pool_h, n, replace=False)
            else:
                ne = min(len(pool_e), round(n * len(pool_e) / (len(pool_e) + len(pool_h))))
                tr = np.concatenate([r2.choice(pool_e, ne, replace=False), r2.choice(pool_h, n - ne, replace=False)])
            a_h.append(auc(tr, te_h)); a_e.append(auc(tr, te_e))
        one = (name == "easy" and n >= len(pool_e))
        print(f"{name:<10}{n:>5} | {np.nanmean(a_h):>16.3f} ±{np.nanstd(a_h):.3f}{np.nanmean(a_e):>16.3f} ±{np.nanstd(a_e):.3f}" + ("   <- single training set" if one else ""))
        out.append([name, n, round(float(np.nanmean(a_h)), 3), round(float(np.nanstd(a_h)), 3), round(float(np.nanmean(a_e)), 3), round(float(np.nanstd(a_e)), 3)])
with open(os.path.join(HERE, "hard_questions.csv"), "w", encoding="utf-8-sig", newline="") as f:
    cw = csv.writer(f); cw.writerow(["trained_on", "n_train", "auc_on_hard", "sd", "auc_on_easy", "sd"]); cw.writerows(out)
