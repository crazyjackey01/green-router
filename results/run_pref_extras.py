"""Two small checks of the live (RouteLLM-based) preference classifier.

1. Learning curve: mean held-out AUC over the six API models as the number of fully labelled training questions grows
   (the 300 two-model questions are always in training). 5-fold x 3 repeats; inside each training fold a random subset
   of the given size is used.
2. Real users: the logged requests from other people (first answer by gpt-4o-mini; retry pressed or not). The classifier
   is trained WITHOUT any logged reactions and asked how likely gpt-4o-mini's answer was to be accepted.

  python results/run_pref_extras.py
"""
import csv, os, sqlite3, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from preference import PreferenceClassifier, question_features
from run_preference import load

SRC = "routellm"
ds, texts, extra = load("api")
items, ids = ds["items"], [m["id"] for m in ds["models"]]
n = len(items)
E, M = question_features(texts, SRC)
kinds = [it["kind"] for it in items]
Y = [{m: it["m"][m][0] for m in ids} for it in items]
xt, xk, xy = [e[0] for e in extra], [e[1] for e in extra], [e[2] for e in extra]
Ex, Mx = question_features(xt, SRC)

print("1. learning curve (mean AUC over six models, held-out questions)")
rows = []
for size in (0, 25, 50, 100, 150, 199):
    aucs, tabs = [], []
    for rep in range(3):
        Pm, Pt = np.zeros((n, len(ids))), np.zeros((n, len(ids)))
        for tr, te in KFold(5, shuffle=True, random_state=5000 + rep).split(np.arange(n)):
            sub = np.random.default_rng(rep).choice(tr, min(size, len(tr)), replace=False) if size else np.array([], int)
            c = PreferenceClassifier(ids, k=12, C=0.1).fit(np.vstack([E[sub], Ex]), np.vstack([M[sub], Mx]), [kinds[i] for i in sub] + xk, [Y[i] for i in sub] + xy)
            Pm[te] = c.proba(E[te], M[te], [kinds[i] for i in te]); Pt[te] = c.table_matrix([kinds[i] for i in te])
        aucs.append(np.mean([roc_auc_score([Y[i][m] for i in range(n)], Pm[:, j]) for j, m in enumerate(ids)]))
        tabs.append(np.mean([roc_auc_score([Y[i][m] for i in range(n)], Pt[:, j]) for j, m in enumerate(ids)]))
    pairs = 600 + size * 6
    print(f"  {size:>3} fully labelled + 300 two-model questions ({pairs:>4} labelled answers): classifier {np.mean(aucs):.3f}, table {np.mean(tabs):.3f}")
    rows.append([size, pairs, round(float(np.mean(aucs)), 3), round(float(np.mean(tabs)), 3)])
with open(os.path.join(HERE, "preference_learning_curve.csv"), "w", encoding="utf-8-sig", newline="") as f:
    cw = csv.writer(f); cw.writerow(["fully_labelled_training_questions", "labelled_answers", "classifier_mean_auc", "table_mean_auc"]); cw.writerows(rows)

print("\n2. real users (requests logged from other people; test accounts left out)")
db = sqlite3.connect(os.path.join(HERE, "..", "green_router.db")); db.row_factory = sqlite3.Row
reqs = [r for r in db.execute("select * from requests") if (r["user"] or "") != "claude-test"]
first = {s["request_id"]: s["model"] for s in db.execute("select * from steps where step = 0")}
reqs = [r for r in reqs if first.get(r["id"]) == "mid_api"]
c = PreferenceClassifier(ids, k=12, C=0.1).fit(np.vstack([E, Ex]), np.vstack([M, Mx]), kinds + xk, Y + xy)
from router import detect_task
q = [r["question"] for r in reqs]
Eq, Mq = question_features(q, SRC)
p = c.proba(Eq, Mq, [detect_task(x) for x in q])[:, ids.index("mid_api")]
retried = np.array([bool(r["escalated"]) for r in reqs]); good = np.array([bool(r["satisfied"]) for r in reqs])
print(f"  {len(reqs)} requests first answered by gpt-4o-mini: {retried.sum()} retried, {good.sum()} marked good enough, {(~retried & ~good).sum()} no reaction")
for name, mask in (("retried", retried), ("marked good enough (not retried)", good & ~retried), ("no reaction", ~retried & ~good)):
    if mask.sum():
        print(f"  predicted acceptance of gpt-4o-mini, {name:<34} n={mask.sum():>2}: mean {p[mask].mean():.2f}  (values {', '.join(f'{v:.2f}' for v in sorted(p[mask]))})")
