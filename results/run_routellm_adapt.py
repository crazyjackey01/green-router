"""Which question representation predicts acceptance best, and does adapting RouteLLM's router help?

Compared on held-out questions (API pool, 249 fully labelled + 300 with two models labelled for training only):
  table              per-kind success rate (what the live router used until now)
  bge-m3             frozen general-purpose embedding  + small model       (preference.py default)
  RouteLLM frozen    RouteLLM router's internal representation + small model
  both               the two representations together   + small model
  RouteLLM fine-tuned  RouteLLM's router trained further, one acceptance output per model (routellm_adapt.Adapted)

For each: AUC per model (0.5 = guessing), and the routing result when its estimates drive the same
energy objective (preference.route's rule, la/lc fixed at the values chosen for bge-m3 in preference.train;
that choice used these questions, which slightly favours bge-m3).

  python results/run_routellm_adapt.py [--folds 5] [--epochs 4] [--no-finetune]
"""
import argparse, csv, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
import simulate_learning as S
from preference import PreferenceClassifier, question_features
from run_preference import load, replay
from run_preference_plan import expected

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--no-finetune", action="store_true")
ap.add_argument("--la", type=float, default=1.5); ap.add_argument("--lc", type=float, default=0.0)
args = ap.parse_args()

ds, texts, extra = load("api")
items, ids = ds["items"], [m["id"] for m in ds["models"]]
n = len(items)
kinds = [it["kind"] for it in items]
Y = [{m: it["m"][m][0] for m in ids} for it in items]
xt, xk, xy = [e[0] for e in extra], [e[1] for e in extra], [e[2] for e in extra]
F = {s: (question_features(texts, s), question_features(xt, s)) for s in ("bge", "routellm", "both")}
print(f"{n} test-eligible questions, {len(extra)} training-only; representations ready", flush=True)

names = ["table", "bge-m3", "RouteLLM frozen", "both", "price-only plan", "live Auto plan"] + ([] if args.no_finetune else ["RouteLLM fine-tuned"])
src = {"bge-m3": "bge", "RouteLLM frozen": "routellm", "both": "both"}
probs = {r: [] for r in names}            # per repeat: [n, models]
res = {r: [] for r in names}
for rep in range(args.repeats):
    P_ = {r: np.zeros((n, len(ids))) for r in names}
    for fi, (tr, te) in enumerate(KFold(args.folds, shuffle=True, random_state=4000 + rep).split(np.arange(n))):
        tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
        kt, kte = [kinds[i] for i in tr], [kinds[i] for i in te]
        for r, s in src.items():
            (E, M), (Ex, Mx) = F[s]
            c = PreferenceClassifier(ids, k=12, C=0.1).fit(np.vstack([E[tr], Ex]), np.vstack([M[tr], Mx]), kt + xk, [Y[i] for i in tr] + xy)
            P_[r][te] = c.proba(E[te], M[te], kte)
        P_["table"][te] = c.table_matrix(kte)
        if "RouteLLM fine-tuned" in names and rep == 0:           # fine-tuning is slow on CPU: one repeat
            import routellm_adapt
            t0 = time.time()
            a = routellm_adapt.Adapted(ids).fit([texts[i] for i in tr] + xt, [Y[i] for i in tr] + xy, epochs=args.epochs, seed=fi,
                                                log=lambda s_: print(s_, flush=True))
            P_["RouteLLM fine-tuned"][te] = a.proba([texts[i] for i in te])
            print(f"fold {fi + 1}/{args.folds} fine-tuned in {time.time() - t0:.0f}s", flush=True)
        kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
        plan0, plan2 = dict(kl0.plan(0)[0]), dict(kl2.plan(2)[0]); fb = max(set(plan0.values()), key=list(plan0.values()).count)
        c1 = np.array([np.mean([it["m"][m][1] for it in tr_items]) for m in ids]); e1 = np.array([np.mean([it["m"][m][2] for it in tr_items]) for m in ids])
        chain = {k: [[ids.index(x) for x in kl2.escalation(k, m, 2)] for m in ids] for k in set(kinds)}
        for r in names:
            if r == "price-only plan": pk = [plan0.get(k, fb) for k in kte]
            elif r == "live Auto plan": pk = [plan2.get(k, fb) for k in kte]
            elif r == "RouteLLM fine-tuned" and rep > 0: continue
            else:
                pk = []
                for i in te:
                    C, En = expected(P_[r][i], chain[kinds[i]], c1, e1)
                    pk.append(ids[int(np.argmin(En / e1.mean() - args.la * P_[r][i] + args.lc * C / c1.mean()))])
            res[r].append((len(te), replay(ds, te_items, pk, kl0).mean(0)))
    for r in names:
        if r in ("price-only plan", "live Auto plan") or (r == "RouteLLM fine-tuned" and rep > 0): continue
        probs[r].append(P_[r])

def agg(lst):
    w = np.array([x[0] for x in lst], float); A = np.array([x[1] for x in lst])
    return (A * w[:, None]).sum(0) / w.sum() * 100

p0 = agg(res["price-only plan"])
print(f"\nheld-out AUC per model, then routing result per 100 questions with retries (energy estimated)")
print(f"{'estimates from':<22}" + "".join(f"{m:>10}" for m in ids) + f"{'mean':>7} |{'first ok':>9}{'Wh':>8}{'$':>9}{'energy':>8}{'cost':>7}{'acc':>7}")
rows = []
for r in names:
    a = agg(res[r])
    if probs[r]:
        au = [np.mean([roc_auc_score([Y[i][m] for i in range(n)], Pm[:, j]) for Pm in probs[r]]) for j, m in enumerate(ids)]
        aus = "".join(f"{x:>10.2f}" for x in au) + f"{np.mean(au):>7.2f}"
    else:
        au, aus = [], " " * (10 * len(ids) + 7)
    print(f"{r:<22}{aus} |{a[0]:>8.1f}%{a[3]:>8.2f}{a[2]:>9.5f}{(a[3] / p0[3] - 1) * 100:>+7.0f}%{(a[2] / p0[2] - 1) * 100:>+6.0f}%{a[0] - p0[0]:>+7.1f}")
    rows.append([r] + [round(x, 3) for x in au] + [""] * (len(ids) - len(au)) + [round(float(np.mean(au)), 3) if au else "", round(a[0], 1), round(a[3], 3), round(a[2], 6),
                                                                      round((a[3] / p0[3] - 1) * 100, 1), round((a[2] / p0[2] - 1) * 100, 1), round(a[0] - p0[0], 1)])
with open(os.path.join(HERE, "routellm_adapt.csv"), "w", encoding="utf-8-sig", newline="") as f:
    cw = csv.writer(f); cw.writerow(["estimates_from"] + [f"auc_{m}" for m in ids] + ["auc_mean", "first_ok_pct", "wh_per_100", "usd_per_100", "energy_vs_price_pct", "cost_vs_price_pct", "accuracy_vs_price_points"]); cw.writerows(rows)
