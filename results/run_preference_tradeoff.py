"""Second test of the preference classifier: at the SAME first-answer accuracy, does it use less energy than the table?

Why this test exists: in run_preference.py the "picks the preferred model" score turned out to be won by the trivial rule
"always start with the lowest-energy model", so it cannot tell a good router from a lazy one. This script was written
after seeing that result (stated as such in the README). Design, fixed before running it:
  - both routers use the same rule (lowest-energy model whose estimate >= tau) and the same retry replay;
  - the operating point is set inside the training fold: the smallest tau whose first-answer accuracy there is at least
    that of the price-only plan minus the eco level's allowance (2 points = Auto);
  - classifier configuration fixed to the one the training folds chose in run_preference.py (k=12, C=0.1);
  - 5-fold x 10 repeats.

  python results/run_preference_tradeoff.py
"""
import csv, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.model_selection import KFold
import simulate_learning as S
from preference import PreferenceClassifier, choose, question_features
from run_preference import load, replay

CFG = dict(k=12, C=0.1)
TAUS = [round(x, 2) for x in np.arange(0.40, 0.96, 0.05)]
REPEATS, FOLDS, ALLOW = 10, 5, 0.02


def run(name):
    ds, texts, extra = load(name)
    items, ids = ds["items"], [m["id"] for m in ds["models"]]
    n = len(items)
    E, M = question_features(texts)
    kinds = [it["kind"] for it in items]
    Y = [{m: it["m"][m][0] for m in ids} for it in items]
    if extra:
        Ex, Mx = question_features([e[0] for e in extra]); kx = [e[1] for e in extra]; Yx = [e[2] for e in extra]

    def fit(tr):
        Et, Mt, kt, Yt = E[tr], M[tr], [kinds[i] for i in tr], [Y[i] for i in tr]
        if extra:
            Et, Mt, kt, Yt = np.vstack([Et, Ex]), np.vstack([Mt, Mx]), kt + kx, Yt + Yx
        return PreferenceClassifier(ids, **CFG).fit(Et, Mt, kt, Yt)

    curve = {(r, t): [] for r in ("classifier", "table") for t in TAUS}
    point = {r: [] for r in ("classifier", "table", "Auto plan", "price plan")}
    for rep in range(REPEATS):
        for tr, te in KFold(FOLDS, shuffle=True, random_state=2000 + rep).split(np.arange(n)):
            order = list(np.argsort([np.mean([items[i]["m"][m][2] for i in tr]) for m in ids]))
            tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
            kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
            plan0, plan2 = dict(kl0.plan(0)[0]), dict(kl2.plan(2)[0])
            fb = max(set(plan0.values()), key=list(plan0.values()).count)
            target = np.mean([it["m"][plan0.get(it["kind"], fb)][0] for it in tr_items]) - ALLOW
            oof_c, oof_t = np.zeros((n, len(ids))), np.zeros((n, len(ids)))
            for a, b in KFold(4, shuffle=True, random_state=rep).split(tr):
                a, b = tr[a], tr[b]
                c = fit(a); kb = [kinds[i] for i in b]
                oof_c[b], oof_t[b] = c.proba(E[b], M[b], kb), c.table_matrix(kb)
            c = fit(tr); kte = [kinds[i] for i in te]
            P_ = {"classifier": (oof_c, c.proba(E[te], M[te], kte)), "table": (oof_t, c.table_matrix(kte))}
            for r, (oof, pte) in P_.items():
                acc_in = {t: np.mean([items[i]["m"][ids[choose(oof[i], order, t)]][0] for i in tr]) for t in TAUS}
                ok = [t for t in TAUS if acc_in[t] >= target]
                tau = min(ok) if ok else max(TAUS, key=lambda t: acc_in[t])
                for t in TAUS:
                    curve[(r, t)].append((len(te), replay(ds, te_items, [ids[choose(p, order, t)] for p in pte], kl0).mean(0)))
                point[r].append((len(te), replay(ds, te_items, [ids[choose(p, order, tau)] for p in pte], kl0).mean(0)))
            point["Auto plan"].append((len(te), replay(ds, te_items, [plan2.get(k, fb) for k in kte], kl0).mean(0)))
            point["price plan"].append((len(te), replay(ds, te_items, [plan0.get(k, fb) for k in kte], kl0).mean(0)))

    def agg(lst):
        w = np.array([x[0] for x in lst], float); A = np.array([x[1] for x in lst])
        return (A * w[:, None]).sum(0) / w.sum() * 100

    print(f"\n===== {name} ({ds['unit']} energy), per 100 questions with retries =====")
    print("trade-off as tau varies (test folds):")
    print(f"{'tau':>5} | {'classifier: first ok':>21}{'Wh':>8}{'$':>10} | {'table: first ok':>16}{'Wh':>8}{'$':>10}")
    rows = []
    for t in TAUS:
        a, b = agg(curve[("classifier", t)]), agg(curve[("table", t)])
        print(f"{t:>5.2f} | {a[0]:>20.1f}%{a[3]:>8.2f}{a[2]:>10.5f} | {b[0]:>15.1f}%{b[3]:>8.2f}{b[2]:>10.5f}")
        rows += [[name, "curve", "classifier", t, round(a[0], 1), round(a[1], 1), round(a[4], 1), round(a[3], 3), round(a[2], 6)],
                 [name, "curve", "table", t, round(b[0], 1), round(b[1], 1), round(b[4], 1), round(b[3], 3), round(b[2], 6)]]
    print(f"\noperating point set in the training fold (first-answer accuracy >= price plan - {ALLOW * 100:.0f} points):")
    print(f"{'router':<28}{'first ok':>10}{'final ok':>10}{'retries':>9}{'Wh/100':>9}{'$ /100':>10}{'energy vs price':>17}{'cost vs price':>15}{'acc vs price':>14}")
    p0 = agg(point["price plan"])
    for r in ("price plan", "Auto plan", "table", "classifier"):
        a = agg(point[r])
        lab = {"price plan": "price-only plan (table)", "Auto plan": "live Auto plan (table)", "table": "table + threshold rule", "classifier": "preference classifier"}[r]
        print(f"{lab:<28}{a[0]:>9.1f}%{a[1]:>9.1f}%{a[4]:>9.1f}{a[3]:>9.2f}{a[2]:>10.5f}{(a[3] / p0[3] - 1) * 100:>+16.0f}%{(a[2] / p0[2] - 1) * 100:>+14.0f}%{a[0] - p0[0]:>+13.1f}")
        rows.append([name, "operating point", lab, "", round(a[0], 1), round(a[1], 1), round(a[4], 1), round(a[3], 3), round(a[2], 6)])
    return rows


if __name__ == "__main__":
    rows = run("api") + run("local")
    with open(os.path.join(HERE, "preference_tradeoff.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["data", "part", "router", "tau", "first_ok_pct", "final_ok_pct", "retries_per_100", "wh_per_100", "usd_per_100"]); cw.writerows(rows)
