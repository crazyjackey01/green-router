"""Does per-question prediction buy anything for routing? The whole trade-off, not one operating point.

For each strength of the accuracy reward (la), route every held-out question with the energy objective, once using the
classifier's per-question estimates and once using the table's per-kind estimates, and record first-answer accuracy and
energy (retries included). No setting is tuned: the full curve is shown. Then energy is read off each curve at the same
accuracy. An oracle that always starts with the lowest-energy model whose answer is accepted shows the room left.
5-fold x 10 repeats.

  GR_PREF_SOURCE=routellm python results/run_frontier.py
"""
import csv, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.model_selection import KFold
import simulate_learning as S
from preference import PreferenceClassifier, question_features
from run_preference import load, replay
from run_preference_plan import CFG, expected

SOURCE = os.environ.get("GR_PREF_SOURCE", "routellm")
GRID = [round(x, 2) for x in np.arange(0, 4.01, 0.2)] + [5, 6, 8, 12]
REPEATS, FOLDS = 10, 5


def run(name):
    ds, texts, extra = load(name)
    items, ids = ds["items"], [m["id"] for m in ds["models"]]
    n = len(items)
    Eq, Mq = question_features(texts, SOURCE)
    kinds = [it["kind"] for it in items]
    Y = [{m: it["m"][m][0] for m in ids} for it in items]
    if extra:
        Ex, Mx = question_features([e[0] for e in extra], SOURCE); kx = [e[1] for e in extra]; Yx = [e[2] for e in extra]
    cur = {(r, la): [] for r in ("classifier", "table") for la in GRID}
    ref = {"price-only plan": [], "oracle": []}
    for rep in range(REPEATS):
        for tr, te in KFold(FOLDS, shuffle=True, random_state=7000 + rep).split(np.arange(n)):
            tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
            Et, Mt, kt, Yt = Eq[tr], Mq[tr], [kinds[i] for i in tr], [Y[i] for i in tr]
            if extra:
                Et, Mt, kt, Yt = np.vstack([Et, Ex]), np.vstack([Mt, Mx]), kt + kx, Yt + Yx
            c = PreferenceClassifier(ids, **CFG).fit(Et, Mt, kt, Yt)
            kte = [kinds[i] for i in te]
            Pm = {"classifier": c.proba(Eq[te], Mq[te], kte), "table": c.table_matrix(kte)}
            kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
            plan0 = dict(kl0.plan(0)[0]); fb = max(set(plan0.values()), key=list(plan0.values()).count)
            c1 = np.array([np.mean([it["m"][m][1] for it in tr_items]) for m in ids]); e1 = np.array([np.mean([it["m"][m][2] for it in tr_items]) for m in ids])
            chain = {k: [[ids.index(x) for x in kl2.escalation(k, m, 2)] for m in ids] for k in set(kinds)}
            for r in ("classifier", "table"):
                EE = [expected(row, chain[kinds[i]], c1, e1)[1] / e1.mean() for row, i in zip(Pm[r], te)]
                for la in GRID:
                    pk = [ids[int(np.argmin(E - la * row))] for E, row in zip(EE, Pm[r])]
                    cur[(r, la)].append((len(te), replay(ds, te_items, pk, kl0).mean(0)))
            ref["price-only plan"].append((len(te), replay(ds, te_items, [plan0.get(k, fb) for k in kte], kl0).mean(0)))
            order = np.argsort(e1)
            orc = [next((ids[j] for j in order if it["m"][ids[j]][0]), ids[order[0]]) for it in te_items]
            ref["oracle"].append((len(te), replay(ds, te_items, orc, kl0).mean(0)))

    def agg(lst):
        w = np.array([x[0] for x in lst], float); A = np.array([x[1] for x in lst])
        return (A * w[:, None]).sum(0) / w.sum() * 100
    C = {r: np.array([agg(cur[(r, la)]) for la in GRID]) for r in ("classifier", "table")}
    p0, orc = agg(ref["price-only plan"]), agg(ref["oracle"])
    print(f"\n===== {name}, representation {SOURCE} ({ds['unit']} energy), per 100 questions with retries =====")
    print(f"{'la':>5} | {'classifier: first ok':>21}{'Wh':>8}{'$':>10} | {'table: first ok':>16}{'Wh':>8}{'$':>10}")
    rows = []
    for i, la in enumerate(GRID):
        a, b = C["classifier"][i], C["table"][i]
        print(f"{la:>5} | {a[0]:>20.1f}%{a[3]:>8.2f}{a[2]:>10.5f} | {b[0]:>15.1f}%{b[3]:>8.2f}{b[2]:>10.5f}")
        rows += [[name, "classifier", la, round(a[0], 2), round(a[3], 3), round(a[2], 6)], [name, "table", la, round(b[0], 2), round(b[3], 3), round(b[2], 6)]]
    print(f"price-only plan: first ok {p0[0]:.1f}%, {p0[3]:.2f} Wh, ${p0[2]:.5f}   |   oracle (perfect prediction): first ok {orc[0]:.1f}%, {orc[3]:.2f} Wh, ${orc[2]:.5f}")
    rows += [[name, "price-only plan", "", round(p0[0], 2), round(p0[3], 3), round(p0[2], 6)], [name, "oracle", "", round(orc[0], 2), round(orc[3], 3), round(orc[2], 6)]]

    def at(r, acc):      # lowest energy on the curve's lower envelope reaching at least this accuracy (interpolated)
        pts = sorted((x[0], x[3]) for x in C[r])
        env = [(a, min(e for a2, e in pts if a2 >= a)) for a, _ in pts]      # energy needed for >= a
        xs, ys = [p[0] for p in env], [p[1] for p in env]
        return float(np.interp(acc, xs, ys)) if xs[0] <= acc <= xs[-1] else float("nan")
    print("energy needed for the same first-answer accuracy (read off the curves):")
    for label, acc in (("price-only plan's accuracy", p0[0]), ("2 points below it (Auto level)", p0[0] - 2), ("5 points below it", p0[0] - 5)):
        ec, et = at("classifier", acc), at("table", acc)
        print(f"  {label:<32} {acc:5.1f}%: classifier {ec:6.2f} Wh ({(ec / p0[3] - 1) * 100:+.0f}% vs price-only), table {et:6.2f} Wh ({(et / p0[3] - 1) * 100:+.0f}%), classifier vs table {(ec / et - 1) * 100:+.1f}%")
        rows.append([name, f"matched: {label}", "", round(acc, 2), round(ec, 3), round(et, 3)])
    return rows


if __name__ == "__main__":
    rows = run("api") + run("local")
    with open(os.path.join(HERE, f"frontier_{SOURCE}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["data", "router", "la", "first_ok_pct", "wh_per_100", "usd_per_100_or_table_wh"]); cw.writerows(rows)
