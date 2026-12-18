"""Third test: the classifier's estimates inside the router's own objective.

The live router minimises energy subject to two limits set by the eco level (Auto: first-answer accuracy no more than
2 points below the price-only plan, cost no more than 20% above it), with one decision per kind of question.
Here the same objective is solved per question: for each question pick the model minimising
    expected energy (retries included) - la * P(accepted) + lc * expected cost (retries included)
where la and lc are set inside the training fold so that both limits hold there. Run once with the classifier's
per-question estimates and once with the table's per-kind estimates. Written after the first two tests; 5-fold x 10 repeats.

  python results/run_preference_plan.py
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

CFG = dict(k=12, C=0.1)
LA = [round(x, 1) for x in np.arange(0, 3.01, 0.1)] + [4, 5, 8]      # finer steps since 18 Dec evening: the coarse grid jumped past good points
LC = [0, 0.25, 0.5, 1, 2, 4]
# How the accuracy and cost limits are set inside the training fold:
#   insample (first version)  the price-only plan replayed on the questions it was fitted to. This flatters the plan by
#                             about 1.7 points, so the limit was stricter than the eco level intends.
#   oof (since 18 Dec, 19:30) the price-only plan fitted on one part of the training fold and replayed on the other,
#                             which is how the candidates themselves are scored.
BASE = os.environ.get("GR_BASE", "oof")
SOURCE = os.environ.get("GR_PREF_SOURCE", "bge")      # question representation: bge | routellm | both
REPEATS, FOLDS, DA, DC = 10, 5, 0.02, 0.20


def expected(p, chains, c1, e1):
    """Expected total (cost, energy) per starting model, following that model's retry chain with acceptance p."""
    C, E = np.zeros(len(p)), np.zeros(len(p))
    for j in range(len(p)):
        reach = 1.0
        for m in [j] + chains[j]:
            C[j] += reach * c1[m]; E[j] += reach * e1[m]; reach *= 1 - p[m]
    return C, E


def run(name):
    ds, texts, extra = load(name)
    items, ids = ds["items"], [m["id"] for m in ds["models"]]
    n = len(items)
    Eq, Mq = question_features(texts, SOURCE)
    kinds = [it["kind"] for it in items]
    Y = [{m: it["m"][m][0] for m in ids} for it in items]
    if extra:
        Ex, Mx = question_features([e[0] for e in extra], SOURCE); kx = [e[1] for e in extra]; Yx = [e[2] for e in extra]

    def fit(tr):
        Et, Mt, kt, Yt = Eq[tr], Mq[tr], [kinds[i] for i in tr], [Y[i] for i in tr]
        if extra:
            Et, Mt, kt, Yt = np.vstack([Et, Ex]), np.vstack([Mt, Mx]), kt + kx, Yt + Yx
        return PreferenceClassifier(ids, **CFG).fit(Et, Mt, kt, Yt)

    names = ["price-only plan (table)", "live Auto plan (table)", "table, per-question objective", "preference classifier, per-question objective", "always lowest-energy model"]
    res = {r: [] for r in names}
    differs = []
    for rep in range(REPEATS):
        for tr, te in KFold(FOLDS, shuffle=True, random_state=3000 + rep).split(np.arange(n)):
            tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
            kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
            plan0, plan2 = dict(kl0.plan(0)[0]), dict(kl2.plan(2)[0])
            fb = max(set(plan0.values()), key=list(plan0.values()).count)
            c1 = np.array([np.mean([it["m"][m][1] for it in tr_items]) for m in ids])
            e1 = np.array([np.mean([it["m"][m][2] for it in tr_items]) for m in ids])
            chain = {k: [[ids.index(x) for x in kl2.escalation(k, m, 2)] for m in ids] for k in set(kinds)}
            base = replay(ds, tr_items, [plan0.get(it["kind"], fb) for it in tr_items], kl0).mean(0)
            oof_c, oof_t = np.zeros((n, len(ids))), np.zeros((n, len(ids)))
            base_oof, w_oof = np.zeros(5), 0
            for a, b in KFold(4, shuffle=True, random_state=rep).split(tr):
                a, b = tr[a], tr[b]
                c = fit(a); kb = [kinds[i] for i in b]
                oof_c[b], oof_t[b] = c.proba(Eq[b], Mq[b], kb), c.table_matrix(kb)
                # the price-only plan scored the same way as the candidates: fitted on one part, replayed on the other
                ka = S.knowledge(ds, 0, items=[items[i] for i in a]); pa = dict(ka.plan(0)[0]); fa = max(set(pa.values()), key=list(pa.values()).count)
                base_oof += len(b) * replay(ds, [items[i] for i in b], [pa.get(k, fa) for k in kb], ka).mean(0); w_oof += len(b)
            if BASE == "oof":
                base = base_oof / w_oof
            c = fit(tr); kte = [kinds[i] for i in te]

            def picks(Pm, idx, la, lc):
                out = []
                for row, i in zip(Pm, idx):
                    C, E = expected(row, chain[kinds[i]], c1, e1)
                    out.append(ids[int(np.argmin(E / e1.mean() - la * row + lc * C / c1.mean()))])
                return out

            pk = {}
            for r, oof, pte in (("table, per-question objective", oof_t, c.table_matrix(kte)),
                                ("preference classifier, per-question objective", oof_c, c.proba(Eq[te], Mq[te], kte))):
                best, best_fb = None, None
                for la in LA:
                    for lc in LC:
                        m_ = replay(ds, tr_items, picks(oof[tr], tr, la, lc), kl0).mean(0)
                        if m_[0] >= base[0] - DA and m_[2] <= base[2] * (1 + DC) and (best is None or m_[3] < best[0]):
                            best = (m_[3], la, lc)
                        if best_fb is None or m_[0] > best_fb[0]:
                            best_fb = (m_[0], la, lc)
                _, la, lc = best or best_fb
                pk[r] = picks(pte, te, la, lc)
            pk["price-only plan (table)"] = [plan0.get(k, fb) for k in kte]
            pk["live Auto plan (table)"] = [plan2.get(k, fb) for k in kte]
            pk["always lowest-energy model"] = [ids[int(np.argmin(e1))]] * len(te)
            for r in names:
                res[r].append((len(te), replay(ds, te_items, pk[r], kl0).mean(0)))
            differs.append(np.mean([a != b for a, b in zip(pk["preference classifier, per-question objective"], pk["price-only plan (table)"])]))

    def agg(lst):
        w = np.array([x[0] for x in lst], float); A = np.array([x[1] for x in lst])
        return (A * w[:, None]).sum(0) / w.sum() * 100

    p0 = agg(res[names[0]])
    print(f"\n===== {name}, representation {SOURCE}, limits from {BASE} baseline ({ds['unit']} energy), per 100 questions with retries; limits: accuracy >= price plan - {DA * 100:.0f} points, cost <= +{DC * 100:.0f}% =====")
    print(f"{'router':<46}{'first ok':>10}{'final ok':>10}{'retries':>9}{'Wh/100':>9}{'$ /100':>10}{'energy':>9}{'cost':>7}{'acc':>7}")
    rows = []
    for r in names:
        a = agg(res[r])
        print(f"{r:<46}{a[0]:>9.1f}%{a[1]:>9.1f}%{a[4]:>9.1f}{a[3]:>9.2f}{a[2]:>10.5f}{(a[3] / p0[3] - 1) * 100:>+8.0f}%{(a[2] / p0[2] - 1) * 100:>+6.0f}%{a[0] - p0[0]:>+7.1f}")
        rows.append([name, r, round(a[0], 1), round(a[1], 1), round(a[4], 1), round(a[3], 3), round(a[2], 6),
                     round((a[3] / p0[3] - 1) * 100, 1), round((a[2] / p0[2] - 1) * 100, 1), round(a[0] - p0[0], 1)])
    print(f"the classifier starts on a different model from the price-only plan for {np.mean(differs) * 100:.0f}% of questions")
    return rows


if __name__ == "__main__":
    rows = run("api") + run("local")
    with open(os.path.join(HERE, f"preference_plan_{SOURCE}_{BASE}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["data", "router", "first_ok_pct", "final_ok_pct", "retries_per_100", "wh_per_100", "usd_per_100",
                                         "energy_vs_price_pct", "cost_vs_price_pct", "accuracy_vs_price_points"]); cw.writerows(rows)
