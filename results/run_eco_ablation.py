"""Acceptance criterion 4: the same preference classifier with the eco factor on and off.

  eco on   pick the model minimising expected ENERGY (retries included) - la * P(accepted) + lc * expected cost
  eco off  pick the model minimising expected COST   (retries included) - la * P(accepted)          (no energy term)

Both use the same classifier and the same first-answer accuracy limit (price-only table plan - 2 points), with la (and lc)
set inside the training fold: eco on takes the lowest-energy feasible setting (cost within +20%), eco off the lowest-cost one.
CO2 is a fixed multiple of energy (energy.py), so the CO2 change equals the energy change. 5-fold x 10 repeats.

READ WITH CARE (found 18 Dec, see eco_ablation_diagnosis.txt): on the API pool the "eco off" arm is a weak price router.
Its lowest-cost feasible setting costs $0.082 per 100 questions in the training folds, while the price-only table plan in
the same folds costs $0.066 at higher accuracy, and the eco-on arm $0.067. So the -25% printed for the API pool is measured
against a baseline that a simpler router beats on both cost and energy. Against the price-only table plan the same
classifier saves 8% (results/preference_plan_routellm.txt). On the local pool the eco-off arm is close to the price-only
plan (16.7 vs 16.5 Wh), so that comparison stands.

  GR_PREF_SOURCE=routellm python results/run_eco_ablation.py
"""
import csv, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.model_selection import KFold
import simulate_learning as S
from energy import footprint
from preference import PreferenceClassifier, question_features
from run_preference import load, replay
from run_preference_plan import CFG, DA, DC, LA, LC, expected

SOURCE = os.environ.get("GR_PREF_SOURCE", "routellm")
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

    def fit(tr):
        Et, Mt, kt, Yt = Eq[tr], Mq[tr], [kinds[i] for i in tr], [Y[i] for i in tr]
        if extra:
            Et, Mt, kt, Yt = np.vstack([Et, Ex]), np.vstack([Mt, Mx]), kt + kx, Yt + Yx
        return PreferenceClassifier(ids, **CFG).fit(Et, Mt, kt, Yt)

    res = {"eco on": [], "eco off": []}
    differ = []
    for rep in range(REPEATS):
        for tr, te in KFold(FOLDS, shuffle=True, random_state=6000 + rep).split(np.arange(n)):
            tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
            kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
            plan0 = dict(kl0.plan(0)[0]); fb = max(set(plan0.values()), key=list(plan0.values()).count)
            c1 = np.array([np.mean([it["m"][m][1] for it in tr_items]) for m in ids]); e1 = np.array([np.mean([it["m"][m][2] for it in tr_items]) for m in ids])
            chain = {k: [[ids.index(x) for x in kl2.escalation(k, m, 2)] for m in ids] for k in set(kinds)}
            base = replay(ds, tr_items, [plan0.get(it["kind"], fb) for it in tr_items], kl0).mean(0)
            oof = np.zeros((n, len(ids)))
            for a, b in KFold(4, shuffle=True, random_state=rep).split(tr):
                a, b = tr[a], tr[b]
                oof[b] = fit(a).proba(Eq[b], Mq[b], [kinds[i] for i in b])
            pte = fit(tr).proba(Eq[te], Mq[te], [kinds[i] for i in te])

            def picks(Pm, idx, eco, la, lc):
                out = []
                for row, i in zip(Pm, idx):
                    C, E = expected(row, chain[kinds[i]], c1, e1)
                    obj = (E / e1.mean() + lc * C / c1.mean()) if eco else C / c1.mean()
                    out.append(ids[int(np.argmin(obj - la * row))])
                return out

            pk = {}
            for eco in (True, False):
                best, fbk = None, None
                for la in LA:
                    for lc in (LC if eco else [0]):
                        m_ = replay(ds, tr_items, picks(oof[tr], tr, eco, la, lc), kl0).mean(0)
                        ok = m_[0] >= base[0] - DA and (m_[2] <= base[2] * (1 + DC) if eco else True)
                        val = m_[3] if eco else m_[2]
                        if ok and (best is None or val < best[0]): best = (val, la, lc)
                        if fbk is None or m_[0] > fbk[0]: fbk = (m_[0], la, lc)
                _, la, lc = best or fbk
                pk[eco] = picks(pte, te, eco, la, lc)
                res["eco on" if eco else "eco off"].append((len(te), replay(ds, te_items, pk[eco], kl0).mean(0)))
            differ.append(np.mean([a != b for a, b in zip(pk[True], pk[False])]))

    def agg(lst):
        w = np.array([x[0] for x in lst], float); A = np.array([x[1] for x in lst])
        return (A * w[:, None]).sum(0) / w.sum() * 100
    on, off = agg(res["eco on"]), agg(res["eco off"])
    print(f"\n===== {name}, representation {SOURCE} ({ds['unit']} energy), per 100 questions with retries =====")
    print(f"{'classifier with':<18}{'first ok':>10}{'final ok':>10}{'retries':>9}{'Wh':>8}{'CO2 g':>8}{'$':>10}")
    for lab, a in (("eco factor off", off), ("eco factor on", on)):
        print(f"{lab:<18}{a[0]:>9.1f}%{a[1]:>9.1f}%{a[4]:>9.1f}{a[3]:>8.2f}{footprint(a[3])['carbon_g']:>8.2f}{a[2]:>10.5f}")
    print(f"eco on vs off: energy and CO2 {(on[3] / off[3] - 1) * 100:+.1f}%, cost {(on[2] / off[2] - 1) * 100:+.1f}%, first-answer accuracy {on[0] - off[0]:+.1f} points; "
          f"different starting model on {np.mean(differ) * 100:.0f}% of questions")
    return [[name, lab, round(a[0], 1), round(a[1], 1), round(a[4], 1), round(a[3], 3), round(footprint(a[3])["carbon_g"], 3), round(a[2], 6)] for lab, a in (("eco off", off), ("eco on", on))]


if __name__ == "__main__":
    rows = run("api") + run("local")
    with open(os.path.join(HERE, "eco_ablation.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["data", "setting", "first_ok_pct", "final_ok_pct", "retries_per_100", "wh_per_100", "co2_g_per_100", "usd_per_100"]); cw.writerows(rows)
