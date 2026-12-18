"""Held-out test of the preference classifier against the question-type table (acceptance criterion 1),
and of both against a price-only router and RouteLLM (criteria 2-4).

Fixed before looking at results:
  - "preferred model" of a question = the lowest-energy model whose answer was accepted
    (energy order = mean energy per answer in the training fold). Questions no model answered acceptably are left out.
  - both routers use the same rule: lowest-energy model whose estimate >= tau; tau is chosen inside the training fold.
  - 5-fold cross-validation repeated 10 times; nothing is tuned on a test fold.

  python results/run_preference.py
"""
import csv, json, os, random, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold
import predictors as P
import simulate_learning as S
from preference import PreferenceClassifier, choose, question_features

CONFIGS = [dict(k=24, C=0.3), dict(k=12, C=0.1), dict(use_embedding=False, C=0.3)]
TAUS = [0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
SOURCE = os.environ.get("GR_PREF_SOURCE", "bge")      # question representation: bge | routellm | both
REPEATS, FOLDS = 10, 5


def load(name):
    """-> ds, texts (per item), extra training-only questions [(text, kind, {model: 0/1})]"""
    if name == "api":
        ds = S.api_dataset()
        from router import detect_task
        extra = []
        for r in csv.DictReader(open(os.path.join(HERE, "..", "data", "extra2", "labeled_public2.csv"), encoding="utf-8")):
            y = {m["id"]: int(r[f"{m['id']}_ok"]) for m in ds["models"] if r.get(f"{m['id']}_ok") not in (None, "")}
            if y:
                extra.append((r["question"], detect_task(r["question"]), y))
        return ds, [it["id"] for it in ds["items"]], extra
    ds = S.local_dataset(k=6, models=S.PRICED_LOCAL, name="local")
    qs = {q["id"]: q for q in json.load(open(os.path.join(HERE, "..", "data", "measured", "questions_en.json"), encoding="utf-8"))}
    return ds, [qs[it["id"]]["prompt"] for it in ds["items"]], []


def replay(ds, items, picks, kl):
    """First answer from `picks`, then retries while the answer is wrong (same escalation for every router)."""
    out = []
    for it, mid in zip(items, picks):
        ok, cost, energy = it["m"][mid]
        first, tried, retries = ok, [mid], 0
        while not ok:
            chain = [m for m in kl.escalation(it["kind"], tried[-1]) if m not in tried] or \
                    sorted([m for m in kl.ids if m not in tried], key=lambda m: -kl._p_model(m))[:1]
            if not chain:
                break
            tried.append(chain[0]); ok, c, e = it["m"][chain[0]]; cost += c; energy += e; retries += 1
        out.append((first, ok, cost, energy, retries))
    return np.array(out, dtype=float)


def run(name):
    ds, texts, extra = load(name)
    items, ids = ds["items"], [m["id"] for m in ds["models"]]
    n = len(items)
    E, M = question_features(texts, SOURCE)
    kinds = [it["kind"] for it in items]
    Y = [{m: it["m"][m][0] for m in ids} for it in items]
    if extra:
        Ex, Mx = question_features([e[0] for e in extra], SOURCE); kx = [e[1] for e in extra]; Yx = [e[2] for e in extra]
    rl = np.array([P.routellm_probs(t)[0] for t in texts]) if name == "api" else None   # RouteLLM: P(strong model wins)

    def fit(cfg, tr):
        Et, Mt, kt, Yt = E[tr], M[tr], [kinds[i] for i in tr], [Y[i] for i in tr]
        if extra:
            Et, Mt, kt, Yt = np.vstack([Et, Ex]), np.vstack([Mt, Mx]), kt + kx, Yt + Yx
        return PreferenceClassifier(ids, **cfg).fit(Et, Mt, kt, Yt)

    def preferred(order, i):
        for j in order:
            if Y[i][ids[j]]:
                return j
        return -1

    routers = ["preference classifier", "question-type table", "live Auto plan (table)", "price-only plan (table)", "always lowest-energy model", "always reference model"]
    if rl is not None:
        routers += ["RouteLLM mini/gpt-4o, 20% strong", "RouteLLM mini/gpt-4o, 50% strong", "RouteLLM mini/gpt-4o, 80% strong", "RouteLLM mini/Luna, 50% strong"]
    match = {r: np.full((REPEATS, n), np.nan) for r in routers}
    rep = {r: [] for r in routers}
    aucs = {"preference classifier": {m: [] for m in ids}, "question-type table": {m: [] for m in ids}}
    chosen_cfg, taus = [], []
    for r in range(REPEATS):
        pc, pt = np.zeros((n, len(ids))), np.zeros((n, len(ids)))
        for tr, te in KFold(FOLDS, shuffle=True, random_state=1000 + r).split(np.arange(n)):
            order = list(np.argsort([np.mean([items[i]["m"][m][2] for i in tr]) for m in ids]))
            pref = {i: preferred(order, i) for i in range(n)}
            # ---- inside the training fold: pick the configuration (log loss) and tau for each router (match rate)
            oof = [np.zeros((n, len(ids))) for _ in CONFIGS]; oof_t = np.zeros((n, len(ids)))
            for a, b in KFold(4, shuffle=True, random_state=r).split(tr):
                a, b = tr[a], tr[b]
                for ci, cfg in enumerate(CONFIGS):
                    c = fit(cfg, a); oof[ci][b] = c.proba(E[b], M[b], [kinds[i] for i in b])
                oof_t[b] = c.table_matrix([kinds[i] for i in b])
            yt = np.array([[Y[i][m] for m in ids] for i in tr]).ravel()
            ci = int(np.argmin([log_loss(yt, np.clip(o[tr].ravel(), 1e-4, 1 - 1e-4)) for o in oof]))
            rate = lambda Pm, tau: np.mean([choose(Pm[i], order, tau) == pref[i] for i in tr if pref[i] >= 0])
            tau_c = max(TAUS, key=lambda t: rate(oof[ci], t)); tau_t = max(TAUS, key=lambda t: rate(oof_t, t))
            chosen_cfg.append(ci); taus.append((tau_c, tau_t))
            # ---- fit on the whole training fold, route the test fold
            c = fit(CONFIGS[ci], tr)
            kte = [kinds[i] for i in te]
            pc[te], pt[te] = c.proba(E[te], M[te], kte), c.table_matrix(kte)
            tr_items, te_items = [items[i] for i in tr], [items[i] for i in te]
            kl0, kl2 = S.knowledge(ds, 0, items=tr_items), S.knowledge(ds, 2, items=tr_items)
            plan0, plan2 = dict(kl0.plan(0)[0]), dict(kl2.plan(2)[0])
            fb = max(set(plan0.values()), key=list(plan0.values()).count)
            picks = {"preference classifier": [ids[choose(pc[i], order, tau_c)] for i in te],
                     "question-type table": [ids[choose(pt[i], order, tau_t)] for i in te],
                     "live Auto plan (table)": [plan2.get(k, fb) for k in kte],
                     "price-only plan (table)": [plan0.get(k, fb) for k in kte],
                     "always lowest-energy model": [ids[order[0]]] * len(te),
                     "always reference model": [ds["reference"]] * len(te)}
            if rl is not None:
                for frac in (20, 50, 80):
                    th = np.percentile(rl[tr], 100 - frac)
                    picks[f"RouteLLM mini/gpt-4o, {frac}% strong"] = ["large" if rl[i] >= th else "mid_api" for i in te]
                th = np.percentile(rl[tr], 50)
                picks["RouteLLM mini/Luna, 50% strong"] = ["luna" if rl[i] >= th else "mid_api" for i in te]
            for name_, pk in picks.items():
                for i, mid in zip(te, pk):
                    if pref[i] >= 0:
                        match[name_][r, i] = float(ids.index(mid) == pref[i])
                rep[name_].append((len(te), replay(ds, te_items, pk, kl0).mean(0)))
        for j, m in enumerate(ids):
            y = np.array([Y[i][m] for i in range(n)])
            if 0 < y.sum() < n:
                aucs["preference classifier"][m].append(roc_auc_score(y, pc[:, j])); aucs["question-type table"][m].append(roc_auc_score(y, pt[:, j]))

    print(f"\n===== {name}: {n} fully labelled questions" + (f" + {len(extra)} training-only questions (2 models labelled)" if extra else "")
          + f", {len(ids)} models, {ds['unit']} energy; {FOLDS}-fold x {REPEATS} repeats =====")
    print(f"configuration chosen inside training folds: {[chosen_cfg.count(i) for i in range(len(CONFIGS))]} of {CONFIGS}")
    print(f"tau chosen (median): classifier {np.median([t[0] for t in taus]):.2f}, table {np.median([t[1] for t in taus]):.2f}")
    base = None
    rows = []
    print(f"\n{'router':<36}{'picks preferred':>16}{'first ok':>10}{'final ok':>10}{'retries':>9}{'Wh/100':>9}{'$ /100':>10}")
    for rname in routers:
        mrate = np.nanmean(match[rname]) * 100
        w = np.array([x[0] for x in rep[rname]], float); A = np.array([x[1] for x in rep[rname]])
        a = (A * w[:, None]).sum(0) / w.sum() * 100
        print(f"{rname:<36}{mrate:>15.1f}%{a[0]:>9.1f}%{a[1]:>9.1f}%{a[4]:>9.1f}{a[3]:>9.2f}{a[2]:>10.5f}")
        rows.append([name, rname, round(mrate, 1), round(a[0], 1), round(a[1], 1), round(a[4], 1), round(a[3], 3), round(a[2], 6)])
    # paired difference, classifier - table, bootstrap over questions
    d = np.nanmean(match["preference classifier"], 0) - np.nanmean(match["question-type table"], 0)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() * 100 for _ in range(5000)]
    print(f"\ncriterion 1: classifier picks the preferred model {d.mean() * 100:+.1f} points vs the table "
          f"(95% interval {np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}; {len(d)} questions with a preferred model, {n - len(d)} with none)")
    print("per-model AUC on held-out questions (classifier / table): " + ", ".join(
        f"{m} {np.mean(aucs['preference classifier'][m]):.2f}/{np.mean(aucs['question-type table'][m]):.2f}" for m in ids if aucs["preference classifier"][m]))
    return rows, {"diff_points": float(d.mean() * 100), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "auc": {k: {m: float(np.mean(v)) for m, v in a.items() if v} for k, a in aucs.items()}}


if __name__ == "__main__":
    allrows, summ = [], {}
    for name in ("api", "local"):
        rows, s = run(name); allrows += rows; summ[name] = s
    with open(os.path.join(HERE, "preference_test.csv"), "w", encoding="utf-8-sig", newline="") as f:
        cw = csv.writer(f); cw.writerow(["data", "router", "picks_preferred_pct", "first_ok_pct", "final_ok_pct", "retries_per_100", "wh_per_100", "usd_per_100"]); cw.writerows(allrows)
    json.dump(summ, open(os.path.join(HERE, "preference_test.json"), "w"), indent=1)
