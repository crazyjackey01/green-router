"""Preference-based classifier: P(the user accepts model m's answer to this question).

The table in learner.py gives every question of a kind the same estimate. This model starts from that
estimate and corrects it per question, using the question's meaning (bge-m3 embedding) and simple
structure features. One pooled model is trained over all (question, model) pairs, so what makes a
question hard is learned from every model's labels at once.

Training labels are preferences: 1 = the answer was accepted (judged sufficient, or the user pressed
"good enough"), 0 = rejected (judged insufficient, or the user pressed retry).

Routing rule (choose): the lowest-energy model whose predicted acceptance is at least `tau`;
if none reaches it, the model with the highest prediction.

  python preference.py train     fit on all labels + logged user reactions -> data/preference.joblib
  python preference.py show "question text"
"""
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "data", "preference.joblib")
_loaded = None


def _logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def question_features(questions):
    """(embedding matrix, structure-feature matrix). Embeddings come from the local bge-m3 cache/server."""
    import predictors as P
    E = np.array([P.embed(q) for q in questions], dtype=float)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return E, np.array([P.meta(q) for q in questions], dtype=float)


class PreferenceClassifier:
    def __init__(self, models, k=24, C=0.3, prior=6.0, use_embedding=True, tau=0.7):
        self.models, self.k, self.C, self.prior, self.use_embedding, self.tau = list(models), k, C, prior, use_embedding, tau

    # ---- the kind table (same estimate the learner uses), needed as the starting point
    def _table(self, kinds, Y):
        s, n, sm, nm = {}, {}, {m: 0.0 for m in self.models}, {m: 0.0 for m in self.models}
        for kind, y in zip(kinds, Y):
            for m, v in y.items():
                s[(kind, m)] = s.get((kind, m), 0.0) + v
                n[(kind, m)] = n.get((kind, m), 0.0) + 1
                sm[m] += v; nm[m] += 1
        self.s, self.n, self.sm, self.nm = s, n, sm, nm

    def table_p(self, kind, m, leave=None):
        """Shrunk success rate of model m on this kind. leave = the question's own label, to leave it out."""
        sm, nm = self.sm[m], self.nm[m]
        s, n = self.s.get((kind, m), 0.0), self.n.get((kind, m), 0.0)
        if leave is not None:
            sm, nm, s, n = sm - leave, nm - 1, s - leave, n - 1
        pm = (sm + 0.5) / (nm + 1.0)
        return (s + self.prior * pm) / (n + self.prior)

    def _x(self, E, M):
        cols = [M]
        if self.use_embedding:
            cols.insert(0, self.pca.transform(self.esc.transform(E)))
        return np.hstack(cols)

    def _rows(self, X, kinds, Y=None):
        """One row per (question, model): question features, model indicator, table estimate (as a logit)."""
        R, y, idx = [], [], []
        for i, kind in enumerate(kinds):
            for j, m in enumerate(self.models):
                if Y is not None and m not in Y[i]:
                    continue
                oh = np.zeros(len(self.models)); oh[j] = 1.0
                t = _logit(self.table_p(kind, m, Y[i][m] if Y is not None else None))
                R.append(np.concatenate([X[i], oh, [t]])); idx.append((i, j))
                if Y is not None:
                    y.append(Y[i][m])
        return np.array(R), np.array(y), idx

    def fit(self, E, M, kinds, Y, W=None):
        """E, M: question_features output. kinds: kind per question. Y: per question {model: 0/1} (may be partial).
        W: optional weight per question (a silent, unconfirmed acceptance counts for less)."""
        self._table(kinds, Y)
        if self.use_embedding:
            self.esc = StandardScaler().fit(E)
            self.pca = PCA(min(self.k, len(E) - 1), random_state=0).fit(self.esc.transform(E))
        R, y, idx = self._rows(self._x(E, M), kinds, Y)
        w = None if W is None else np.array([W[i] for i, _ in idx])
        self.sc = StandardScaler().fit(R)
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(self.sc.transform(R), y, sample_weight=w)
        self.n_rows = len(y)
        return self

    def proba(self, E, M, kinds):
        """Matrix [question, model] of predicted acceptance."""
        R, _, idx = self._rows(self._x(E, M), kinds)
        p = self.lr.predict_proba(self.sc.transform(R))[:, 1]
        out = np.zeros((len(kinds), len(self.models)))
        for (i, j), v in zip(idx, p):
            out[i, j] = v
        return out

    def table_matrix(self, kinds):
        return np.array([[self.table_p(k, m) for m in self.models] for k in kinds])


def choose(p_row, energy_order, tau):
    """Lowest-energy model with predicted acceptance >= tau; if none, the most likely one. Returns a column index."""
    for j in energy_order:
        if p_row[j] >= tau:
            return j
    return int(np.argmax(p_row))


# ---------------------------------------------------------------- product side
def training_data():
    """All labelled questions plus logged user reactions (retry = 0, 'good enough' = 1) -> (questions, kinds, Y)."""
    import config
    import feedback
    import kinds as K
    pool = config.LEARN_POOL
    Q, kinds_, Y = [], [], []
    for r in feedback.labelled_rows():
        y = {m: int(r[f"{m}_ok"]) for m in pool if r.get(f"{m}_ok") not in (None, "")}
        if y:
            Q.append(r["question"]); kinds_.append(K.kind_of(r["question"])); Y.append(y)
    n_labels = len(Q)
    W = [1.0] * n_labels
    for q, lab, w in feedback.usage_examples():
        lab = {m: int(v) for m, v in lab.items() if m in pool}
        if lab:
            Q.append(q); kinds_.append(K.kind_of(q)); Y.append(lab); W.append(float(w))
    return Q, kinds_, Y, W, n_labels


def train(tau=None):
    import joblib
    import config
    Q, kinds_, Y, W, n_labels = training_data()
    E, M = question_features(Q)
    clf = PreferenceClassifier(config.LEARN_POOL).fit(E, M, kinds_, Y, W)
    if tau is not None:
        clf.tau = tau
    joblib.dump(clf, PATH)
    print(f"trained on {len(Q)} questions ({n_labels} labelled, {len(Q) - n_labels} user reactions), {clf.n_rows} (question, model) pairs -> {PATH}")
    return clf


def load():
    global _loaded
    if _loaded is None and os.path.exists(PATH):
        import joblib
        _loaded = joblib.load(PATH)
    return _loaded


def predict(question, kind):
    """{model: predicted acceptance} for one question, or None if no trained model / embedding server is down."""
    clf = load()
    if clf is None:
        return None
    try:
        E, M = question_features([question])
        return dict(zip(clf.models, clf.proba(E, M, [kind])[0]))
    except Exception:
        return None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        import preference           # so the saved object is importable elsewhere
        preference.train()
    elif cmd == "show":
        import kinds as K
        q = sys.argv[2]
        print(K.kind_of(q), {m: round(float(v), 2) for m, v in (predict(q, K.kind_of(q)) or {}).items()})
    else:
        print(__doc__)
