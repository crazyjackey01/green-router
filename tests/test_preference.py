"""Fast checks of the preference classifier and the routing rule. No model server or API needed.
  .venv/bin/python tests/test_preference.py      (or: python -m pytest tests -q)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from preference import PreferenceClassifier, choose, route

MODELS = ["small", "mid", "big"]


def synthetic(n=400, seed=0):
    """Questions with one hidden 'difficulty' direction. small fails on hard ones, mid on the hardest, big rarely."""
    rng = np.random.default_rng(seed)
    hard = rng.normal(size=n)
    E = np.outer(hard, rng.normal(size=32)) + 0.5 * rng.normal(size=(n, 32))     # difficulty is spread over many dimensions
    M = rng.normal(size=(n, 3))
    Y = [{"small": int(h < 0.0), "mid": int(h < 1.0), "big": int(rng.random() < 0.95)} for h in hard]
    return E, M, ["general"] * n, Y, hard


class StubLearner:
    """Three models: energy and cost rise with size; retry goes to the next larger model."""
    ids = MODELS
    ce = {"small": (1.0, 1.0), "mid": (3.0, 4.0), "big": (10.0, 20.0)}
    def cost_energy(self, kind, m): return self.ce[m]
    def escalation(self, kind, m): return MODELS[MODELS.index(m) + 1:]


def test_learns_per_question_difficulty_the_table_cannot_see():
    from sklearn.metrics import roc_auc_score
    E, M, k, Y, _ = synthetic()
    tr, te = slice(0, 300), slice(300, 400)
    c = PreferenceClassifier(MODELS, k=8).fit(E[tr], M[tr], k[tr], Y[tr])
    y = [v["small"] for v in Y[te]]
    assert roc_auc_score(y, c.proba(E[te], M[te], k[te])[:, 0]) > 0.9
    assert len(set(np.round(c.table_matrix(k[te])[:, 0], 6))) == 1        # the table gives every question the same number


def test_partial_labels_are_accepted():
    E, M, k, Y, _ = synthetic(200)
    Y = [({"small": y["small"]} if i % 2 else y) for i, y in enumerate(Y)]
    p = PreferenceClassifier(MODELS, k=8).fit(E, M, k, Y).proba(E[:5], M[:5], k[:5])
    assert p.shape == (5, 3) and np.all((p > 0) & (p < 1))


def test_table_estimate_leaves_the_question_out():
    c = PreferenceClassifier(MODELS, prior=0.0)
    c._table(["a", "a", "a", "a"], [{"small": 1}, {"small": 1}, {"small": 0}, {"small": 0}])
    assert abs(c.table_p("a", "small") - 0.5) < 1e-9
    assert abs(c.table_p("a", "small", leave=1) - 1 / 3) < 1e-9


def test_threshold_rule_picks_lowest_energy_model_that_is_likely_enough():
    order = [0, 1, 2]
    assert choose(np.array([0.9, 0.95, 0.99]), order, 0.8) == 0
    assert choose(np.array([0.5, 0.85, 0.99]), order, 0.8) == 1
    assert choose(np.array([0.1, 0.2, 0.3]), order, 0.8) == 2             # nobody reaches it: most likely one


def test_route_trades_energy_against_acceptance():
    ln = StubLearner()
    easy = {"small": 0.95, "mid": 0.97, "big": 0.99}
    hard = {"small": 0.10, "mid": 0.60, "big": 0.95}
    assert route(easy, "general", ln, la=1.5, lc=0.0) == "small"
    assert route(hard, "general", ln, la=1.5, lc=0.0) != "small"          # starting small would mostly mean a wasted answer
    assert route(hard, "general", ln, la=50.0, lc=0.0) == "big"           # accuracy above everything
    assert route(hard, "general", ln, la=0.0, lc=0.0) in MODELS


def test_route_counts_the_energy_of_expected_retries():
    """A model that almost always fails is not 'low energy': its retries are counted."""
    ln = StubLearner()
    p = {"small": 0.02, "mid": 0.99, "big": 0.99}
    assert route(p, "general", ln, la=0.0, lc=0.0) == "mid"


if __name__ == "__main__":          # runs without pytest:  .venv/bin/python tests/test_preference.py
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok   ", name)
            except AssertionError as e:
                fails += 1; print("FAIL ", name, e)
    sys.exit(1 if fails else 0)
