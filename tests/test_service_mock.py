"""End-to-end check of the request flow with fake model replies: answer, retry, "good enough", saved state.
Runs without network, API key or trained classifier.

  python tests/test_service_mock.py
"""
import hashlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TMP = tempfile.mkdtemp(prefix="gr_test_")
os.environ.update({"GR_MOCK": "1", "GR_MODE": "learn", "GR_USE_PREFERENCE": "0", "GR_USE_CHECKER": "0", "GR_EXPLORE": "0",
                   "GR_STYLE": "sufficient", "GR_DB": os.path.join(TMP, "requests.db"), "GR_STATE": os.path.join(TMP, "state.json")})
sys.path.insert(0, ROOT)

LIVE = [os.path.join(ROOT, "data", "router_state.json"), os.path.join(ROOT, "green_router.db")]


def _digest():
    return [hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None for p in LIVE]


BEFORE = _digest()

import config      # noqa: E402  (the environment above must be set first)
import db          # noqa: E402
import learning    # noqa: E402
import service     # noqa: E402
from learner import Learner   # noqa: E402

Q = [{"role": "user", "content": "이 문장 영어로 번역해줘: 내일 회의는 3시입니다"}]


def test_mock_mode_has_its_own_files_by_default():
    env = {k: v for k, v in os.environ.items() if k not in ("GR_DB", "GR_STATE")}
    out = subprocess.check_output([sys.executable, "-c", "import config; print(config.DB_PATH); print(config.ROUTER_STATE_PATH)"],
                                  cwd=ROOT, env=env, text=True).split()
    assert "mock" in os.path.basename(out[0]) and "mock" in os.path.basename(out[1]), out


def test_answer_is_logged_with_routing_energy_counted():
    r = service.chat(Q, user="t1")
    d = r["decision"]
    assert r["text"] and d["mode"] == "learn" and d["chosen"] in learning.get().ids
    assert d["router_overhead_wh"] > 0
    row = db.request(r["request_id"])
    assert row["kind"] == d["kind"] and row["chosen"] == d["chosen"] and row["cost_usd"] > 0


def test_retry_goes_to_another_model_and_lowers_the_estimate():
    r = service.chat(Q, user="t2")
    kind, first = r["decision"]["kind"], r["decision"]["chosen"]
    ln = learning.get()
    before = ln.acc(kind, first)
    e = service.escalate(r["request_id"], Q)
    # The next model is chosen from the table as it stands after the retry is counted, so it can differ from the
    # ladder shown with the first answer (seen here: shown luna, served flashlite).
    assert e is not None and e["model"] != first and e["model"] in ln.ids
    assert ln.acc(kind, first) < before
    assert db.request(r["request_id"])["fb"] == "retry"


def test_good_enough_raises_the_estimate_once():
    r = service.chat(Q, user="t3")
    kind, first = r["decision"]["kind"], r["decision"]["chosen"]
    ln = learning.get()
    before = ln.acc(kind, first)
    service.mark_ok(r["request_id"])
    after = ln.acc(kind, first)
    assert after > before
    service.mark_ok(r["request_id"])                 # a second click must not count again
    assert ln.acc(kind, first) == after


def test_no_reaction_counts_as_weak_success_when_the_user_moves_on():
    r = service.chat(Q, user="t4")
    ln = learning.get()
    t = ln.t
    service.chat(Q, user="t4")                       # same user asks again without reacting to the first answer
    assert ln.t == t + 1 and db.request(r["request_id"])["fb"] == "silent"


def test_state_is_saved_and_reloads():
    ln = learning.get()
    saved = Learner.load(config.ROUTER_STATE_PATH)
    assert saved.t == ln.t and saved.kinds.keys() == ln.kinds.keys()


def test_live_log_and_state_are_untouched():
    assert _digest() == BEFORE


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok   ", name)
            except Exception as ex:      # noqa: BLE001
                fails += 1; print("FAIL ", name, "-", repr(ex)[:300])
    sys.exit(1 if fails else 0)
