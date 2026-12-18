"""SQLite 로그. 질문마다 무엇을 보냈고 얼마나 썼는지, 어떤 계수로 계산했는지 남긴다."""
import json
import sqlite3
import time

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL, question TEXT, task TEXT,
  chosen TEXT, price_choice TEXT, threshold REAL, p_sufficient REAL,
  in_tokens INTEGER, out_tokens INTEGER,
  actual_wh REAL, baseline_wh REAL, wh_source TEXT,
  coef_version TEXT, escalated INTEGER DEFAULT 0, decision_json TEXT
);
"""
STEPS = """
CREATE TABLE IF NOT EXISTS steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id INTEGER, step INTEGER, model TEXT, ts REAL,
  in_tokens INTEGER, out_tokens INTEGER, wh REAL
);
"""



def conn():
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute(SCHEMA)
    c.execute(STEPS)
    cols = {r[1] for r in c.execute("PRAGMA table_info(requests)")}
    for col, typ in (("user", "TEXT"), ("satisfied", "INTEGER DEFAULT 0"), ("style", "TEXT"), ("kind", "TEXT"),
                     ("explore", "INTEGER DEFAULT 0"), ("cost_usd", "REAL DEFAULT 0"), ("baseline_cost_usd", "REAL DEFAULT 0"),
                     ("fb", "TEXT"), ("learner_version", "INTEGER"), ("answer", "TEXT"), ("checker_p", "REAL")):   # 옛 DB 에 열 추가
        if col not in cols:
            c.execute(f"ALTER TABLE requests ADD COLUMN {col} {typ}")
    return c


def log(question, decision, in_tokens, out_tokens, actual_wh, wh_source, user=None) -> int:
    chosen = next(c for c in decision["candidates"] if c["id"] == decision["chosen"])
    with conn() as c:
        cur = c.execute(
            "INSERT INTO requests (ts, question, task, chosen, price_choice, threshold, p_sufficient,"
            " in_tokens, out_tokens, actual_wh, baseline_wh, wh_source, coef_version, decision_json, user, style)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), question, decision["task"], decision["chosen"],
             decision["price_router_would_choose"], decision["threshold"], chosen["p_sufficient"],
             in_tokens, out_tokens, actual_wh, decision["baseline_wh_est"], wh_source,
             config.COEF["version"], json.dumps(decision, ensure_ascii=False), user, decision.get("style")))
        c.execute("INSERT INTO steps (request_id, step, model, ts, in_tokens, out_tokens, wh) VALUES (?,?,?,?,?,?,?)",
                  (cur.lastrowid, 0, decision["chosen"], time.time(), in_tokens, out_tokens, actual_wh))
        return cur.lastrowid


def mark_escalated(request_id: int, extra_wh: float):
    """'고성능 모델로 다시 답변'이 눌렸을 때: 재요청 표시 + 추가로 쓴 전력을 더한다."""
    with conn() as c:
        c.execute("UPDATE requests SET escalated = 1, actual_wh = actual_wh + ? WHERE id = ?",
                  (extra_wh, request_id))


def rows(limit: int = 1000):
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,))]


def add_step(request_id: int, model: str, in_tokens: int, out_tokens: int, wh: float) -> int:
    """재요청으로 한 단계 올라갔을 때: 단계 기록 + 재요청 횟수와 누적 전력 갱신. 새 단계 번호를 돌려준다."""
    with conn() as c:
        n = c.execute("SELECT COUNT(*) FROM steps WHERE request_id = ?", (request_id,)).fetchone()[0]
        c.execute("INSERT INTO steps (request_id, step, model, ts, in_tokens, out_tokens, wh) VALUES (?,?,?,?,?,?,?)",
                  (request_id, n, model, time.time(), in_tokens, out_tokens, wh))
        c.execute("UPDATE requests SET escalated = escalated + 1, actual_wh = actual_wh + ? WHERE id = ?",
                  (wh, request_id))
        return n


def steps(request_id: int | None = None):
    """요청의 단계들(순서대로). request_id 가 없으면 전체."""
    with conn() as c:
        if request_id is None:
            q = c.execute("SELECT s.*, r.question, r.satisfied FROM steps s JOIN requests r ON r.id = s.request_id "
                          "ORDER BY s.request_id, s.step")
        else:
            q = c.execute("SELECT * FROM steps WHERE request_id = ? ORDER BY step", (request_id,))
        return [dict(r) for r in q]


def request(request_id: int):
    with conn() as c:
        r = c.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
        return dict(r) if r else None


def mark_ok(request_id: int):
    """사용자가 '충분해요'를 눌렀을 때: 마지막 단계의 답이 충분했다는 강한 신호."""
    with conn() as c:
        c.execute("UPDATE requests SET satisfied = 1 WHERE id = ?", (request_id,))


def set_fields(request_id: int, **fields):
    """요청 행의 일부 열을 갱신한다 (kind, explore, cost_usd, fb 등)."""
    if not fields:
        return
    with conn() as c:
        c.execute("UPDATE requests SET " + ", ".join(f"{k} = ?" for k in fields) + " WHERE id = ?",
                  (*fields.values(), request_id))


def add_cost(request_id: int, cost_usd: float):
    with conn() as c:
        c.execute("UPDATE requests SET cost_usd = COALESCE(cost_usd, 0) + ? WHERE id = ?", (cost_usd, request_id))


def pending(user):
    """아직 반응이 기록되지 않은(재요청도 '충분해요'도 없는) 학습 모드 요청들."""
    with conn() as c:
        q = ("SELECT * FROM requests WHERE fb IS NULL AND kind IS NOT NULL AND escalated = 0 AND "
             + ("user = ?" if user else "user IS NULL"))
        return [dict(r) for r in c.execute(q, (user,) if user else ())]
