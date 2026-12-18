"""사용할수록 나아지는 라우팅 분류기.

질문의 '종류'마다, 모델별로 "답이 충분했던 비율 · 답 하나의 비용 · 답 하나의 전력"을 계속 갱신해 두고,
그 표에서 '정확도 기준을 지키면서 가격과 전력을 함께 본 비용이 가장 낮은 모델'을 고른다.

배우는 신호 (즉시 반영, 재학습 불필요):
  재요청            → 그 (종류, 모델)에 실패 1
  '충분해요'        → 성공 1
  아무 반응 없음    → 성공에 가깝게 (기본 0.9). 재요청하지 않았다면 대개 답이 괜찮았다는 뜻이다.
                      (0.1~0.3 으로 낮게 두면, 자주 쓰는 모델일수록 점수가 깎여 좋은 선택에서 멀어진다 — 재생 실험에서 확인.)
조심성: 답이 적게 쌓인 (종류, 모델)은 추정 정확도에서 불확실성만큼 깎아서 본다. 기준 모델은 반대로 올려서 본다.
        그래서 처음에는 안전한(정확한) 모델 쪽에서 시작하고, 근거가 쌓일수록 더 싼·저전력 모델로 옮겨 간다.
탐색: 일부 요청은 평소라면 고르지 않을 모델로 보낸다. 표가 불확실할수록 많이, 확실해지면 최소 비율(기본 5%)만.
       탐색이 없으면 쓰지 않는 모델에 대해 영영 배울 수 없고, 새 모델이나 가격 변화를 알아챌 수 없다.

에코 단계(eco level): 0 = 가격만 본다(일반 가격 라우터). 단계가 오를수록 정확도와 비용을 조금 내주고 전력을 줄인다.
  단계 k 의 계획 = (0단계 계획의 정확도 − a_k) 이상, (0단계 계획의 총비용 × (1 + c_k)) 이하에서 전력이 가장 낮은 계획.
  0단계 계획 = 기준 모델 정확도 − 2%p 이상에서 총비용이 가장 낮은 계획.
"""
import json
import math
import os
import random

import numpy as np

LEVELS = {0: (0.0, 0.0), 1: (0.01, 0.10), 2: (0.02, 0.20), 3: (0.03, 0.30), 4: (0.05, 0.50)}
REF_TOLERANCE = 0.02       # 0단계: 기준 모델 정확도에서 이만큼까지 내려가도 된다
DEFAULT_TOKENS = (120, 180)  # 관측이 없을 때 쓰는 (입력, 출력) 토큰 가정


class Learner:
    def __init__(self, models, reference, eco_level=2, explore=0.05, prior_strength=6.0, weak=0.9, caution=0.1, seed=None):
        """models: [{'id', 'price_in', 'price_out', 'wh_per_1k_out'}]  (USD/100만 토큰, Wh/1000 출력 토큰)"""
        self.models = {m["id"]: dict(m) for m in models}
        self.ids = [m["id"] for m in models]
        self.reference = reference
        self.eco_level = eco_level
        self.explore = explore
        self.lam = prior_strength
        self.weak = weak
        self.caution = caution     # 덜 검증된 모델을 얼마나 조심스럽게 볼지 (표준편차의 배수)
        self.rng = random.Random(seed)
        self.kinds = {}            # kind -> {"n": 요청 수, "m": {model: {"s","f","c","e","k"}}}
        self.overall = {i: {"s": 0.0, "f": 0.0, "c": 0.0, "e": 0.0, "k": 0} for i in self.ids}
        self.t = 0                 # 반영한 사용자 반응 수
        self.version = 1
        # 종류별 보호선 (기본 꺼짐): 켜면 어떤 종류도 가격 라우터의 선택보다 정확도가 (허용폭 × 이 값) 넘게 낮은 모델에서
        # 시작하지 않는다. 재생 실험에서 3.0 으로 켜면 품질은 고르게 지켜지지만 전력 절감이 −27% → −6% 로 줄었다.
        self.kind_guard = float(os.environ.get("GR_KIND_GUARD", "0"))
        self.count_retries = True  # 시작 모델을 고를 때 예상 재요청 비용까지 센다
        self.replan_every = 1      # 반응 몇 개마다 계획을 다시 세울지 (재생 실험에서 속도용)
        self._plan_cache = {}

    # ------------------------------------------------------------ 추정값
    def _cell(self, kind, mid):
        k = self.kinds.setdefault(kind, {"n": 0, "m": {}})
        return k["m"].setdefault(mid, {"s": 0.0, "f": 0.0, "c": 0.0, "e": 0.0, "k": 0})

    def _p_model(self, mid):
        o = self.overall[mid]
        return (o["s"] + 1.0) / (o["s"] + o["f"] + 2.0)          # Beta(1,1) 사전분포

    def acc(self, kind, mid):
        """그 종류에서 이 모델의 답이 충분할 확률. 표본이 적은 칸은 모델 전체 평균 쪽으로 당긴다."""
        c = self._cell(kind, mid)
        return (c["s"] + self.lam * self._p_model(mid)) / (c["s"] + c["f"] + self.lam)

    def std(self, kind, mid):
        c = self._cell(kind, mid)
        a = c["s"] + self.lam * self._p_model(mid) * 0.5 + 0.5
        b = c["f"] + self.lam * (1 - self._p_model(mid)) * 0.5 + 0.5
        return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    def _default(self, mid):
        m = self.models[mid]
        i, o = DEFAULT_TOKENS
        return (i * m["price_in"] + o * m["price_out"]) / 1e6, o * m["wh_per_1k_out"] / 1000

    def cost_energy(self, kind, mid):
        """(답 하나의 예상 비용 USD, 예상 전력 Wh). 그 종류의 관측 → 모델 전체 관측 → 가정값 순으로 쓴다."""
        c, o = self._cell(kind, mid), self.overall[mid]
        dc, de = self._default(mid)
        oc, oe = (o["c"] / o["k"], o["e"] / o["k"]) if o["k"] else (dc, de)
        w = c["k"] / (c["k"] + 3.0)
        if c["k"]:
            return w * c["c"] / c["k"] + (1 - w) * oc, w * c["e"] / c["k"] + (1 - w) * oe
        return oc, oe

    def expected_totals(self, kind, mid, level):
        """이 모델에서 시작했을 때의 예상 총비용·총전력: 틀리면 재요청으로 다음 모델이 답하는 것까지 포함한다.
        (첫 답만 싸고 자주 틀리는 모델은, 재요청 때문에 결국 더 비쌀 수 있다.)"""
        c_tot = e_tot = 0.0
        p_reach, cur, seen = 1.0, mid, set()
        while cur is not None and cur not in seen and p_reach > 1e-3:
            seen.add(cur)
            c, e = self.cost_energy(kind, cur)
            c_tot += p_reach * c; e_tot += p_reach * e
            p_reach *= 1.0 - self.acc(kind, cur)
            nxt = [m for m in self.escalation(kind, cur, level) if m not in seen]
            cur = nxt[0] if nxt else None
        return c_tot, e_tot

    # ------------------------------------------------------------ 계획 (종류 → 모델)
    def _tables(self, level=0):
        kinds = sorted(self.kinds) or ["general"]
        w = np.array([max(self.kinds.get(k, {"n": 0})["n"], 1) for k in kinds], float)
        w /= w.sum()
        A = np.array([[self.acc(k, m) - (0.0 if m == self.reference else self.caution * self.std(k, m)) for m in self.ids] for k in kinds])
        self._ref_bonus = float((w * np.array([self.caution * self.std(k, self.reference) for k in kinds])).sum())
        CE = np.array([[self.expected_totals(k, m, level) if self.count_retries else self.cost_energy(k, m)
                        for m in self.ids] for k in kinds])
        return kinds, w, A, CE[:, :, 0], CE[:, :, 1]

    _combo_cache = {}

    @classmethod
    def _combos(cls, K, M):
        if (K, M) not in cls._combo_cache:
            import itertools
            cls._combo_cache[(K, M)] = np.array(list(itertools.product(range(M), repeat=K)), dtype=np.int16)
        return cls._combo_cache[(K, M)]

    @classmethod
    def _solve(cls, w, A, obj, cons):
        """각 종류에 모델 하나를 골라 Σ w·obj 를 최소화. cons = [(행렬, 방향, 한계, 척도)] 는 Σ w·행렬 에 대한 제약
        (방향 +1: 합 ≤ 한계, −1: 합 ≥ 한계). 조합 수가 작으면 전부 따져 보고(정확), 크면 탐욕적 교체로 푼다.
        제약을 모두 지키는 계획이 없으면 가장 덜 어기는 계획."""
        K, M = A.shape
        rows = np.arange(K)
        if M ** K <= 300000:
            combos = cls._combos(K, M)
            val = (w * obj[rows, combos]).sum(1)
            viol = np.zeros(len(combos))
            for mat, sign, lim, sc in cons:
                viol += np.maximum(0.0, sign * ((w * mat[rows, combos]).sum(1) - lim)) / sc
            ok = viol <= 1e-9
            if ok.any():
                idx = np.where(ok)[0]
                return combos[idx[val[idx].argmin()]].astype(int)
            return combos[viol.argmin()].astype(int)
        # 큰 문제: 제약을 가장 잘 지키는 계획에서 시작해, 제약을 지키면서 목적값을 줄이는 교체를 반복
        def viol_of(pick):
            return sum(max(0.0, sign * (float((w * mat[rows, pick]).sum()) - lim)) / sc for mat, sign, lim, sc in cons)
        pick = np.array([int(np.argmax(A[k])) for k in range(K)])
        improved = True
        while improved:
            improved = False
            cur_v, cur_o = viol_of(pick), float((w * obj[rows, pick]).sum())
            best = None
            for k in range(K):
                for m in range(M):
                    if m == pick[k]:
                        continue
                    trial = pick.copy(); trial[k] = m
                    v, o = viol_of(trial), float((w * obj[rows, trial]).sum())
                    if (cur_v > 1e-9 and v < cur_v - 1e-12) or (cur_v <= 1e-9 and v <= 1e-9 and o < cur_o - 1e-15):
                        gain = (cur_v - v) if cur_v > 1e-9 else (cur_o - o)
                        if best is None or gain > best[0]:
                            best = (gain, trial)
            if best is not None:
                pick, improved = best[1], True
        return pick

    def plan(self, level=None):
        """{종류: 모델} 과 그 계획의 예상 (정확도, 비용, 전력)."""
        level = self.eco_level if level is None else level
        key = (level, self.t // self.replan_every, self.version, len(self.ids), len(self.kinds))
        if key in self._plan_cache:
            return self._plan_cache[key]
        kinds, w, A, C, E = self._tables(0)
        rows = np.arange(len(kinds))
        ref = self.ids.index(self.reference)
        acc_ref = float((w * A[:, ref]).sum()) + self._ref_bonus
        sa, sc = 0.01, max(float(C.mean()), 1e-12)
        # 0단계: 정확도 ≥ 기준 − 2%p 에서 비용 최소 (정확도 제약: −acc ≤ −한계)
        p0 = self._solve(w, A, C, [(A, -1.0, acc_ref - REF_TOLERANCE, sa)])
        acc0, cost0 = float((w * A[rows, p0]).sum()), float((w * C[rows, p0]).sum())
        if level == 0:
            pick = p0
        else:
            da, dc = LEVELS[level]
            _, _, _, C, E = self._tables(level)       # 이 단계의 재요청 순서로 다시 계산한 예상 총비용·총전력
            sc = max(float(C.mean()), 1e-12)
            # 종류별 보호선: 어떤 종류도, 가격 라우터가 그 종류에 고른 모델보다 정확도가 한참(허용폭의 3배) 낮은
            # 모델에서 시작하지 않는다. (허용된 정확도 손실을 한 종류에 몰아서 그 종류 사용자만 손해 보는 것을 막는다.)
            if self.kind_guard:
                floor = A[rows, p0] - max(0.03, self.kind_guard * da)
                E = np.where(A >= floor[:, None] - 1e-9, E, E + 1e6)
            pick = self._solve(w, A, E, [(A, -1.0, acc0 - da, sa), (C, 1.0, cost0 * (1 + dc), sc)])
            if pick is None:
                pick = p0
        out = ({k: self.ids[j] for k, j in zip(kinds, pick)},
               {"accuracy": float((w * A[rows, pick]).sum()), "cost": float((w * C[rows, pick]).sum()),
                "energy": float((w * np.minimum(E, 1e5)[rows, pick]).sum()), "reference_accuracy": acc_ref})
        if len(self._plan_cache) > 8:
            self._plan_cache = {}
        self._plan_cache[key] = out
        return out

    # ------------------------------------------------------------ 고르기
    def choose(self, kind, level=None, allow_explore=True):
        """(모델, 탐색 여부). 처음 보는 종류는 표에 추가된다."""
        self.kinds.setdefault(kind, {"n": 0, "m": {}})
        for mid in self.ids:
            self._cell(kind, mid)
        planned = self.plan(level)[0].get(kind) or self.ids[0]
        if allow_explore and self.explore > 0:
            # 탐색 대상: 이 종류에서 아직 거의 안 써 본 모델, 또는 지금 고른 모델과 정확도가 비슷한(15%p 이내) 모델.
            # 이미 한참 못하다고 확인된 모델을 계속 다시 써 보지는 않는다.
            base_acc = self.acc(kind, planned)
            others = [m for m in self.ids if m != planned and
                      (self._cell(kind, m)["s"] + self._cell(kind, m)["f"] < 8 or self.acc(kind, m) >= base_acc - 0.15)]
            if others:
                # 모델 전체에 대한 불확실성이 클수록 탐색을 많이 한다: 표가 비어 있으면 최대 30%,
                # 모델마다 답이 쌓이면 최소 비율(self.explore)로 내려간다. 종류별이 아니라 모델 전체 기준이라 빨리 줄어든다.
                u = {m: self._overall_std(m) for m in others}
                p = max(self.explore, min(0.30, 2.0 * max(u.values()) - 0.10))
                if self.rng.random() < p:
                    # 무엇을 써 볼지: 불확실할수록, 그리고 쌀수록(비용·전력이 낮을수록) 자주
                    base = min(self._blend(kind, m) for m in self.ids)
                    wts = {m: (u[m] + 0.5 * self.std(kind, m)) / math.sqrt(max(self._blend(kind, m) / max(base, 1e-12), 1.0)) for m in others}
                    r, acc = self.rng.random() * sum(wts.values()), 0.0
                    for m in others:
                        acc += wts[m]
                        if r <= acc:
                            return m, True
                    return others[-1], True
        return planned, False

    def _overall_std(self, mid):
        o = self.overall[mid]
        a, b = o["s"] + 1.0, o["f"] + 1.0
        return math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    def _blend(self, kind, mid):
        """가격과 전력을 기준 모델 대비로 정규화해 반반 섞은 값 (탐색 대상 고를 때만 쓴다)."""
        c, e = self.cost_energy(kind, mid)
        rc, re_ = self.cost_energy(kind, self.reference)
        return 0.5 * c / max(rc, 1e-12) + 0.5 * e / max(re_, 1e-12)

    def escalation(self, kind, current, level=None):
        """재요청 때 올라갈 순서: 그 종류에서 지금 모델보다 뚜렷이(3%p 이상) 정확하다고 추정되는 모델들.
        0단계는 비용 순, 그 외 단계는 가격·전력을 섞은 값 순."""
        level = self.eco_level if level is None else level
        better = [m for m in self.ids if m != current and self.acc(kind, m) >= self.acc(kind, current) + 0.03]
        key = (lambda m: self.cost_energy(kind, m)[0]) if level == 0 else (lambda m: self._blend(kind, m))
        return sorted(better, key=key)

    def price_router_choice(self, kind):
        return self.plan(0)[0].get(kind) or self.ids[0]

    # ------------------------------------------------------------ 배우기
    def saw(self, kind):
        self.kinds.setdefault(kind, {"n": 0, "m": {}})["n"] += 1

    def observe_usage(self, kind, mid, cost_usd, energy_wh):
        """답 하나의 실제 비용·전력 (토큰 수에서 계산한 값 또는 실측값)."""
        for c in (self._cell(kind, mid), self.overall[mid]):
            c["c"] += cost_usd; c["e"] += energy_wh; c["k"] += 1

    def feedback(self, kind, mid, signal, checker_p=None, checker_base=0.75):
        """signal: 'retry' | 'ok' | 'silent'.
        checker_p: (선택) 답 점검기가 본 '이 답이 충분할 확률'. 침묵일 때만 쓴다: 침묵의 기본 믿음(self.weak)을
        점검기 의견으로 조정해, 사용자가 못 알아채고 넘어간 틀린 답이 성공으로 쌓이는 것을 줄인다."""
        w_s, w_f = {"retry": (0.0, 1.0), "ok": (1.0, 0.0), "silent": (self.weak, 0.0)}[signal]
        if signal == "silent" and checker_p is not None:
            cp = min(max(checker_p, 0.02), 0.98)
            odds = (self.weak / (1 - self.weak)) * (cp / (1 - cp)) / (checker_base / (1 - checker_base))
            w_s = odds / (1 + odds)
            w_f = 1 - w_s
        for c in (self._cell(kind, mid), self.overall[mid]):
            c["s"] += w_s; c["f"] += w_f
        self.t += 1

    def seed(self, kind, mid, success, weight=1.0, cost_usd=None, energy_wh=None):
        """라벨 데이터로 미리 채워 넣기 (콜드 스타트 방지)."""
        for c in (self._cell(kind, mid), self.overall[mid]):
            c["s"] += weight * success; c["f"] += weight * (1 - success)
            if cost_usd is not None:
                c["c"] += cost_usd; c["e"] += energy_wh; c["k"] += 1
        self._plan_cache = {}

    def add_model(self, model):
        """새 모델을 후보에 넣는다. 표가 비어 있으므로 탐색이 먼저 써 본다."""
        self.models[model["id"]] = dict(model)
        if model["id"] not in self.ids:
            self.ids.append(model["id"])
            self.overall[model["id"]] = {"s": 0.0, "f": 0.0, "c": 0.0, "e": 0.0, "k": 0}
        self.version += 1
        self._plan_cache = {}

    # ------------------------------------------------------------ 저장
    def to_dict(self):
        return {"version": self.version, "t": self.t, "eco_level": self.eco_level, "explore": self.explore,
                "prior_strength": self.lam, "weak": self.weak, "caution": self.caution, "reference": self.reference,
                "models": list(self.models.values()), "kinds": self.kinds, "overall": self.overall}

    def save(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, models=None, **override):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ln = cls(models or d["models"], d["reference"], d["eco_level"], d["explore"], d["prior_strength"], d["weak"], d.get("caution", 0.1))
        ln.kinds, ln.version, ln.t = d["kinds"], d["version"], d["t"]
        for mid in ln.ids:                                   # 모델이 새로 추가됐으면 빈 칸으로 시작
            ln.overall[mid] = d["overall"].get(mid, ln.overall[mid])
        for k, v in override.items():
            setattr(ln, k, v)
        return ln

    def summary(self):
        plan, exp = self.plan()
        return {"version": self.version, "interactions_learned": self.t, "eco_level": self.eco_level,
                "plan": plan, "price_router_plan": self.plan(0)[0], "expected": exp,
                "kinds": {k: {"requests": v["n"], "accuracy": {m: round(self.acc(k, m), 3) for m in self.ids}}
                          for k, v in self.kinds.items()}}
