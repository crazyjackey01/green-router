"""추가 평가: 침묵을 답 점검기로 해석하는 설정을, 새 무작위 순서(시드 200~249)에서 한 번 돌린다. API 데이터만 (로컬에는 점검기가 없다)."""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import simulate_learning as S

ds = S.api_dataset()
seeds = list(range(200, 250))
out = {}
for use in (False, True):
    S.USE_CHECKER = use
    tag = "with_checker" if use else "without_checker"
    print(f"\n######## {tag} ########")
    for sc, kw in (("cold", {}), ("noisy", {}), ("warm", {}), ("cold", {"length": 1000, "bins": 10}), ("noisy", {"length": 1000, "bins": 10})):
        long = "length" in kw
        res = S.run(ds, seeds[:20] if long else seeds, sc, **kw)
        name = sc + ("_long" if long else "")
        S.show(f"[api] {name}, Auto, {tag}", res)
        g0, g1, pct = S.gap_closed(res)
        print(f"  gap to best fixed plan: first part {g0:.1f} → last part {g1:.1f} pts (closed {pct:.0f}%) | energy first part {res['curve'][0]['energy']:.1f} → last {res['curve'][-1]['energy']:.1f} Wh")
        out[f"{tag}_{name}"] = res
    r0 = S.run(ds, seeds, "warm", level=0)
    a, b = r0["total"], out[f"{tag}_warm"]["total"]
    print(f"  warm, learned level 0: first {a['first']:.1f}% energy {a['energy']:.2f} cost ${a['cost']:.4f} | Auto vs level 0: energy {(b['energy']/a['energy']-1)*100:+.0f}% cost {(b['cost']/a['cost']-1)*100:+.0f}% first {b['first']-a['first']:+.1f} pts")
    out[f"{tag}_warm_level0"] = r0
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning_checker_addendum.json"), "w"), ensure_ascii=False, indent=1)
