"""Prints the four acceptance criteria with their results, read from the committed result files.
  python results/criteria.py
"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda n: list(csv.DictReader(open(os.path.join(HERE, n), encoding="utf-8-sig")))
T = {(r["data"], r["router"]): r for r in rd("preference_test.csv")}                 # live (RouteLLM-based) classifier, fixed-in-advance test
P = {(r["data"], r["router"]): r for r in rd("preference_plan_routellm_oof.csv")}     # nested routing test, corrected limit
P1 = {(r["data"], r["router"]): r for r in rd("preference_plan.csv")}                 # same test, first (stricter) limit
J = json.load(open(os.path.join(HERE, "preference_test.json")))
CLF, PRICE = "preference classifier, per-question objective", "price-only plan (table)"
f = lambda r, k: float(r[k])
verdict = lambda ok: "MET" if ok else "NOT MET"

print("1. Classifier selects the user-preferred model at least 5 points more often than the question-type version")
for d in ("api", "local"):
    s = J[d]
    print(f"   {d:<6} {s['diff_points']:+.1f} points vs the table with the same rule (95% interval {s['ci'][0]:+.1f} to {s['ci'][1]:+.1f})  -> {verdict(s['diff_points'] >= 5)}")
print(f"   note: 'always start with the lowest-energy model' scores {f(T[('api', 'always lowest-energy model')], 'picks_preferred_pct'):.1f}% on this measure "
      f"against the classifier's {f(T[('api', 'preference classifier')], 'picks_preferred_pct'):.1f}%, so the measure cannot separate a good router from a lazy one")

g = P[("api", CLF)]
print("\n2. At least 10% less estimated energy than a standard cost/quality router   3. accuracy within 5 points, price within +15%")
for name in ("RouteLLM mini/gpt-4o, 50% strong", "RouteLLM mini/Luna, 50% strong"):
    r = T[("api", name)]
    de, dc, da = (f(g, "wh_per_100") / f(r, "wh_per_100") - 1) * 100, (f(g, "usd_per_100") / f(r, "usd_per_100") - 1) * 100, f(g, "first_ok_pct") - f(r, "first_ok_pct")
    print(f"   vs {name:<34} energy {de:+.0f}% -> {verdict(de <= -10)};  accuracy {da:+.1f} points, price {dc:+.0f}% -> {verdict(da >= -5 and dc <= 15)}")
print("   note: RouteLLM chooses between two models, Green Router among six; the two come from different random splits of the same 249 questions")

print("\n4. Eco factor on: at least 10% lower CO2 than off (CO2 is a fixed multiple of energy; 'off' = the price-only router)")
for d in ("api", "local"):
    a, b, a1 = P[(d, CLF)], P[(d, PRICE)], P1.get((d, CLF))
    de = (f(a, "wh_per_100") / f(b, "wh_per_100") - 1) * 100
    first = f", first run with the stricter limit {f(a1, 'energy_vs_price_pct'):+.0f}%" if a1 else ""
    print(f"   {d:<6} {de:+.0f}% (accuracy {f(a, 'first_ok_pct') - f(b, 'first_ok_pct'):+.1f} points, cost {(f(a, 'usd_per_100') / f(b, 'usd_per_100') - 1) * 100:+.0f}%){first}  -> {verdict(de <= -10)}")
print("   note: the accuracy limit was corrected after the first run missed on the API pool; see README")
