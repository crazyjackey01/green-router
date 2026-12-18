"""Shows one routing decision in full, without calling any model: what the agent observes, what it estimates,
what it chooses and why, and how a user's reaction would change it.

  python agent_demo.py "Prove that the square root of 2 is irrational"
  python agent_demo.py                 (three built-in examples)

Needs the trained classifier (python preference.py train) and RouteLLM's weights in data/cache/routellm_bert.
"""
import copy
import sys
import warnings

warnings.filterwarnings("ignore")
import config
import kinds
import learning
import preference

NAME = {"mid_api": "gpt-4o-mini", "gptoss120": "gpt-oss-120b", "flashlite": "Gemini 3.1 Flash-Lite", "luna": "GPT-5.6 Luna",
        "large": "gpt-4o", "terra": "GPT-5.6 Terra"}


def show(question):
    ln = learning.get()
    clf = preference.load()
    kind = kinds.kind_of(question)
    p = preference.predict(question, kind)
    print("\n" + "=" * 100)
    print(f"QUESTION   {question[:90]}")
    print(f"OBSERVES   kind of question: {kind}   |   table built from {ln.kinds.get(kind, {}).get('n', 0)} earlier questions of this kind")
    if p is None:
        print("classifier unavailable (train it first); the table would choose", ln.plan()[0].get(kind)); return
    ce = {m: ln.cost_energy(kind, m) for m in ln.ids}
    print(f"\nESTIMATES  {'model':<24}{'accepted? (this question)':>26}{'(kind average)':>16}{'energy mWh':>12}{'price $/1k answers':>20}")
    for m in ln.ids:
        print(f"           {NAME.get(m, m):<24}{p[m] * 100:>25.0f}%{ln.acc(kind, m) * 100:>15.0f}%{ce[m][1] * 1000:>12.1f}{ce[m][0] * 1000:>20.3f}")
    mine = preference.route(p, kind, ln, clf.la, clf.lc)
    table, price = ln.plan()[0].get(kind), ln.price_router_choice(kind)
    print(f"\nCHOOSES    Green Router (classifier + energy objective): {NAME.get(mine, mine)}")
    print(f"           previous version (table, same for every '{kind}' question): {NAME.get(table, table)}")
    print(f"           a price-only router: {NAME.get(price, price)}")
    e = lambda m: ce[m][1] * 1000
    if mine != price:
        print(f"           first answer: {e(mine):.1f} mWh against {e(price):.1f} mWh for the price-only choice "
              f"({(e(mine) / e(price) - 1) * 100:+.0f}%), predicted acceptance {p[mine] * 100:.0f}% against {p[price] * 100:.0f}%")
    chain = ln.escalation(kind, mine)
    print(f"IF RETRIED the next answer comes from: {NAME.get(chain[0], chain[0]) if chain else '(already at the strongest model)'}")
    trial = copy.deepcopy(ln)                      # a copy: the demo does not change the real router
    before = trial.acc(kind, mine)
    trial.feedback(kind, mine, "retry")
    print(f"LEARNS     one retry on {NAME.get(mine, mine)} moves its '{kind}' estimate from {before * 100:.1f}% to {trial.acc(kind, mine) * 100:.1f}%;"
          f" 'good enough' would move it up. The classifier is refitted from these reactions with: python preference.py train")
    print(f"OVERHEAD   this decision cost about {config.ROUTER_OVERHEAD_WH['preference'] * 1000:.2f} mWh of routing energy (measured), which is added to the request's total")


if __name__ == "__main__":
    for q in sys.argv[1:] or ["1+1은?", "피보나치 수열의 일반항을 증명과 함께 유도해줘", "이 문장 맞춤법 고쳐줘: 나는 어제 학교에 갔읍니다"]:
        show(q)
