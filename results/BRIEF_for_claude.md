# Brief: Green Router — what we built, how it works, and what the evidence says (3 Dec 2026)

You have no access to my files, so everything you need is in this brief. Please don't invent numbers beyond what is here. If something you need is missing, ask me.

## What I need from you

[Replace this line with your request. For example: "Help my team turn this into a 10-slide pitch in Korean", or "Stress-test this as a sceptical technical judge".]

## Background

- This is my team's entry for an AI x ESG startup idea contest in Korea. Documents are due Friday 4 Dec, 17:00; the final presentation is 9 Dec. My team is making the slides; my part is the router.
- Item definition: "A solution that reduces the environmental burden of AI use and proves the reduction with data."
- The claim I need to be able to make: a router that saves energy compared with normal routers that choose by price, that still takes price into account, and that actually works.
- It is infrastructure (an OpenAI-compatible API plus a savings report), not an app. A simple chat page exists only to collect real usage.

## What we made

**In one sentence:** a layer between a company's software and AI models that sends each question to the model with the best mix of accuracy, price and energy for that kind of question, learns from how users react, and reports the electricity, CO2 and water saved against always using a large model.

The pieces:

1. **A learning router.** Chooses the starting model for each question and updates itself from every user reaction.
2. **A retry ladder.** If the user says the answer is not enough, a stronger model answers. Every attempt's energy and cost is counted.
3. **An answer-checker.** A small trained classifier (not another LLM call) that estimates whether an answer is sufficient, used to interpret users who say nothing.
4. **A labelling pipeline.** Candidate models answer a question set and an AI judge marks each answer, which gives the router its starting knowledge.
5. **Energy accounting.** Estimated energy for API models, measured energy for local models, converted to CO2 and water.
6. **A savings report and dashboard**, and a password-protected chat page for collecting usage.

## How it works

### One question, start to finish

1. The question arrives at an OpenAI-compatible endpoint. For a customer this is a one-line change: point existing calls at Green Router.
2. The router assigns the question a **kind**: translation, summary, proofreading, code, reasoning, or general. This is a keyword rule today; a grouping by meaning (embeddings + clustering) exists as a candidate and is adopted only if it predicts feedback better.
3. The router looks up its table for that kind and picks a starting model (next section).
4. That model answers. The reply carries which model answered, its cost, its energy, and what a price-only router would have chosen.
5. Under the answer the user can press "not enough, try a stronger model" or "good enough", or do nothing.
6. On "not enough", the router picks the next model that is meaningfully more accurate for that kind and answers again. This can repeat.
7. Every attempt is logged with tokens, cost, energy and the user's reaction, and the table is updated immediately.

### How the router decides

- **What it knows.** For every kind × model: how often that model's answer was sufficient (a running count of successes and failures, with uncertainty), and the average real cost and energy per answer. Thin cells borrow from the model's overall record.
- **What it optimises.** It does not judge single answers in isolation. It searches for the assignment of one starting model per kind that minimises a blend of price and energy, counting the expected retries, subject to an accuracy and cost limit.
- **The eco level sets the limit.** One setting, "how much is the customer willing to give up":

| Level | Accuracy it may give up | Extra cost it may accept | Behaviour |
|---|---|---|---|
| 0 | 0 | 0 | Price only: a normal price router |
| 1 | 1 point | 10% | |
| 2 = **Auto (default)** | 2 points | 20% | Our recommended trade-off |
| 3 | 3 points | 30% | |
| 4 | 5 points | 50% | Most energy saved |

  So price is always a factor: level 0 is price alone, and higher levels trade a bounded amount of accuracy and cost for lower energy.

### How it learns

- **Retry** on a model's answer = one failure for that kind × model.
- **"Good enough"** = one success.
- **Silence** = a success weighted by the answer-checker's estimate, so wrong answers that users don't flag stop being counted as full successes.
- **Exploration.** About 5% of requests (more when the router is unsure) go to a model it would not normally pick, weighted towards models it knows least about and away from expensive ones. This is how it learns about models it doesn't use and adopts new ones.
- **Start.** The table was seeded from 549 labelled questions, so it does not begin from zero.
- **Periodic step.** A retrain command refits the answer-checker and the predictor from accumulated logs, re-derives kinds, and promotes a new version only if it does better on held-out feedback.

### How the environmental numbers are produced

- **API models (estimated):** electricity = output tokens × an estimated Wh per 1,000 tokens for that model, from EcoLogits 0.12.0 (an open-source estimator).
- **Local models (measured):** GPU power and CPU package energy were metered for every answer on a laptop, idle power subtracted.
- **CO2** = electricity × 1.15 (datacentre overhead, PUE; AWS global figure) × 0.4173 kg CO2eq/kWh (Korea's national electricity emission factor for 2023).
- **Water** = electricity × 0.36 L/kWh (on-site cooling water, WUE; U.S. data-centre average for 2023, Lawrence Berkeley National Laboratory estimate).
- **Saving** = what gpt-4o with no instruction would have used for the same question, minus everything the router used, retries included.
- CO2 and water are fixed multiples of electricity, so their saving percentages always equal the electricity percentage.

### How it is built

- Python, FastAPI server: chat endpoint (OpenAI-compatible), retry and "good enough" endpoints, report endpoint, a chat page and a dashboard.
- SQLite log of every request and every step. Router state in a JSON file, versioned.
- API models through OpenRouter; local models through Ollama.
- The answer-checker and predictor are logistic regressions (scikit-learn) on simple question features, the outputs of RouteLLM's pretrained router (run locally, unmodified), and text embeddings.
- Working on one laptop with real models. Not deployed publicly; no real customers.

### What the router currently chooses (API models, Auto)

| Kind | Auto starts with | A price router would start with |
|---|---|---|
| Translation | gpt-4o-mini | gpt-4o-mini |
| Summary | GPT-5.6 Luna | GPT-5.6 Luna |
| Proofreading | GPT-5.6 Luna | GPT-5.6 Luna |
| General | Gemini 3.1 Flash-Lite | Gemini 3.1 Flash-Lite |
| Code | Gemini 3.1 Flash-Lite | Gemini 3.1 Flash-Lite |
| Reasoning | gpt-4o-mini (47% correct) | gpt-oss-120b (62% correct) |

On this model pool the eco and price settings differ only for reasoning questions. gpt-oss-120b is cheaper than gpt-4o-mini but is estimated at about ten times the energy per answer.

## Evidence

Keep three things apart when you use these: **estimated** vs **measured** energy, and **simulated** users (an AI judge's or answer key's verdict stands in for the user's reaction) vs real ones. All figures are per 100 questions with retries included unless stated.

### A. Learning router on API models (energy estimated, simulated users)

249 Korean questions labelled for all models, replayed in 50 random orders. The router sees feedback only for the model it chose.

| | First answer correct | Energy | Cost |
|---|---|---|---|
| gpt-4o first, then escalate | 83.4% | 35.0 Wh | $0.209 |
| Learning router, level 0 (price) | 81.6% | 20.3 Wh | $0.079 |
| Learning router, Auto | 79.8% | 15.5 Wh | $0.074 |

- Auto against the price setting: 24% less estimated energy, 7% lower cost, 1.9 points lower first-answer accuracy. Final accuracy after retries is the same, 98.5%.
- Auto against gpt-4o first: 56% less energy, 65% less cost.
- Against a price router that already knows every answer in advance, Auto uses only 5% less energy and costs 16% more, because learning needs exploration.
- From nothing, first-answer accuracy went from 77% to 82% over 1,000 simulated interactions and energy from 22 to 17 Wh per 100.
- With the answer-checker on and careless users (half of wrong answers not flagged), first answers correct rose from 73.7% to 77.1% and the gap to the best plan closed from 5.4 to 0.2 points. With the checker, Auto used 19.9% less energy than the price setting, against 22.8% without it.

### B. Measured energy where price and energy disagree (local models, simulated users)

Five local models that all have a public hosted price (OpenRouter list prices, 3 Dec 2026), 250 English benchmark questions graded against answer keys, energy measured per answer on a laptop with an 8 GB GPU.

| Model | Correct | Measured mWh per answer | List price, $ per 1M output tokens | Price rank | Energy rank |
|---|---|---|---|---|---|
| Llama 3.2 3B | 68.8% | 18.7 | 0.33 | 5 (dearest) | 1 (lowest) |
| Gemma 3 4B | 70.0% | 38.8 | 0.10 | 3 | 2 |
| Llama 3.1 8B | 76.4% | 56.8 | 0.08 | 2 | 3 |
| Mistral Nemo 12B | 76.4% | 90.4 | 0.03 | 1 (cheapest) | 4 |
| Gemma 3 12B | 82.8% | 211.7 | 0.15 | 4 | 5 |

| | First answer correct | Measured Wh | Cost |
|---|---|---|---|
| Largest model first | 82.8% | 24.10 | $0.00362 |
| Price setting, every answer known | 82.0% | 16.11 | $0.00262 |
| Auto, every answer known | 80.0% | 14.08 | $0.00248 |
| Level 3, every answer known | 79.6% | 12.88 | $0.00282 |
| Level 4, every answer known | 78.0% | 10.62 | $0.00304 |
| Learning router at price setting (learned from half the questions) | 78.8% | 16.98 | $0.00273 |
| Learning router at Auto (learned from half the questions) | 77.2% | 14.60 | $0.00288 |

- Auto against the price setting: 13% less measured energy with every answer known, 14% less when learned. Cost −5% and +5%; accuracy −2.0 and −1.6 points.
- This is below the 20% target we set. Level 3 reaches −20% at +8% cost and −2.4 points; level 4 reaches −34% at +16% cost and −4.0 points.
- Auto against largest-model-first (learned): 39% less measured energy, 20% less cost, 6.1 points lower first-answer accuracy. Final accuracy after retries is the same for every plan (94.8%).
- Always starting with the cheapest model (Mistral Nemo) costs less than any plan ($0.0020) at 14.3 Wh and 76.9% first-answer accuracy, so on this pool it is close to Auto on energy and cost and a little less accurate.
- Limits: laptop energy is paired with hosted prices, so the two do not come from the same machine; Gemma 3 12B does not fit fully in the 8 GB GPU (67% of its measured energy was CPU, against 20–40% for the others), which inflates its energy here; 250 English benchmark questions; one run per model.

### C. The fixed ladder against gpt-4o (energy estimated, simulated users)

The earlier design: start at the lowest-energy model, climb on retry (gpt-4o-mini → Gemini 3.1 Flash-Lite → GPT-5.6 Luna → GPT-5.6 Terra). Same 249 questions.

| | gpt-4o for everything | Four-level ladder | Reduction |
|---|---|---|---|
| Electricity | 47.0 Wh | 9.8 Wh | 79.1% |
| CO2 | 22.6 g | 4.7 g | 79.1% |
| Water | 16.9 mL | 3.5 mL | 79.1% |
| Answers correct | 83.1% (gpt-4o with a concise instruction) | 98.4% after retries | |
| Retries | 0 | 46 | |

- Under the least favourable reading of the energy estimates the saving is 63.9%.
- If users retry only half of the wrong answers: 95.8% saved, 76.3% correct.
- The four models: gpt-4o-mini 67% correct, Flash-Lite 81%, Luna 92%, Terra 94%.

### D. Against RouteLLM (energy estimated)

- RouteLLM used off the shelf (choosing between gpt-4o-mini and gpt-4o) did no better than a random split on these Korean questions: 72.7% correct and 13.5 Wh at a half-and-half setting, against 74.8% and 11.7 Wh for a random split.
- The ladder uses 27% less electricity than that setting (9.8 vs 13.5 Wh) and ends at 98.4% correct, but it gets there through 46 user retries per 100, which RouteLLM does not ask for. That comparison is not like for like.
- Like for like (one answer, no retries, gpt-4o-mini or Luna, about 72% saving): our predictor 83.9% correct, RouteLLM 79.1%.

### E. Price and energy disagree on API models too (estimates)

- gpt-oss-120b is cheaper than gpt-4o-mini ($0.25 vs $0.60 per 1M output tokens) and is estimated at about ten times the energy per answer.
- Claude Haiku 5.5 costs a third of Gemini 3.1 Flash-Lite per token but its estimated energy per answer is about double.
- Gemini 3.1 Pro and GPT-5.6 Terra cost the same, but Gemini 3.1 Pro is estimated at more than ten times the energy per answer.

### F. Predicting difficulty from the question alone is weak

- A per-question predictor ("will this model be enough for this question?") reaches AUC 0.71 for gpt-4o-mini and 0.62 for Flash-Lite, and stops improving after about 300 training questions.
- That is why the router learns by kind of question and from reactions, not from a per-question difficulty score. The answer-checker (which also reads the answer) scores 0.63–0.74 and was still improving with more data.

### G. Can it choose differently without losing any first-answer accuracy? (offline test)

Rule tested: switch away from the price router's pick only to a model at least as accurate, taking the lowest-energy one within a cost cap. Tables from half the questions, evaluated on the other half, 50 splits.

| Rule | Differs from price router on | Energy | Cost | First-answer accuracy |
|---|---|---|---|---|
| Local, measured: Auto | 43% of questions | −15% | +8% | −1.9 pts |
| Local, measured: equal accuracy, cost cap +20% | 1% | 0% | +1% | −0.1 pts |
| Local, measured: equal accuracy, no cost cap | 24% | −4% | +21% | −1.2 pts |
| API, estimated: Auto | 31% of questions | −18% | 0% | −1.5 pts |
| API, estimated: equal accuracy, cost cap +20% | 1% | 0% | 0% | +0.1 pts |
| API, estimated: equal accuracy, no cost cap | 16% | −4% | +8% | +0.1 pts |

- An equally accurate, lower-energy, similarly priced alternative almost never exists in these pools. Auto's saving comes from accepting a slightly weaker first answer.
- Final accuracy after retries is identical to the price router's (98.4% API, 95.1% local); Auto needs about one more retry per 100 questions. This assumes users retry every wrong answer.

### H. What "the model" is today, and the roadmap

- Today's router is a learned table: keyword rules sort questions into six kinds, and success rates per kind × model are learned from labels and user reactions. It is a coarse classifier (a contextual bandit with a discrete context), not a neural model.
- On the live API pool it differs from a price router on reasoning questions only (about 13% of labelled questions).
- Rough data needs, my estimates and not measurements: 2,000–5,000 interactions for a solid six-kind table; 10,000–30,000 for 30–50 kinds grouped by meaning; 50,000–100,000 or more for a per-question classifier, which may still not beat the table. A new model replaces the table only if it wins on held-out feedback; that check is built.
- With more models in the pool, more price–energy mismatches are likely and the router should differ more from a price router. Seen going from one mismatch (6 API models) to several (5 local models); not tested beyond that.

### Tests set before the learning experiments

| Test | Result |
|---|---|
| Learns from a cold start (gap to best plan halves) | Pass on API data; on local data only over a longer run |
| Learns when users ignore half the wrong answers | Failed as first built; passes with the answer-checker |
| Adopts a newly added model | Partly |
| Auto saves at least 20% energy against the price setting, cost within +10%, accuracy within 2 points | Pass on API data (estimated, 19.9–22.8%); **not met on measured local data (13–14%)** |
| Feedback loop works on the running site and survives a restart | Pass |

## What is weak — please don't paper over these

- **The advantage over a price router is modest.** 24% on estimated energy with API models, 13–14% on measured energy with local models, and only 5% against a price router with perfect knowledge. The large numbers (56–79%) are against always using a big model, which any router would also beat.
- **On the current API pool, eco and price differ on one kind of question only** (reasoning), and Auto gets its saving there by starting with a weaker model and relying on retries.
- **API energy is estimated, not measured.** The models are closed; EcoLogits guesses their sizes. Flash-Lite's estimate spans a factor of seven.
- **Measured energy is laptop energy**, not datacentre energy.
- **Users are simulated.** The live site has about 19 logged questions, all mine. Nothing here is evidence from real users.
- **Quality is one AI judge's verdict** (Claude Sonnet) on the Korean questions; a human check of 25 verdicts is prepared but not done.
- **The questions are not real traffic.** Models did much worse on public questions than on the ones written for the test.
- **Conversion factors are single figures applied to every model:** an AWS global PUE, the Korean grid factor (even for models served overseas), and a U.S. average for water. Input tokens, model loading, idle time and hardware manufacturing are not counted.
- **Small samples:** 249 and 250 questions; some kinds have 14–17 questions.
- **Learning is by kind of question.** It does not judge how hard an individual question is.

## How I'd like you to work

- Use only the numbers above. Label estimates as estimates; keep "simulated" and "measured" apart; never merge the 24% (estimated) and 13–14% (measured) into one figure.
- Lead with what holds up: price and energy rank models differently (now shown with measured energy); a router that weighs both saves energy against a price-only router at a bounded cost in accuracy and price; and it has a working loop that learns from user reactions.
- Present the learning as demonstrated in replay, not with real users.
- If a claim would not survive a technical judge's question, tell me instead of softening it.
