# Green Router — results report (2 Dec 2026)

Everything here can be regenerated with `python results/make_results.py` from the label files in `data/`.

**How to read the numbers**
- **Energy, carbon and water are estimates, not measurements.** Energy = output tokens × an EcoLogits 0.12.0 estimate per model. Carbon and water follow from the fixed factors in `config.py` (PUE 1.15, 0.4173 kg CO2/kWh, WUE 0.36 L/kWh), so their saving percentages always equal the electricity percentage.
- **Quality is one AI judge's verdict.** Claude Sonnet marks each answer "correct and complete" or not, using gpt-4o's uninstructed answer as a guide to correctness.
- **Ladder results are a replay on labelled questions.** They assume a user retries exactly when an answer is wrong.
- **Baseline for every saving:** gpt-4o answering every question with no instruction (0.47 Wh per answer on these questions).

## 1. Final model lineup and energy coefficients

All coefficients are **estimated**. Nothing in the saving calculation is measured.

| Level | Model | Est. Wh per 1,000 output tokens (range) | Model size | Answers correct | Est. Wh per answer | $ per 1M output tokens |
|---|---|---|---|---|---|---|
| 1 | gpt-4o-mini | 0.060 (0.055–0.066) | guessed by EcoLogits | 64.5% of 549 | 0.008 | 0.60 |
| 2 | Gemini 3.1 Flash-Lite | 0.245 (0.06–0.43) | guessed by EcoLogits | 80.5% of 549 | 0.042 | 1.50 |
| 3 | GPT-5.6 Luna | 0.569 (0.47–0.66) | guessed by EcoLogits | 92.4% of 249 | 0.227 | 1.20 |
| 4 | GPT-5.6 Terra | 1.688 (1.21–2.17) | guessed by EcoLogits | 93.6% of 249 | 0.664 | 12.00 |
| baseline | gpt-4o, no instruction | 1.61 (1.21–2.01) | guessed by EcoLogits | not graded on the same basis | 0.471 | 10.00 |

Tested and not used: gpt-4o with a concise instruction (83.1%, 0.226 Wh), EXAONE 3.5 2.4B (43%), EXAONE 3.5 7.8B (63%), Gemma 3 27B (74%), gpt-oss-120b (57%). Full table: `models.csv`.

**Measured reference values (not used in any saving figure).** On this laptop (RTX 4070 Laptop GPU via nvidia-smi plus CPU package via Intel RAPL, idle subtracted): EXAONE 2.4B 0.180 Wh/1k (rounds 0.151–0.200), EXAONE 7.8B 0.403 (0.390–0.423), gemma3:27b 2.235 (1.729–2.556, mostly on CPU). These are 2.6–5.4 times the datacenter estimates for the same models, because a laptop serves one request at a time.

## 2. Result at the operating point

The original design (a quality threshold picked from a curve) was replaced, with the user's agreement, by an energy-ordered **ladder**: the lowest-energy model answers first and each retry moves one level up. The reasons are in section 5. `fig1_quality_vs_saving.png` shows every strategy tested.

**Four-level ladder, 249 questions, per 100 questions**

| | Baseline (gpt-4o) | Ladder | Reduction |
|---|---|---|---|
| Electricity (server) | 47.0 Wh | 9.8 Wh | 79.1% |
| CO2 | 22.6 g | 4.7 g | 79.1% |
| Water | 16.9 mL | 3.5 mL | 79.1% |
| Answers correct | 83.1% (gpt-4o, concise) | 98.4% | — |
| Retries needed | 0 | 46 | — |

- **By question set:** 89.5% saved and 100% correct on the 100 Claude-written questions; 72.2% saved and 97.3% correct on the 149 public questions.
- **Sensitivity to the energy guesses:** 76.4% if Flash-Lite is at the top of its range; 63.9% if all four ladder models are at the top of their ranges and gpt-4o is at the bottom of its.
- **If users retry only half of wrong answers:** 95.8% saved, 76.3% correct.
- **Where the energy goes:** 67 of 100 questions stop at level 1, 23 at level 2, 7 at level 3 and 3 at level 4. Answers that were later retried cost 2.2 Wh of the ladder's 9.8 Wh. About 5 questions in 100 use more than the baseline. Table: `energy_breakdown_per_100_questions.csv`.

Alternatives (`ladders.csv`): Flash-Lite → Luna → Terra gives the same 98.4% correct with 24 retries per 100 and 70.2% saved.

## 3. Model-selection effect vs. answer-length effect

Measured on the first lineup (gpt-4o-mini or gpt-4o, 100 Claude-written questions, 20 random train/validation splits):
- **Concise instruction alone, on gpt-4o:** 42.3% saved. It shortened answers from 290 to 170 tokens and gpt-4o then scored 89 of 100.
- **Model selection on top of that:** a further 24–31 points at about 95% of gpt-4o's quality.

In the ladder, most of the saving is model choice: level 1 uses about 2% of the baseline's energy per answer. A 40-question test of a "sufficiency-first" instruction doubled answer length without raising the judge's pass rate and cut a two-level ladder's saving from 84% to 69%. The live site is running an A/B test of the two instructions; there is too little usage to report.

## 4. Where a price-based router would choose differently

In the threshold-router evaluation (six models, 20 splits), a stand-in price router (cheapest model predicted to pass) picked a different model on 35–45% of questions and kept 88–92% of gpt-4o's quality against about 95% for the energy rule. That stand-in shares our predictor and is not a real product, so treat it as illustrative.

Concrete cases where price and estimated energy point in opposite directions (`price_vs_energy_examples.csv`):
- **Claude Haiku 5.5 vs Gemini 3.1 Flash-Lite.** Haiku is a third of the price per token ($0.50 vs $1.50) but reasons at length (about 1,280 tokens per answer), so its estimated energy per answer is about double (0.115 vs 0.057 Wh).
- **Gemini 3.1 Pro vs GPT-5.6 Terra.** Same price ($12), but Gemini 3.1 Pro is estimated at more than ten times the energy per answer (about 15 vs 1.2 Wh).
- **gpt-oss-120b vs gpt-4o-mini.** gpt-oss is cheaper ($0.25 vs $0.60) and uses about ten times the estimated energy per answer (0.10 vs 0.01 Wh).

## 5. The trained router (predictor)

- **What it is:** one logistic regression per model, trained on our labels, using 14 simple question features (type, length, structure) plus the three output probabilities of RouteLLM's pretrained router. RouteLLM itself is unmodified.
- **Skill on unseen questions (AUC; 0.5 = guessing):** 0.71 for "gpt-4o-mini is enough" and 0.62 for "Flash-Lite is enough", at 549 labelled questions. RouteLLM's outputs alone: 0.67.
- **Learning curve (`fig2_learning_curve.png`):** 0.62 at 25 training questions, 0.70 at 200, 0.71 at 300 and 0.71 at 439. It rose with data and then levelled off. A variant that also reads the first answer reaches 0.75 and is still rising slowly.
- **Effect in the ladder (`predictor_skip_effect.csv`):** skipping level 1 for the 20% of questions it rates lowest cuts retries from 46 to 35 per 100 for 1.3 points of saving; skipping a random 20% cuts them to 42. The live setting skips about 14%.
- **RouteLLM off the shelf** (choosing between gpt-4o and gpt-4o-mini by its own score) did no better than a random 50/50 split on the first 100 questions.

## 5b. Compared with RouteLLM as designed

Same 249 questions, per 100 questions (`vs_routellm.csv`). RouteLLM's own score decides which questions go to the strong model.

| Approach | Electricity used | Saved | Answers correct | User retries |
|---|---|---|---|---|
| RouteLLM, gpt-4o-mini or gpt-4o, half to gpt-4o | 13.5 Wh | 71.3% | 72.7% | 0 |
| Random split, same models | 11.7 Wh | 75.1% | 74.8% | 0 |
| RouteLLM, gpt-4o-mini or Luna, half to Luna | 12.9 Wh | 72.5% | 79.1% | 0 |
| Our predictor, gpt-4o-mini or Luna, 40% to Luna, no retries | 13.2 Wh | 71.9% | 83.9% | 0 |
| Our four-level ladder | 9.8 Wh | 79.1% | 98.4% | 46 |

RouteLLM off the shelf performs like a random split here. The ladder uses 27% less electricity than RouteLLM's half-and-half setting and answers far more questions correctly, but it relies on user retries, which RouteLLM does not. With one answer and no retries, our predictor gets 83.9% correct against RouteLLM's 79.1% at about the same saving.

## 6. What not to trust, and why

- **All energy figures are estimates on guessed model sizes.** Every model in the ladder and the baseline is closed; EcoLogits guesses their sizes. Flash-Lite's range spans a factor of seven. OpenRouter may also serve a model from a different provider than EcoLogits assumes.
- **Korean grid factor and a datacenter PUE are applied to every model,** including ones served from overseas.
- **Input tokens, model loading, idle time, the router's own computation and hardware manufacturing are not counted.**
- **One AI judge, not yet checked by a person.** `judge_audit_25.md` holds 25 random verdicts for a human check. The judge is anchored to gpt-4o's reference answers, and graded without a reference it failed 25 of 100 of those references.
- **The baseline's own quality is not measured on the same basis.** The 83.1% is gpt-4o with a concise instruction.
- **The questions are not real user traffic.** 100 were written by Claude; 449 come from two public Korean sets (KoAlpaca, whose licence is not stated, and OIG-chip2-ko, Apache-2.0). Models did much worse on the public sets (gpt-4o-mini 56% vs 83%).
- **The ladder assumes users notice wrong answers.** Confidently wrong answers (for example an invented company name) will not be retried.
- **Sample sizes are small.** 249 questions for the ladder, 13–17 for some question types, and the live log has 16 questions with 3 retries.
- **The predictor is partial.** AUC 0.71, and it transfers poorly between very different question sets (0.53 trained on public, tested on Claude-written).

## 8. Learning router (3 Dec 2026)

A routing classifier that chooses by accuracy, price and energy, and updates itself from user feedback. Code: `learner.py` (the classifier), `learning.py` (product wiring), `kinds.py` (question kinds), `feedback.py relearn` (periodic update), `simulate_learning.py` (replay). The live site runs it (`GR_MODE=learn`), started from the 549 labelled questions.

**How it works**
- **Kind of question:** six keyword types by default. Grouping by meaning (bge-m3 embeddings, six groups) predicted held-out outcomes slightly better and is available with `feedback.py relearn --cluster`.
- **What it keeps:** for each kind and model, a running estimate of how often the answer was good enough, and running averages of cost and energy from real token counts.
- **How it chooses:** eco level 0 picks the plan with the lowest expected cost whose accuracy is within 2 points of the reference model (a price router). Level k picks the lowest expected energy with accuracy within a_k points of level 0 and cost within c_k of it (1: 1 pt / 10%; 2 = Auto: 2 pt / 20%; 3: 3 pt / 30%; 4: 5 pt / 50%). Expected cost and energy include the retries a weak start will cause.
- **How it learns:** a retry is a failure for that kind and model, "good enough" is a success, silence counts as 0.9 of a success. Only reactions to first answers update accuracy.
- **Exploration:** up to 30% of requests while it knows little, falling to a 5% floor, and only towards models that are untested for that kind or within 15 points of the current choice.

**Replay results.** Questions are streamed in random order; the router sees feedback only for the model it chose; the judge's verdict (API) or the answer key (local) stands in for the user. Per 100 questions, retries and their energy included, mean of 50 random orders not used for tuning. Files: `learning_summary.csv`, `learning_curves.csv`, `learning_final.txt`, `fig4_learning_cold_start.png`, `fig5_learning_careless_users.png`.

*API models, 249 Korean questions, energy estimated. Router started from half the questions, run on the other half:*

| | First answer correct | Final correct | Retries | Energy | Cost |
|---|---|---|---|---|---|
| Reference model first (gpt-4o, concise) | 83.4% | 98.5% | 24 | 35.0 Wh | $0.209 |
| Price router with full knowledge | 81.8% | 98.5% | 30 | 16.3 Wh | $0.064 |
| Best fixed Auto plan with full knowledge | 79.7% | 98.5% | 32 | 14.0 Wh | $0.066 |
| Learning router at level 0 (price) | 81.6% | 98.5% | 30 | 20.3 Wh | $0.079 |
| **Learning router at Auto** | **79.8%** | **98.5%** | **31** | **15.5 Wh** | **$0.074** |

- Auto against the learned price setting: 24% less energy, 7% less cost, 1.9 points lower first-answer accuracy.
- Auto against reference-first: 56% less energy and 65% less cost, 3.6 points lower first-answer accuracy, same final accuracy.
- Auto against a price router that already knows every answer: 5% less energy, 16% more cost. The learner pays for exploration; the fully informed plans do not.

*Local models, 250 English benchmark questions, energy measured:* reference-first (Gemma 3 12B) 83.1% and 23.0 Wh; learning router at Auto 77.4% and 16.7 Wh (27% less measured energy); Auto against the learned price setting: 11% less energy, 2.1 points lower accuracy.

*Learning from nothing (cold start):*

| | First-answer gap to the best fixed plan, start → end | Energy per 100, start → end |
|---|---|---|
| API, 249 interactions | 4.2 → −0.4 points | — |
| API, 1,000 interactions (resampled) | 3.7 → −0.8 points | 22.0 → 17.1 Wh (best plan 12.4, price router 14.8, reference first 33.7) |
| Local, 250 interactions | 12.4 → 7.9 points | — |
| Local, 1,000 interactions (resampled) | 10.2 → 3.2 points | 15.0 → 14.9 Wh (best plan 15.1, reference first 22.8) |

*Careless users (retry only half of wrong answers, and 5% of good ones):* gap 6.6 → 5.5 points on API (5.1 → 3.0 over 1,000) and 19.2 → 14.5 on local (19.4 → 9.5 over 1,000).

*A model added halfway:* API (Flash-Lite): first answers correct 76.1% before → 80.4% at the end; its share of traffic was about 30% from the moment it appeared. Local (Llama 3.1 8B): 69.3% → 76.3%, share 31% → 38%.

**Criteria fixed before the run**

| # | Criterion | Result |
|---|---|---|
| 1 | From a cold start, the accuracy gap to the best fixed plan at least halves | **Pass on API** (4.2 → −0.4). **Fail on local at 250 interactions** (closed 36%); it does halve over 1,000 (closed 69%). |
| 2 | The same with careless users | **Fail as first built:** closed 17% on API (41% over 1,000) and 25% on local (51% over 1,000). **Pass on API after adding the answer-checker** (see below): closed 96% (72% over 1,000). Still failing on local, where there is no checker. |
| 3 | A new model is adopted and results move towards the plan that includes it | **Partly.** Results improved on both; traffic share rose on local, and was flat on API because it was adopted at once. |
| 4 | Auto uses at least 20% less energy than level 0, cost within +10%, accuracy within 2 points | **Pass on API** (−24%, −7%, −1.9). **Fail on local** (−11%), as expected: those models' prices and energies rank alike. |
| 5 | On the running site, a retry and a "good enough" click change the stored estimates and survive a restart | **Pass**, with real models. |

Measured in six equal parts of each stream (about 42 interactions each) instead of the planned 60.

**Addition after the first scoring: the answer-checker interprets silence.** Because criterion 2 failed, a small trained classifier (`checker.py`: question + answer + which model → probability the answer is sufficient; trained on all 2,394 judged answers, no extra LLM call) now adjusts how much a silent reaction counts. An answer the checker doubts counts partly as a failure even if the user said nothing. It was chosen on tuning orders and then run once on 50 new random orders (`learning_checker_addendum.txt`), API data only:

| Careless users, API | Without checker | With checker |
|---|---|---|
| First answers correct, 249 interactions | 73.7% | 77.1% |
| Gap to best fixed plan, start → end | 6.7 → 4.9 points | 5.4 → 0.2 points |
| Same over 1,000 interactions | 7.5 → 5.0 points | 5.0 → 1.4 points |

With attentive users it changes little: cold start 3.1 → 0.0 points (4.8 → 0.8 without). Its cost is slightly higher energy when started from labels (17.5 against 16.7 Wh per 100), which puts Auto at 19.9% less energy than the learned price setting on those orders (22.8% without the checker), a hair under the 20% in criterion 4. The checker's scores in the replay are cross-validated, so each answer was scored by a model that had not seen that question. It is on by default on the live site (`GR_USE_CHECKER`), and needs the local embedding server; without it the router falls back to the flat 0.9.

**Design changes made during the night, all on tuning runs only**
- Silence counts 0.9, not 0.3. At 0.3 the router underrated whichever model it used most and drifted away from good choices.
- Exploration adapts to how much the router knows (up to 30% early), not a flat 5%.
- The start is chosen on expected cost and energy including likely retries.
- A cautious start: untested models are marked down slightly, the reference model up.
- A per-kind accuracy guard exists (`GR_KIND_GUARD`) and is off by default. With it on at 3×, quality is spread evenly across kinds and the energy advantage of Auto over level 0 fell from 27% to 6% on tuning runs. With it off, Auto starts reasoning questions at gpt-4o-mini (47% correct on that kind) and relies on retries.

**Limits**
- The replay is a simulation. User reactions are the AI judge's verdicts or answer keys, and "careless" users are a simple model.
- Energy for the API models is estimated; the local replay is measured but on a laptop.
- It learns by kind of question. It does not judge an individual question's difficulty.
- The earlier estimate of 26–38% less energy than a price router counted first answers only. With retries and learning costs included the figure is 24%, and it disappears against a price router that already knows every answer.
- The live site has 17 logged questions; nothing here is evidence from real users.

## 9. Overnight additions (3 Dec 2026, 04:20–05:50)

### 9a. Measured energy where price and energy disagree

Three more local models were metered on the same 250 English questions (answer keys, GPU + CPU package energy per answer), giving a pool of five models that all have a public hosted price. Prices are OpenRouter list prices looked up on 3 Dec 2026; energy is measured on this laptop. This is the first test here in which **energy is measured and the price ranking differs from the energy ranking**.

| Model | Correct | Measured mWh / answer | List price, $ / 1M output tokens | Price rank | Energy rank |
|---|---|---|---|---|---|
| Llama 3.2 3B | 68.8% | 18.7 | 0.33 | 5 (dearest) | 1 (lowest) |
| Gemma 3 4B | 70.0% | 38.8 | 0.10 | 3 | 2 |
| Llama 3.1 8B | 76.4% | 56.8 | 0.08 | 2 | 3 |
| Mistral Nemo 12B | 76.4% | 90.4 | 0.03 | 1 (cheapest) | 4 |
| Gemma 3 12B (reference) | 82.8% | 211.7 | 0.15 | 4 | 5 |

Price rank is by actual cost per answer (list price × real token counts).

**Fixed plans with every answer known** (all 250 questions, retries replayed, per 100 questions):

| Plan | First answer correct | Measured Wh | Cost $ | vs price setting |
|---|---|---|---|---|
| Reference model first | 82.8% | 24.10 | 0.00362 | |
| Price setting (level 0) | 82.0% | 16.11 | 0.00262 | |
| Level 1 | 81.2% | 15.49 | 0.00270 | energy −4%, cost +3%, −0.8 pts |
| **Auto (level 2)** | 80.0% | 14.08 | 0.00248 | **energy −13%, cost −5%, −2.0 pts** |
| Level 3 | 79.6% | 12.88 | 0.00282 | energy −20%, cost +8%, −2.4 pts |
| Level 4 | 78.0% | 10.62 | 0.00304 | energy −34%, cost +16%, −4.0 pts |

Every plan reaches the same final accuracy (94.8%) after retries.

**Learning router** (started from half the questions, run on the other half, 50 random orders, seeds 400–449, used once; no setting was tuned on this data):

| | First answer correct | Measured Wh / 100 | Cost $ / 100 |
|---|---|---|---|
| Reference model first | 83.3% | 23.97 | 0.00358 |
| Learning router, level 0 (price) | 78.8% | 16.98 | 0.00273 |
| Learning router, Auto | 77.2% | 14.60 | 0.00288 |

Auto against level 0: **measured energy −14%, cost +5%, first-answer accuracy −1.6 points.** Auto against reference-first: measured energy −39%, cost −20%, first-answer accuracy −6.1 points.

From a cold start over 1,000 interactions, the accuracy gap to the best fixed plan went from 4.5 to 2.1 points and energy from 13.6 to 13.0 Wh per 100.

What to take from this, and what not to:

- The eco setting saves measured energy against a price-only setting, in the direction the estimates predicted. The size is smaller: 13–14% here, against the 20% criterion and the 24% estimated saving on the API models. **On measured data the 20% criterion is not met at Auto**; it is met at level 3 with full knowledge (−20%, cost +8%, −2.4 points).
- The learned router is 3–5 points less accurate on the first answer than the plan with full knowledge. Half of 250 questions is little to learn from.
- Always starting with the cheapest model (Mistral Nemo) costs less than any plan ($0.0020 per 100) at 14.3 Wh and 76.9% first-answer accuracy. On cost and energy it is close to Auto; Auto is more accurate.
- The energy figures are for an 8 GB laptop GPU. Gemma 3 12B does not fit fully in GPU memory: 67% of its measured energy was CPU (142 of 212 mWh), against 20–40% for the other models (Mistral Nemo 40%). Its energy is inflated here relative to a datacentre. The prices are hosted prices, the energy is local, so this pairs two things that do not come from the same machine.
- English multiple-choice and arithmetic questions, 250 of them, one run per model.

Files: `results/run_measured_price.py`, `measured_price.txt`, `measured_price_models.csv`, `measured_price_plans.csv`, `measured_price_learning.json`. The earlier four-model data is backed up at `data/measured/answers_4models_backup.jsonl`.

### 9b. The reasoning guard (`GR_KIND_GUARD`)

On the full label table (549 questions, API models, estimated energy), the price setting and Auto choose differently only for reasoning questions.

| Setting | Model for reasoning (accuracy on reasoning) | First answer correct, all | Estimated energy vs price setting | Cost vs price setting |
|---|---|---|---|---|
| Price setting | gpt-oss-120b (62%) | 80.2% | | |
| Auto, guard off (current) | gpt-4o-mini (47%) | 78.3% | −16% | +5% |
| Auto, guard 3–5 points | Gemini Flash Lite (70%) | 81.2% | −5% | +15% |

The guard is left off: that gives the trade-off asked for (less energy, a little less accuracy). With the guard on, reasoning answers are better than the price router's, but nearly all of the energy saving goes and the cost exceeds the +10% limit. To switch, set `GR_KIND_GUARD=0.04`.

### 9c. Check of the three conversion constants

Details and sources are in `results/constants_check.md`.

- **PUE 1.15:** confirmed (AWS global figure; 1.14 for 2025).
- **Emission factor 0.4173 kg CO2eq/kWh:** confirmed as Korea's national figure for 2023, published December 2025.
- **WUE:** the original 0.84 L/kWh could not be traced to a source, so it was replaced on 3 Dec with **0.36 L/kWh** (U.S. data-centre average for 2023, Lawrence Berkeley National Laboratory estimate). It counts on-site cooling water only. Percentages are unchanged; absolute water figures are 43% of the earlier ones (baseline 16.9 mL per 100 questions, ladder 3.5 mL). The pre-change `config.py` is at `data/backup_0312/config_before_wue.py`.

### 9d. Test: switching only to models that are at least as accurate (3 Dec, afternoon)

Question: can the router choose differently from a price router without giving up any first-answer accuracy? Rule tested offline (the live rule is unchanged): for each kind, among models at least as accurate as the price router's pick, take the lowest-energy one within a cost cap. Tables built from half the questions, evaluated on the other half, 50 splits (seeds 500–549), fixed plans with full labels, per 100 questions with retries.

| Rule | Differs from price router on | Energy | Cost | First-answer accuracy |
|---|---|---|---|---|
| **Local models, measured energy** (price setting: 78.4% first, 16.28 Wh, $0.00255) | | | | |
| Auto (current rule) | 43% of questions | −15% | +8% | −1.9 pts |
| Equal accuracy, cost cap +20% | 1% | 0% | +1% | −0.1 pts |
| Equal accuracy, cost cap +100% | 16% | −1% | +7% | −0.9 pts |
| Equal accuracy, no cost cap | 24% | −4% | +21% | −1.2 pts |
| **API models, estimated energy** (price setting: 80.3% first, 18.11 Wh, $0.0709) | | | | |
| Auto (current rule) | 31% of questions | −18% | 0% | −1.5 pts |
| Equal accuracy, cost cap +20% | 1% | 0% | 0% | +0.1 pts |
| Equal accuracy, cost cap +100% | 14% | −3% | +7% | 0.0 pts |
| Equal accuracy, no cost cap | 16% | −4% | +8% | +0.1 pts |

- In these pools a model that is as accurate, lower-energy and not much dearer than the price router's pick almost never exists. Nearly all of Auto's saving comes from accepting a slightly weaker first answer.
- Final accuracy after retries is the same for every rule: 95.1% (local) and 98.4% (API). Auto costs about one extra retry per 100 questions.
- What can be claimed: same final answer quality as a price router, a different first choice on 31–43% of questions, 15–18% less energy, with every retry counted. This assumes users retry every wrong answer.

Files: `results/run_equal_accuracy.py`, `results/equal_accuracy.txt`.

### 9e. What routes today, and the classifier roadmap

- The live router is a learned table: keyword rules sort a question into one of six kinds; for each kind × model a success rate is learned from labels and user reactions. In effect a coarse classifier (a contextual bandit with a discrete context). It gives every question of a kind the same prediction.
- On the live API pool, Auto and the price setting differ on one kind only (reasoning: gpt-4o-mini against gpt-oss-120b), about 13% of the labelled questions.
- Trained classifiers exist (per-question predictor, answer-checker) but do not make the routing decision. The per-question predictor levelled off at AUC 0.71 after about 300 questions.
- Rough data needs, **estimates, not measured**: 2,000–5,000 interactions for a solid six-kind table; 10,000–30,000 for 30–50 kinds grouped by meaning; 50,000–100,000 or more for a per-question classifier, with no assurance the last one beats the table. A new model is promoted only if it wins on held-out feedback.
- A model list with all figures is in `results/MODELS.md`.

## 10. Preference classifier and RouteLLM adaptation (18 Dec 2026)

The summary and the acceptance-criteria table are in the top-level `README.md`. Files behind each statement:

| Topic | Script | Output |
|---|---|---|
| Classifier vs table, "picks the preferred model" (fixed before running) | `run_preference.py` | `preference_test.txt` (bge-m3), `preference_test_routellm.txt` (live version) |
| Same-accuracy trade-off curve (written after the first result) | `run_preference_tradeoff.py` | `preference_tradeoff.txt` |
| Classifier inside the energy objective, nested | `run_preference_plan.py` | `preference_plan.txt` (bge-m3, first limit), `preference_plan_routellm_insample.txt` (live version, first limit), `preference_plan_routellm_oof.txt` (live version, corrected limit) |
| Representations: bge-m3, RouteLLM frozen, both, RouteLLM fine-tuned | `run_routellm_adapt.py` | `routellm_adapt.txt`, `routellm_adapt.csv` |
| Eco factor on and off | `run_eco_ablation.py` | `eco_ablation.txt`, `eco_ablation_diagnosis.txt` (read the caveat) |
| Learning curve; real-user check | `run_pref_extras.py` | `pref_extras.txt`, `preference_learning_curve.csv` |
| Hard versus easy questions | `run_hard_questions.py` | `hard_questions.md` |
| Energy of routing itself | `../measure_overhead.py` | `routing_overhead.csv` |
| Whole accuracy-energy trade-off, classifier vs table, and the perfect-prediction bound | `run_frontier.py` | `frontier_routellm.txt` |
| Each acceptance criterion, printed from the files above | `criteria.py` | |

CSV files are named by representation and limit, e.g. `preference_plan_routellm_oof.csv`; `preference_plan.csv` is the first-limit RouteLLM run.

## 7. Files changed or added

- **Changed:** `config.py`, `router.py`, `backends.py`, `db.py`, `service.py`, `app.py`, `demo.py`, `eval.py`, `measure.py`, `feedback.py`
- **Unchanged:** `energy.py`
- **New code:** `predictors.py`, `ladder.py`, `chat.py`, `static/chat.html`, `serve.sh`, `data/make_questions.py`, `results/make_results.py`, `learner.py`, `learning.py`, `kinds.py`, `simulate_learning.py`, `route_demo.py`, `measure_answers.py`, `eval_measured.py`, `eval_measured_router.py`, `results/make_learning_results.py`
- **New data:** `data/questions.csv`, `data/labeled_v2.csv` (+ judgments), `data/extra/`, `data/extra2/`, `data/refs.jsonl`, `data/calibration.json`, `data/predictor.joblib`
- **Kept for reference:** `data/v1_hardcap/` (first labelling run with the hard length cap and gpt-4o as its own judge, plus pre-change copies of code)
- **Results:** this folder

API spend for all of the above was about $21 on OpenRouter.
