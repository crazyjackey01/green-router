# Green Router

An LLM router that chooses, for each question, which model should answer it, weighing three things together: how likely the user is to accept the answer, the price, and the energy the answer uses. Ordinary routers weigh the first two only.

> Draft written with Claude Code on 18 Dec 2026 from the experiment outputs in `results/`. Numbers are copied from those files.

## Purpose and intended user

Students and small teams who already use several LLMs through one API and want lower energy use and cost without worse answers. They point their existing OpenAI-style calls at Green Router; nothing else changes except a "not enough, try a stronger model" button under each answer.

## The agent

For every question the router observes the question text and its own record of past outcomes, and chooses an action: which of six models answers first. It then observes what the user does (retry, "good enough", or nothing) and updates itself. Its objective is the lowest expected energy, retries included, subject to limits on accuracy and cost.

1. **Estimate acceptance.** A preference classifier (`preference.py`) predicts, for each model, the chance the user accepts its answer. It reads the question through RouteLLM's pretrained router, kept frozen (`routellm_adapt.py`), and starts from a table of success rates per kind of question (`learner.py`).
2. **Choose.** `preference.route` picks the model minimising expected energy minus a reward for likely acceptance plus a penalty for cost. Energy and price are known per model; only acceptance is learned.
3. **Explore.** About 5% of requests go to a model it would not have chosen, so it keeps learning about all of them.
4. **Learn.** A retry counts against the model for that kind of question, "good enough" counts for it, and silence is weighed by a small answer-checker (`checker.py`). `python preference.py train` refits the classifier on all labels plus logged reactions.

RouteLLM asks one question, "is the strong model needed?", for two models. This project reuses its reading of the question and asks "will the user accept model *m*?" for every model, then lets energy and price decide among the acceptable ones.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

.venv/bin/python tests/test_preference.py     # six checks, no model or key needed
GR_MOCK=1 .venv/bin/python demo.py            # whole flow with fake model replies
```

For real answers, create `.env` with `OPENAI_BASE_URL`, `OPENAI_API_KEY` (an OpenRouter key works), `GR_MODE=learn`, `GR_USE_PREFERENCE=1`, then `./serve.sh` and open http://localhost:8000.

**Not in the repository:** RouteLLM's weights (download `routellm/bert_gpt4_augmented` into `data/cache/routellm_bert`), the trained classifier, the request log, raw model answers, and the public benchmark samples, whose redistribution terms I have not checked. The scripts in `results/` therefore do not rerun from a fresh clone; their outputs are committed beside them.

## Acceptance criteria and results

All tests replay labelled questions: the router picks a first model, and a wrong answer is "retried" on stronger models, with every attempt's energy and cost counted. Classifier and settings are fitted on four fifths of the questions and scored on the rest (5-fold, 10 repeats). **API pool:** six hosted models, 249 Korean questions judged by an AI judge, energy *estimated* (EcoLogits). **Local pool:** five open models, 250 English benchmark questions with answer keys, energy *measured* on a laptop.

| # | Criterion | Result |
|---|---|---|
| 1 | Classifier selects the user-preferred model ≥5 points more often than the question-type version | **Not met.** Against the table using the same rule: +1.8 points on the API pool (95% interval −1.1 to +4.7), −2.0 on the local pool (−3.3 to −0.9). |
| 2 | ≥10% less estimated energy than a standard cost/quality router | **Met, with a caveat.** 15.4 Wh per 100 questions against 26.8 for RouteLLM choosing between gpt-4o-mini and gpt-4o (−42%), and 22.1 for gpt-4o-mini and GPT-5.6 Luna (−30%). |
| 3 | Accuracy no more than 5 points lower, price no more than 15% higher than that router | **Met.** First answers accepted 79.9% against 72.7% and 79.0%; cost 56% and 20% lower. |
| 4 | Eco factor on gives ≥10% lower CO2 than off | **Met after a correction, see note.** Against the best price-only router: −13% on the API pool (accuracy −0.7 points, cost −1%) and −25% on the local pool (measured; accuracy −3.3 points, cost +14%). |

Notes that change how these should be read:

- **Criterion 1.** "Preferred model" was fixed in advance as the lowest-energy model whose answer was accepted. Read literally against the previous live router, the classifier wins by 33 points, but the rule "always start with the smallest model" wins by as much, so that reading proves nothing. The classifier does predict acceptance better than the table (mean AUC 0.68 against 0.55; 0.5 is guessing), yet that has not produced better routing: the table driving the same objective does about as well.
- **Criteria 2–3.** RouteLLM chooses between two models and Green Router among six, so part of the gap is the larger pool. The two results also come from different random splits of the same questions.
- **Criterion 4.** The first run gave −8% on the API pool, a miss. I then found the accuracy limit was set from the price-only plan's score on its own training questions, which flattered it by about 1.7 points and made the router too cautious. Scoring that plan on unseen questions, as the router is scored, gives −13%. The correction was made after seeing the miss; both runs are in `results/`. A separate on/off test printed −25% for the API pool; I do not use it, because its "eco off" arm was dearer and more energy-hungry than a plain price-only plan (`results/eco_ablation_diagnosis.txt`).

Other results:

- **Routing overhead** (a professor's objection: choosing a model also uses electricity). Metered on the laptop: 0.00003 mWh per question for the table, 0.17 mWh for the classifier, 0.79 mWh per answer for the answer-checker. The router saves about 22 mWh per question against a price-only router on the API pool. Overhead is now added to every request's reported energy. Caveat: laptop measurement set against datacentre estimates.
- **Harder questions** (another suggestion). Training on hard questions scored 0.05–0.07 AUC higher than on equally many easy ones, but only when tested on hard questions, and it still levelled off. The reverse check had three rejected answers, too few to use. Not confirmed, not refuted (`results/hard_questions.md`).
- **More labels.** Mean AUC rose from 0.54 to 0.69 between 600 and 1,794 labelled answers, and was nearly flat over the last step.
- **Representations.** bge-m3 embeddings, RouteLLM frozen, both together, and RouteLLM fine-tuned all reached 0.68–0.69. Fine-tuning added nothing.
- **Real users.** 13 logged requests from other people. The classifier's predictions did not separate retried answers (mean 0.75, n=3) from accepted ones (0.73, n=7).

## Work process

- **1–3 Dec.** Labelling pipeline, a fixed ladder of models, then the learning table, with replay experiments to check each. Local models were metered to get measured energy.
- **18 Dec.** Version control started here, with a snapshot commit; earlier work has no history. Then, in order: the preference classifier; a test fixed before looking at results; two follow-up tests once that test proved uninformative; routing-overhead metering; the RouteLLM-based version; the eco on/off test. Each step is its own commit.
- Tests were written before their results were known. Follow-up tests written after seeing a result say so in their headers.

## AI systems used and how the output was checked

- **Claude Code (Anthropic)** wrote most of the code, ran the experiments and drafted this README, under my direction on goals, constraints and what to test.
- **Claude Sonnet** judged whether answers to the Korean questions were correct. **gpt-4o** produced reference answers. **RouteLLM** supplies the question representation. **EcoLogits** supplies energy estimates for hosted models.

What was kept was checked by:

- held-out tests with criteria fixed beforehand, reported whether they passed or not;
- trivial baselines beside every result, which is how the criterion 1 problem was found;
- answer keys instead of an AI judge wherever available;
- investigating results that looked too good: the eco test above, and an unusable column in the hard-question test;
- unit tests of the routing rule.

Not yet done: a human check of the AI judge's verdicts. 25 are prepared.

## Known limitations and unresolved failures

- Criterion 1 failed. Per-question prediction improves ranking but not routing at this data size.
- Users are simulated from labels; the simulation assumes every wrong answer is retried. Real usage is 13 requests.
- Energy for hosted models is estimated from guessed model sizes. Measured energy is laptop energy, and one 12B model ran mostly on CPU there.
- CO2 and water are fixed multiples of energy: PUE 1.15, 0.4173 kg CO2/kWh (Korea, 2023), 0.36 L/kWh (US average).
- The table driving the same objective matches the classifier, so the gain over a price-only router comes from the energy objective, not from per-question prediction.
- On the local pool the corrected setting lost 3.3 points of first-answer accuracy, more than the 2 it aims for.
- 249 and 250 questions; some kinds have under 20.
- The results scripts need data that is not in the repository.

Detailed tables: `results/REPORT.md`. Earlier Korean README: `docs/README_ko_3dec.md`.
