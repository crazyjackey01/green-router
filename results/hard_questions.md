# Do harder questions fix the learning curve? (18 Dec 2026)

Suggested by a professor. Tested on existing labels only: will gpt-4o-mini's answer be accepted?
Script and raw output: `run_hard_questions.py`, `hard_questions.txt`, `hard_questions.csv`.

## What was measured

AUC on one fixed held-out set of 120 hard questions (37 rejected answers), 30 random training draws per cell.

| Trained on | n = 35 | n = 70 | n = 140 | n = 280 |
|---|---|---|---|---|
| Easy questions only | 0.568 ±0.085 | 0.626 (one training set) | not possible, 70 available | |
| Hard questions only | 0.636 ±0.065 | 0.673 ±0.029 | 0.686 ±0.025 | 0.681 ±0.016 |
| Mix, natural proportion | 0.633 ±0.075 | 0.672 ±0.041 | 0.689 ±0.030 | 0.707 ±0.016 |

## What this does and does not show

- At equal size, training on hard questions scored 0.05–0.07 higher than training on easy ones, when tested on hard
  questions. At n = 35 that gap is about one standard deviation of the draws.
- Hard-only training still levelled off: no gain from 140 to 280 questions.
- The hard-over-easy gap has two readings this test cannot separate: hard questions carry more information per label, or
  the classifier simply does better on the kind of question it was trained on. Telling them apart needs the reverse
  check, scoring on held-out easy questions.
- **That reverse check is not usable.** The held-out easy set has 30 questions and only 3 rejected answers; its AUCs
  (0.22 to 0.92 in the raw output) are noise and are not reported as results. All 100 easy questions together contain
  about 17 rejected answers, so no re-split of this data fixes it.
- All cells share one test set, so differences between cells are not independent; no paired test was run.

## Status

Not confirmed, not refuted. The test that would decide it: a few hundred more easy questions labelled for
gpt-4o-mini, so the easy held-out set has enough rejected answers. That needs API spending and was not run.
