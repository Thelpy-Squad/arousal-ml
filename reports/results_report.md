# UniML Project: results report

*Generated 2026-11-20 from the aggregate reports in `reports/` (no data rows were viewed).*

## 1. Task

Binary classification of **high vs low arousal** from wearable sensor windows before each self-report.
Label: high arousal = class 1 (the majority, ~72% after the cut); exact-50 answers are excluded.
Because class 1 is the majority, models are ranked by **balanced accuracy**; F1 of class 1 is always shown
next to the always-high baseline (F1 0.844, balanced accuracy 0.50).

## 2. Data and evaluation protocol

| item | value |
|---|---|
| rows after cleaning | 12,478 (dropped 4,505 exact-50 answers and 435 windows with < 80% coverage) |
| test set | 21 people (15%), held out once, 1,599 scored rows |
| cross-validation | 5-fold StratifiedGroupKFold by person on the remaining people (23–28 people per fold) |
| person overlap between splits | zero |
| features | `pre_d3`: 87 features from the window *before* the report, plus HR in excess of motion and per-person baselines |
| class weights | balanced |
| decision threshold | tuned on validation folds for balanced accuracy, never on test |

## 3. Model comparison (cross-validation)

Five model families, 83 hyperparameter settings in total. Best setting per family:

| family | best setting | balanced accuracy | F1 class 1 | ROC-AUC | FP rate high motion | size (KB) | latency (ms) |
|---|---|---|---|---|---|---|---|
| **logistic regression** | L1, C=0.1 | **0.612 ± 0.025** | 0.679 | 0.650 | **0.71** | **14** | 3.6 |
| RBF SVM | C=3, gamma=0.003 | 0.606 ± 0.029 | 0.694 | 0.644 | 0.78 | 4,654 | 4.6 |
| hist. gradient boosting | lr=0.03, 7 leaves | 0.603 ± 0.022 | 0.694 | 0.638 | 0.83 | 444 | 4.9 |
| random forest | depth 6, leaf 50 | 0.602 ± 0.016 | 0.709 | 0.636 | 0.90 | 1,708 | 36.4 |
| small MLP | 128-64, alpha=1 | 0.602 ± 0.031 | 0.706 | 0.642 | 0.73 | 481 | 3.5 |

**Selection rule (fixed before results):** families within one standard error (0.011) of the best are
eligible; the smallest eligible model wins. All five were within noise, so the **L1 logistic regression**
was chosen: best score, smallest model (14 KB, fits on a watch), and fewest false alarms during exertion.
More complex models did not beat it.

Earlier findings (Step 4b):
- Added features (HR in excess of motion, per-person baseline) helped by about +0.02 balanced accuracy
  and lowered the high-motion false-positive rate from 0.81 to 0.72.
- Using the whole window instead of only the pre-report part added just ~0.006.

## 4. Final test (run once, 21 unseen people)

| subset | rows | balanced accuracy | F1 class 1 | macro F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **main** | 1,599 | **0.605** | 0.653 | 0.556 | 0.630 | 0.814 |
| scheduled prompts only (unbiased) | – | 0.591 | 0.583 | 0.530 | 0.617 | 0.798 |
| realistic (all rows) | 1,703 | 0.602 | 0.649 | 0.557 | 0.627 | 0.806 |
| arousal-only cut | 1,345 | 0.617 | 0.673 | 0.563 | 0.646 | 0.835 |
| baseline: always high | – | 0.500 | 0.844 | – | – | – |

Confusion matrix (main, rows = true, columns = predicted):

| | pred low | pred high |
|---|---|---|
| **true low** | 287 | 145 |
| **true high** | 531 | 636 |

Recall of high arousal 0.55, specificity 0.66.

**Generalisation:** test balanced accuracy 0.605 vs CV 0.612, so there is no overfitting to the CV folds.

## 5. Main weakness: exertion

False-positive rate on low-arousal windows with **high motion: 0.67** (85 rows) vs **0.25** with low motion (347 rows).
Physical activity raises heart rate and is mistaken for arousal. This is the main thing to improve.

## 6. Caveats for the write-up

- The signal is weak (ROC-AUC ~0.63). The model beats chance on balanced accuracy, but its F1 for class 1
  is below the always-high baseline.
- The threshold was tuned on models fitted to 4/5 of the people and then applied to the model refitted on all of them.
- The per-person baseline features use each person's whole data, so they are retrospective.
- Events triggered by the old ML model are a biased sample; they stay in training, and scores on
  scheduled prompts only are reported separately.

## 7. Delivered model

| item | value |
|---|---|
| file | `step4_final.joblib` |
| model | logistic regression, L1 penalty, C=0.1, balanced class weights |
| features | `pre_d3`, 87 features, HR excess on |
| decision threshold | 0.52 on the class-1 probability |
| trained on | 130 people, 9,859 rows (all CV people) |
| size | ~14 KB |
