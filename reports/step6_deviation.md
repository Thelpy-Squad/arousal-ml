# Step 6: deviation detector (step6_deviation)

Side experiment, cross-validation only (5 person folds of Step 4a; the test people are never used).
- Class 1: arousal < 40 or > 60; class 0: arousal in [40, 60]; valence not used.
- Variant a: exact-50 answers left out (D5). Variant b: exact-50 answers kept as class 0.
- Features: pre_d3 (87); the abs models add 28 |person-centred| heart-rate, motion and HR-excess-over-motion features.
- Threshold tuned for balanced_accuracy on the pooled out-of-fold rows (D7).
- Caveat: per-person baselines use each person's whole data (retrospective), as in D3.

## Class shares (CV rows)

| variant | n_rows | n_people | share_class1 | share_low_tail | share_high_tail | share_neutral | share_exact_50 |
|---|---|---|---|---|---|---|---|
| a_exclude_50 | 10775 | 130 | 0.7843 | 0.2021 | 0.5822 | 0.2157 | 0.0 |
| b_50_as_neutral | 14583 | 130 | 0.5795 | 0.1494 | 0.4302 | 0.4205 | 0.2611 |

## Results

Recall per tail = share of the tail's rows that fire. FP = share of neutral-band rows that fire; high / low motion split at the 75th percentile of motion_active_frac_pre on each fold's training rows (the Step 4 FP motion metric).

| variant | model | balanced accuracy | ROC-AUC | PR-AUC | F1 class 1 | threshold | recall low tail (<40) | recall high tail (>60) | FP neutral | FP high motion | FP low motion | size_kb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_exclude_50 | lr_l1_C0.1 | 0.5552 ± 0.0474 | 0.57 | 0.8279 | 0.6007 | 0.52 | 0.3618 | 0.5147 | 0.3614 | 0.4934 | 0.3228 | 14.4 |
| a_exclude_50 | lr_l1_C0.1_abs | 0.5556 ± 0.0468 | 0.5683 | 0.8283 | 0.5679 | 0.53 | 0.3356 | 0.4687 | 0.3184 | 0.4345 | 0.2844 | 20.6 |
| a_exclude_50 | hgb_abs | 0.5217 ± 0.0155 | 0.5224 | 0.7962 | 0.7067 | 0.57 | 0.6061 | 0.6475 | 0.5964 | 0.7211 | 0.5598 | 629.3 |
| a_exclude_50 | always class 1 | 0.5000 ± 0.0000 | 0.5 | 0.7849 | 0.8793 | n/a | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | n/a |
| b_50_as_neutral | lr_l1_C0.1 | 0.5162 ± 0.0214 | 0.5213 | 0.6041 | 0.5885 | 0.48 | 0.4982 | 0.6443 | 0.5747 | 0.728 | 0.5279 | 14.4 |
| b_50_as_neutral | lr_l1_C0.1_abs | 0.5137 ± 0.0208 | 0.5197 | 0.6023 | 0.5831 | 0.48 | 0.5069 | 0.6267 | 0.568 | 0.7155 | 0.523 | 20.6 |
| b_50_as_neutral | hgb_abs | 0.5163 ± 0.0067 | 0.5238 | 0.6012 | 0.6157 | 0.48 | 0.596 | 0.6566 | 0.6084 | 0.7699 | 0.5592 | 333.3 |
| b_50_as_neutral | always class 1 | 0.5000 ± 0.0000 | 0.5 | 0.5816 | 0.7347 | n/a | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | n/a |

## Context: the current main model (high vs low arousal)

- logistic_regression l1 C=0.1, high vs low arousal (square cut, exact 50 left out): CV balanced accuracy 0.6115 ± 0.0249, ROC-AUC 0.6499, F1 class 1 0.6793, FP high motion 0.7082, FP low motion 0.2891.
- Source: reports/model_comparison.json (Step 4c, not recomputed). A different task and row set: compare with care.

## Verdict

1. **No: the deviation detector is less useful than high vs low.** The best CV balanced accuracy is 0.556 ± 0.047 (variant a, LR), against 0.612 ± 0.025 for the main model. With exact-50 answers kept (variant b), every model is at chance: 0.51–0.52, ROC-AUC about 0.52.
2. **It does not catch low arousal.** Recall on the low tail (0.34–0.61) never beats the false-alarm rate on neutral-band rows (0.32–0.61). Low-arousal moments fire no more often than neutral ones. The only signal comes from the high tail, which the main model already targets.
3. **The |person-centred| features add nothing.** LR goes from 0.5552 to 0.5556 (ROC-AUC 0.570 to 0.568). Gradient boosting with them is worse (0.522). The watch data show no "distance from the usual level" signal for a two-sided target.
4. **Exertion false alarms still split by motion.** Variant a LR fires on 0.49 of high-motion neutral rows and 0.32 of low-motion ones. The rates are lower than the main model's only because this model fires less overall. Exact-50 rows (variant b) fire like other neutral rows (0.57), so the slider default does not explain the weak result.
5. **Recommendation:** keep high vs low as the app's model and drop the deviation detector. Revisit it only if new signal arrives: an EDA sensor, or the recent-state features of gap 3.
