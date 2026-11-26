# Step 7: app models (step7_app_models)

Cross-validation only (5 person folds of Step 4a; the test people are never used).
- Protocol: Same 5 person folds and protocol as Step 4 (D5, D7). The test people are removed before anything else. prepare_step4 drops exact-50 answers and poor whole-window coverage. Each fold trains on the cut_square rows of the other folds and is scored on its own rows. The threshold is tuned for balanced accuracy on the pooled out-of-fold cut rows. The model is logistic regression, L1, C=0.1 (the Step 4 final model), unless a variant says otherwise. Retrospective person baselines (orig_retro, causal_retro) use all of a person's windows; running ones (orig_causal, causal_causal) use only the earlier windows.
- App-full sensors: all (probe report not available: assumed every sensor exists). Excluded pedometer names: ped_walking_steps_, ped_running_steps_, ped_distance_, ped_calories_.
- App-field (Galaxy Watch 8 set, sensor probe): no HRM feature (hrm_*, cov_HRM_pre, gapmax_HRM_pre_s), the pedometer as in app-full, the PPG beat features kept (amplitude-free timing), pressure column v1. Gyroscope unit: training GYR is in °/s (motion_gyro_mean_pre p50 ≈ 24.5): convert Android rad/s × 57.2958.
- Counts: test people dropped 21, people not in the split 0, cv people 130, rows 15100.
- Caveats: the thresholds are tuned on the pooled out-of-fold rows (D7), so they are optimistic. The retrospective person baseline uses each person's future windows; the causal one only earlier windows.
- In the dataset the beats come from our PPG peak detector, while the app gets Samsung's IBIs.

## Unit check and app-lite coverage

- m/s² expected: p50 near 9.8 (g units would give ~1)
- Accelerometer magnitude per window, median (p05 / p50 / p95): 9.6476 / 9.8877 / 10.2019.
- Rows with the error flag (lite_err): 0.

Share of NaN per app-lite feature:

| feature | NaN share |
|---|---|
| lite_mv_mean_pre | 0.0 |
| lite_mv_p90_pre | 0.0 |
| lite_mv_logmean_pre | 0.0 |
| lite_mv_active_frac_pre | 0.0 |
| lite_mv_cov_pre | 0.0 |
| lite_mv_mean_early | 0.0017 |
| lite_mv_active_frac_early | 0.0017 |
| lite_mv_mean_last60 | 0.0 |
| lite_mv_active_frac_last60 | 0.0 |
| lite_hr_mean_pre | suppressed (<10) |
| lite_hr_std_pre | suppressed (<10) |
| lite_sdnn_pre | 0.0011 |
| lite_rmssd_pre | 0.0011 |
| lite_pnn50_pre | 0.0011 |
| lite_valid_ibi_frac_pre | 0.0 |
| lite_n_beats_pre | 0.0 |
| lite_hr_slope_pre | 0.0011 |
| lite_hr_mean_early | 0.0142 |
| lite_hr_mean_last60 | 0.0101 |
| lite_rmssd_last60 | 0.0201 |

## Causal vs zero-phase features

- Rule: matters = Spearman < 0.95 or median |causal - original| > 0.1 × IQR. Compared: 26; matters: 13.

| feature | Spearman | rel. MAD |
|---|---|---|
| motion_linmag_mean_pre | 0.9935 | 0.3014 |
| motion_linmag_std_pre | 0.9724 | 0.5765 |
| motion_linmag_p90_pre | 0.9836 | 0.3863 |
| motion_linmag_mean_early | 0.9928 | 0.2576 |
| motion_linmag_std_early | 0.9709 | 0.4529 |
| motion_linmag_p90_early | 0.9819 | 0.3108 |
| ppg_hr_mean_pre | 0.8422 | 0.1617 |
| ppg_hr_std_pre | 0.8306 | 0.2311 |
| ppg_sdnn_pre | 0.8595 | 0.2183 |
| ppg_rmssd_pre | 0.825 | 0.2834 |
| ppg_pnn50_pre | 0.7803 | 0.3548 |
| ppg_valid_ibi_frac_pre | 0.8953 | 0.2445 |
| ppg_n_beats_pre | 0.9415 | 0.2 |

## Results (CV, 5 person folds)

Balanced accuracy and F1 of class 1: mean ± std over the folds. FP = share of class-0 cut rows that fire, split by motion at the 75th percentile of each fold's training rows. FP post-motion = early motion high and last-60-s motion low.

| variant | n_features | balanced accuracy | ROC-AUC | PR-AUC | F1 class 1 | threshold | scheduled bal. acc | realistic bal. acc | FP high motion | FP low motion | FP post-motion | size_kb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final_pre_d3 | 87 | 0.6115 ± 0.0249 | 0.6499 | 0.8179 | 0.6793 ± 0.0391 | 0.52 | 0.6066 | 0.6036 | 0.7082 | 0.2891 | 0.6355 | 14.4 |
| full_causal_retro | 87 | 0.6150 ± 0.0304 | 0.6519 | 0.8159 | 0.7124 ± 0.0431 | 0.5 | 0.6125 | 0.6087 | 0.7429 | 0.3399 | 0.67 | 14.4 |
| app_full | 79 | 0.6061 ± 0.0235 | 0.6417 | 0.8088 | 0.7216 ± 0.0332 | 0.49 | 0.6039 | 0.6003 | 0.8367 | 0.3666 | 0.7586 | 13.4 |
| app_field | 66 | 0.6007 ± 0.0166 | 0.6362 | 0.8036 | 0.6878 ± 0.0297 | 0.51 | 0.5947 | 0.5956 | 0.8265 | 0.314 | 0.7291 | 11.5 |
| lite_raw | 20 | 0.5842 ± 0.0143 | 0.6097 | 0.7862 | 0.6844 ± 0.0168 | 0.5 | 0.5857 | 0.5791 | suppressed (<10) | 0.3212 | 0.9409 | 4.7 |
| lite_retro | 42 | 0.6085 ± 0.0262 | 0.6466 | 0.8104 | 0.7255 ± 0.0474 | 0.48 | 0.6088 | 0.6028 | 0.8776 | 0.363 | 0.803 | 8.3 |
| app_lite | 42 | 0.5863 ± 0.0079 | 0.6138 | 0.7889 | 0.7075 ± 0.0190 | 0.49 | 0.586 | 0.5811 | 0.951 | 0.3719 | 0.8571 | 8.3 |
| app_lite_l1_C0.03 | 42 | 0.5850 ± 0.0084 | 0.6125 | 0.7889 | 0.6920 ± 0.0163 | 0.5 | 0.5904 | 0.5784 | 0.9673 | 0.3381 | 0.9064 | 8.3 |
| app_lite_l1_C0.3 | 42 | 0.5871 ± 0.0088 | 0.6138 | 0.7879 | 0.7072 ± 0.0180 | 0.49 | 0.585 | 0.5825 | 0.9367 | 0.3719 | 0.8177 | 8.3 |
| app_lite_l1_C1 | 42 | 0.5872 ± 0.0127 | 0.615 | 0.7888 | 0.7057 ± 0.0155 | 0.49 | 0.5844 | 0.5829 | 0.9224 | 0.3706 | 0.803 | 8.3 |

## Per-person tuning

Gain = the variant minus general, per fold (mean ± std). Bootstrap = the 2.5 / 50 / 97.5 percentiles of the pooled main gain over resampled people.

| model | N | tuning variant | people | later rows (main) | bal. acc main | bal. acc realistic | gain per fold (mean ± std) | bootstrap gain p2.5 | bootstrap gain p50 | bootstrap gain p97.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| final_pre_d3 | 10 | general | <10 | 8633 | 0.6125 | 0.6043 | n/a | n/a | n/a | n/a |
| final_pre_d3 | 10 | offset | <10 | 8633 | 0.6286 | 0.6291 | 0.0154 ± 0.0418 | -0.0129 | 0.0149 | 0.0438 |
| final_pre_d3 | 10 | threshold | <10 | 8633 | 0.5923 | 0.5858 | -0.0209 ± 0.0261 | -0.0417 | -0.02 | 0.0013 |
| final_pre_d3 | 10 | offset_threshold | <10 | 8633 | 0.6 | 0.602 | -0.0131 ± 0.0482 | -0.0383 | -0.013 | 0.0162 |
| final_pre_d3 | 20 | general | 120 | 7426 | 0.6064 | 0.5991 | n/a | n/a | n/a | n/a |
| final_pre_d3 | 20 | offset | 120 | 7426 | 0.6309 | 0.6277 | 0.0248 ± 0.0371 | -0.0066 | 0.0232 | 0.0528 |
| final_pre_d3 | 20 | threshold | 120 | 7426 | 0.5761 | 0.5654 | -0.0302 ± 0.0281 | -0.0609 | -0.0282 | -0.0008 |
| final_pre_d3 | 20 | offset_threshold | 120 | 7426 | 0.5888 | 0.586 | -0.0178 ± 0.0331 | -0.0489 | -0.016 | 0.014 |
| final_pre_d3 | 30 | general | 109 | 6256 | 0.6058 | 0.598 | n/a | n/a | n/a | n/a |
| final_pre_d3 | 30 | offset | 109 | 6256 | 0.6393 | 0.6355 | 0.0333 ± 0.0319 | 0.0019 | 0.0333 | 0.0635 |
| final_pre_d3 | 30 | threshold | 109 | 6256 | 0.5946 | 0.5853 | -0.0107 ± 0.0125 | -0.0383 | -0.0112 | 0.0151 |
| final_pre_d3 | 30 | offset_threshold | 109 | 6256 | 0.5962 | 0.5946 | -0.0091 ± 0.0247 | -0.0401 | -0.0093 | 0.0198 |
| final_pre_d3 | 50 | general | 88 | 4255 | 0.6027 | 0.5948 | n/a | n/a | n/a | n/a |
| final_pre_d3 | 50 | offset | 88 | 4255 | 0.6376 | 0.6366 | 0.0356 ± 0.0292 | 0.0007 | 0.0341 | 0.0668 |
| final_pre_d3 | 50 | threshold | 88 | 4255 | 0.6034 | 0.5902 | 0.0022 ± 0.0240 | -0.034 | 0.0017 | 0.0388 |
| final_pre_d3 | 50 | offset_threshold | 88 | 4255 | 0.6096 | 0.6072 | 0.0085 ± 0.0306 | -0.0253 | 0.007 | 0.04 |
| app_full | 10 | general | <10 | 8633 | 0.6078 | 0.6017 | n/a | n/a | n/a | n/a |
| app_full | 10 | offset | <10 | 8633 | 0.6164 | 0.6167 | 0.0076 ± 0.0432 | -0.0231 | 0.0083 | 0.0399 |
| app_full | 10 | threshold | <10 | 8633 | 0.5741 | 0.5684 | -0.0347 ± 0.0216 | -0.0604 | -0.0336 | -0.0095 |
| app_full | 10 | offset_threshold | <10 | 8633 | 0.5834 | 0.583 | -0.0255 ± 0.0510 | -0.0564 | -0.0242 | 0.0059 |
| app_full | 20 | general | 120 | 7426 | 0.606 | 0.6 | n/a | n/a | n/a | n/a |
| app_full | 20 | offset | 120 | 7426 | 0.6129 | 0.6099 | 0.0065 ± 0.0480 | -0.0252 | 0.0058 | 0.0387 |
| app_full | 20 | threshold | 120 | 7426 | 0.5426 | 0.5389 | -0.0638 ± 0.0416 | -0.0951 | -0.0611 | -0.0312 |
| app_full | 20 | offset_threshold | 120 | 7426 | 0.5645 | 0.567 | -0.0421 ± 0.0650 | -0.0747 | -0.0409 | -0.0073 |
| app_full | 30 | general | 109 | 6256 | 0.6077 | 0.6009 | n/a | n/a | n/a | n/a |
| app_full | 30 | offset | 109 | 6256 | 0.6244 | 0.6202 | 0.0157 ± 0.0519 | -0.0173 | 0.0161 | 0.0489 |
| app_full | 30 | threshold | 109 | 6256 | 0.5593 | 0.5546 | -0.0480 ± 0.0413 | -0.0806 | -0.0475 | -0.0189 |
| app_full | 30 | offset_threshold | 109 | 6256 | 0.5702 | 0.5716 | -0.0364 ± 0.0496 | -0.0708 | -0.0366 | -0.0058 |
| app_full | 50 | general | 88 | 4255 | 0.6039 | 0.5974 | n/a | n/a | n/a | n/a |
| app_full | 50 | offset | 88 | 4255 | 0.6232 | 0.6207 | 0.0206 ± 0.0505 | -0.0154 | 0.0185 | 0.0518 |
| app_full | 50 | threshold | 88 | 4255 | 0.5585 | 0.5537 | -0.0427 ± 0.0380 | -0.0861 | -0.0429 | -0.0043 |
| app_full | 50 | offset_threshold | 88 | 4255 | 0.5698 | 0.573 | -0.0315 ± 0.0378 | -0.0739 | -0.0333 | 0.0034 |
| app_field | 10 | general | <10 | 8633 | 0.6009 | 0.5962 | n/a | n/a | n/a | n/a |
| app_field | 10 | offset | <10 | 8633 | 0.6181 | 0.6192 | 0.0157 ± 0.0377 | -0.0131 | 0.0165 | 0.0474 |
| app_field | 10 | threshold | <10 | 8633 | 0.5903 | 0.5842 | -0.0118 ± 0.0075 | -0.0371 | -0.0111 | 0.0146 |
| app_field | 10 | offset_threshold | <10 | 8633 | 0.6074 | 0.6099 | 0.0046 ± 0.0254 | -0.0227 | 0.0054 | 0.0357 |
| app_field | 20 | general | 120 | 7426 | 0.6007 | 0.596 | n/a | n/a | n/a | n/a |
| app_field | 20 | offset | 120 | 7426 | 0.6168 | 0.6139 | 0.0154 ± 0.0362 | -0.0171 | 0.0155 | 0.0474 |
| app_field | 20 | threshold | 120 | 7426 | 0.5615 | 0.557 | -0.0404 ± 0.0514 | -0.0698 | -0.0372 | -0.0067 |
| app_field | 20 | offset_threshold | 120 | 7426 | 0.5776 | 0.5792 | -0.0252 ± 0.0516 | -0.0572 | -0.0219 | 0.0099 |
| app_field | 30 | general | 109 | 6256 | 0.603 | 0.597 | n/a | n/a | n/a | n/a |
| app_field | 30 | offset | 109 | 6256 | 0.6283 | 0.6241 | 0.0238 ± 0.0358 | -0.0073 | 0.0253 | 0.0555 |
| app_field | 30 | threshold | 109 | 6256 | 0.5606 | 0.5537 | -0.0424 ± 0.0259 | -0.0713 | -0.042 | -0.0149 |
| app_field | 30 | offset_threshold | 109 | 6256 | 0.5724 | 0.5724 | -0.0299 ± 0.0321 | -0.0613 | -0.0299 | -0.0005 |
| app_field | 50 | general | 88 | 4255 | 0.6034 | 0.5974 | n/a | n/a | n/a | n/a |
| app_field | 50 | offset | 88 | 4255 | 0.6272 | 0.6243 | 0.0242 ± 0.0373 | -0.0095 | 0.0231 | 0.0562 |
| app_field | 50 | threshold | 88 | 4255 | 0.5702 | 0.5615 | -0.0331 ± 0.0338 | -0.066 | -0.0316 | -0.0006 |
| app_field | 50 | offset_threshold | 88 | 4255 | 0.5871 | 0.5864 | -0.0156 ± 0.0320 | -0.0483 | -0.0149 | 0.0168 |
| app_lite | 10 | general | <10 | 8633 | 0.5874 | 0.5823 | n/a | n/a | n/a | n/a |
| app_lite | 10 | offset | <10 | 8633 | 0.6183 | 0.6191 | 0.0295 ± 0.0431 | -0.006 | 0.029 | 0.0701 |
| app_lite | 10 | threshold | <10 | 8633 | 0.5806 | 0.576 | -0.0072 ± 0.0305 | -0.0323 | -0.0068 | 0.0182 |
| app_lite | 10 | offset_threshold | <10 | 8633 | 0.5956 | 0.5973 | 0.0070 ± 0.0375 | -0.0241 | 0.0068 | 0.04 |
| app_lite | 20 | general | 120 | 7426 | 0.5879 | 0.583 | n/a | n/a | n/a | n/a |
| app_lite | 20 | offset | 120 | 7426 | 0.6052 | 0.6021 | 0.0159 ± 0.0365 | -0.0271 | 0.0149 | 0.0555 |
| app_lite | 20 | threshold | 120 | 7426 | 0.5688 | 0.5605 | -0.0206 ± 0.0261 | -0.0482 | -0.019 | 0.0088 |
| app_lite | 20 | offset_threshold | 120 | 7426 | 0.5725 | 0.5699 | -0.0175 ± 0.0204 | -0.0496 | -0.0159 | 0.0176 |
| app_lite | 30 | general | 109 | 6256 | 0.5868 | 0.5821 | n/a | n/a | n/a | n/a |
| app_lite | 30 | offset | 109 | 6256 | 0.6189 | 0.616 | 0.0300 ± 0.0370 | -0.0115 | 0.0313 | 0.071 |
| app_lite | 30 | threshold | 109 | 6256 | 0.5872 | 0.5777 | -0.0009 ± 0.0217 | -0.0272 | -0.0002 | 0.0277 |
| app_lite | 30 | offset_threshold | 109 | 6256 | 0.5837 | 0.5817 | -0.0047 ± 0.0317 | -0.0339 | -0.0037 | 0.0282 |
| app_lite | 50 | general | 88 | 4255 | 0.5902 | 0.5847 | n/a | n/a | n/a | n/a |
| app_lite | 50 | offset | 88 | 4255 | 0.6221 | 0.6207 | 0.0323 ± 0.0488 | -0.0103 | 0.0307 | 0.0737 |
| app_lite | 50 | threshold | 88 | 4255 | 0.5777 | 0.5722 | -0.0119 ± 0.0395 | -0.0428 | -0.0117 | 0.0166 |
| app_lite | 50 | offset_threshold | 88 | 4255 | 0.5964 | 0.5954 | 0.0064 ± 0.0425 | -0.0234 | 0.0063 | 0.0353 |

## Context: the Step 4 final model

- logistic_regression l1 C=0.1, high vs low arousal (square cut, exact 50 left out): CV balanced accuracy 0.6115 ± 0.0249, ROC-AUC 0.6499, F1 class 1 0.6793, FP high motion 0.7082, FP low motion 0.2891.
- Source: reports/model_comparison.json (Step 4c, not recomputed). A different task and row set: compare with care.

## Verdict

- Causal features cost nothing: the full model with causal filters and data cut at the moment scores 0.615 (Step 4 final 0.6115, reproduced exactly). The full feature set can be computed live.
- The running person baseline costs a little for the full set (app_full 0.606) and a lot for app-lite (0.609 with the retrospective baseline, 0.586 with the running one).
- app_field, the set a Galaxy Watch 8 can reproduce (no HRM, total steps only, pressure v1 = hPa), keeps 0.601 ± 0.017 with 66 features: about 0.01 below the final model, within one fold std. It is the recommended field model.
- App-lite (what the current app sends) is not good enough: 0.586, and it fires on 95% of calm high-motion windows and 86% of post-motion windows (app_field 83% and 73%, final model 71% and 64%). Exertion false alarms stay the main weakness for every variant; the app's mute after activity is needed.
- Per-person tuning: an intercept offset fitted on a person's first surveys helps: +0.02 to +0.03 balanced accuracy for app_field from N = 30 (bootstrap 95% interval just touches 0), +0.03 for the final model from N = 30 (interval above 0), +0.03 for app-lite from N = 10. A personal threshold hurts at almost every N: do not use it.
- Limits: thresholds are tuned on pooled out-of-fold rows; the dataset's beats come from our PPG detector, not Samsung's IBIs; the PPG pulse channel of the Watch 8 is still unmapped; this is cross-validation on the study population, not a field result.
