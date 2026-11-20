# Model comparison: step4_check

- train_cut: cut_square
- tune_metric: balanced_accuracy
- sorted by: balanced_accuracy
- n_features: 50
- n_folds: 5

| model | f1_class1 | balanced_accuracy | pr_auc | roc_auc | threshold | scheduled_f1_class1 | realistic_f1_class1 | fp_rate_high_motion | size_kb | fit_seconds | latency_ms | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.6513 ± 0.0180 | 0.5856 ± 0.0092 | 0.8009 | 0.6224 | 0.52 | 0.5955 | 0.6398 | 0.8122 | 7.9 | 0.1694 | 1.768 | n/a |
| baseline_majority | 0.8390 ± 0.0059 | 0.5000 ± 0.0000 | 0.7226 | 0.5 | 0.01 | 0.8291 | 0.8293 | 1.0 | 7.2 | 0.0507 | 1.778 | n/a |
