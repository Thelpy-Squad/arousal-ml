# Model comparison: model_comparison

Best candidate per family by mean balanced accuracy (errored candidates skipped, ties to the first); the family whose best is highest is the best, the families whose best lies within one standard error of it (its fold std over the square root of the number of scored folds) are eligible, and the eligible family with the smallest model (size_kb) is chosen, ties to the higher mean.

- standard error (se): 0.0111
- best: logistic_regression / l1 C=0.1
- chosen: logistic_regression / l1 C=0.1 (balanced accuracy 0.6115, size 14.4 KB, threshold 0.52)

| family | candidate | balanced_accuracy | f1_class1 | roc_auc | threshold | scheduled bal. acc | realistic bal. acc | FP high motion | FP low motion | size_kb | latency_ms | within noise | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | l1 C=0.1 | 0.6115 ± 0.0249 | 0.6793 | 0.6499 | 0.52 | 0.6066 | 0.6036 | 0.7082 | 0.2891 | 14.4 | 3.573 | True | True |
| rbf_svm | C=3 gamma=0.003 | 0.6060 ± 0.0293 | 0.6942 | 0.6444 | 0.72 | 0.6043 | 0.5981 | 0.7755 | 0.3207 | 4653.7 | 4.554 | True | False |
| hist_gradient_boosting | lr=0.03 leaves=7 leaf=20 l2=1 | 0.6028 ± 0.0216 | 0.6937 | 0.6384 | 0.52 | 0.6032 | 0.5982 | 0.8306 | 0.3149 | 443.9 | 4.897 | True | False |
| random_forest | depth=6 leaf=50 feat=0.3 | 0.6021 ± 0.0161 | 0.7091 | 0.6355 | 0.51 | 0.6037 | 0.5982 | 0.902 | 0.335 | 1707.7 | 36.436 | True | False |
| small_mlp | h=128-64 alpha=1 | 0.6017 ± 0.0308 | 0.7062 | 0.6415 | 0.71 | 0.6001 | 0.5951 | 0.7306 | 0.3697 | 480.5 | 3.514 | True | False |
