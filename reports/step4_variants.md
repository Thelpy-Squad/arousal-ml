# Grid comparison: step4_variants

- configs: 4
- sorted by: balanced_accuracy mean

| config | model | features | train_cut | balanced_accuracy | f1_class1 | roc_auc | pr_auc | threshold | scheduled bal. acc | realistic bal. acc | arousal-cut bal. acc | FP high motion | FP low motion | size_kb | fit_seconds | latency_ms | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_d3 | logistic_regression | 199 | cut_square | 0.6109 ± 0.0210 | 0.6798 ± 0.0252 | 0.6442 | 0.8154 | 0.52 | 0.6064 | 0.6002 | 0.6231 | 0.6306 | 0.3078 | 25.4 | 1.2899 | 4.251 | n/a |
| pre_d3_arousal_cut | logistic_regression | 87 | cut_arousal | 0.5998 ± 0.0221 | 0.6895 ± 0.0181 | 0.6349 | 0.8105 | 0.5 | 0.5952 | 0.5914 | 0.6116 | 0.7429 | 0.3359 | 14.4 | 0.3925 | 3.535 | n/a |
| pre_d3_no_cut | logistic_regression | 87 | all labelled rows | 0.5952 ± 0.0238 | 0.6519 ± 0.0371 | 0.6285 | 0.8083 | 0.53 | 0.5921 | 0.5879 | 0.6042 | 0.6527 | 0.2954 | 14.4 | 0.5338 | 3.796 | n/a |
| all | logistic_regression | 162 | cut_square | 0.5945 ± 0.0179 | 0.6629 ± 0.0180 | 0.6289 | 0.8048 | 0.52 | 0.5795 | 0.5872 | 0.6045 | 0.7531 | 0.2971 | 18.9 | 0.7174 | 2.175 | n/a |
| all_d3 | hist_gradient_boosting | 199 | cut_square | 0.5893 ± 0.0145 | 0.7589 ± 0.0093 | 0.6251 | 0.7992 | 0.52 | 0.5931 | 0.5824 | 0.601 | 0.8694 | 0.4993 | 720.8 | 13.3663 | 5.123 | n/a |
| pre_d3_arousal_cut | hist_gradient_boosting | 87 | cut_arousal | 0.5837 ± 0.0100 | 0.7574 ± 0.0075 | 0.6182 | 0.7935 | 0.52 | 0.5908 | 0.5802 | 0.5941 | 0.8959 | 0.5078 | 566.5 | 6.2457 | 4.309 | n/a |
| all | hist_gradient_boosting | 162 | cut_square | 0.5810 ± 0.0106 | 0.6947 ± 0.0046 | 0.6122 | 0.7955 | 0.57 | 0.5786 | 0.5787 | 0.5916 | 0.7898 | 0.3938 | 650.8 | 10.1346 | 3.132 | n/a |
| pre_d3_no_cut | hist_gradient_boosting | 87 | all labelled rows | 0.5793 ± 0.0218 | 0.7459 ± 0.0106 | 0.6132 | 0.7942 | 0.51 | 0.5811 | 0.576 | 0.5909 | 0.8703 | 0.496 | 567.3 | 6.5158 | 4.389 | n/a |
