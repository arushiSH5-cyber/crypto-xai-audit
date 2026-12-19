| measure | xgb | xgb_shuffled | advantage | ci_lo | ci_hi | more_stable_than_control |
|---|---|---|---|---|---|---|
| agreement, tree~kernel | 0.686 | 0.651 | 0.035 | -0.004 | 0.075 | False |
| retraining, seeds | 0.624 | 0.593 | 0.031 | 0.005 | 0.056 | True |
| retraining, bootstraps | 0.312 | 0.285 | 0.027 | 0.011 | 0.041 | True |
| perturbation, TreeSHAP eps=0.05 | 0.280 | 0.298 | 0.018 | -0.022 | 0.057 | False |
