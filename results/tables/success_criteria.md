| criterion | model | detail | value | ci_lo | ci_hi | threshold | verdict |
|---|---|---|---|---|---|---|---|
| S1 skill | xgb | all | 0.512 | 0.502 | 0.523 | 0.504 | failure |
| S1 skill | xgb | calm | 0.502 | 0.491 | 0.513 | 0.506 | failure |
| S1 skill | xgb | volatile | 0.538 | 0.520 | 0.558 | 0.496 | success |
| S1 skill | lgbm | all | 0.512 | 0.501 | 0.522 | 0.504 | failure |
| S1 skill | lgbm | calm | 0.501 | 0.489 | 0.513 | 0.506 | failure |
| S1 skill | lgbm | volatile | 0.537 | 0.521 | 0.555 | 0.496 | success |
| S1 skill | mlp | all | 0.507 | 0.498 | 0.517 | 0.504 | failure |
| S1 skill | mlp | calm | 0.501 | 0.490 | 0.512 | 0.506 | failure |
| S1 skill | mlp | volatile | 0.522 | 0.506 | 0.538 | 0.496 | success |
| S2 repeatable | xgb | kernel | 0.043 |  |  | 0.050 | success |
| S2 repeatable | xgb | lime | 0.238 |  |  | 0.050 | failure |
| S2 repeatable | xgb | tree | 0.000 |  |  | 0.050 | success |
| S2 repeatable | lgbm | kernel | 0.047 |  |  | 0.050 | success |
| S2 repeatable | lgbm | lime | 0.261 |  |  | 0.050 | failure |
| S2 repeatable | lgbm | tree | 0.000 |  |  | 0.050 | success |
| S2 repeatable | mlp | kernel | 0.068 |  |  | 0.050 | failure |
| S2 repeatable | mlp | lime | 0.231 |  |  | 0.050 | failure |
| S3 agreement | xgb | kernel~lime | 0.329 | 0.307 | 0.353 | 0.500 | failure |
| S3 agreement | xgb | tree~kernel | 0.686 | 0.659 | 0.714 | 0.500 | success |
| S3 agreement | xgb | tree~lime | 0.324 | 0.301 | 0.347 | 0.500 | failure |
| S3 agreement | lgbm | kernel~lime | 0.319 | 0.298 | 0.339 | 0.500 | failure |
| S3 agreement | lgbm | tree~kernel | 0.653 | 0.628 | 0.676 | 0.500 | success |
| S3 agreement | lgbm | tree~lime | 0.328 | 0.305 | 0.353 | 0.500 | failure |
| S3 agreement | mlp | kernel~lime | 0.438 | 0.415 | 0.461 | 0.500 | failure |
| S4 retraining | xgb | bootstrap | 0.312 | 0.301 | 0.323 | 0.500 | failure |
| S4 retraining | xgb | seed | 0.624 | 0.607 | 0.641 | 0.500 | success |
| S4 retraining | lgbm | bootstrap | 0.320 | 0.309 | 0.332 | 0.500 | failure |
| S4 retraining | lgbm | seed | 0.582 | 0.569 | 0.595 | 0.500 | success |
| S4 retraining | mlp | bootstrap | 0.446 | 0.425 | 0.467 | 0.500 | failure |
| S4 retraining | mlp | seed | 0.313 | 0.302 | 0.325 | 0.500 | failure |
| S5 perturbation | xgb | kernel | 0.232 | 0.207 | 0.258 | 0.133 | failure |
| S5 perturbation | xgb | lime | 0.273 | 0.240 | 0.308 | 0.133 | failure |
| S5 perturbation | xgb | tree | 0.280 | 0.251 | 0.308 | 0.136 | failure |
| S5 perturbation | lgbm | kernel | 0.280 | 0.252 | 0.307 | 0.145 | failure |
| S5 perturbation | lgbm | lime | 0.290 | 0.255 | 0.324 | 0.145 | failure |
| S5 perturbation | lgbm | tree | 0.278 | 0.253 | 0.303 | 0.142 | failure |
| S5 perturbation | mlp | kernel | 0.175 | 0.147 | 0.202 | 0.059 | failure |
| S5 perturbation | mlp | lime | 0.345 | 0.312 | 0.381 | 0.059 | failure |
| S6 informative | xgb | agreement, tree~kernel | 0.035 | -0.004 | 0.075 | 0.000 | failure |
| S6 informative | xgb | retraining, seeds | 0.031 | 0.005 | 0.056 | 0.000 | success |
| S6 informative | xgb | retraining, bootstraps | 0.027 | 0.011 | 0.041 | 0.000 | success |
| S6 informative | xgb | perturbation, TreeSHAP eps=0.05 | 0.018 | -0.022 | 0.057 | 0.000 | failure |
