## seeds1_5

| 조건 | 방법 | AUC | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG (2M) | SABER | **0.755 ± 0.066** | 0.99 | 0.99 | 5/5 |
|  | Context-Eligible Random | 0.605 ± 0.345 | 0.80 | 0.80 | 4/5 |
|  | TD-error Top-k | 0.739 ± 0.127 | 0.99 | 1.00 | 5/5 |
| FPP–TD3 (1M) | SABER | **0.411 ± 0.079** | 0.73 | 0.86 | 4/5 |
|  | Context-Eligible Random | 0.391 ± 0.070 | 0.66 | 0.91 | 4/5 |
|  | TD-error Top-k | 0.344 ± 0.023 | 0.51 | 0.55 | 0/5 |
| FPP–DDPG (1M) | SABER | **0.597 ± 0.068** | 0.96 | 0.98 | 5/5 |
|  | Context-Eligible Random | 0.484 ± 0.248 | 0.77 | 0.76 | 4/5 |
|  | TD-error Top-k | 0.594 ± 0.063 | 0.96 | 0.97 | 5/5 |
| FPP–SAC (1M) | SABER | 0.565 ± 0.021 | 1.00 | 1.00 | 5/5 |
|  | Context-Eligible Random | 0.509 ± 0.079 | 0.88 | 0.90 | 4/5 |
|  | TD-error Top-k | **0.573 ± 0.020** | 0.99 | 1.00 | 5/5 |
| DrawerClose–DDPG (2M) | SABER | 0.295 ± 0.039 | 0.23 | 0.07 | 5/5 |
|  | Context-Eligible Random | 0.279 ± 0.049 | 0.27 | 0.04 | 5/5 |
|  | TD-error Top-k | **0.301 ± 0.049** | 0.33 | 0.62 | 5/5 |

| 조건 | 비교 | 평균 차이 | 95% 신뢰구간 | 보정 구간 | SABER가 높은 seed |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | SABER − Random | +0.150 | [−0.068, +0.480] | [−0.070, +0.500] | 3/5 |
| DrawerOpen–DDPG | SABER − TD-error Top-k | +0.016 | [−0.084, +0.153] | [−0.092, +0.161] | 2/5 |
| FPP–TD3 | SABER − Random | +0.020 | [−0.022, +0.067] | [−0.029, +0.073] | 3/5 |
| FPP–TD3 | SABER − TD-error Top-k | +0.067 | **[+0.017, +0.119]** | [+0.014, +0.121] | 4/5 |
| FPP–DDPG | SABER − Random | +0.113 | [−0.016, +0.302] | [−0.029, +0.317] | 4/5 |
| FPP–DDPG | SABER − TD-error Top-k | +0.003 | [−0.070, +0.081] | [−0.086, +0.088] | 2/5 |
| FPP–SAC | SABER − Random | +0.055 | [−0.002, +0.124] | [−0.005, +0.132] | 3/5 |
| FPP–SAC | SABER − TD-error Top-k | −0.009 | [−0.027, +0.010] | [−0.030, +0.012] | 2/5 |
| DrawerClose–DDPG | SABER − Random | +0.016 | [−0.025, +0.060] | [−0.029, +0.065] | 3/5 |
| DrawerClose–DDPG | SABER − TD-error Top-k | −0.006 | [−0.066, +0.055] | [−0.076, +0.058] | 2/5 |

| 조건 | TD-error Top-k 실행: 상위 k개 중 support-positive 비율 | 무작위 기대값 | SABER 실행: 겹침 | 무작위 기대값 |
| --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | 0.529 | 0.447 | 0.507 | 0.434 |
| FPP–TD3 | 0.346 | 0.230 |  | |
| FPP–DDPG | 0.510 | 0.438 |  | |
| FPP–SAC | 0.381 | 0.238 |  | |
| DrawerClose–DDPG | 0.474 | 0.403 |  | |

## seeds6_10

| 조건 | 방법 | AUC | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG (2M) | SABER | **0.550 ± 0.329** | 0.79 | 0.79 | 4/5 |
|  | Context-Eligible Random | 0.426 ± 0.390 | 0.60 | 0.60 | 3/5 |
|  | TD-error Top-k | 0.330 ± 0.452 | 0.39 | 0.40 | 2/5 |
| FPP–TD3 (1M) | SABER | **0.392 ± 0.042** | 0.63 | 0.82 | 3/5 |
|  | Context-Eligible Random | 0.365 ± 0.040 | 0.60 | 0.75 | 2/5 |
|  | TD-error Top-k | 0.365 ± 0.041 | 0.57 | 0.71 | 2/5 |
| FPP–DDPG (1M) | SABER | 0.563 ± 0.055 | 0.93 | 0.96 | 5/5 |
|  | Context-Eligible Random | **0.571 ± 0.055** | 0.96 | 0.91 | 5/5 |
|  | TD-error Top-k | 0.554 ± 0.124 | 0.87 | 0.89 | 5/5 |
| FPP–SAC (1M) | SABER | 0.538 ± 0.044 | 0.89 | 0.99 | 5/5 |
|  | Context-Eligible Random | 0.517 ± 0.070 | 0.86 | 0.90 | 4/5 |
|  | TD-error Top-k | **0.539 ± 0.052** | 0.89 | 0.99 | 5/5 |
| DrawerClose–DDPG (2M) | SABER | 0.305 ± 0.034 | 0.33 | 0.40 | 5/5 |
|  | Context-Eligible Random | **0.318 ± 0.081** | 0.32 | 0.31 | 5/5 |
|  | TD-error Top-k | 0.280 ± 0.028 | 0.33 | 0.29 | 5/5 |

| 조건 | 비교 | 평균 차이 | 95% 신뢰구간 | 보정 구간 | SABER가 높은 seed |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | SABER − Random | +0.124 | [−0.315, +0.490] | [−0.399, +0.491] | 4/5 |
| DrawerOpen–DDPG | SABER − TD-error Top-k | +0.220 | [−0.097, +0.574] | [−0.143, +0.612] | 2/5 (같음 1) |
| FPP–TD3 | SABER − Random | +0.026 | [−0.038, +0.073] | [−0.044, +0.074] | 4/5 |
| FPP–TD3 | SABER − TD-error Top-k | +0.027 | [−0.038, +0.091] | [−0.047, +0.096] | 3/5 |
| FPP–DDPG | SABER − Random | −0.007 | [−0.061, +0.042] | [−0.069, +0.050] | 2/5 |
| FPP–DDPG | SABER − TD-error Top-k | +0.010 | [−0.056, +0.075] | [−0.062, +0.087] | 3/5 |
| FPP–SAC | SABER − Random | +0.022 | [−0.013, +0.056] | [−0.019, +0.059] | 3/5 |
| FPP–SAC | SABER − TD-error Top-k | −0.000 | [−0.043, +0.042] | [−0.046, +0.046] | 3/5 |
| DrawerClose–DDPG | SABER − Random | −0.013 | [−0.093, +0.052] | [−0.104, +0.063] | 2/5 |
| DrawerClose–DDPG | SABER − TD-error Top-k | +0.025 | [−0.012, +0.063] | [−0.017, +0.071] | 3/5 |

| 조건 | TD-error Top-k 실행: 상위 k개 중 support-positive 비율 | 무작위 기대값 | SABER 실행: 겹침 | 무작위 기대값 |
| --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | 0.560 | 0.461 | 0.501 | 0.421 |
| FPP–TD3 | 0.337 | 0.231 |  | |
| FPP–DDPG | 0.509 | 0.436 |  | |
| FPP–SAC | 0.380 | 0.229 |  | |
| DrawerClose–DDPG | 0.460 | 0.390 |  | |

## seeds1_10

| 조건 | 방법 | AUC | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG (2M) | SABER | **0.653 ± 0.248** | 0.89 | 0.89 | 9/10 |
|  | Context-Eligible Random | 0.516 ± 0.359 | 0.70 | 0.70 | 7/10 |
|  | TD-error Top-k | 0.535 ± 0.380 | 0.69 | 0.70 | 7/10 |
| FPP–TD3 (1M) | SABER | **0.401 ± 0.060** | 0.68 | 0.84 | 7/10 |
|  | Context-Eligible Random | 0.378 ± 0.055 | 0.63 | 0.83 | 6/10 |
|  | TD-error Top-k | 0.354 ± 0.034 | 0.54 | 0.63 | 2/10 |
| FPP–DDPG (1M) | SABER | **0.580 ± 0.061** | 0.94 | 0.97 | 10/10 |
|  | Context-Eligible Random | 0.527 ± 0.176 | 0.86 | 0.83 | 9/10 |
|  | TD-error Top-k | 0.574 ± 0.095 | 0.92 | 0.93 | 10/10 |
| FPP–SAC (1M) | SABER | 0.552 ± 0.035 | 0.94 | 0.99 | 10/10 |
|  | Context-Eligible Random | 0.513 ± 0.070 | 0.87 | 0.90 | 8/10 |
|  | TD-error Top-k | **0.556 ± 0.042** | 0.94 | 0.99 | 10/10 |
| DrawerClose–DDPG (2M) | SABER | **0.300 ± 0.035** | 0.28 | 0.23 | 10/10 |
|  | Context-Eligible Random | 0.298 ± 0.066 | 0.30 | 0.17 | 10/10 |
|  | TD-error Top-k | 0.290 ± 0.039 | 0.33 | 0.46 | 10/10 |

| 조건 | 비교 | 평균 차이 | 95% 신뢰구간 | 보정 구간 | SABER가 높은 seed |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | SABER − Random | +0.137 | [−0.125, +0.385] | [−0.162, +0.419] | 7/10 |
| DrawerOpen–DDPG | SABER − TD-error Top-k | +0.118 | [−0.053, +0.321] | [−0.070, +0.353] | 4/10 (같음 1) |
| FPP–TD3 | SABER − Random | +0.023 | [−0.015, +0.057] | [−0.020, +0.062] | 7/10 |
| FPP–TD3 | SABER − TD-error Top-k | +0.047 | **[+0.004, +0.088]** | [−0.003, +0.093] | 7/10 |
| FPP–DDPG | SABER − Random | +0.053 | [−0.024, +0.161] | [−0.030, +0.180] | 6/10 |
| FPP–DDPG | SABER − TD-error Top-k | +0.006 | [−0.045, +0.057] | [−0.051, +0.064] | 5/10 |
| FPP–SAC | SABER − Random | +0.039 | **[+0.004, +0.079]** | [+0.000, +0.086] | 6/10 |
| FPP–SAC | SABER − TD-error Top-k | −0.004 | [−0.028, +0.019] | [−0.030, +0.022] | 5/10 |
| DrawerClose–DDPG | SABER − Random | +0.002 | [−0.045, +0.043] | [−0.052, +0.049] | 5/10 |
| DrawerClose–DDPG | SABER − TD-error Top-k | +0.009 | [−0.029, +0.046] | [−0.035, +0.050] | 5/10 |

| 조건 | TD-error Top-k 실행: 상위 k개 중 support-positive 비율 | 무작위 기대값 | SABER 실행: 겹침 | 무작위 기대값 |
| --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | 0.544 | 0.454 | 0.504 | 0.427 |
| FPP–TD3 | 0.341 | 0.230 |  | |
| FPP–DDPG | 0.509 | 0.437 |  | |
| FPP–SAC | 0.380 | 0.233 |  | |
| DrawerClose–DDPG | 0.467 | 0.397 |  | |
