# DrawerOpen–SAC 배정 비교, seed 1–10 (2026-12-28)

SABER(`support`) / Context-Eligible Random(`random`) / TD-error Top-k(`td_topk`)를 SAC + HER로 비교한 결과다.

- 실행: 방법마다 seed 1–10, 2M step, UTD 1. 30개 모두 끝났고 실패는 없다(2026-12-21 – 12-27 KST). 이전 checkpoint는 쓰지 않았다.
- 소스와 규칙: `handoff/drawer-assignment` 브랜치의 `handoff/drawer_assignment/`. 실행 전에 동결한 소스이고, manifest 해시는 `run_records.json`의 각 실행에 적혀 있다.
- 같은 자료가 그 브랜치의 `handoff/drawer_assignment/results/draweropen_sac/`(커밋 `b1946e3`)에 있다.

## 결과

| 방법 | 평균 AUC ± SD | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 | 최종 성공률이 0인 실행 |
| --- | --- | --- | --- | --- | --- |
| SABER | 0.495 ± 0.357 | 0.698 | 0.700 | 7/10 | 3/10 |
| Context-Eligible Random | 0.434 ± 0.325 | 0.697 | 0.695 | 7/10 | 3/10 |
| TD-error Top-k | 0.471 ± 0.300 | 0.792 | 0.800 | 8/10 | 2/10 |

| 비교 (AUC) | 평균 차이 | 95% 구간 | 보정 구간 (Bonferroni 97.5%) | SABER가 높은 seed | 판정 |
| --- | --- | --- | --- | --- | --- |
| SABER − Random | +0.061 | [−0.170, +0.317] | [−0.196, +0.358] | 4/10 (동률 1) | 판단 보류 |
| SABER − TD-error Top-k | +0.024 | [−0.275, +0.331] | [−0.318, +0.383] | 5/10 | 판단 보류 |

- AUC는 [10k, 2M], 마지막 1/4 AUC는 [1.5M, 2M] 구간의 사다리꼴 적분을 구간 길이로 나눈 값이다. 10k step마다 20 episode를 평가했다. `eval/env_success_mean`으로 계산했고, 이 실행들에서 AUC와 최종값은 `eval/success_mean`으로 계산해도 같다.
- 구간은 seed 단위 paired percentile bootstrap **10,000회**다(`report.json`). `main`의 다른 배정 비교와 같은 방식이며, stage 1 프로토콜의 100,000회가 아니다.

## 읽을 때 주의할 점

- **SABER 10개는 새로운 독립 표본이 아니다.** `main`의 `metaworld_Drawer_Open_SAC/paper_artifacts/drawer_open_sac_main_seed_extension_2m/analysis/learning_curves.csv`에 있는 SABER seed 1–10과 평가 지점 2,000개의 성공률이 모두 같다. 두 결과를 합산하지 않는다. 새로 얻은 것은 Random과 TD-error Top-k 20개다.
- **분산은 학습이 되느냐 안 되느냐에서 나온다.** 30개 중 8개는 성공률 0.9에 한 번도 닿지 못하고 0으로 끝난다(SABER seed 2, 3, 8 / Random seed 3, 4, 5 / TD-error Top-k seed 4, 6). 실패하는 seed가 방법마다 달라 쌍별 AUC 차이가 −0.79에서 +0.80까지 벌어진다. 결과를 본 뒤에 한 확인이다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `report.json` | 실행별 지표, 배정 진단, paired 차이와 구간 |
| `seed_metrics.csv` | 실행별 AUC, 마지막 1/4 AUC, 최종 성공률, 0.9 도달 step |
| `evaluation_curves.csv` | 실행별 평가 곡선(6,000개 지점) |
| `run_records.json` | 실행별 설정과 상태 |
| `environment.json`, `env_snapshot.json` | 실행 환경(30개 동일), SABER seed 1의 과제 설정 |

호스트 이름과 절대 경로는 뺐다. 원시 로그, checkpoint, 배정 trace는 넣지 않았다.
