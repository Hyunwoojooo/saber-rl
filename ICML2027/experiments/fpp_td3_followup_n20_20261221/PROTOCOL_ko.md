# FPP TD3 후속 실험 세 가지 (2026-12-21, 실행 전에 고정)

이 문서는 실행을 하나도 시작하기 전에 썼다. 1–8절은 실행을 시작한 뒤에 고치지 않는다. 실행 기록은 10절에 날짜와 함께 덧붙인다.

## 1. 묻는 것

FPP TD3는 리뷰 이후에 SABER > HER가 성립한 유일한 조건이다(seed 11–30, n = 20, AUC +0.045 [+0.018, +0.073], `paper_artifacts/fpp_td3_primary_rerun_20261110/n20_seeds11_30/analysis.json`). 이 결과에 남은 질문 셋을 본다.

| 실험 | 질문 | 새 실행 |
|---|---|---|
| 1. 업데이트를 늘린 HER | SABER가 쓰는 만큼의 계산을 HER의 업데이트에 쓰면 같은 step 수에서 SABER만큼 되는가 | HER, step당 업데이트 4회, seed 11–30, 20개 |
| 2. Q 수준을 맞춘 HER | critic의 Q 수준을 SABER만큼만 고르게 올리면 HER가 SABER만큼 되는가 | HER, target 완화 α = 0.05, seed 11–30, 20개 |
| 3. 새 seed | seed 11–30의 이득이 새 seed에서도 나오는가 | HER와 기본 SABER, seed 31–50, 40개 |

실험 1은 리뷰의 "실행 시간" 요구와 같은 계산 시간 분석(`paper_artifacts/fpp_td3_offline_analyses_20261215/`, 같은 시간에서는 HER가 높다)의 다음 질문이다. 실험 2는 사후 분석(`paper_artifacts/cross_cell_posthoc_20261209/`, 변형 9개에서 Q 이동과 AUC 이동의 순위 상관 0.95)이 낸 가설의 직접 검정이다. 실험 3은 설정 민감도 실험(N_scan, K)에서 기본 설정만 HER보다 높았던 것이 seed 11–30의 우연인지 본다.

## 2. 공통 규칙

- 과제와 backbone: FetchPickAndPlace, TD3. 1M step, cuda, thread 1개.
- 코드: 동결 패키지 `experiment_FPP/td3_her_baseline_ls512`, `experiment_FPP/td3_saber_critic_only_v4_ls512`를 그대로 쓴다. 실험 2만 `../fpp_td3_target_pessimism_20261125/sources/her/code/src`(동결 HER 코드에 옵션 `--td3_target_mix_alpha` 하나를 더한 것)를 쓴다. 이 폴더는 복사하지도 고치지도 않고, launcher가 그 실험을 시작할 때 기록된 hash와 지금의 hash가 같은지 확인한다.
- 명령: 기존 20쌍의 명령(`../fpp_td3_primary_checkpoint_rerun_20261110/launch.py`의 `build_command`)에서 실행 이름, 출력 폴더, 그리고 실험마다 정한 설정 하나만 바꾼다. seed 11–30의 HER와 기본 SABER는 기존 실행을 쓰고 다시 돌리지 않는다.
- 분석(동결 규칙): 분석 단위는 seed. 주 지표는 `eval/success_mean`을 10k부터 1M까지 사다리꼴로 적분한 AUC. 95% 구간은 paired bootstrap 100,000회(seed 20261113), p값은 exact sign-flip. 다중 비교 보정은 하지 않는다. final-quarter AUC(750k–1M)와 최종 성공률은 구간과 함께 보고하되 판정에 쓰지 않는다. 계산은 기존 20쌍 분석 코드(`analyze_n20.py`의 `curve`, `auc`, `stats`)를 그대로 불러 쓴다.
- 초반 Q: `critic/q_policy_mean`을 100k–400k에서 50k step 창 일곱 개로 평균한 값. target 비관성 실험의 `early_q`(누적 효과 분석의 L2)를 그대로 불러 쓴다.
- "이득의 절반"은 +0.0225다(seed 11–30 이득 +0.045의 절반). 앞선 실험들과 같은 값이다.
- 실험마다 실행이 모두 끝난 뒤에 한 번 분석한다. 그 전에는 arm별 성능을 보지 않는다(`launch.py status`는 진행 step만 보여 준다).
- 세 실험의 결과를 서로 합치거나, 한 실험의 결과를 보고 다른 실험의 규칙을 바꾸지 않는다.

## 3. 실험 1: step당 업데이트 4회의 HER

### 3.1 조작

HER 명령에서 `--updates_per_step`을 1에서 4로 바꾼다. 환경 step마다 batch를 새로 뽑아 critic·actor 갱신을 네 번 한다(`trainer.py`의 갱신 반복문). 다른 설정은 같다. arm 이름은 `utd4`다.

### 3.2 4로 정한 근거 (성능을 보고 고른 값이 아니다)

- 제출본 보충 자료가 이미 쓴 값이다. 리뷰 이전의 High-RR 참고 실행이 UTD 4였다(`paper/supplementary_artifacts/update_budget_references/high_rr_aggregate_metrics.csv`, seed 1–5, 50k–1M에서 800k를 뺀 19점 격자: FPP TD3 HER의 AUC 0.381 → 0.467, final-quarter AUC 0.549 → 0.551, 최종 성공률 0.84 → 0.61). 이번 실험은 그 비교를 seed 11–30, 동결 규칙으로 다시 하는 것이다. 두 시기의 수치는 합치지 않는다.
- 지금 있는 측정으로 보면 SABER와 step당 시간이 같아지는 UTD는 2에서 4 사이다. 보충 자료의 측정(seed 1, 2만–10만 step, 한 번에 하나씩 실행)은 HER 124.0, SABER 41.4 step/s로 step당 8.06 ms와 24.15 ms다. HER의 step 시간을 환경 step과 갱신 한 번으로 나누면, UTD 3의 step당 시간은 24.2 ms에서 환경 step 시간의 두 배를 뺀 값이라 SABER보다 조금 작고, UTD 4는 환경 step 시간이 2.7 ms보다 작을 때 SABER보다 크다. 환경 step 시간은 따로 잰 적이 없다. 18개를 함께 돌린 기존 20쌍의 기록에서는 step당 HER 26.5 ms(이 가운데 갱신 13.6 ms), SABER 40.7 ms였다(`runtime/total_sec`, `time/actor_critic_update`의 seed 평균). 이 부하에서는 UTD 2에서 이미 SABER와 비슷해진다(26.5 + 13.6 = 40.1 ms에 batch를 뽑는 시간이 더해진다).
- 이 범위에서 가장 큰 4를 써서 HER 쪽에 유리하게 둔다. UTD 4의 step당 시간이 실제로 SABER 이상인지는 3.4절의 측정으로 확인하고, 그 결과에 따라 서술한다. UTD는 이 값 하나만 돌린다.

### 3.3 비교와 읽는 규칙 (AUC)

| 비교 | 뜻 |
|---|---|
| C1: HER(UTD 4) − HER | 업데이트를 늘리면 HER가 좋아지는가 |
| C2: SABER − HER(UTD 4) | SABER 이상의 계산을 받은 HER 위에 SABER의 이득이 남는가 |

- C1: 구간 하한 > 0이면 "올랐다", 상한 < 0이면 "내렸다", 아니면 "그대로".
- C2:

| C2의 구간 | 판정 |
|---|---|
| 하한 > 0 | **SABER가 높다.** step당 업데이트 4회의 HER보다 SABER가 높다 |
| 상한 < 0 | **HER(UTD 4)가 높다.** 같은 계산을 업데이트에 쓰는 쪽이 낫다 |
| 0을 포함, 상한 < +0.0225 | 판단 보류. 다만 같은 업데이트 수에서의 이득의 절반도 남지 않는다고 적는다 |
| 0을 포함, 상한 ≥ +0.0225 | 판단 보류 |

- final-quarter AUC와 최종 성공률의 C1·C2도 구간과 함께 보고한다. 리뷰 이전 참고 실행에서 UTD 4는 AUC를 올리고 최종 성공률을 내렸으므로, AUC의 판정과 방향이 다르면 그대로 함께 적는다. 판정은 AUC로만 한다.
- 초반 Q의 HER(UTD 4) − HER를 기술값으로 보고한다(실험 2와 나란히 읽기 위한 것이고 판정에 쓰지 않는다).

### 3.4 계산 시간의 측정과 서술

- `launch.py timing`: 다른 학습과 GPU 작업이 없는 상태에서 seed 11로 HER, HER(UTD 4), SABER를 한 번에 하나씩 40,000 step 돌리고, 로그의 20,000 step과 40,000 step 사이의 환경 step/s를 잰다. 결과는 `outputs/timing_report.json`이다.
- 이 측정은 서술을 위한 것이다. 측정값에 따라 UTD나 다른 설정을 바꾸지 않는다.
- 서술 규칙: HER(UTD 4)의 step당 시간이 SABER 이상이면 "SABER 이상의 계산 시간을 쓴 HER"라고 쓴다. 미만이면 측정된 비를 적고 그 표현을 쓰지 않는다.
- 본실행의 소요 시간(`runtime_total_sec`)도 보고하지만, 여러 실험의 실행이 섞여 도는 부하에서 잰 값이라 계산량 비교의 근거로 쓰지 않는다.
- 측정이 실패하면 본실행은 그대로 진행하고, 측정은 장비가 빈 때에 따로 한다.

### 3.5 미리 적는 한계

- UTD 4 하나만 본다. HER(UTD 4)가 높게 나와도 "UTD 2나 3에서도 그렇다"는 말은 못 한다. SABER가 높게 나와도 UTD를 더 올린 HER에 대해서는 말하지 못한다.
- SABER에 업데이트를 늘린 arm은 없다. 두 방법을 함께 쓰면 어떤지는 이 실험으로 알 수 없다.
- C2의 표준오차는 약 0.015–0.02로 예상한다(기존 20쌍의 쌍 차이 SD 0.065). 이득이 절반쯤 남는 경우는 판단 보류가 될 가능성이 높다.

## 4. 실험 2: Q 수준을 맞춘 HER

### 4.1 조작

HER의 TD3 target을 `min(Q1', Q2') + α·|Q1' − Q2'|`로 바꾼다(α = 0이면 TD3 그대로). target 비관성 실험(`../fpp_td3_target_pessimism_20261125/`)과 같은 코드, 같은 옵션이고 α만 0.05다. arm 이름은 `a005`다.

### 4.2 α = 0.05로 정한 근거 (성능을 보고 고른 값이 아니다)

맞추려는 것은 SABER가 만든 초반 Q의 차이다. seed 11–30에서 SABER − HER의 초반 Q는 +0.594 [+0.350, +0.827]이다(`paper_artifacts/fpp_td3_target_pessimism_20261125/analysis.json`). 같은 파일에서 HER(α) − HER의 초반 Q는 α = 0.25에서 +3.044 [+2.711, +3.349], α = 0.5에서 +6.857 [+6.403, +7.354]다.

- 원점과 α = 0.25를 잇는 직선으로는 +0.594가 되는 α가 0.049다.
- 원점과 두 점을 지나는 2차식으로는 0.054다.
- 둘 사이의 0.05를 쓴다. 이 값에서 예상되는 이동은 직선으로 +0.61, 2차식으로 +0.55이고 둘 다 SABER의 구간 안이다.

α는 이 값 하나만 돌린다. 기존 두 용량에서 HER의 AUC는 +0.132, +0.215 올랐다. 그 실험의 용량은 SABER가 만든 차이의 5배와 12배였고, 이번 용량은 그 차이에 맞춘 것이다.

### 4.3 조작 확인 (초반 Q)

| 값 | 뜻 |
|---|---|
| M1: HER(α) − HER | 조작이 Q를 얼마나 올렸는가 |
| M2: HER(α) − SABER | SABER의 Q 수준과 맞았는가 |

M2의 95% 구간이 0을 포함하면 "맞았다", 하한 > 0이면 "과다", 상한 < 0이면 "부족"으로 읽는다. "맞았다"는 두 값이 구별되지 않는다는 뜻이고 같다는 증명이 아니다. M2의 구간 폭을 함께 보고한다.

### 4.4 비교와 판정 (AUC)

| 비교 | 뜻 |
|---|---|
| C1: HER(α) − HER | Q 수준을 이만큼 올리면 HER가 좋아지는가 |
| C2: SABER − HER(α) | Q 수준을 맞춘 HER 위에 SABER의 이득이 남는가 |

C2는 구간 하한 > 0이면 "남는다", 상한 < +0.0225이면 "절반도 남지 않는다"(구간이 0 아래인 경우를 포함한다), 그 밖은 "판단 보류"다.

| 조작 확인 | C2 | 판정 |
|---|---|---|
| 맞았다 | 남는다 | **Q 수준만으로 설명되지 않는다.** Q 수준이 같아도 SABER가 높다 |
| 맞았다 | 절반도 남지 않는다 | **Q 수준 경로와 맞는다.** 같은 크기의 고른 이동이 이득의 대부분을 재현한다 |
| 과다 | 남는다 | **Q 수준만으로 설명되지 않는다.** HER의 Q가 더 높은데도 SABER가 높다 |
| 과다 | 절반도 남지 않는다 | 맞춘 검정이 아니다. SABER보다 큰 이동이 이득을 지운다는 것만 말한다 |
| 부족 | 남는다 | 검정 불성립. 이동이 모자라 맞춘 비교가 아니다 |
| 부족 | 절반도 남지 않는다 | **Q 수준 경로와 맞는다.** 더 작은 이동으로도 이득의 대부분이 재현된다 |
| 무엇이든 | 판단 보류 | 판단 보류 |

### 4.5 미리 적는 한계

- 이 가설은 결과를 본 뒤에 세운 것이다(12-09 사후 분석). 이 실험은 그 가설을 미리 정한 규칙으로 한 번 검정한다.
- "Q 수준 경로와 맞는다"가 나와도 SABER가 Q 수준을 올리는 이유는 알 수 없다. "설명되지 않는다"가 나와도 SABER의 이득이 무엇 때문인지는 알 수 없다.
- 초반 Q는 정책 행동에서의 batch 평균 하나다. 평균을 맞춰도 Q의 분포나 어느 상태에서 올랐는지는 다를 수 있다.
- C2의 표준오차는 약 0.015–0.02로 예상한다. 이득의 절반이 남는 경우는 판단 보류가 될 가능성이 높다. 이 arm을 seed 31–50으로 늘리는 것은 이 문서에 없다. 하려면 이 실험의 결과를 보기 전에 새 문서로 정한다.

## 5. 실험 3: 새 seed (31–50)

### 5.1 실행

HER와 기본 SABER를 seed 31–50으로 돌린다. 명령은 기존 20쌍의 것과 같고 seed 값(환경·torch·numpy·행동 노이즈 = seed, 가중 = 20000 + seed, 평가 = 10000 + seed)과 출력 폴더만 다르다. launcher가 기록된 seed 11의 명령과 대조해 확인한다. seed 31–50의 FPP TD3 실행은 이 PC의 작업 폴더와 `origin/main`(d6d7f31)에 없다(2026-12-21 확인).

### 5.2 분석

- **주 분석: seed 31–50만(n = 20).** SABER − HER의 AUC.

| 구간 | 판정 |
|---|---|
| 하한 > 0 | **재현됐다.** 새 seed에서도 SABER가 높다 |
| 상한 < 0 | **뒤집혔다.** 새 seed에서는 HER가 높다 |
| 0을 포함, 상한 < +0.0225 | **재현되지 않았다.** seed 11–30 이득의 절반 크기의 이득도 없다 |
| 0을 포함, 상한 ≥ +0.0225 | 판단 보류 |

- **미리 정한 합산: seed 11–50(n = 40).** 두 cohort의 쌍 차이 40개를 합쳐 같은 bootstrap으로 구간을 낸다. sign-flip은 2^40가지를 다 셀 수 없어 무작위 부호 1,000,000개(seed 20261221)로 계산한다. 이 합산은 실행 전에 정했지만 절반(seed 11–30)은 결과를 이미 본 상태에서 정했다. 그래서 주 분석은 새 seed만이고, 합산은 효과 크기의 추정으로만 쓰며 그렇다고 적는다.
- **두 cohort의 차이.** 이득(31–50) − 이득(11–30)을 cohort별로 따로 다시 뽑은 bootstrap 구간과 함께 보고한다. 기술값이다.
- HER와 SABER의 수준(AUC, final-quarter AUC, 최종 성공률, 초반 Q)을 cohort별로 나란히 적는다.

### 5.3 미리 적는 한계

- 주 분석이 판단 보류여도 "이득이 없다"는 뜻이 아니다. seed 20개로 +0.045를 가를 검정력은 기존 20쌍에서 본 대로 넉넉하지 않다(쌍 차이 SD 0.065, 표준오차 0.0145).
- 설정 민감도 실험의 변형(N_scan, K, λ)은 seed 31–50으로 돌리지 않는다. 이 실험은 기본 설정의 이득만 본다.
- FPP TD3 하나다. 다른 조건의 재현 여부는 다루지 않는다.

## 6. 실행

| 순서 | 실험 | arm | seed | 개수 |
|---|---|---|---|---|
| 1 | 업데이트를 늘린 HER | `utd4` | 11–30 | 20 |
| 2 | Q 수준을 맞춘 HER | `a005` | 11–30 | 20 |
| 3 | 새 seed | `saber`, `her` (seed마다 SABER 먼저) | 31–50 | 40 |

- launcher 하나가 80개를 이 순서로 시작한다. 장비 전체의 trainer가 18개를 넘지 않게 하고, 자리가 비면 다음 실행을 시작한다. 그래서 뒤 실험의 실행이 앞 실험의 실행과 겹쳐 돈다. 이 PC에서 같은 명령·같은 seed의 실행은 다른 부하에서도 같은 값을 냈다. 기본 SABER seed 11의 30,000 step 실행이 11월의 기존 실행과 기록 603행에서 글자 단위로 같았다(K와 λ 실험의 `outputs/verify_report.json`, 12-14와 12-15). HER에 대해서는 7.1절의 확인이 처음이다.
- 실패한 실행은 다시 돌리지 않는다. 실패가 나오면 새 실행을 시작하지 않고 `outputs/FAILED`를 쓴다.
- 중단 뒤의 재시작은 `launch.py run --resume`이다. `summary.json`이 있는 실행은 그대로 두고, 남은 실행의 명령·코드 hash·설치 패키지가 첫 실행의 기록과 같을 때만 처음부터 다시 돌린다. 도중에 끊긴 실행의 폴더는 먼저 옮겨 두고 분석에 쓰지 않는다. 이어 달리기(checkpoint에서 재개)는 하지 않는다.
- 실험 하나의 실행이 모두 끝나면 `outputs/DONE_<utd|qmatch|newseed>`가 생긴다. 전부 끝나면 `outputs/DONE`이다.

## 7. 사전 확인과 대기열

### 7.1 `launch.py verify` (cuda, seed 11, 30,000 step, 다섯 개를 함께 실행)

| 실행 | 확인 |
|---|---|
| HER 그대로 | 기존 20쌍의 HER seed 11과 기록된 값이 글자 단위로 같다 |
| SABER 그대로 | 기존 20쌍의 SABER seed 11과 기록된 값이 글자 단위로 같다 |
| 패치 코드, α = 0 | 기존 HER seed 11과 같다 (패치 코드의 α = 0은 동결 코드와 같다) |
| `utd4` | 설정이 `updates_per_step` 하나만 다르다. 갱신 횟수가 정확히 4배다. 기록된 값은 기존 실행과 다르다 |
| `a005` | 설정이 `td3_target_mix_alpha` 하나만 다르다(0.05로 기록). 기록된 값은 기존 실행과 다르다 |

- 다섯 실행 모두: 설정의 차이가 의도한 것뿐이다(실행 이름·출력 폴더·기기·총 step 제외). 무작위 행동 구간(10,000 step까지)의 학습 episode가 기존 seed 11과 같다. 갱신 횟수가 `UTD × (step − 5,000 + 1)`이다.
- 실행 없이 하는 확인: 패치 코드의 hash가 target 비관성 실험을 시작할 때의 기록과 같다. seed 31–50의 명령이 기록된 기존 명령과 seed 값·출력 폴더만 다르다.
- 하나라도 어긋나면 본실행을 시작하지 않는다. `launch.py run`은 cuda로 통과한 `outputs/verify_report.json`이 있어야 돈다.
- `verify --device cpu`는 코드 경로를 시험하는 용도다. cpu 실행은 cuda로 돌린 기존 실행과 값이 같을 수 없으므로 통과로 치지 않고, 결과도 다른 파일(`verify_report_cpu.json`)에 쓴다.

### 7.2 대기열 (`queue_after_handoff.sh`)

이 PC에서는 공동 작업자의 DrawerOpen–SAC 배정 비교 cohort(30개, `~/Hyunwoo/saber-drawer-assignment`, 2026-12-21 04:30 UTC 시작)가 GPU를 쓰고 있다. 그 cohort는 재시작할 수 없으므로 끝날 때까지 이 실험은 GPU를 쓰지 않는다.

대기열은 그 cohort의 launcher가 끝나기를 기다린 뒤 다음 순서로 진행한다.

1. cohort가 `report.json`을 남기고 끝났는지 확인한다. 남기지 않고 끝났으면 아무것도 시작하지 않고 멈춘다(그 cohort를 어떻게 할지가 먼저다).
2. 장비 확인: 다른 trainer 0개, handoff worker 0개, GPU 작업 0개, vLLM 컨테이너 없음, 가용 메모리 60 GB 이상. 어긋나면 멈춘다.
3. `launch.py verify`. 실패하면 멈춘다.
4. `launch.py timing`. 실패해도 계속한다(3.4절).
5. `launch.py run --max-total 18`.

멈출 때는 `outputs/QUEUE_STOPPED`에 이유를 쓴다. 대기열은 handoff cohort의 파일을 읽기만 하고 그 프로세스나 파일을 건드리지 않는다.

## 8. 출력

- 실행: `outputs/runs/<arm 또는 패키지 이름>/<실행 이름>/` (git 제외).
- 분석: `.venv/bin/python ICML2027/experiments/fpp_td3_followup_n20_20261221/analyze.py --batch <utd|qmatch|newseed>` → `ICML2027/paper_artifacts/fpp_td3_followup_n20_20261221/`에 `analysis_<batch>.json`, `per_seed_<batch>.csv`.
- 실행이 하나라도 빠진 실험은 분석하지 않는다. 설정(seed, 총 step, 기기, 방법, UTD, α, λ)이 기대값과 다르면 분석이 멈춘다.

## 9. 이 문서를 쓸 때 알고 있던 것

- seed 11–30의 HER·SABER 결과와 그 위의 모든 분석(대조군, baseline, target 비관성, 사후 분석, N_scan, K, 같은 계산 시간).
- λ 실험(0.5, 2)은 실행이 끝났지만 분석을 돌리지 않았고 arm별 성능을 보지 않았다.
- 리뷰 이전의 UTD 4 참고 실행(seed 1–5)의 요약 수치(3.2절).
- 이 실험의 arm으로 돌린 것은 launcher 시험용 cpu 실행뿐이다(seed 11, 12,000 step, 다섯 개). 그 길이의 평가 성공률은 10,000 step에서 0.05, 12,000 step에서 0.10으로 다섯 실행이 모두 같았다. 성능에 대한 정보가 아니다.

## 10. 실행 기록

- 2026-12-21: 문서, `launch.py`, `analyze.py`, `queue_after_handoff.sh`를 썼다. `launch.py plan`으로 80개의 명령을 확인했다(패치 코드 hash 일치, seed 31–50 명령 일치). `launch.py verify --device cpu --steps 12000`으로 launcher의 확인 코드를 시험했다. 기기와 무관한 확인(설정 차이, 무작위 행동 구간 200 episode 일치, 갱신 횟수 7,001 / 28,004, α 기록)은 다섯 실행 모두 통과했다. cpu에서 패치 코드의 α = 0은 동결 HER와 기록된 값이 같았고 α = 0.05는 달랐다. `analyze.py`는 기존 실행을 대역으로 넣어 코드 경로만 시험했고 결과는 저장소 밖 임시 폴더에 썼다.
- 2026-12-21 (UTC 05시경): `queue_after_handoff.sh`를 건다. DrawerOpen–SAC cohort(launcher pid 946789)가 `report.json`을 남기고 끝나면 7.2절의 순서로 진행한다. 이 줄 뒤로는 본실행이 시작될 때까지 이 폴더의 네 파일(`PROTOCOL_ko.md`, `launch.py`, `analyze.py`, `queue_after_handoff.sh`)을 고치지 않는다. 대기열에 건 시점의 hash는 `outputs/queue_metadata.json`, 시작 시점의 hash는 `outputs/launch_metadata.json`에 남는다.
- 2026-12-21 04:54 UTC, 정정과 재등록: 9절의 λ 문장을 바로잡는다. 이 문서를 쓰는 동안 다른 세션이 λ 분석을 돌렸다(04:49 UTC, 커밋 da23353, `paper_artifacts/fpp_td3_setting_sensitivity_lambda_n20_20261215/analysis_lambda.json`). 1–9절과 세 스크립트는 그 결과를 모르는 상태에서 썼고, 대기열을 처음 건 뒤(04:53 UTC)에 결과를 읽었다(λ 0.5와 2 모두 HER 대비 구간이 0 위, 기본값 대비는 0 포함). 읽은 뒤에 1–9절과 스크립트는 고치지 않았다. 따라서 1절의 "기본 설정만 HER보다 높았던 것"은 N_scan과 K의 변형에 한한 말이다. 이 줄을 더해 문서의 hash가 바뀌므로 처음 건 대기열(pid 958497)을 멈추고 다시 건다. 처음 건 기록은 `outputs/queue_attempt1.log`와 `outputs/queue_metadata_attempt1.json`이다. 이 줄의 시각 표기를 고치느라 04:54에 건 두 번째 대기열(pid 959061)도 멈추고 한 번 더 걸었다(`outputs/queue_attempt2.log`, `outputs/queue_metadata_attempt2.json`). 세 번 모두 기다리기만 했고 아무 실행도 시작하지 않았다. 앞 줄의 "고치지 않는다"는 이 줄부터 적용한다.
