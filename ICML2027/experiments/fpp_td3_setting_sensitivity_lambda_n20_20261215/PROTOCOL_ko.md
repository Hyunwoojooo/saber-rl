# FPP TD3 SABER 설정 민감도, seed 11–30. 셋째 묶음: λ (2026-12-15 고정)

- 상태: **실행 전에 고정.** 분석 규칙은 `analyze.py`에 코드로 고정했다. 예약 스크립트가 시작할 때 `outputs/queue_metadata.json`에, 실행기가 시작할 때 `outputs/launch_metadata_lambda.json`에 이 문서, `analyze.py`, `launch.py`, `queue_after_k.sh`의 SHA256을 적는다. 사용자가 λ 실험을 준비해 K 묶음 뒤에 예약하라고 했다(2026-12-15). 값 0.5와 2는 N_scan 문서 9절에 적어 둔 계획값이다.
- 첫 묶음(N_scan)은 [`../fpp_td3_setting_sensitivity_n20_20261210/`](../fpp_td3_setting_sensitivity_n20_20261210/PROTOCOL_ko.md)에 있고 2026-12-12에 끝났다. 둘째 묶음(K)은 [`../fpp_td3_setting_sensitivity_k_n20_20261214/`](../fpp_td3_setting_sensitivity_k_n20_20261214/PROTOCOL_ko.md)에 있고 이 문서를 고정할 때 실행 중이었다(40개 중 18개 완료, 분석 전). 두 폴더의 문서와 코드는 고치지 않는다.
- 전체 정리에서의 위치: [작업 정리 문서](../../experment_design/2026-11-25_post_review_work_inventory_ko.md) 9절, 14절의 "설정 민감도"

## 1. 왜 하나

λ(`lambda_support`)는 support-positive 표본의 critic 손실에 주는 가중의 크기다. positive 표본의 가중은 1 + λ, 나머지는 1이고, 그 뒤 minibatch 평균이 1이 되도록 나눈다. 기본값 λ = 1에서는 positive와 나머지의 가중 비율이 2:1이다.

리뷰어 wpgC(4점)는 binary 규칙의 근거를 물었다. 리뷰 정리 문서(`origin/main`의 `ICML_27/postAAAI_Review.md`)는 "가중치 강도가 성능과 어떤 관계인지 밝혀야 한다"고 적고, "binary gate와 2:1 비율이 최적이다"를 정의만으로는 보장되지 않는 성질로 분류한다. 이 실험은 그중 비율(λ)만 다룬다.

λ를 바꾼 기존 자료는 하나다.

| λ | AUC (seed 1–3 평균) | 평가가 전부 0인 실행 |
|---|---|---|
| 0.5 | 0.478 | 3개 중 1개 |
| 1 (기본) | 0.745 | 0개 |
| 2 | 0.538 | 3개 중 1개 |

- DrawerOpen DDPG, seed 1–3(n = 3), 2M step, 2026-10의 탐색 실험이다. 구간은 계산하지 않았다. 결과 파일은 저장소 밖 이 PC의 `~/ICML2027/draweropen_ddpg_lambda_sensitivity_20261015/outputs/analysis/lambda_summary.csv`에 있다.
- 과제와 backbone이 다르고 seed가 세 개다. FPP TD3에서 λ를 바꾼 학습은 한 적이 없다.

이 실험은 새 seed 20개에서 λ를 바꿨을 때 두 가지를 본다.

1. HER보다 높은 이득이 그 값에서도 남는가.
2. 기본 설정(λ = 1)과 성능이 달라지는가.

조건은 FPP TD3다. 새 seed 20쌍에서 SABER > HER가 확인된 조건이 이것 하나이기 때문이다(seed 11–30, AUC +0.0451 [+0.0175, +0.0730]).

## 2. arm

| arm | `--lambda_support` | 가중 비율 (positive : 나머지) |
|---|---|---|
| `lam05` | 0.5 | 1.5 : 1 |
| `lam2` | 2.0 | 3 : 1 |

- **기준.** HER와 기본 설정 SABER(λ = 1)는 `../fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20`의 같은 seed 실행이다. 이미 끝나 있고 결과를 알고 있다(HER 0.371, SABER 0.416). 다시 돌리지 않는다(6절).
- **코드.** 고정된 package `experiment_FPP/td3_saber_critic_only_v4_ls512`를 그대로 쓴다. 소스는 고치지 않는다.
- **명령.** n20 SABER의 명령(`../fpp_td3_primary_checkpoint_rerun_20261110/launch.py`의 `build_command`)에서 실행 이름, 출력 위치, `--lambda_support`의 값(1.0)만 바꾼다. 실행 폴더는 `outputs/runs/<arm>/fetch_pick_and_place_td3_saber_<arm>_s<seed>_1000000`이다.
- **바꾸지 않는 것.** 어느 표본이 positive인지 정하는 규칙 전부(조회 수 N_scan 512, 조회 순서 `deterministic_tail_v1`, 최소 개수 N_local_min 4·M_Q_min 4·M_B 16, bin 수 K = 5, context 구간), 가중 대상(critic만), minibatch 평균 1 정규화, TD3·HER 설정 전부.
- **값.** 0.5와 2는 기본값의 절반과 두 배다. 위 DrawerOpen 탐색 실험과 같은 값이다.
- **HER와 λ = 0.** HER 실행의 설정에는 `lambda_support`가 0.0으로 적혀 있고 가중은 모두 1이다(n20 HER seed 11의 `lite/max_w_P`가 전 구간 1.0). 손실 식으로는 SABER에서 λ = 0으로 둔 것과 같다. 그래서 HER, `lam05`, 기본 설정, `lam2`를 λ = 0, 0.5, 1, 2의 네 점으로 나란히 적는다(5절). 다만 HER는 `td3_her` 경로로 돌았고 support 조회를 하지 않는다. λ = 0인 SABER 실행을 따로 돌려 HER와 대조하지는 않았다.

## 3. 고정 조건

| 항목 | 값 |
|---|---|
| seed | 11–30. env·torch·numpy·action noise seed는 seed 값, eval seed는 10000 + seed, weight seed는 20000 + seed. n20 HER·SABER와 같다 |
| 길이 | 1M step. 평가는 1만 step마다 20 episode |
| device | cuda, 실행당 thread 1개 |
| 동시 실행 | 이 PC 전체 학습 프로세스 18개 이하. 여유 메모리가 12 GB 아래면 새 실행을 시작하지 않는다 |
| 순서 | `lam05`, `lam2`. arm 안에서는 seed 순 |
| 시작 시점 | K 묶음이 끝난 뒤(7절의 예약) |
| 저장본 | n20 SABER와 같이 50k마다 저장한다. 실행 하나에 약 2.8 GB, 40개에 약 110 GB다 |
| 출력 | `outputs/runs/<arm>/` |
| 실패 처리 | 실패가 나면 새 실행을 시작하지 않는다. 재시도나 seed 교체는 하지 않는다 |

새 실행은 40개다(2 arm × 20 seed).

## 4. 실행 전 확인

### 4.1 학습 없이 확인한 것 (2026-12-15)

- **설정 정규화.** `LiteConfig.normalize()`에 λ = 0.5와 2를 넣어 실행했다. 넣은 값 그대로 남았고, 나머지 설정은 기본 설정과 같았다. `normalize()`는 λ를 건드리지 않는다.
- **명령.** 새 실행기가 만든 40개 명령은 모두 같은 seed의 n20 SABER 명령과 `--run_name`, `--output_root`, `--lambda_support`의 값만 다르다. 인자 수는 같다(81개).
- **가중 식.** package의 `weights.py`에서 positive 표본의 가중은 `1.0 + lambda_support`, 나머지는 1이고, `batch_norm` 방식에서 minibatch 평균으로 나눈다. 가중은 critic 손실에만 들어간다(`critic_only`).
- **가중 검사가 값을 구별하는가.** 4.2의 3번 검사를 이미 끝난 실행에 적용했다. n20 SABER seed 11(λ = 1)을 λ = 1로 검사하면 통과하고(기록 20,000줄, 오차 0), λ = 0.5나 2로 검사하면 실패한다.
- **분석 코드.** `analyze.py`에 이미 끝난 실행을 변형 자리에 넣어 돌렸다(결과는 임시 폴더에만 썼다). `ls128`을 `lam05` 자리에, `ls1024`를 `lam2` 자리에 넣으면 N_scan 분석(`analysis_nscan.json`)과 대비 12개의 n, 평균, 구간, 부호 수, p값, 읽기가 모두 같다. 실제 arm으로 실행하면 "실행이 끝나지 않았다"며 거부한다.
- **예약 스크립트.** `queue_after_k.sh`를 임시 폴더에서 가짜 실행기로 시험했다. 정상 흐름에서는 사전 확인 뒤 K 종료를 기다렸다가 실행기를 시작했다. K 실행 실패, `FAILED_k`, K 실행기 소실, 사전 확인 실패, 다른 학습이 도는 경우에는 멈추고 실행기를 시작하지 않았다.
- **같은 seed의 실행은 같은 값을 낸다.** K 문서 4.1에 적은 확인이다(2026-12-10과 12-14에 두 번, 30,000 step까지).

### 4.2 짧은 실행으로 확인하는 것 (`launch.py verify`)

기본 설정과 두 arm을 seed 11, 30,000 step, cuda로 돌린다(`outputs/precheck/`, 분석에 쓰지 않는다).

1. **설정 대조.** 각 실행의 `config.json`이 n20 SABER seed 11의 것과 `lambda_support`(변형만), 실행 이름, 출력 위치, step 수, 감사 간격에서만 다르다.
2. **seed 흐름.** 무작위 행동 구간(처음 1만 step)의 학습 에피소드 결과가 n20 SABER seed 11과 같다.
3. **값이 실제로 가중을 바꾸는가.** 기록된 `config/lambda_support`가 그 실행의 λ다. 기록된 update마다 `lite/mean_w_P`가 1 + λ × `lite/psi_q_rank_rate`와 같고(오차 10⁻⁶ 이하), positive가 있는 update에서 `lite/max_w_P`가 1 + λ다. positive가 있는 기록이 하나 이상 있어야 한다. 조회한 후보 수는 세 실행 모두 512를 넘지 않아야 한다.
4. **조기 종료 조회의 판정.** 이 확인에서만 `--support_diagnostic_audit_interval 1`을 켠다. 조기 종료 없이 같은 후보를 끝까지 본 판정과 비교해 `runtime/audit_psi_A_policy_mismatch_rate`가 0이어야 하고, 감사가 실제로 수행돼야 한다. `runtime/numba_support_scan_fallback_rate`도 0이어야 한다. 본 실행은 n20과 같이 감사를 끈다.
5. **환경이 그대로인가.** 기본 설정 실행의 기록값 일곱 항목이 n20 SABER seed 11의 같은 구간과 글자 그대로 같아야 한다. 두 arm은 같지 않아야 한다.

- 다섯 항목이 모두 통과해야 `launch.py run`이 시작된다(`outputs/verify_report.json`의 `ok`).
- positive 비율의 순서는 조건으로 두지 않는다. λ는 판정 규칙을 바꾸지 않는다. 학습이 달라지면서 비율이 달라질 수는 있다.
- 이 확인은 예약 스크립트가 돌린다(7절). 통과하지 못하면 다시 돌리지 않고 예약이 멈춘다. 결과는 돌린 뒤 8절에 적는다.

## 5. 분석 규칙 (`analyze.py`)

N_scan, K 묶음과 같은 규칙이고 같은 함수를 쓴다. 읽기와 판정 함수, 보정 구간, 진단값 계산은 N_scan 묶음의 `analyze.py`에서 불러온다.

- 단위: seed. AUC와 통계는 n20 분석과 같은 코드(`analyze_n20.py`)를 쓴다. AUC는 `eval/success_mean`을 [10k, 1M]에서 사다리꼴 적분하고, 짝 bootstrap 95% 구간은 100,000회(난수 seed 20261113), sign-flip p는 정확 계산이다.
- 변형 V마다 대비 두 개를 본다.

| 대비 | 뜻 |
|---|---|
| C1: V − HER | 이 값에서도 이득이 남는가 |
| C2: V − SABER(λ = 1) | 기본 설정과 다른가 |

**C1 읽기** (위에서부터 먼저 맞는 줄)

| 결과 | 읽기 |
|---|---|
| 95% 구간 하한 > 0 | 이득이 남는다 |
| 95% 구간 상한 < 0 | HER보다 낮다 |
| 95% 구간 상한 < +0.0225 (기본 설정 이득의 절반) | 이득이 절반도 남지 않는다 |
| 그 밖 | 판단 보류 |

**C2 읽기**

| 결과 | 읽기 |
|---|---|
| 95% 구간 하한 > 0 | 기본 설정보다 높다 |
| 95% 구간 상한 < 0 | 기본 설정보다 낮다 |
| 구간이 0을 포함 | 판단 보류. "같다"는 판정은 없다 |

**변형별 판정**

| C1 | C2 | 판정 |
|---|---|---|
| 이득이 남는다 | 낮다가 아님 | **이득 유지** |
| 이득이 남는다 | 기본 설정보다 낮다 | **이득은 남지만 기본 설정보다 작다** |
| HER보다 낮다, 또는 절반도 남지 않는다 | 무엇이든 | **이 값에서는 이득이 없다** |
| 판단 보류 | 무엇이든 | **판단 보류.** C2가 "기본 설정보다 낮다"이면 그것을 함께 적는다 |

**λ에 대한 서술**

- 두 변형이 모두 "이득 유지"이면 "λ = 0.5–2 범위에서 이득이 유지된다"고 쓴다.
- 어느 변형이 "이 값에서는 이득이 없다"이거나 C2가 "기본 설정보다 낮다"이면 그 값에서 민감하다고 쓴다.
- 그 밖에는 변형별 결과를 그대로 적는다. "강건하다", "민감하지 않다"고 쓰지 않는다.
- 변형이 기본 설정보다 높게 나와도 기본 설정을 바꾸지 않는다. 기존 결과도 그대로 둔다.

**λ를 따라 본 표 (판정 없음)**

- HER(λ = 0), `lam05`(0.5), 기본 설정(1), `lam2`(2)의 arm 평균을 λ 순서로 나란히 적는다. 항목은 AUC, 초반 Q, support-positive 비율, 가중의 유효 표본 비율(`lite/ESS_w_normalized`의 평균. 1이면 가중이 모두 같다)이다.
- 추세에 대한 검정은 정하지 않았다. "λ가 클수록 높다(낮다)"는 평균의 순서를 적는 말로만 쓴다. 구간이 붙는 비교는 C1과 C2뿐이다.
- `lam05`와 `lam2`를 직접 견주는 대비는 정하지 않았다.

**그 밖의 규칙**

- 판정은 95% 구간으로 한다. λ의 변형이 두 개이므로 같은 bootstrap에서 97.5% 구간(0.05 / 2)도 함께 적는다. 이 보정 구간으로는 판정을 바꾸지 않고, 판정이 보정 구간에서도 유지되는지를 같이 보고한다. 보정의 단위는 설정 하나(λ)의 변형들이다. N_scan이나 K의 변형과 묶어서 보정하지 않는다.
- 보조(판정 없음): final-quarter AUC([750k, 1M]), 최종 성공률.
- 진단(판정 없음, arm별 seed 평균): support-positive 비율(`lite/psi_A_policy_rate`), 조회한 후보 수(`lite/mean_num_scanned_candidates`), 조회가 잘린 비율(`lite/local_scan_truncated_rate`), 초반 Q(`critic/q_policy_mean`의 100k–400k 평균), 가중의 유효 표본 비율.
- **실행 시간.** 판정하지 않는다. arm별 update당 조회 시간(`time/local_context_lookup`)과 실행 시간을 기술 통계로 적는다. 기본 설정 실행은 다른 시기에 다른 동시 실행 수로 돌았으므로 그 차이를 함께 적는다.
- arm의 20개 실행이 모두 끝난 뒤에만 그 arm을 분석한다. arm별 분석(`--arms`)은 허용하되, λ에 대한 서술은 두 arm이 모두 끝난 뒤에만 한다.
- DrawerOpen DDPG의 λ 결과(1절)와 이 실험의 결과를 합치지 않는다. 함께 적을 때는 조건, seed 범위, n을 각각 적는다.

## 6. 미리 적어 두는 점

- **알고 정한 것.** 이 실험은 다음을 안 뒤에 정했다. (1) HER와 SABER의 seed 11–30 결과. (2) DrawerOpen DDPG의 λ 탐색 결과(1절의 표). 기본값이 가장 높게 나온 표다. (3) N_scan 묶음의 결과: 128, 256, 1024의 V − HER가 +0.019 [−0.007, +0.045], +0.022 [−0.009, +0.054], +0.014 [−0.007, +0.035]로 모두 판단 보류이고, 1024는 기본 설정보다 낮다(−0.031 [−0.061, −0.001]).
- **K 묶음의 결과는 모르고 정했다.** 이 문서를 고정할 때 K 실행은 40개 중 18개가 끝나 있었다. K의 분석은 돌리지 않았고, K 실행의 성공률이나 AUC도 보지 않았다(진행 step과 속도만 확인했다). K 결과를 본 뒤에 이 문서의 arm, 값, 규칙을 바꾸지 않는다. 예약을 취소할지는 사용자가 정한다.
- **λ는 배분만 바꾼다.** 평균 1 정규화 때문에 λ가 커지면 positive 표본의 가중이 커지는 만큼 나머지의 가중이 작아진다. minibatch의 positive 비율이 p이면 positive의 가중은 (1 + λ) / (1 + λp), 나머지는 1 / (1 + λp)다. p = 0.211(n20 SABER의 평균 positive 비율)을 넣으면 λ = 0.5, 1, 2에서 positive 1.36, 1.65, 2.11, 나머지 0.90, 0.83, 0.70이다. 실제 비율은 minibatch마다 다르므로 어림값이다.
- **이 실험이 답하지 않는 것.** binary 규칙 자체(positive이면 일정한 가중을 주는 것)는 그대로다. 연속 가중이나 다른 형태와의 비교는 없다. λ도 두 값뿐이라 0.5보다 작거나 2보다 큰 값에 대해서는 알 수 없다.
- **검정력.** n20에서 SABER − HER 쌍 차이의 표준편차는 0.065이고 20쌍의 표준오차는 0.0145다(`per_seed_nscan.csv`의 `saber_auc − her_auc`). 변형의 실제 이득이 기본 설정과 같다면(+0.045) C1이 0을 벗어날 확률은 약 0.87이고, 절반이라면(+0.0225) 약 0.34다. 정규 근사로 어림한 값이다. 따라서 "판단 보류"가 나올 수 있고, 그것은 강건하다는 근거가 아니다.
- **기준 실행을 다시 돌리지 않는 이유.** 같은 seed·같은 설정의 실행은 기존 실행과 같은 값을 낸다(4.1). 다시 돌려도 같은 숫자가 나올 뿐이다. 기존 기본 설정 실행이 우연히 높게 나온 것인지는 HER와 SABER를 새 seed에서 돌려야 알 수 있고, 그것은 이 실험의 범위가 아니다.
- **기본값은 리뷰 이전에 정했다.** λ = 1은 seed 11–30을 돌리기 전에 정한 값이고, seed 11–30은 그 선택에 쓰이지 않았다.
- 이 조건 하나의 결과다. 다른 과제나 backbone에서의 민감도는 알 수 없다.

## 7. 실행

K 묶음이 GPU를 쓰고 있어서 바로 시작하지 않고 예약한다. 저장소 root에서 한 번 실행한다.

```bash
setsid nohup bash ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/queue_after_k.sh > ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/outputs/queue.log 2>&1 < /dev/null &
```

`queue_after_k.sh`는 두 단계로 움직인다.

| 단계 | 기다리는 조건 | 하는 일 |
|---|---|---|
| 1. 사전 확인 | K 실행기에 대기 중인 실행이 없고, 이 PC의 학습 프로세스가 15개 이하이고, 여유 메모리가 20 GB 이상 | `launch.py verify` (짧은 실행 3개). 학습 프로세스 합계는 18개를 넘지 않는다 |
| 2. 시작 | K 묶음의 `DONE_k` | PC 상태를 확인하고 `launch.py run --batch lambda --max-total 18`을 시작한다 |

- **멈추는 경우.** 아래 중 하나면 `outputs/QUEUE_STOPPED`에 이유를 적고 끝낸다. λ 실행은 시작하지 않는다.
  - K 실행이 실패했다, `FAILED_k`가 생겼다, 또는 K 실행기가 `DONE_k` 없이 사라졌다.
  - 사전 확인이 통과하지 못했다. 다시 돌리지 않는다.
  - `DONE_k` 뒤에 다른 학습 프로세스가 돌고 있다, vLLM 컨테이너가 켜져 있다, 또는 여유 메모리가 60 GB 아래다.
- **K 묶음은 건드리지 않는다.** 예약 스크립트는 K의 상태 파일을 읽기만 한다.
- **상태.** `outputs/queue_state.txt`(지금 단계), `outputs/queue.log`(기록, 첫 줄이 스크립트의 프로세스 번호), `outputs/verify.log`와 `outputs/verify_report.json`(사전 확인). `launch.py status`도 예약 상태를 함께 보여 준다.
- **취소.** `outputs/queue.log` 첫 줄의 프로세스를 끝낸다. 실행기가 시작된 뒤에는 그 번호가 실행기의 번호다.

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/launch.py status
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/analyze.py
```

- 끝나면 `outputs/DONE_lambda`(실패가 있으면 `FAILED_lambda`)가 생긴다.
- 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_lambda_n20_20261215/`에 `per_seed_lambda.csv`와 `analysis_lambda.json`으로 쓴다.
- 예상 시간: K 묶음의 첫 18개는 실행 하나에 14.5–15.0시간 걸렸다(`run.log`의 처음과 마지막 기록 시각). 40개면 약 37시간으로 본다. K 묶음이 2026-12-15 18:30 UTC쯤 끝나면 λ 묶음은 12-17 07:30 UTC쯤 끝난다. 어림값이다.
- `outputs/MAX_TOTAL`에 정수를 쓰면 실행 중에 동시 실행 상한을 바꿀 수 있다.
- 중단되면 `run --batch lambda --resume`으로 잇는다. 끝난 실행은 그대로 두고, 남은 실행의 명령·코드 hash·설치 패키지가 첫 실행의 기록과 같은지 확인한 뒤에만 시작한다. 중간에 죽은 실행의 폴더는 먼저 `outputs/aborted_<날짜>/`로 옮긴다.

## 8. 실행 중 변경 기록

- **2026-12-15 05:45:12 UTC, 예약.** `queue_after_k.sh`를 시작했다(프로세스 2618733). 그 시점의 네 파일 SHA256은 `outputs/queue_metadata.json`에 있다. 그때 K 묶음은 18개 완료, 18개 실행 중, 4개 대기, 실패 0이었다. 이 줄은 그 뒤에 덧붙인 기록이다.
- **2026-12-15, 예약 직후.** 6절 "검정력"의 수치를 고쳤다. 쌍 차이의 표준편차를 약 0.063으로 적었는데, `per_seed_nscan.csv`로 다시 계산하니 0.065였다. 표준오차와 확률 어림도 그에 맞췄다(0.014 → 0.0145, 약 0.9 → 약 0.87, 약 0.4 → 약 0.34). arm, 값, 분석 규칙, 코드는 바꾸지 않았다. 사전 확인과 본 실행을 하나도 시작하기 전의 변경이다.
- **2026-12-15 11:53 UTC, 사전 확인 통과(덧붙인 기록).** `queue_after_k.sh`가 `launch.py verify`를 한 번 돌렸고 통과했다(`outputs/verify.log`, `outputs/verify_report.json`). seed 11, 30,000 step에서 support-positive 비율은 기본 설정 0.253, `lam05` 0.155, `lam2` 0.342였다. 세 실행 모두 설정이 의도한 값만 다르고, 처음 1만 step이 기존 실행과 같으며, 기록된 λ가 의도한 값이고, 가중이 λ를 따른다(503줄, 불일치 0). 기본 설정 실행은 n20 SABER seed 11과 603줄이 같고 두 변형은 다르다.
- **2026-12-15 18:08:02 UTC, 실행기 시작.** K 묶음의 `DONE_k`(18:06:29)를 확인한 뒤 예약 스크립트가 실행기를 시작했다(`outputs/launch_metadata_lambda.json`, 40개, 동시 실행 상한 18). 시작할 때 이 PC에 다른 학습은 없었고 vLLM 컨테이너는 꺼져 있었다.
- **2026-12-21, 분석 실행.** λ 40개가 2026-12-17 06:24 UTC에 끝났다(`outputs/DONE_lambda`, 실패 0, 중단·재시작 없음). 2026-12-21 04:48 UTC에 `analyze.py`를 한 번 실행했다. 그 전에 arm별 분석(`--arms`)은 하지 않았고 결과 폴더도 없었다. 이 폴더의 `PROTOCOL_ko.md`(이 기록을 덧붙이기 전), `analyze.py`, `launch.py`, `queue_after_k.sh`는 `outputs/launch_metadata_lambda.json`에 적힌 SHA256과 같고, 불러 쓰는 N_scan 묶음의 `analyze.py`도 그 묶음의 기록과 같다. 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_lambda_n20_20261215/`의 `analysis_lambda.json`과 `per_seed_lambda.csv`에 있다. 분석 뒤에 따로 확인한 것: 40개 실행의 `config.json`은 같은 seed의 n20 SABER 실행과 `lambda_support`, 실행 이름, 출력 위치만 다르고, 평가는 10k부터 1M까지 100개가 모두 있으며, 처음 1만 step의 episode return은 같은 seed의 n20 SABER 실행과 같다. 40개 로그에 오류나 강제 종료 흔적은 없다.
