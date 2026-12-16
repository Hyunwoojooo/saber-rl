# FPP TD3 SABER 설정 민감도, seed 11–30. 둘째 묶음: K (2026-12-14 고정)

- 상태: **실행 전에 고정.** 분석 규칙은 `analyze.py`에 코드로 고정했다. 실행기가 `outputs/launch_metadata_k.json`에 이 문서, `analyze.py`, `launch.py`의 SHA256을 적는다. 사용자가 K = 3, 7 실험을 사전 확인 통과를 조건으로 승인했다(2026-12-14).
- 첫 묶음(N_scan)은 [`../fpp_td3_setting_sensitivity_n20_20261210/`](../fpp_td3_setting_sensitivity_n20_20261210/PROTOCOL_ko.md)에 있고 2026-12-12에 끝났다. 그 폴더의 문서와 코드는 고치지 않는다. 이 묶음은 그 문서 9절의 계획 중 K만 고정한다. λ는 정하지 않았다.
- 전체 정리에서의 위치: [작업 정리 문서](../../experment_design/2026-11-25_post_review_work_inventory_ko.md) 9절, 14절의 "설정 민감도"

## 1. 왜 하나

K는 action 차원마다 나누는 구간 수다. action이 4차원이므로 joint bin은 K⁴개다(K = 3이면 81개, 5이면 625개, 7이면 2,401개). policy action이 속한 bin에 같은 context의 기록이 있어야 support-positive가 되므로, K는 "같은 action"의 기준을 정한다.

K에 대한 자료는 제출한 보충 자료의 표 하나다(`paper/supplementary_artifacts/action_bin_sensitivity/`).

| K | AUC (seed 1–5 평균) | support-positive 비율 |
|---|---|---|
| 3 | 0.353 | 0.396 |
| 5 (기본) | 0.442 | 0.219 |
| 7 | 0.361 | 0.148 |

- FPP TD3, seed 1–5(n = 5), 리뷰 이전 실행이다. 같은 seed의 HER는 0.372다(`paper/supplementary_artifacts/primary_seed_results/per_seed_metrics.csv`).
- K = 5와의 차이는 K = 3이 0.089, K = 7이 0.081이고 다섯 쌍 모두 K = 5가 높았다.
- 평균만 보면 K = 3과 7은 HER보다 낮다. seed가 다섯 개이고, 리뷰 이전의 개발과 제출에 쓰던 seed다.

이 실험은 새 seed 20개에서 K를 바꿨을 때 두 가지를 본다.

1. HER보다 높은 이득이 그 값에서도 남는가.
2. 기본 설정(K = 5)과 성능이 달라지는가.

조건은 FPP TD3다. 새 seed 20쌍에서 SABER > HER가 확인된 조건이 이것 하나이기 때문이다(seed 11–30, AUC +0.045 [+0.018, +0.073]).

## 2. arm

| arm | `--action_bins_per_dim` | joint bin 수 |
|---|---|---|
| `k3` | 3 | 81 |
| `k7` | 7 | 2,401 |

- **기준.** HER와 기본 설정 SABER(K = 5)는 `../fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20`의 같은 seed 실행이다. 이미 끝나 있고 결과를 알고 있다(HER 0.371, SABER 0.416). 다시 돌리지 않는다(6절).
- **코드.** 고정된 package `experiment_FPP/td3_saber_critic_only_v4_ls512`를 그대로 쓴다. 소스는 고치지 않는다.
- **명령.** n20 SABER의 명령(`../fpp_td3_primary_checkpoint_rerun_20261110/launch.py`의 `build_command`)에서 실행 이름과 출력 위치를 바꾸고 `--action_bins_per_dim <값>`을 덧붙인다. n20 명령에는 이 옵션이 없고 기본값 5가 쓰였다. 실행 폴더는 `outputs/runs/<arm>/fetch_pick_and_place_td3_saber_<arm>_s<seed>_1000000`이다.
- **바꾸지 않는 것.** 조회 수(N_scan 512), 조회 순서(`deterministic_tail_v1`), 최소 개수(N_local_min 4, M_Q_min 4, M_B 16), 가중 강도(λ = 1), context 구간, 가중 대상(critic만), minibatch 평균 1 정규화, TD3·HER 설정 전부.
- **값.** 3과 7은 제출 자료의 K 실험과 같은 값이다.

## 3. 고정 조건

| 항목 | 값 |
|---|---|
| seed | 11–30. env·torch·numpy·action noise seed는 seed 값, eval seed는 10000 + seed, weight seed는 20000 + seed. n20 HER·SABER와 같다 |
| 길이 | 1M step. 평가는 1만 step마다 20 episode |
| device | cuda, 실행당 thread 1개 |
| 동시 실행 | 이 PC 전체 학습 프로세스 18개 이하. 여유 메모리가 12 GB 아래면 새 실행을 시작하지 않는다 |
| 순서 | `k3`, `k7`. arm 안에서는 seed 순 |
| 저장본 | n20 SABER와 같이 50k마다 저장한다. 실행 하나에 약 2.8 GB, 40개에 약 110 GB다 |
| 출력 | `outputs/runs/<arm>/` |
| 실패 처리 | 실패가 나면 새 실행을 시작하지 않는다. 재시도나 seed 교체는 하지 않는다 |

새 실행은 40개다(2 arm × 20 seed).

## 4. 실행 전 확인

### 4.1 학습 없이 확인한 것 (2026-12-14)

- **설정 정규화.** `LiteConfig.normalize()`에 K = 3과 7을 넣어 실행했다. 넣은 값 그대로 남았고, 나머지 설정은 기본 설정과 같았다. `normalize()`가 K에 하는 일은 2 미만을 2로 올리는 것뿐이다.
- **명령.** 새 실행기가 만든 `k3`, `k7` seed 11의 명령은 n20 SABER seed 11의 명령과 `--run_name`, `--output_root`의 값이 다르고 `--action_bins_per_dim`이 덧붙은 것만 다르다.
- **bin 함수.** package의 `action_bin_batch`에 [−1, 1]⁴의 무작위 action 40만 개를 넣었다. 서로 다른 bin의 수가 K = 3, 5, 7에서 81, 625, 2,401개로 K⁴과 같았다.
- **분석 코드.** `analyze.py`에 이미 끝난 실행을 변형 자리에 넣어 돌렸다(결과는 저장소 밖 임시 폴더에만 썼다). `ls128`을 `k3` 자리에, `ls1024`를 `k7` 자리에 넣으면 N_scan 분석(`analysis_nscan.json`)과 평균, 구간, 부호 수, p값, 읽기가 모두 같다. 실제 arm으로 실행하면 "실행이 끝나지 않았다"며 거부한다.
- **같은 seed의 실행은 같은 값을 낸다.** N_scan 묶음의 사전 확인에서 돌린 기본 설정 실행(seed 11, 30,000 step, 2026-12-10)을 n20 SABER seed 11(2026-11)의 같은 구간과 비교했다. 기록 603줄에서 일곱 항목(학습 에피소드의 return과 성공 여부, policy action의 Q 평균, support-positive 비율, 조회한 후보 수, 평가 성공률, 평가 return)이 글자 그대로 같다. 이 PC에서 같은 device로 같은 seed·같은 설정을 다시 돌리면 같은 실행이 나온다는 뜻이다(30,000 step까지 확인).

### 4.2 짧은 실행으로 확인하는 것 (`launch.py verify`)

기본 설정과 두 arm을 seed 11, 30,000 step, cuda로 돌린다(`outputs/precheck/`, 분석에 쓰지 않는다).

1. **설정 대조.** 각 실행의 `config.json`이 n20 SABER seed 11의 것과 `action_bins_per_dim`(변형만), 실행 이름, 출력 위치, step 수, 감사 간격에서만 다르다.
2. **seed 흐름.** 무작위 행동 구간(처음 1만 step)의 학습 에피소드 결과가 n20 SABER seed 11과 같다.
3. **값이 실제로 다른 판정을 만드는가.** bin이 거칠수록 채워진 bin에 들어가기 쉬우므로 `lite/psi_A_policy_rate`의 평균이 K = 3 > 5 > 7 순서여야 한다. 조회한 후보 수는 세 실행 모두 512를 넘지 않아야 한다.
4. **조기 종료 조회의 판정.** 이 확인에서만 `--support_diagnostic_audit_interval 1`을 켠다. 조기 종료 없이 같은 후보를 끝까지 본 판정과 비교해 `runtime/audit_psi_A_policy_mismatch_rate`가 0이어야 하고, 감사가 실제로 수행돼야 한다. `runtime/numba_support_scan_fallback_rate`도 0이어야 한다. 본 실행은 n20과 같이 감사를 끈다.
5. **환경이 그대로인가.** 기본 설정 실행의 기록값(4.1의 마지막 확인과 같은 일곱 항목)이 n20 SABER seed 11의 같은 구간과 글자 그대로 같아야 한다. 두 arm은 같지 않아야 한다.

다섯 항목이 모두 통과해야 `launch.py run`이 시작된다(`outputs/verify_report.json`의 `ok`).

**결과 (2026-12-14 05:50 UTC, 통과, `outputs/verify_report.json`).** 한 번 돌렸고 다시 돌리지 않았다.

| 항목 | 기본 설정 (K = 5) | `k3` | `k7` |
|---|---|---|---|
| 1. 설정 대조 | 통과 | 통과 | 통과 |
| 2. seed 흐름 (에피소드 200개) | 같다 | 같다 | 같다 |
| 3. support-positive 비율 평균 | 0.253 | 0.418 | 0.085 |
| 3. 조회한 후보 수 평균 (최대 / 상한) | 343.8 (439.1 / 512) | 299.0 (424.1 / 512) | 392.4 (463.7 / 512) |
| 4. 감사가 수행된 기록 수 | 503 | 503 | 503 |
| 4. 판정 불일치, Numba fallback | 0, 0 | 0, 0 | 0, 0 |
| 5. n20 SABER seed 11과 기록값이 같은가 (603줄) | 같다 | 다르다 | 다르다 |

- seed 11 하나의 30,000 step 실행에서 나온 확인용 값이다. 분석에 쓰지 않는다.
- 조회한 후보 수가 K에 따라 다른 것은 조기 종료 때문이다. bin이 거칠수록 판정이 일찍 끝난다. 상한은 세 실행 모두 512다.

## 5. 분석 규칙 (`analyze.py`)

N_scan 묶음과 같은 규칙이고 같은 함수를 쓴다. 읽기와 판정 함수, 보정 구간, 진단값 계산은 N_scan 묶음의 `analyze.py`에서 불러온다.

- 단위: seed. AUC와 통계는 n20 분석과 같은 코드(`analyze_n20.py`)를 쓴다. AUC는 `eval/success_mean`을 [10k, 1M]에서 사다리꼴 적분하고, 짝 bootstrap 95% 구간은 100,000회(난수 seed 20261113), sign-flip p는 정확 계산이다.
- 변형 V마다 대비 두 개를 본다.

| 대비 | 뜻 |
|---|---|
| C1: V − HER | 이 값에서도 이득이 남는가 |
| C2: V − SABER(K = 5) | 기본 설정과 다른가 |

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

**K에 대한 서술**

- 두 변형이 모두 "이득 유지"이면 "K = 3–7 범위에서 이득이 유지된다"고 쓴다.
- 어느 변형이 "이 값에서는 이득이 없다"이거나 C2가 "기본 설정보다 낮다"이면 그 값에서 민감하다고 쓴다.
- 그 밖에는 변형별 결과를 그대로 적는다. "강건하다", "민감하지 않다"고 쓰지 않는다.
- 변형이 기본 설정보다 높게 나와도 기본 설정을 바꾸지 않는다. 기존 결과도 그대로 둔다.

**그 밖의 규칙**

- 판정은 95% 구간으로 한다. K의 변형이 두 개이므로 같은 bootstrap에서 97.5% 구간(0.05 / 2)도 함께 적는다. 이 보정 구간으로는 판정을 바꾸지 않고, 판정이 보정 구간에서도 유지되는지를 같이 보고한다. 보정의 단위는 설정 하나(K)의 변형들이다. N_scan의 세 변형과 묶어서 보정하지 않는다.
- 보조(판정 없음): final-quarter AUC([750k, 1M]), 최종 성공률.
- 진단(판정 없음, arm별 seed 평균): support-positive 비율(`lite/psi_A_policy_rate`), 조회한 후보 수(`lite/mean_num_scanned_candidates`), 조회가 잘린 비율(`lite/local_scan_truncated_rate`), 초반 Q(`critic/q_policy_mean`의 100k–400k 평균).
- **실행 시간.** 판정하지 않는다. arm별 update당 조회 시간(`time/local_context_lookup`)과 실행 시간을 기술 통계로 적는다. 기본 설정 실행은 다른 시기에 다른 동시 실행 수로 돌았으므로 그 차이를 함께 적는다.
- arm의 20개 실행이 모두 끝난 뒤에만 그 arm을 분석한다. arm별 분석(`--arms`)은 허용하되, K에 대한 서술은 두 arm이 모두 끝난 뒤에만 한다.
- seed 1–5의 K 결과(1절)와 이 실험의 결과를 합치지 않는다. 함께 적을 때는 seed 범위와 n을 각각 적는다.

## 6. 미리 적어 두는 점

- **알고 정한 것.** 이 실험은 다음을 안 뒤에 정했다. (1) HER와 SABER의 seed 11–30 결과. (2) seed 1–5의 K 결과(1절의 표). K = 3과 7이 불리하게 나온 표다. (3) N_scan 묶음의 결과: 128, 256, 1024의 V − HER가 +0.019 [−0.007, +0.045], +0.022 [−0.009, +0.054], +0.014 [−0.007, +0.035]로 모두 판단 보류이고, 1024는 기본 설정보다 낮다(−0.031 [−0.061, −0.001]). FPP TD3 seed 11–30에서 K를 바꾼 학습 결과는 본 적이 없다.
- **K는 두 가지를 함께 바꾼다.** K가 작을수록 positive 판정이 늘고, "같은 action"으로 치는 범위가 넓어진다. 이 실험으로 둘을 가를 수 없다.
- **검정력.** n20에서 SABER − HER 쌍 차이의 표준편차는 약 0.063이고 20쌍의 표준오차는 약 0.014다. 변형의 실제 이득이 기본 설정과 같다면(+0.045) C1이 0을 벗어날 확률은 약 0.9이고, 절반이라면(+0.0225) 약 0.4다. 정규 근사로 어림한 값이다. 따라서 "판단 보류"가 나올 수 있고, 그것은 강건하다는 근거가 아니다.
- **기준 실행을 다시 돌리지 않는 이유.** 초안에는 기본 설정(K = 5)을 seed 11–30에서 다시 돌리는 arm이 있었다. N_scan의 세 변형이 모두 기본 설정보다 낮게 나와서, 기존 기본 설정 실행이 우연히 높게 나온 것인지 보려는 것이었다. 4.1의 마지막 확인에서 같은 seed·같은 설정의 실행이 기존 실행과 같은 값을 내는 것을 보았으므로, 다시 돌려도 같은 숫자가 나올 뿐이다. 그래서 뺐다. 그 질문에 답하려면 HER와 SABER를 새 seed에서 돌려야 하고, 그것은 이 실험의 범위가 아니다.
- **기본값은 리뷰 이전에 정했다.** K = 5는 seed 11–30을 돌리기 전에 정한 값이고, seed 11–30은 그 선택에 쓰이지 않았다.
- 이 조건 하나의 결과다. 다른 과제나 backbone에서의 민감도는 알 수 없다.

## 7. 실행

저장소 root에서 실행한다.

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_k_n20_20261214/launch.py verify
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_k_n20_20261214/launch.py run --batch k --max-total 18
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_k_n20_20261214/launch.py status
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_k_n20_20261214/analyze.py
```

- 끝나면 `outputs/DONE_k`(실패가 있으면 `FAILED_k`)가 생긴다.
- 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_k_n20_20261214/`에 `per_seed_k.csv`와 `analysis_k.json`으로 쓴다.
- 예상 시간: N_scan 묶음은 60개가 18개 동시 실행으로 51.8시간 걸렸다(실행 하나에 12–15시간). 40개면 1.5–2일로 본다.
- 시작 전에 `docker ps`와 여유 메모리를 확인한다. vLLM 컨테이너가 켜져 있으면 동시 실행 수를 줄인다. `outputs/MAX_TOTAL`에 정수를 쓰면 실행 중에 상한을 바꿀 수 있다.
- 중단되면 `run --batch k --resume`으로 잇는다. 끝난 실행은 그대로 두고, 남은 실행의 명령·코드 hash·설치 패키지가 첫 실행의 기록과 같은지 확인한 뒤에만 시작한다. 중간에 죽은 실행의 폴더는 먼저 `outputs/aborted_<날짜>/`로 옮긴다.

## 8. 실행 중 변경 기록

- **2026-12-14, 실행 전.** 초안의 arm은 `k3`, `k7`과 기본 설정 재실행이었다. 재실행 arm을 뺐다(6절). 본 실행을 하나도 시작하기 전의 변경이다.
- **2026-12-14 05:50:29 UTC.** K 실행기를 시작했다(`outputs/launch_metadata_k.json`, 40개, 동시 실행 상한 18). 그 시점의 `PROTOCOL_ko.md`, `analyze.py`, `launch.py`의 SHA256이 거기에 적혀 있다. 이 줄은 그 뒤에 덧붙인 기록이다. 시작할 때 이 PC에 다른 학습은 없었고 vLLM 컨테이너는 꺼져 있었다. 첫 실행(`k3` seed 11)의 `config.json`은 n20 SABER seed 11의 것과 `action_bins_per_dim`, 실행 이름, 출력 위치만 다르다.
- **2026-12-15, 분석 실행.** K 40개가 18:06 UTC에 끝났다(`outputs/DONE_k`, 실패 0, 중단·재시작 없음). 18:07 UTC에 `analyze.py`를 한 번 실행했다. 그 전에 arm별 분석(`--arms`)은 하지 않았고, 결과 폴더도 없었다. 이 폴더의 `analyze.py`는 `outputs/launch_metadata_k.json`에 적힌 SHA256과 같고, 불러 쓰는 N_scan 묶음의 `analyze.py`는 그 묶음의 `launch_metadata_nscan.json`에 적힌 SHA256과 같다. 규칙과 코드는 시작할 때의 것 그대로다. 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_k_n20_20261214/`의 `analysis_k.json`과 `per_seed_k.csv`에 있다. 분석 뒤에 따로 확인한 것: 40개 실행의 `config.json`은 같은 seed의 n20 SABER 실행과 `action_bins_per_dim`, 실행 이름, 출력 위치만 다르고, 평가는 10k부터 1M까지 100개가 모두 있으며, 처음 1만 step의 episode return은 같은 seed의 n20 SABER 실행과 같다.
