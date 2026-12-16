# FPP TD3 SABER 설정 민감도, seed 11–30. 첫 묶음: N_scan (2026-12-10 고정)

- 상태: **실행 전에 고정.** 분석 규칙은 `analyze.py`에 코드로 고정했다. 실행기가 `outputs/launch_metadata_nscan.json`에 이 문서, `analyze.py`, `launch.py`의 SHA256을 적는다. 사용자가 값(128, 256, 1024)을 정했고, 사전 확인 통과를 조건으로 실행을 승인했다(2026-12-10).
- 전체 정리에서의 위치: [작업 정리 문서](../../experment_design/2026-11-25_post_review_work_inventory_ko.md) 9절, 14절의 "설정 민감도"
- 10월의 설계 [`02_support_hyperparameter_sensitivity.md`](../../experment_design/02_support_hyperparameter_sensitivity.md)를 대신한다. 그 설계는 DrawerOpen DDPG seed 1–5가 대상이었는데, 그 조건은 새 seed에서 SABER − HER가 확인되지 않았다.
- 이 문서는 첫 묶음인 N_scan만 고정한다. λ와 K는 다음 묶음이다(9절). 시작하기 전에 이 문서에 절을 추가해 고정한다.

## 1. 왜 하나

AAAI 리뷰가 SABER 고유 설정의 민감도를 물었다. mK8N은 N_local·N_scan·threshold 민감도와 Tail-512의 근거를, wpgC는 binary gate와 2:1 비율의 근거를 물었다.

지금 있는 자료는 셋이고, 어느 것도 N_scan에 대한 답이 되지 못한다.

| 자료 | 조건 | 결과 | 한계 |
|---|---|---|---|
| K = 3 / 5 / 7 | FPP TD3, seed 1–5, 리뷰 이전 | AUC 0.353 / 0.442 / 0.361. 같은 seed의 HER는 0.372 | seed 5개. 평균만 보면 K = 3, 7에서는 이득이 없다 |
| λ = 0.5 / 1 / 2 | DrawerOpen DDPG, seed 1–3, pilot | AUC 0.478 / 0.745 / 0.538 | λ = 0.5와 2는 각각 3개 중 1개가 평가 성공 0인 실행이다. 구간을 내지 않았다 |
| Tail-512 대 Random-512 | DrawerOpen DDPG, 10쌍 | Tail − Random +0.222 [−0.081, +0.518] | 판단 보류. N_scan을 바꾼 실험이 아니다 |

N_scan부터 하는 이유는 이 설정이 판정을 가장 크게 좌우하기 때문이다. n20 SABER 실행의 로그에서 coarse 후보는 평균 5,500–10,000개인데 조회는 512개에서 멈춘다. 조회의 89–96%가 잘린다(학습 구간별 20개 seed 평균).

이 실험은 N_scan을 바꿨을 때 두 가지를 본다.

1. HER보다 높은 이득이 그 값에서도 남는가.
2. 기본 설정(512)과 성능이 달라지는가.

조건은 FPP TD3다. 새 seed 20쌍에서 SABER > HER가 확인된 조건이 이것 하나이기 때문이다(seed 11–30, AUC +0.045 [+0.018, +0.073]). 이득이 확인되지 않은 조건에서는 설정을 바꿔 차이가 없어도 읽을 수 없다.

## 2. arm

| arm | `--local_search_max` | 기본값 대비 |
|---|---|---|
| `ls128` | 128 | 1/4 |
| `ls256` | 256 | 1/2 |
| `ls1024` | 1024 | 2배 |

기본값 512와 합쳐 2배 간격의 네 점이 된다.

- **기준.** HER와 기본 설정 SABER는 `../fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20`의 같은 seed 실행이다. 이미 끝나 있고 결과를 알고 있다(HER 0.371, SABER 0.416). 다시 돌리지 않는다.
- **코드.** 고정된 package `experiment_FPP/td3_saber_critic_only_v4_ls512`를 그대로 쓴다. 소스는 고치지 않는다.
- **명령.** n20 SABER의 명령(`../fpp_td3_primary_checkpoint_rerun_20261110/launch.py`의 `build_command`)에서 `--local_search_max`의 값, 실행 이름, 출력 위치만 바꾼다. 실행 폴더는 `outputs/runs/<arm>/fetch_pick_and_place_td3_saber_<arm>_s<seed>_1000000`이다.
- **바꾸지 않는 것.** 조회 순서(`deterministic_tail_v1`), 최소 개수(N_local_min 4, M_Q_min 4, M_B 16), action bin(K = 5), 가중 강도(λ = 1), context 구간, 가중 대상(critic만), minibatch 평균 1 정규화, TD3·HER 설정 전부.
- **2048을 넣지 않은 이유(2026-12-10, 사용자 결정).** 2048도 전체 조회가 아니어서 "전부 조회하면 어떻게 되는가"에는 답하지 못하고, 실행 시간은 가장 길다. 1024에서 기본 설정과 차이가 나면 그때 절을 추가해 더 큰 값을 정한다.

## 3. 고정 조건

| 항목 | 값 |
|---|---|
| seed | 11–30. env·torch·numpy·action noise seed는 seed 값, eval seed는 10000 + seed, weight seed는 20000 + seed. n20 HER·SABER와 같다 |
| 길이 | 1M step. 평가는 1만 step마다 20 episode |
| device | cuda, 실행당 thread 1개 |
| 동시 실행 | 이 PC 전체 학습 프로세스 18개 이하. 여유 메모리가 12 GB 아래면 새 실행을 시작하지 않는다 |
| 순서 | 오래 걸리는 arm부터(`ls1024`, `ls256`, `ls128`). arm 안에서는 seed 순 |
| 저장본 | n20 SABER와 같이 50k마다 저장한다. 실행 하나에 약 2.8 GB, 60개에 약 170 GB다 |
| 출력 | `outputs/runs/<arm>/` |
| 실패 처리 | 실패가 나면 새 실행을 시작하지 않는다. 재시도나 seed 교체는 하지 않는다 |

새 실행은 60개다(3 arm × 20 seed).

## 4. 실행 전 확인

### 4.1 학습 없이 확인한 것 (2026-12-10)

- **설정 정규화.** `LiteConfig.normalize()`는 FPP에서 `local_search_max = 8192`를 1024로, `N_local_min = 8`을 4로, `M_Q_min = 8`을 4로 바꾼다. 128, 256, 1024를 넣어 `normalize()`를 실행했고 모두 넣은 값 그대로 남았다. 나머지 설정은 기본값과 같았다.
- **명령.** 새 실행기가 만든 `ls1024` seed 11의 명령은 n20 SABER seed 11의 명령과 `--run_name`, `--output_root`, `--local_search_max` 세 값만 다르다.
- **분석 코드.** `analyze.py`에 이미 끝난 실행을 변형 자리에 넣어 돌렸다(결과는 저장소 밖 임시 폴더에만 썼다). count-matched 실행을 넣으면 기존 분석과 같은 값이 나온다(count-matched − HER −0.006 [−0.034, +0.023], SABER − count-matched의 부호를 뒤집은 −0.051 [−0.086, −0.015]). HER와 SABER의 초반 Q도 target 검정의 값과 같다(−9.38, −8.78).

### 4.2 짧은 실행으로 확인하는 것 (`launch.py verify`)

기본 설정과 세 arm을 seed 11, 30,000 step, cuda로 돌린다(`outputs/precheck/`, 분석에 쓰지 않는다). 12,000 step에서는 coarse 후보가 평균 580개쯤이라 512와 1024의 차이가 거의 드러나지 않아서 30,000 step으로 정했다.

1. **설정 대조.** 각 실행의 `config.json`이 n20 SABER seed 11의 것과 `local_search_max`(변형만), 실행 이름, 출력 위치, step 수, 감사 간격에서만 다르다.
2. **seed 흐름.** 무작위 행동 구간(처음 1만 step)의 학습 에피소드 결과가 n20 SABER seed 11과 같다.
3. **값이 실제로 다른 조회를 만드는가.** `lite/mean_num_scanned_candidates`가 N_scan을 넘지 않고, 그 평균이 128 < 256 < 512 < 1024 순서로 커진다.
4. **조기 종료 조회의 판정.** 이 확인에서만 `--support_diagnostic_audit_interval 1`을 켠다. 조기 종료 없이 같은 후보를 끝까지 본 판정과 비교해 `runtime/audit_psi_A_policy_mismatch_rate`가 0이어야 하고, 감사가 실제로 수행돼야 한다. `runtime/numba_support_scan_fallback_rate`도 0이어야 한다. 본 실행은 n20과 같이 감사를 끈다.

네 항목이 모두 통과해야 `launch.py run`이 시작된다(`outputs/verify_report.json`의 `ok`).

**결과 (2026-12-10 07:10 UTC, 통과, `outputs/verify_report.json`).**

| 항목 | 기본 설정 | `ls128` | `ls256` | `ls1024` |
|---|---|---|---|---|
| 1. 설정 대조 | 통과 | 통과 | 통과 | 통과 |
| 2. seed 흐름 (에피소드 200개) | 같다 | 같다 | 같다 | 같다 |
| 3. 조회한 후보 수 평균 (최대 / 상한) | 343.8 (439.1 / 512) | 113.0 (122.1 / 128) | 214.6 (239.2 / 256) | 516.4 (790.7 / 1024) |
| 4. 감사가 수행된 기록 수 | 503 | 502 | 503 | 503 |
| 4. 판정 불일치, Numba fallback | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

- seed 11 하나의 30,000 step 실행에서 나온 확인용 값이다. 분석에 쓰지 않는다.
- 30,000 step 시점의 coarse 후보는 평균 1,000–1,300개다. 본 실행에서는 후보가 더 많아지므로 arm 사이의 조회 수 차이가 더 벌어진다.
- **첫 시도(07:01 UTC)는 4번 항목을 판정하지 못했다.** 감사 간격을 100으로 돌렸는데, 로그는 기록 시점의 update 하나만 남기고 그 update들에는 감사가 한 번도 걸리지 않았다(감사가 수행된 기록 0개). 불일치 0이 비교 0건에서 나온 값이라 통과로 치지 않았다. 감사 간격을 1로 바꿔 다시 돌렸다. 1–3번 항목의 값은 두 시도에서 같았다. 첫 시도의 기록은 `outputs/verify_report_attempt1_audit100.json`에 있다. 본 실행의 명령은 바뀌지 않았다.

## 5. 분석 규칙 (`analyze.py`)

- 단위: seed. AUC와 통계는 n20 분석과 같은 코드(`analyze_n20.py`)를 쓴다. AUC는 `eval/success_mean`을 [10k, 1M]에서 사다리꼴 적분하고, 짝 bootstrap 95% 구간은 100,000회(난수 seed 20261113), sign-flip p는 정확 계산이다.
- 변형 V마다 대비 두 개를 본다.

| 대비 | 뜻 |
|---|---|
| C1: V − HER | 이 값에서도 이득이 남는가 |
| C2: V − SABER(기본 설정) | 기본 설정과 다른가 |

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

**N_scan에 대한 서술**

- 세 변형이 모두 "이득 유지"이면 "128–1024 범위에서 이득이 유지된다"고 쓴다.
- 어느 변형이 "이 값에서는 이득이 없다"이거나 C2가 "기본 설정보다 낮다"이면 그 값에서 민감하다고 쓴다.
- 그 밖에는 변형별 결과를 그대로 적는다. "강건하다", "민감하지 않다"고 쓰지 않는다.
- 변형이 기본 설정보다 높게 나와도 기본 설정을 바꾸지 않는다. 기존 결과도 그대로 둔다.

**그 밖의 규칙**

- 판정은 95% 구간으로 한다. N_scan의 변형이 세 개이므로 같은 bootstrap에서 98.33% 구간(0.05 / 3)도 함께 적는다. 이 보정 구간으로는 판정을 바꾸지 않고, 판정이 보정 구간에서도 유지되는지를 같이 보고한다. 보정의 단위는 설정 하나(N_scan)의 변형들이다.
- 보조(판정 없음): final-quarter AUC([750k, 1M]), 최종 성공률.
- 진단(판정 없음, arm별 seed 평균): support-positive 비율(`lite/psi_A_policy_rate`), 조회한 후보 수(`lite/mean_num_scanned_candidates`), 조회가 잘린 비율(`lite/local_scan_truncated_rate`), 초반 Q(`critic/q_policy_mean`의 100k–400k 평균, 누적 효과 분석의 L2와 같은 지표).
- **실행 시간.** 판정하지 않는다. arm별 update당 조회 시간(`time/local_context_lookup`)과 실행 시간을 기술 통계로 적는다. 기본 설정 실행은 다른 시기에 다른 동시 실행 수로 돌았으므로 그 차이를 함께 적는다.
- arm의 20개 실행이 모두 끝난 뒤에만 그 arm을 분석한다. arm별 분석(`--arms`)은 허용하되, N_scan에 대한 서술은 세 arm이 모두 끝난 뒤에만 한다.

## 6. 미리 적어 두는 점

- 이 실험은 HER와 SABER의 seed 11–30 결과를 안 뒤에 정했다. 그 결과는 바뀌지 않는다.
- **값을 고른 근거.** 128, 256, 1024는 기본값의 1/4, 1/2, 2배다. FPP TD3에서 N_scan을 바꾼 학습 결과는 본 적이 없다. 512에서 조회의 대부분이 잘린다는 로그 통계(1절)는 알고 정했다.
- **1024도 전체 조회가 아니다.** coarse 후보가 평균 5,500–10,000개이므로 1024에서도 대부분의 조회가 잘릴 것이다. 위쪽으로는 2배만 넓혔으므로, 1024에서 차이가 없더라도 "더 많이 조회해도 달라지지 않는다"고 쓰지 않는다.
- **검정력.** n20에서 SABER − HER 쌍 차이의 표준편차는 약 0.063이고 20쌍의 표준오차는 약 0.014다. 변형의 실제 이득이 기본 설정과 같다면(+0.045) C1이 0을 벗어날 확률은 약 0.9이고, 절반이라면(+0.0225) 약 0.4다. 정규 근사로 어림한 값이다. 따라서 "판단 보류"가 나올 수 있고, 그것은 강건하다는 근거가 아니다.
- **N_scan은 두 가지를 함께 바꾼다.** 조회 순서가 tail이므로 N_scan이 작을수록 positive 판정이 줄고, 판정의 근거가 색인 끝쪽의 기록으로 좁아진다. 이 실험으로 둘을 가를 수 없다.
- Tail-512는 정확한 "최근 512개"가 아니다. 조회 순서는 바꾸지 않으므로 "왜 Tail인가"는 이 실험으로 답하지 못한다.
- 이 조건 하나의 결과다. 다른 과제나 backbone에서의 민감도는 알 수 없다.

## 7. 실행

저장소 root에서 실행한다.

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_n20_20261210/launch.py verify
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_n20_20261210/launch.py run --batch nscan --max-total 18
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_n20_20261210/launch.py status
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_setting_sensitivity_n20_20261210/analyze.py --axis nscan
```

- 끝나면 `outputs/DONE_nscan`(실패가 있으면 `FAILED_nscan`)이 생긴다.
- 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_n20_20261210/`에 `per_seed_nscan.csv`와 `analysis_nscan.json`으로 쓴다.
- 예상 시간: 18개를 동시에 돌릴 때 기본 설정 SABER 실행 하나가 약 15시간이었다(target 검정의 SABER 40개, 중앙값 14.9시간). 60개면 2.5–3일로 본다. `ls1024`는 조회가 늘어 더 걸리고 `ls128`·`ls256`은 덜 걸릴 것이다.
- 시작 전에 `docker ps`와 여유 메모리를 확인한다. vLLM 컨테이너가 켜져 있으면 동시 실행 수를 줄인다. `outputs/MAX_TOTAL`에 정수를 쓰면 실행 중에 상한을 바꿀 수 있다.
- 중단되면 `run --batch nscan --resume`으로 잇는다. 끝난 실행은 그대로 두고, 남은 실행의 명령·코드 hash·설치 패키지가 첫 실행의 기록과 같은지 확인한 뒤에만 시작한다. 중간에 죽은 실행의 폴더는 먼저 `outputs/aborted_<날짜>/`로 옮긴다.

## 8. 함께 하면 좋은 진단 (학습 없음, 아직 정하지 않음)

n20 SABER의 저장본에는 replay가 들어 있다. 같은 query에 N_scan을 128부터 전체 조회까지 바꿔 가며 positive 비율과 512 판정과의 일치율을 계산할 수 있다. DrawerOpen DDPG에는 이 진단이 있고(전체 조회 기준 positive 90%, Tail-512 54%), FPP TD3에는 없다. 이 실험이 답하지 못하는 "512가 무엇을 놓치는가"를 메운다. 하기로 하면 계산 전에 별도 문서로 규칙을 고정한다.

## 9. 다음 묶음 (아직 고정하지 않음)

| 설정 | 계획한 값 | 기본값 | 비고 |
|---|---|---|---|
| λ (`--lambda_support`) | 0.5, 2 | 1 | 가중 비율 1.5:1, 3:1. HER를 λ = 0으로 놓고 초반 Q와 AUC가 λ를 따라 움직이는지도 본다 |
| K (`--action_bins_per_dim`) | 3, 7 | 5 | 제출 자료의 K 실험과 같은 값. bin 수는 K⁴ |

- 두 설정의 여섯 값(0.5, 2, 3, 7과 기본값)도 `normalize()`를 거쳐 그대로 남는 것을 확인했다(2026-12-10).
- 제출 자료의 K = 3 seed 1 실행의 `config.json`은 n20 SABER seed 11의 것과 `action_bins_per_dim`, seed, 실행 이름, 출력 위치, thread 표시만 다르다.
- N_local은 계획에 없다. FPP TD3에서는 context 최소 개수 조건의 통과율이 약 0.95이고(context-count-only 실행 20개의 `query/context_count_eligible_rate` 평균 0.952), 조회 안에서 같은 context인 기록의 수는 중앙값이 25–31개다. 4를 8로 올려도 판정이 거의 바뀌지 않는다.

## 10. 실행 중 변경 기록

- **2026-12-10, 실행 전.** 초안의 arm은 128과 2048이었다. 사용자가 128, 256, 1024로 정했다(2절). 사전 확인의 감사 간격을 100에서 1로 바꿨다(4.2절). 둘 다 본 실행을 하나도 시작하기 전의 변경이다.
- **2026-12-10 07:10:58 UTC.** N_scan 실행기를 시작했다(`outputs/launch_metadata_nscan.json`, 60개, 동시 실행 상한 18). 그 시점의 `PROTOCOL_ko.md`, `analyze.py`, `launch.py`의 SHA256이 거기에 적혀 있다. 이 줄은 그 뒤에 덧붙인 기록이다. 시작할 때 이 PC에 다른 학습은 없었고 vLLM 컨테이너는 꺼져 있었다. 첫 실행(`ls1024` seed 11)의 `config.json`은 n20 SABER seed 11의 것과 `local_search_max`, 실행 이름, 출력 위치만 다르다.
- **2026-12-12, 분석 실행.** N_scan 60개가 10:58 UTC에 끝났다(`outputs/DONE_nscan`, 실패 0, 중단·재시작 없음). 11:01 UTC에 `analyze.py --axis nscan`을 한 번 실행했다. 그 전에 arm별 분석(`--arms`)은 하지 않았고, 끝나기 전에 본 것은 진행 step과 조회 시간뿐이다. 규칙과 코드는 시작할 때의 것 그대로다. 결과는 `ICML2027/paper_artifacts/fpp_td3_setting_sensitivity_n20_20261210/`의 `analysis_nscan.json`과 `per_seed_nscan.csv`에 있다.
