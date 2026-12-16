# FPP TD3 기존 방법 비교, seed 11–30 (2026-12-07 고정)

- 상태: **실행 전에 고정.** 분석 규칙은 `analyze.py`에 코드로 고정했다. `launch_metadata_*.json`에 이 문서와 `analyze.py`의 SHA256을 적는다.
- 전체 정리에서의 위치: [작업 정리 문서](../../experment_design/2026-11-25_post_review_work_inventory_ko.md) 2.1절, 14절의 "기존 재가중·우선순위 방법과 무엇이 다르고 더 나은가"

## 1. 왜 하나

SABER > HER가 확립된 조건은 FPP TD3 하나다(seed 11–30, AUC +0.045 [+0.018, +0.073]). 그런데 이 조건에는 리뷰 이후에 돌린 기존 방법 비교가 없다. PER, HGR, PAL 비교는 Drawer 과제에만 있고 FPP에는 제출 당시의 seed 1–5뿐이다.

이 실험은 같은 seed 11–30에서 기존 방법을 돌려 두 가지를 본다.

1. 기존 방법이 HER보다 나은가.
2. SABER가 기존 방법보다 나은가.

## 2. arm

각 arm은 저장소에 고정돼 있는 package를 그대로 쓴다. package의 `run.py`가 만드는 명령에서 출력 위치만 바꾼다.

| arm | package | 방법 |
|---|---|---|
| PER | `experiment_FPP/td3_her_per_full_ls512` | 우선순위 sampling. slot 우선순위는 두 critic의 \|TD 오차\| 평균 + 1e-6. α = 0.6, β는 0.4에서 1.0까지(환경 step 100만에 걸쳐). 중요도 가중은 두 critic loss에만 준다. 우선순위로 뽑은 뒤에 HER 목표를 바꾼다 |
| HGR | `experiment_FPP/td3_hgr_tdpriority_1m` | 끝난 에피소드를 먼저 고르고 그 안에서 (transition, 미래 목표) 쌍을 고르는 2단계 우선순위. 쌍 우선순위는 두 critic \|TD 오차\| 중 작은 값 + 1e-6. α = 0.6 / 0.6, β는 0.4에서 1.0까지(critic update 995,001회에 걸쳐). 중요도 가중은 critic loss에만 준다 |

PAL은 FPP TD3용 코드가 없다(DrawerOpen DDPG용만 있다). 코드를 옮기고 검증한 뒤, 그 arm의 실행을 시작하기 전에 이 문서에 절을 추가한다. PER와 HGR의 분석은 PAL을 기다리지 않는다. → 9절에 추가했다.

짝이 되는 HER와 SABER는 `../fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20`의 같은 seed 실행이다. 이미 끝나 있고 결과를 알고 있다(HER 0.371, SABER 0.416).

## 3. 고정 조건

| 항목 | 값 |
|---|---|
| seed | 11–30. env·torch·numpy·action noise seed는 seed 값, eval seed는 10000 + seed, weight seed는 20000 + seed. n20 HER·SABER와 같다 |
| 길이 | 1M step. 평가는 1만 step마다 20 episode |
| device | cuda, 실행당 thread 1개 |
| 동시 실행 | 이 PC 전체 학습 프로세스 18개 이하. 여유 메모리가 12 GB 아래면 새 실행을 시작하지 않는다. 시작 시점에 DrawerClose DDPG n20의 남은 실행 13개가 같이 돌고 있다 |
| 순서 | 오래 걸리는 arm부터(HGR, 그다음 PER), arm 안에서는 seed 순 |
| 저장본 | package 설정 그대로다. PER는 50k마다 저장하고 HGR는 저장하지 않는다 |
| 출력 | `outputs/runs/<arm>/` |
| 실패 처리 | 실패가 나면 새 실행을 시작하지 않는다. 재시도나 seed 교체는 하지 않는다 |

## 4. 실행 전 확인 (2026-12-07)

seed 11, 12,000 step, cpu로 두 arm을 짧게 돌렸다(`outputs/precheck/`, 분석에 쓰지 않는다).

- **설정 대조.** 각 실행의 `config.json`을 n20 HER seed 11의 것과 비교했다. PER는 135개 항목 중 15개, HGR는 170개 항목 중 51개가 달랐다. 다른 항목은 방법 고유의 설정(`method`, `per_beta_*`, `hgr_*`, `weight_scope`), 쓰이지 않는 support 조회 옵션, 진단·저장 옵션, 그리고 시험용으로 바꾼 device·step 수·이름뿐이다. 학습률, batch, buffer, HER 비율, γ, τ, 탐색 노이즈, TD3 설정, seed는 모두 같다.
- **기록된 실행과의 대조.** PER 시험 실행의 설정은 제출 당시의 seed 1 실행(`experiment_FPP/runs/td3_her_per_full_ls512`)과 seed, device, step 수, 출력 위치, thread 표시만 다르다.
- **seed 흐름.** 무작위 탐색 구간(처음 1만 step)의 에피소드 결과와 1만 step의 첫 평가(성공률 0.05)가 n20 HER seed 11과 같다.

## 5. 분석 규칙 (`analyze.py`)

- 단위: seed. AUC와 통계는 n20 분석과 같은 코드를 쓴다. AUC는 `eval/success_mean`을 [10k, 1M]에서 사다리꼴 적분하고, 짝 bootstrap 95% 구간은 100,000회(난수 seed 20261113), sign-flip p는 정확 계산이다.
- 기존 방법 B마다 대비 두 개를 본다: **SABER − B**와 **B − HER**.

| 결과 | 판정 |
|---|---|
| 95% 구간 하한 > 0 | 앞의 방법이 높다 |
| 95% 구간 상한 < 0 | 뒤의 방법이 높다 |
| 구간이 0을 포함 | 판단 보류. 효과 크기와 구간을 그대로 보고 |

- 판정은 위의 95% 구간으로 한다. 기존 방법이 세 개(PER, HGR, PAL)이므로 같은 bootstrap에서 98.33% 구간(0.05 / 3)도 함께 적는다. 이 보정 구간으로는 판정을 바꾸지 않고, 판정이 보정 구간에서도 유지되는지를 같이 보고한다.
- 보조(판정 없음): final-quarter AUC([750k, 1M]), 최종 성공률.
- arm 20개 실행이 모두 끝난 뒤에만 분석한다. 끝나지 않은 arm이 있으면 `analyze.py`가 멈춘다.
- 속도는 비교하지 않는다. 동시 실행 수와 진단 기록이 arm마다 달라 같은 조건의 시간 비교가 아니다.

## 6. 미리 적어 두는 점

- 이 실험은 HER와 SABER의 seed 11–30 결과를 안 뒤에 정했다. 그 결과는 바뀌지 않는다.
- 제출 당시 seed 1–5의 기록: PER 평균 AUC 0.369(같은 seed의 HER 0.372), HGR − HER −0.004 [−0.045, +0.023]. 둘 다 HER와 비슷했다.
- main의 FPP TD3 배정 비교(seed 1–10, 12-07 공개)에서 TD-error top-k는 SABER보다 낮았다(0.354 대 0.401). top-k는 loss 가중만 바꾸는 방법이고, PER와 HGR는 sampling을 바꾸는 방법이라 같은 것이 아니다.
- 이 조건 하나의 결과다. 기존 방법이 HER와 같게 나오더라도 다른 과제나 backbone에서 그렇다는 뜻은 아니다. Drawer SAC에서는 PER와 HGR가 HER·SABER보다 높았다.

## 7. 실행

저장소 root에서 실행한다.

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_baselines_n20_20261207/launch.py run --arms per hgr --max-total 18
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_baselines_n20_20261207/launch.py status
```

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_baselines_n20_20261207/analyze.py --arms per hgr
```

끝나면 `outputs/DONE_per_hgr`(실패가 있으면 `FAILED_per_hgr`)가 생긴다.

## 8. 실행 중 변경 기록

- **2026-12-07 05:45 UTC.** PER·HGR 실행기를 시작했다(`launch_metadata_per_hgr.json`). 이 시점의 `PROTOCOL_ko.md`, `analyze.py`, `launch.py`의 SHA256이 거기에 적혀 있다.
- **2026-12-07 05:51 UTC, PAL arm 추가(9절).** `launch.py`에 PAL arm과 `verify-pal` 명령을 넣었고, `analyze.py`에 PAL의 실행 폴더 경로와 설정 확인 한 줄을 넣었다. 통계 코드와 판정 규칙은 바꾸지 않았다. 이때 PER·HGR 실행은 1만 step 안팎이었고 평가 결과는 하나도 보지 않았다. 이미 돌고 있는 PER·HGR 실행기는 시작할 때 읽은 코드로 계속 돈다.

- **2026-12-09, 분석 실행.** PAL은 02:49 UTC에, PER·HGR은 12:49 UTC에 끝났다(60개, 실패 0). HGR 20개는 그보다 먼저 끝나 있어서 PAL과 함께 02:55 UTC에 arm별로 분석했고(`--arms pal`, `--arms hgr`), PER는 끝난 뒤에 분석했다(`--arms per`). 그때 PER는 20개 중 2개만 끝나 있었고 PER의 평가 값은 보지 않았다. 마지막에 `--arms per hgr pal`로 한 파일에 모았다. arm별 결과와 값이 같은 것을 확인하고 arm별 파일은 지웠다. 결과는 [`paper_artifacts/fpp_td3_baselines_n20_20261207/README_ko.md`](../../paper_artifacts/fpp_td3_baselines_n20_20261207/README_ko.md)에 있다.

## 9. PAL arm 추가 (2026-12-07, PAL 실행 시작 전에 고정)

**방법.** PAL(Prioritized Approximation Loss)은 sampling을 바꾸지 않고 critic loss의 모양을 바꿔 PER와 같은 기댓값의 기울기를 내도록 만든 방법이다(Fujimoto et al., 2020). 원저자의 TD3 구현(`sources/pal/third_party/lap_pal/PAL_TD3.py`, MIT)을 그대로 따른다.

```text
PAL(x)      = mean( |x| < m 이면 0.5 · m^α · x²,  아니면 m · |x|^(1+α) / (1+α) )
critic loss = ( PAL(δ1) + PAL(δ2) ) / mean( max(|δ1|, |δ2|).clamp(min=m)^α ).detach()
α = 0.4, m = 1  (원저자 기본값. main의 DrawerOpen DDPG PAL 실험과 같다)
```

**코드.** FPP TD3용 PAL package가 없어서, n20 HER가 쓴 고정 코드(`experiment_FPP/td3_her_baseline_ls512/code/src`)를 `sources/pal/`에 복사하고 고쳤다. 바뀐 내용은 `sources/PATCH_pal.diff`에 있다.

- 새 파일 `metacog_lite_v0/pal.py`와 인자 `--critic_objective {mse, pal}`, `--pal_alpha`, `--pal_min_priority`를 넣었다.
- `critic_objective`가 `mse`(기본값)이면 원래의 loss 한 줄을 그대로 쓴다. `pal`이면 위 식을 쓴다.
- actor, target, sampling, HER, gradient clipping(norm 10), 저장 형식은 바꾸지 않았다.

**실행 명령.** n20 HER의 명령(`../fpp_td3_primary_checkpoint_rerun_20261110/launch.py`의 `build_command`)에서 trainer 경로, 실행 이름, 출력 위치만 바꾸고 `--critic_objective pal --pal_alpha 0.4 --pal_min_priority 1.0`을 붙인다. 실행 폴더는 `outputs/runs/pal/fetch_pick_and_place_td3_her_pal_s<seed>_1000000_ls512`다. 3절의 고정 조건은 그대로 적용한다(HER와 같이 50k마다 저장한다).

**실행 전 확인.**

- `sources/pal/tests/test_pal.py`: 내 구현의 loss 값과 기울기가 원저자 코드와 정확히 같다(α와 m 4조합 × 입력 6종).
- `launch.py verify-pal`(seed 11, 8,000 step, cpu, `outputs/verify_report_pal.json`):
  - 고친 코드를 `mse`로 돌리면 고정 HER 코드와 network 30개 tensor가 비트 단위로 같다.
  - `pal`로 돌리면 달라진다.
  - `config.json`에서 고정 HER와 다른 항목은 새로 생긴 `critic_objective`, `pal_alpha`, `pal_min_priority` 셋뿐이다.

**분석.** `analyze.py --arms pal`. 대비와 판정 규칙은 5절과 같다(SABER − PAL, PAL − HER).

**미리 적어 두는 점.**

- 원저자 구현을 따랐기 때문에 오차가 작을 때 PAL은 0.5·δ²이고 HER의 loss는 δ²다. 작은 오차에서는 기울기 크기가 절반이 된다. 이 상수는 고치지 않았다.
- 이 과제의 Q 값 범위는 [−50, 0]이라 학습 초반에는 |δ| ≥ 1인 샘플이 적지 않을 수 있다. 그 비율은 따로 기록하지 않는다. 기존 로그의 `loss/td_error_abs_mean`과 `p90`으로 짐작할 수 있다.
- main의 DrawerOpen DDPG에서는 SABER − PAL이 +0.107 [−0.153, +0.358]이었다(10쌍, 판정 불가).

**실행.**

```bash
.venv/bin/python ICML2027/experiments/fpp_td3_baselines_n20_20261207/launch.py run --arms pal --max-total 18
```

끝나면 `outputs/DONE_pal`(실패가 있으면 `FAILED_pal`)이 생긴다. PER·HGR 실행기와 동시 실행 상한 18개를 함께 쓴다.
