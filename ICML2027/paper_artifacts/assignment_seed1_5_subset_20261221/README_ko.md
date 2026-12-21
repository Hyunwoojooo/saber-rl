# 배정 비교 다섯 조건의 seed 1–5 부분 (2026-12-21)

`origin/main`(`d6d7f31`)에 공개된 배정 비교 다섯 개(SABER / Context-Eligible Random / TD-error Top-k)의 실행별 지표에서 seed 1–5만 골라 다시 요약한 것이다. 새 학습은 없다.

**사후 분할이다.** 다섯 실험은 모두 seed 1–10으로 돌렸고, 원래 분석도 seed 1–10이다(각 폴더의 `report.json`). seed 1–10 결과를 본 뒤인 2026-12-21에, 초안 본문의 seed 범위(1–5)에 맞추기로 정하고 계산했다. 실험 전에 정한 규칙이 아니므로 그렇게 밝히고 쓴다. 견주어 볼 수 있도록 seed 6–10과 seed 1–10도 같은 방식으로 함께 계산해 두었다.

| 파일 | 내용 |
| --- | --- |
| `analysis.json` | 조건 × 구간(`seeds1_5`, `seeds6_10`, `seeds1_10`)별 방법 평균, paired 차이, 구간, 겹침 |
| `per_seed.csv` | 실행별 AUC, 마지막 1/4 AUC, 최종 성공률, 0.9 도달 step, 겹침 |
| `tables.md` | 위 값을 초안의 표 형식으로 찍은 것 |

- 코드: `ICML2027/experiments/assignment_seed1_5_subset_20261221/analyze.py` (표준 라이브러리만 쓴다. 저장소 루트에서 실행)
- AUC, 마지막 1/4 AUC, 최종 성공률, 0.9 도달은 `main`의 `report.json`에 적힌 실행별 값을 그대로 쓴다.
- 구간: seed를 단위로 한 paired percentile bootstrap 100,000회(난수 seed 20261221). 보정 구간은 조건마다 두 비교에 대한 Bonferroni 97.5% 구간이다. `main`의 seed 1–10 구간은 10,000회여서 이 파일의 `seeds1_10` 구간과 셋째 자리가 다를 수 있다. seed 1–10을 인용할 때는 `main`의 값을 쓴다.
- 겹침: TD-error Top-k 실행에서 TD-error 상위 k개 가운데 support-positive인 위치의 비율과 무작위 기대값. DrawerOpen–DDPG는 보고서 형식이 달라 SABER 실행에서 잰 값(`overlap_in_saber_runs`)도 있다. 둘 다 높은 가중의 배정이 실제로 갈리는 갱신만 센 값이다.
- 세 방법 모두 이 비교를 위해 새로 돌린 실행이다. SABER의 seed 1–5도 제출본 주 비교(`paper/supplementary_artifacts/primary_seed_results/per_seed_metrics.csv`)의 실행과 다르다.
