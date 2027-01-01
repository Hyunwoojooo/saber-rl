# SABER 저장소 작업 안내

SABER(Support-Conditioned Adaptive Bellman Error Reweighting)는 HER로 goal을 다시 붙인 뒤 critic 손실의 가중을 조정하는 방법이다. AAAI-27에 제출해 탈락했고, 리뷰를 반영해 ICML 2027에 다시 낸다. 이 저장소의 Claude 세션은 주로 논문 작성과 그에 필요한 분석에 쓴다.

ICML 2027 마감(AoE): 초록 2027-01-14, 본문 2027-01-22.

## 언어

- 대화, 보고, `_ko.md` 문서는 한국어로 쓴다.
- 논문 원고(`.tex`), 코드, 커밋 메시지는 영어로 쓴다.
- 실험·지표·방법 이름은 원문 표기를 유지한다(FPP, DrawerOpen, AUC, HER, SABER, PER, HGR, PAL).

## 먼저 읽을 문서

| 알고 싶은 것 | 문서 |
| --- | --- |
| 자료 위치와 브랜치 | `WORKSPACE.md` |
| 리뷰 이후 실험의 계획과 상태 | `ICML2027/README.md` |
| 리뷰 이후 작업 전체와 결과 요약 | `ICML2027/experment_design/2026-11-25_post_review_work_inventory_ko.md` |
| AAAI 리뷰 요약 | `git show origin/main:ICML_27/postAAAI_Review.md` |
| 리뷰 이후 분석 규칙(동결) | `ICML2027/experiments/stage1_n20_extension_20261118/PROTOCOL_ko.md` 4절 |
| AAAI 원고 작성 방침 | `SABER_AAAI_WRITING_GUIDE_KO.md` (2026-07 기준. 이후 결과와 맞지 않는 주장이 있으니 그대로 따르지 않는다) |

어떤 주장이 지금 근거로 성립하는지는 위의 작업 목록 문서에서 확인한다. 리뷰 이후 결과는 엇갈리며, AAAI 원고의 주장 일부는 재현되지 않았다. 논문의 틀(무엇을 주장하는 논문인가)은 사용자가 정한다. 초안을 쓸 때 틀을 임의로 가정하지 말고, 정해지지 않았으면 묻는다.

## 논문 파일

- **AAAI 제출본의 기준은 PDF다**: `paper/SABER_Support_Conditioned_Adaptive_Bellman_Error_Reweighting.pdf`. 이 PDF를 만든 `.tex`는 저장소에 없다.
- `paper/main_final.tex`가 PDF에 가장 가깝다. DrawerOpen–DDPG 진단 수치 다섯 개가 낡았다(`.tex` 0.429 / 1.17× / 2.10× / 73.8% / 0.326, PDF 0.417 / 1.16× / 1.79× / 73.0% / 0.306). `.tex`의 값은 옛 10-seed 진단 집계(`metaworld_Drawer_Open_DDPG/paper_artifacts/drawer_open_ddpg_saber_diagnostic_10seed_2m/results/`)와 일치하는데, 문장은 "five seeds"라고 쓴다.
- `paper/main_compact.tex`와 `paper/main_pro_fix.tex`는 여기에 더해 DrawerClose–DDPG 진단 수치 네 개가 PDF와 다르다(seed 1–10 합산값 1.45× / 3.48× / 74.5% / 0.208, PDF는 seed 1–5 값 1.42× / 2.94× / 74.7% / 0.212).
- 보충 자료는 `paper/technical_supplement.tex`와 `paper/tables/*.tex`가 원본이고, `paper/technical_supplement.pdf`와 수치가 일치한다.
- PDF와 표 원본이 함께 결과 파일과 다른 곳이 하나 있다. DrawerClose–DDPG의 SABER−HER AUC 구간 상한이 `paper/tables/primary_posther_comparisons_table.tex:49`와 PDF에는 0.143, `paper/supplementary_artifacts/primary_seed_results/paired_statistics.csv`에는 0.144422다. seed가 다섯 개라 bootstrap 평균이 가질 수 있는 값이 띄엄띄엄하고, 0.143191과 0.144422가 97.5% 지점의 이웃한 두 값이다(난수가 다른 실행의 값으로 추정). 판정(0을 포함하지 않음)은 같다.
- ICML 영어 원고는 `ICML2027/paper/main.tex`다(2026-12-29 시작. 제목은 임시이고 초록과 서론이 있다. 참고문헌은 같은 폴더의 `references.bib`). 공식 양식 파일이 같은 폴더에 있고, 조판 방법은 그 폴더의 `README.md`에 있다. `.claude/skills/paper-numbers/config.json`의 `tex` 목록에 들어 있다.
- 한국어 흐름본이 `ICML2027/paper_draft/`에 판별로 있다. 최신은 v12 `icml2027_draft_ko_v12_20261231.md`(2026-12-31)이고, `icml2027_draft_ko.md`는 v2(2026-12-15)다. 판 사이에 바뀐 곳은 줄 긋기(지운 글 가운데 줄, 새 글 밑줄)로 표시한다. 판 목록은 그 폴더의 `README.md`에 있다. 판을 새로 만들 때는 앞의 판 파일을 고치지 않고 새 파일을 더한다. 구성과 흐름을 정하려는 문서이고 제출 원고가 아니다. `python3 ICML2027/paper_draft/build.py [파일.md]`로 같은 폴더에 HTML과 PDF를 만든다(Chrome 필요). v8부터 PDF는 ICML 2027 판형의 2단이다(파일 안의 `<!-- layout: icml2027 -->` 줄이 정한다. 공식 LaTeX 양식으로 조판한 것은 아니다). 본문은 AAAI 제출본의 결과(seed 1–5)와 배정 비교(SABER / Context-Eligible Random / TD-error Top-k)를 쓰고, v8부터 주 비교에 제출 뒤에 돌린 Drawer SAC 두 조건(seed 1–5, `origin/main`의 `metaworld_Drawer_{Open,Close}_SAC/paper_artifacts/`)을 더해 아홉 조건이다. 배정 비교는 v2에서 두 조건의 seed 1–10, v3에서 다섯 조건의 seed 1–5다(실험은 seed 1–10으로 돌았다). 결정이 필요한 곳은 문서 끝의 "저자 메모"에 있다.
- LaTeX가 설치돼 있지 않을 수 있다(`command -v latexmk pdflatex tectonic`으로 확인). 없으면 컴파일 확인을 하지 못했다고 밝힌다. 컴파일하지 않은 원고를 "빌드된다"고 말하지 않는다.

AAAI 원고를 ICML 초안의 출발점으로 삼을 때는 위의 낡은 수치부터 맞춘다.

## 두 시기를 섞지 않는다

| | 리뷰 이전 (AAAI 제출까지) | 리뷰 이후 (ICML 준비) |
| --- | --- | --- |
| seed | 주로 1–5, 일부 6–10 확장 | 11–20, 11–30 등 사전에 정한 확장 |
| 구간 계산 | percentile bootstrap 10,000회 | paired bootstrap 100,000회, 동결 프로토콜 |
| 결과 위치 | `paper/supplementary_artifacts/`, 실험 폴더별 `paper_artifacts/` | `ICML2027/paper_artifacts/` (이 브랜치), `ICML_27/experiments/` (`origin/main`) |

- 한 문장이나 한 표에 두 시기의 수치를 함께 쓸 때는 각각의 seed 범위와 n을 적는다.
- 사전에 정하지 않은 합산(예: seed 1–10과 11–20을 합친 평균)은 기술적 참고로만 쓰고, 그렇다고 적는다.
- 같은 조건의 수치가 두 시기에 다르게 나온 경우(예: FPP–TD3 이득) 어느 쪽을 쓰는지 밝힌다.

## 수치를 쓸 때

1. 결과 수치는 저장소의 결과 파일(CSV/JSON)의 특정 칸까지 추적할 수 있어야 한다. 기억, 이전 대화, 요약 문서에서 옮겨 적지 않고 파일을 열어 확인한다.
2. 수치에는 표본(n, seed 범위), 지표 정의, 구간 계산 방식을 함께 적는다.
3. 리뷰 이후 분석의 동결 규칙: 분석 단위는 seed, AUC는 `eval/success_mean`을 10k부터 끝까지 사다리꼴로 적분한 값, 95% CI는 paired bootstrap 100,000회, p값은 exact sign-flip, 다중 비교 보정은 하지 않는다. 새 분석도 실험을 돌리기 전에 프로토콜 문서로 규칙을 고정한다.
4. 판정 표현을 구간에 맞춘다.
   - CI 하한이 0보다 크다: SABER가 높다.
   - CI 상한이 0보다 작다: HER(또는 비교 대상)가 높다.
   - CI가 0을 포함한다: 판단 보류. 효과 크기와 구간을 그대로 보고하고, "개선한다", "outperforms", "consistently" 같은 표현을 쓰지 않는다.
5. 불리한 결과(재현되지 않은 이득, 방향이 뒤집힌 결과)도 같은 기준으로 적는다.
6. 원고에 수치를 새로 쓰거나 고친 뒤에는 `paper-numbers` 스킬로 대조한다.

## 리뷰가 요구한 것

세 리뷰가 공통으로 요구한 것은 세 가지다. 자세한 내용과 원문 요약은 `origin/main`의 `ICML_27/postAAAI_Review.md`에 있다.

1. 원리: replay action에서의 적합이 왜 actor가 질의하는 지점에 도움이 되는지. 휴리스틱이 아닌 설명.
2. 서술: 방법 절의 기호를 줄이고 알고리즘과 context 표로 정리, 진단 결과는 문장이 아니라 표로.
3. 구체 사항: Tail-512의 근거, 설정 민감도, context 설계의 과제 의존성과 전이, PAL·APER 비교, seed 수와 분산, 실행 시간.

## 브랜치와 파일

- `work/icml2027`이 이 PC의 작업 브랜치다. `main`은 공동 작업자와 공유하며 `ICML_27/`은 `main`에만 있다. `main`의 파일은 체크아웃하지 않고 `git show origin/main:<경로>`로 읽는다.
- 요청받기 전에는 커밋하거나 푸시하지 않는다.
- 동결한 실험 소스, manifest, PROTOCOL 문서는 고치지 않는다. 바꿔야 하면 새 폴더에 새로 만든다.
- 원시 로그, checkpoint, `outputs/`의 실행 상태 파일은 커밋하지 않는다. 논문에 쓸 요약 결과만 `paper_artifacts/`에 둔다.
- 폴더 이름 `experment_design`과 `ICML_27`·`ICML2027`의 구분은 기존 링크 때문에 그대로 둔다.

## 스킬

- `paper-numbers` (`.claude/skills/paper-numbers/`): 원고의 모든 수치를 결과 파일과 대조한다. AAAI 시기 원고에는 `--tag pre`를 붙인다. 손으로 확인한 수치는 `paper/number_ledger.json`에 근거와 함께 기록한다.
