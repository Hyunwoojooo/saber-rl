# ICML 2027 한국어 흐름본: 판 목록

영어 원고를 쓰기 전에 구성과 흐름을 정하려는 한국어 초안이다. 판을 새로 만들 때는 앞의 판 파일을 고치지 않고 새 파일을 더한다.

| 판 | 날짜 | 파일 | 달라진 점 |
| --- | --- | --- | --- |
| v1 | 2026-12-07 | 파일로 남아 있지 않다. `git show 632f8d7:ICML2027/paper_draft/icml2027_draft_ko.md` | 첫 흐름본. 본문은 AAAI 제출본 결과(seed 1–5)와 배정 비교 두 조건(seed 1–10). 그림 1 포함(12-08) |
| v2 | 2026-12-15 | `icml2027_draft_ko.md`, `.pdf` | 3.4절 신호 통계(N<sub>local</sub>, N<sub>scan</sub>)와 4.7절 같은 계산 시간 비교를 더했다 |
| v3 | 2026-12-21 | `icml2027_draft_ko_v3_20261221.md`, `.pdf` | 4.5절 배정 비교를 다섯 조건, seed 1–5로 바꿨다. v2에서 지운 글에는 가운데 줄, 새로 쓴 글에는 밑줄이 그어져 있고, 문서 맨 위에 수정 내역 표가 있다 |

- 빌드: `python3 ICML2027/paper_draft/build.py [파일.md]`. 파일을 주지 않으면 v2를 만든다. HTML은 저장소에 올리지 않는다.
- 줄 긋기 표시를 뺀 판: `python3 ICML2027/paper_draft/build.py --clean 파일.md`가 `파일_clean.pdf`를 만든다. 지운 글은 빠지고 새 글만 남는다.
- v3의 4.5절 수치: `ICML2027/paper_artifacts/assignment_seed1_5_subset_20261221/`
