# ICML 2027 영어 원고

- `main.tex`: 원고. 2026-12-31 현재 제목(임시), 초록, 서론이 있다. 초록은 한국어 흐름본 v10(`../paper_draft/icml2027_draft_ko_v10_20261229.md`)에서, 서론은 v12(`../paper_draft/icml2027_draft_ko_v12_20261231.md`)에서 옮겼다.
- `references.bib`: 참고문헌. 서론에서 인용한 세 편이 있고, 항목은 `paper/saber_refs.bib`(AAAI 제출본)에서 그대로 가져왔다.
- `main.pdf`: `main.tex`를 조판한 것.
- `icml2027.sty`, `icml2027.bst`, `algorithm.sty`, `algorithmic.sty`, `fancyhdr.sty`: 공식 양식 묶음 `icml2027.zip`(2026-12-02판, https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)의 파일 그대로다. 고치지 않는다.
- 이 PC에는 LaTeX가 설치돼 있지 않다. `main.pdf`는 Tectonic 0.17.0(XeTeX 계열)으로 만들었다: `tectonic -X compile main.tex`. 제출본은 pdfLaTeX로 만들고 쪽수와 글꼴(Type 1)을 다시 확인한다.
