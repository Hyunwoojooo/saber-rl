# SABER: 정책 행동의 국소 replay support로 HER 이후 critic 손실을 다시 배정하기

<p class="meta">ICML 2027 초안 · 한국어 흐름본 · 2026-12-07 작성 · 2026-12-15 고침</p>

<div class="note" markdown="1">

**이 문서는** 영어 원고를 쓰기 전에 흐름을 확인하려는 한국어 초안이다.

- 실험 구성과 수치는 AAAI-27 제출본과 같다. 바꾼 것은 설명의 순서와 구성이다.
- 새로 넣은 실험은 4.5절의 배정 비교(SABER / Context-Eligible Random / TD-error Top-k) 하나다.
- 2026-12-15에 새 학습 없이 한 분석 둘을 더했다. 3.4절의 신호 통계(N<sub>local</sub>, N<sub>scan</sub>)와 4.7절의 같은 계산 시간 비교다.
- 결정이 필요한 곳은 〔메모 n〕으로 표시했고, 문서 끝 "저자 메모"에 모았다. 메모는 논문 본문이 아니다.
- 수치는 결과 파일에서 직접 옮겼다. 출처는 문서 끝 "수치 출처"에 있다.

</div>

**AAAI 원고에서 달라진 점**

| 위치 | 달라진 점 | 답하는 리뷰 |
| --- | --- | --- |
| 서론 | 규칙을 첫 쪽에서 평이한 말로 제시한다. 파이프라인에서 바뀌지 않는 요소의 반복 설명을 줄였다 | 신규성이 불분명하다 |
| 관련 연구 | 방법들을 "어디에 개입하는가"로 분류한 표를 둔다 | 일반적인 재가중과 무엇이 다른가 |
| 방법 | 순서를 "규칙 → 이유 → 구현"으로 뒤집었다. 알고리즘 상자와 과제별 context 표를 본문에 둔다 | 3.3절의 기호가 너무 많다 |
| 실험 | 자료의 종류가 아니라 질문의 순서로 묶었다. 진단 수치는 문장에서 표로 옮겼다 | 4.3절이 숫자의 나열이다 |
| 실험 4.5 | 같은 개수·같은 가중에서 위치만 바꾼 배정 비교를 추가했다 | 왜 support인가 |
| 방법 3.4 | N<sub>local</sub>과 N<sub>scan</sub>을 바꾸면 신호가 얼마나 달라지는지를 수치로 제시한다 | 설정 민감도, Tail-512의 근거 |
| 실험 4.7 | step이 아니라 계산 시간을 맞춘 비교를 추가했다 | 실행 시간 |
| 한계 | 별도의 절로 두었다 | seed 수, 적용 범위, 비용 |

---

## 초록

Hindsight Experience Replay(HER)는 실패한 궤적의 목표를 실제로 도달한 목표로 바꿔 붙여, 보상이 드문 목표 조건부 강화학습에서 학습 신호를 만든다. 그런데 어떤 목표를 붙이고 어떤 전이를 뽑을지가 정해진 뒤에도 정해지지 않은 것이 하나 남는다. 뽑힌 Bellman residual 각각에 critic을 얼마나 세게 맞출 것인가이다. 표준 HER는 모든 residual에 같은 계수를 준다.

우리는 이 계수를 정하는 규칙 SABER를 제안한다. SABER는 표본마다 한 가지를 묻는다. 이 표본과 같은 국소 상황(상태, 목표, 남은 시간)에서 지금의 정책이 고를 행동이 replay에 이미 관찰되어 있는가. 그렇다면 그 표본의 critic 손실 계수를 높이고, 계수의 minibatch 평균이 1이 되도록 정규화한다. 정책 행동은 이 조회에만 쓰이고, Bellman 회귀는 원래의 replay 행동에서 이루어진다. 표본 구성, relabeling, Bellman target, actor의 목적함수, 네트워크 구조, 업데이트 횟수는 바뀌지 않는다.

FetchPickAndPlace와 Meta-World Drawer 과제의 일곱 조건(과제 × backbone, 조건마다 seed 5개)에서 SABER의 평균 success AUC는 모든 조건에서 HER보다 높았고, 그중 네 조건에서 paired 95% 신뢰구간이 0을 포함하지 않았다. 같은 개수의 표본에 같은 가중을 주면서 위치만 바꾼 대조 실험(무작위 배정, TD-error 상위 배정)에서는 관측 평균이 SABER 쪽이었으나 대부분의 구간이 0을 포함했다. PER, HGR과의 순위는 과제와 backbone에 따라 달랐다. 손실 배정은 표본 선택과 다른 지점의 개입이며, 둘을 함께 쓴 경우는 시험하지 않았다. 우리는 그 효과의 범위와 한계를 함께 보고한다.

---

## 1. 서론

보상이 드문 목표 조건부 강화학습에서는 성공한 궤적이 거의 없어서 쓸 만한 학습 신호를 얻기 어렵다. HER는 실패한 경험의 목표를 그 궤적이 실제로 도달한 목표로 바꿔 붙여 이 문제를 푼다. HER와 그 후속 연구들은 주로 세 가지를 정한다. 어떤 목표를 붙일 것인가, 어떤 전이를 뽑을 것인가, 무엇을 target으로 회귀할 것인가.

이 세 가지가 모두 정해진 뒤에도 남는 결정이 있다. minibatch에 들어온 residual들 사이에 critic의 학습을 어떻게 나눌 것인가이다. 표준 HER actor–critic은 모든 residual에 같은 계수를 준다. 이 균일한 배정은 off-policy actor–critic의 구조에 있는 한 가지 어긋남을 고려하지 않는다. critic은 과거에 수행된 **replay 행동**에서 Bellman target에 맞춰지지만, actor는 **지금의 정책이 고르는 행동**에서 critic 값을 읽어 갱신된다.

relabeling된 두 표본을 생각해 보자. Bellman 오차의 크기는 비슷하다. 첫 번째 표본의 상황에서는 replay 안에 지금 정책이 고를 행동과 같은 영역의 행동이 이미 들어 있다. 두 번째 표본의 상황에서는 그런 행동이 없다. 두 residual을 똑같이 다루면, 관찰할 수 있는 이 차이를 버리게 된다. 이것이 support가 없는 표본을 빼야 한다는 뜻은 아니고, support가 가치의 정확도나 불확실성을 추정한다는 뜻도 아니다. 우리가 시험하는 것은 더 좁은 원칙이다. **모든 표본과 target을 그대로 두고, 정책이 critic을 읽는 지점 근처에 replay 근거가 있는 표본에 critic 학습을 상대적으로 더 배정한다.**

SABER(Support-Conditioned Adaptive Bellman Error Reweighting)는 이 원칙을 구현한 critic 손실이다. 표본마다 같은 국소 상황의 replay 행동들이 정책 행동의 구간을 차지하고 있는지 조회하고, 그렇다면 그 residual의 계수를 높인 뒤 계수의 평균을 1로 맞춘다. 우선순위 재생(PER, HGR)이 **어떤 전이가 minibatch에 들어오는지**를 바꾸는 것과 달리, SABER는 minibatch의 구성을 그대로 두고 **들어온 residual의 계수**만 바꾼다.

일곱 개의 과제–backbone 조건에서 SABER의 평균 success AUC는 모두 HER보다 높았고, 네 조건에서 paired 신뢰구간이 0을 포함하지 않았다. 이득이 어디서 오는지를 가르기 위해 조회에 쓰는 행동, 조회와 표본의 짝, 높은 가중의 위치를 하나씩 바꾼 대조 실험을 했다. 관측 평균은 일관되게 SABER 쪽이었으나 구간의 다수가 0을 포함했다. PER, HGR과 비교하면 어느 한쪽이 모든 조건에서 앞서지 않았다.

이 논문의 기여는 세 가지다.

- **신호.** HER로 relabeling된 상황에서 정책 행동의 국소 replay support를 조회해 critic 손실 계수를 정하는 규칙을 제안한다. 학습되는 요소가 없고, 표본·target·actor를 바꾸지 않는다.
- **통제된 비교.** 표본 추출, relabeling, 업데이트 횟수를 고정한 비교와 개수를 맞춘 대조군으로, 손실 배정 신호의 효과를 다른 요인과 분리해 평가한다.
- **범위와 한계.** 세 backbone과 세 과제에서 이득이 나타난 조건과 불확실한 조건, 기존 우선순위 방법이 앞서는 조건을 함께 보고한다.

---

## 2. 관련 연구

HER 주변의 방법들은 학습 과정의 서로 다른 지점에 개입한다. 표 1은 "무엇을 바꾸는가"로 이들을 나눈 것이다.

**표 1. 개입 지점에 따른 분류.**

| 개입 지점 | 정하는 것 | 대표 방법 | SABER에서는 |
| --- | --- | --- | --- |
| 목표 선택·생성 | 어떤 hindsight 목표를 붙일까 | HER, HGG, CHER | 그대로 둔다 (future HER) |
| 표본 추출 | 어떤 전이가 minibatch에 들어올까 | PER, HGR, EBP, AER, ReF-ER | 그대로 둔다 (균일 추출) |
| target·보상 구성 | 무엇에 회귀할까 | MHER, ARCHER, USHER | 그대로 둔다 |
| 행동 제약 (offline RL) | 정책·백업 행동을 데이터 쪽으로 묶을까 | BCQ, BEAR, CQL | 묶지 않는다 |
| **손실 배정** | 뽑힌 residual을 얼마나 세게 맞출까 | LFIW, DisCor, PAL, **SABER** | 학습하지 않는 이진 support 조건 |

**표본 추출과의 차이.** PER는 TD error에 비례해 전이를 뽑고 importance weight로 보정한다. HGR은 에피소드와 전이–미래 목표 쌍을 TD error로 우선순위화한다. 두 방법 모두 minibatch의 구성을 바꾼다. Fujimoto et al. (2020)은 적절한 변환 아래에서 비균일 추출과 균일 추출 뒤의 손실 변형이 같은 기대 gradient를 낼 수 있음을 보였고, 이를 손실 형태로 옮긴 것이 PAL이다. 이 계열의 신호는 모두 **오차의 크기**다.

**손실 배정 안에서의 차이.** LFIW는 현재 정책과 replay 분포 사이의 밀도비를 추정하고, DisCor는 target의 정확도를 추정해 가중한다. 둘 다 별도의 모델을 학습한다. SABER의 신호는 학습되지 않는다. 같은 국소 상황에서 정책 행동의 구간이 관찰됐는지를 세는 이진 판정이며, Q 값도 TD error도 쓰지 않는다.

**Offline RL의 support와의 차이.** BCQ, BEAR, CQL은 데이터 분포 밖의 행동을 피하도록 정책이나 백업을 제약한다. SABER는 온라인 학습에서 HER와 함께 쓰이고, actor도 target도 제약하지 않는다. support는 replay 행동의 residual들 사이에 계수를 나누는 데에만 쓰인다.

---

## 3. 방법

<figure>
<img src="figures/fig1_method.svg" alt="SABER 방법 개요">
<figcaption><b>그림 1. SABER가 표본 하나에 하는 일.</b> (a) HER로 목표를 바꿔 붙인 표본 i에는 두 행동이 있다. critic은 replay 행동 a<sub>i</sub><sup>r</sup>에서 target y<sub>i</sub>에 맞춰지고(residual δ<sub>i</sub>), actor는 정책 행동 a<sub>i</sub><sup>π</sup>에서 critic 값을 읽는다. (b) SABER는 표본 i와 같은 context에 속하는 replay 전이 I<sub>i</sub>의 행동 가운데, 정책 행동과 같은 칸에 있는 것이 있는지 확인한다. 있으면 ψ<sub>i</sub> = 1, 없으면 0이다. 그림은 행동의 두 차원만 보인 것이고, 두 격자의 replay 행동은 같다. (c) ψ<sub>i</sub> = 1인 표본의 가중을 2로, 나머지를 1로 두고 minibatch 평균으로 나눈다. 예시는 열 개 가운데 세 개가 ψ<sub>i</sub> = 1인 경우이며, 점선은 모든 계수가 1인 HER다. 표본 추출, target, actor 갱신은 바꾸지 않는다.</figcaption>
</figure>

### 3.1 설정: 두 개의 행동

목표 조건부 MDP에서 에이전트는 관측 o와 목표 g를 입력 x = (o, g)로 받는다. 보상은 도달한 목표가 g에서 ε 이내이면 0, 아니면 −1이다. future HER는 전이 하나를 뽑은 뒤, 같은 에피소드의 나중 시점에 도달한 목표로 g를 바꾸고 보상을 다시 계산한다. 이렇게 만든 표본 i의 입력을 x<sub>i</sub>, backbone(DDPG, TD3, SAC)이 만드는 Bellman target을 y<sub>i</sub>라고 하자.

이후의 설명에는 두 행동만 구분하면 된다.

- **replay 행동** a<sub>i</sub><sup>r</sup>: 그 전이에서 실제로 수행된 행동. critic의 회귀는 여기서 이루어진다.
- **정책 행동** a<sub>i</sub><sup>π</sup> = π(x<sub>i</sub>): 지금의 정책이 같은 입력에서 고르는 행동. actor는 이 지점의 critic 값으로 갱신된다.

residual은 δ<sub>i</sub> = Q(x<sub>i</sub>, a<sub>i</sub><sup>r</sup>) − y<sub>i</sub>이고, 표준 HER의 critic 손실은 minibatch B에서 δ<sub>i</sub><sup>2</sup>의 단순 평균이다. 즉 모든 residual의 계수가 1이다.

### 3.2 SABER의 규칙

SABER는 표본 i마다 두 가지를 확인한다.

1. **같은 국소 상황의 경험이 충분한가.** 표본 i와 같은 context(상태, 목표, 남은 시간을 이산화한 것)에 속하는 replay 전이의 집합을 I<sub>i</sub>라고 할 때, 그 개수가 N<sub>local</sub> 이상인가.
2. **그 경험 가운데 정책 행동과 같은 구간의 행동이 있는가.** 행동의 각 차원을 K개 구간으로 나눈 격자에서, 정책 행동 a<sub>i</sub><sup>π</sup>가 속한 칸을 I<sub>i</sub>의 replay 행동 가운데 하나라도 차지하고 있는가.

둘 다 참이면 ψ<sub>i</sub> = 1, 아니면 ψ<sub>i</sub> = 0이다.

<p class="eq">ψ<sub>i</sub> = 1[ |I<sub>i</sub>| ≥ N<sub>local</sub> ] · 1[ bin<sub>K</sub>(a<sub>i</sub><sup>π</sup>) ∈ { bin<sub>K</sub>(a<sub>j</sub><sup>r</sup>) : j ∈ I<sub>i</sub> } ]</p>

계수는 ψ<sub>i</sub> = 1인 표본을 λ만큼 올린 뒤 minibatch 평균으로 나눈다.

<p class="eq">w<sub>i</sub> = 1 + λ ψ<sub>i</sub>,&emsp;Ω<sub>i</sub> = w<sub>i</sub> / mean<sub>B</sub>(w),&emsp;L<sub>SABER</sub> = mean<sub>B</sub>( Ω<sub>i</sub> · δ<sub>i</sub><sup>2</sup> )</p>

본 실험은 λ = 1을 쓴다. minibatch에서 ψ = 1인 비율이 p이면 계수는 다음 두 값만 가진다.

| | ψ<sub>i</sub> = 1 | ψ<sub>i</sub> = 0 |
| --- | --- | --- |
| 계수 Ω<sub>i</sub> | (1 + λ) / (1 + λp) | 1 / (1 + λp) |
| 예: λ = 1, p = 0.3 | 1.54 | 0.77 |

이 식에서 바로 읽을 수 있는 성질은 네 가지다.

- 모든 표본이 손실에 남는다. ψ = 0인 표본의 계수도 0보다 크다.
- 계수의 평균은 항상 1이다. 다만 손실 값이나 gradient 크기가 HER와 같다는 뜻은 아니다. 계수와 residual 크기가 상관될 수 있기 때문이다.
- minibatch의 모든 표본이 같은 ψ를 가지면 모든 계수가 1이 되어 HER와 같아진다.
- 정책 행동은 조회에만 쓰인다. 회귀 지점은 replay 행동 그대로다.

<table class="algo">
<thead><tr><th colspan="3">알고리즘 1. SABER의 갱신 한 번</th></tr></thead>
<tbody>
<tr><td colspan="3"><b>입력</b>: replay buffer D, 정책 π, critic Q, 설정 (K, N<sub>scan</sub>, N<sub>local</sub>, λ)</td></tr>
<tr><td>1</td><td>D에서 minibatch B를 균일하게 뽑는다</td><td>HER와 같음</td></tr>
<tr><td>2</td><td>HER로 목표를 바꿔 붙이고 보상을 다시 계산한다</td><td>HER와 같음</td></tr>
<tr><td>3</td><td>backbone의 Bellman target y<sub>i</sub>를 만든다</td><td>HER와 같음</td></tr>
<tr class="saber"><td>4</td><td>B의 각 표본 i에 대해:</td><td></td></tr>
<tr class="saber"><td>5</td><td class="in">a<sub>i</sub><sup>π</sup> ← π(x<sub>i</sub>)</td><td>조회에만 쓴다</td></tr>
<tr class="saber"><td>6</td><td class="in">I<sub>i</sub> ← 같은 국소 상황에 속하는 replay 전이</td><td>후보는 최대 N<sub>scan</sub>개</td></tr>
<tr class="saber"><td>7</td><td class="in">ψ<sub>i</sub> ← 1[ |I<sub>i</sub>| ≥ N<sub>local</sub> ] · 1[ a<sub>i</sub><sup>π</sup>의 행동 칸을 I<sub>i</sub>가 차지함 ]</td><td></td></tr>
<tr class="saber"><td>8</td><td>w<sub>i</sub> ← 1 + λ ψ<sub>i</sub>,&emsp;Ω<sub>i</sub> ← w<sub>i</sub> / mean<sub>B</sub>(w)</td><td>평균이 1</td></tr>
<tr class="saber"><td>9</td><td>critic 손실 ← mean<sub>B</sub>( Ω<sub>i</sub> · (Q(x<sub>i</sub>, a<sub>i</sub><sup>r</sup>) − y<sub>i</sub>)<sup>2</sup> )</td><td>회귀는 replay 행동에서</td></tr>
<tr><td>10</td><td>actor와 target network를 backbone의 원래 방식으로 갱신한다</td><td>HER와 같음</td></tr>
</tbody>
</table>

색칠한 줄(4–9)이 SABER가 더하는 부분이다. 나머지는 HER와 같다.

### 3.3 왜 이 신호인가

**동기.** actor는 Q(x, π(x))가 커지는 방향으로 갱신되므로, actor에게 중요한 것은 정책 행동 근처의 critic이다. 그런데 critic이 지도받는 곳은 replay 행동뿐이다. 어떤 상황에서는 정책 행동 근처에 replay 행동이 있고, 어떤 상황에서는 없다. ψ는 이 차이를 표본마다 관찰할 수 있게 만든 것이다.

**가설.** 정책 행동 근처에 replay 근거가 있는 표본에 critic 학습을 더 배정하면, 같은 업데이트 횟수에서 정책의 성능이 더 빨리 오른다. 이 논문은 이 가설을 학습 성능으로 시험한다. 〔메모 6〕

**이 신호가 아닌 것.** ψ는 이진 점유 판정이다. 행동 밀도, 불확실성, target의 정확도나 분산을 추정하지 않는다. critic을 정책 행동에서 회귀시키지도 않고, replay에 없는 좋은 행동을 찾아 주지도 않는다.

**오차 기반 신호와의 차이.** PER, HGR, TD-error 상위 배정은 "오차가 큰 곳"에 학습을 모은다. SABER는 "정책이 지금 읽는 곳에 데이터가 있는 곳"에 모은다. 두 기준이 같은 표본을 고르는지는 경험적으로 확인할 문제이며, 4.5절과 4.6절에서 다룬다.

각 주장을 어느 실험이 시험하는지는 다음과 같다.

| 질문 | 시험하는 실험 |
| --- | --- |
| 균일 배정(HER)보다 나은가 | 4.2절: 일곱 조건의 paired 비교 |
| 표본 추출을 바꾸는 방법과 비교하면 어떤가 | 4.3절: PER, HGR |
| 조회에 정책 행동을 쓰는 것이 중요한가 | 4.4절: Replay-Action Query, Shuffled-Policy Query |
| 높은 가중의 개수만 맞추면 되는가 | 4.4절: Random-Support, Context-Eligible Count-Matched |
| 오차가 큰 표본을 고르는 것과 같은가 | 4.5절: TD-error weighting, TD-error Top-k 배정. 4.6절: 진단 |

### 3.4 구현

**국소 상황(context).** context는 에이전트가 관측하는 입력에서 과제와 관련된 특징을 뽑아 고정된 경계로 이산화한 것이다. 시뮬레이터의 내부 상태는 쓰지 않는다.

**표 2. 과제별 context 구성.**

| 과제 | context의 구성 요소 | 후보 조회에 쓰는 요소 |
| --- | --- | --- |
| FetchPickAndPlace | 단계(approach, grasp, lift, place), 손–물체 거리, 물체–목표 거리, 물체 높이, gripper 간격, 남은 시간 | 손–물체 거리, 물체 높이, gripper 간격, 남은 시간 |
| DrawerOpen / DrawerClose | 단계(approach, contact, opening/closing, open/closed), 손–손잡이 거리, 손잡이–목표 거리, 손잡이 위치, gripper 상태, 남은 시간 | 손–손잡이 거리, 손잡이 위치, gripper 상태, 남은 시간 |

context는 과제마다 손으로 설계했다. 이산화 경계는 부록에 있다. 이 설계가 최적이라고 주장하지 않으며, 다른 과제로의 이전은 이 논문의 범위 밖이다(5절).

**조회.** replay 전체를 매번 훑을 수 없으므로 세 단계로 조회한다.

1. context의 일부 요소로 만든 거친 열쇠(coarse key)로 색인에서 후보 전이를 가져온다.
2. 후보 가운데 색인 순서의 끝에서 N<sub>scan</sub>개까지만 살핀다.
3. 살핀 후보 가운데 context의 모든 요소가 표본 i와 정확히 같은 것만 I<sub>i</sub>에 넣는다. 이때 후보의 목표는 원래 저장된 목표가 아니라 표본 i의 relabeling된 목표로 계산한다.

이 때문에 ψ<sub>i</sub> = 0의 뜻은 **"살핀 범위에서 support가 확인되지 않았다"**이다. replay 전체에 그런 행동이 없다는 뜻이 아니다. 또한 색인 순서의 끝은 시간상 가장 최근과 같지 않다. 〔메모 7〕

**설정값.** 모든 실험에서 K = 5, N<sub>scan</sub> = 512, N<sub>local</sub> = 4, λ = 1을 쓴다. 과제나 backbone에 따라 조정하지 않았다. 행동 구간 수 K의 민감도는 FPP–TD3에서 확인했다. K = 3과 K = 7은 모두 K = 5보다 평균 AUC가 낮았다(부록).

**N<sub>local</sub>과 N<sub>scan</sub>이 신호에 주는 영향.** <span class="new">신규</span> FPP–TD3의 저장된 replay와 정책에서 설정만 바꿔 ψ를 다시 계산했다(seed 11–30, 저장본 200개, 표본 2,048개씩, 새 학습 없음). 괄호 안은 seed 20개에 대한 95% 구간이다. 〔메모 12〕

| 바꾼 설정 | 값 | support-positive 비율 | 기본값 대비 | 전체 조회의 positive 가운데 놓친 비율 |
| --- | --- | --- | --- | --- |
| N<sub>local</sub> | 1 | 0.214 | +0.2% | |
| | 4 (기본) | 0.214 [0.205, 0.222] | | |
| | 8 | 0.212 | −0.6% | |
| | 16 | 0.208 | −2.9% | |
| N<sub>scan</sub> | 128 | 0.105 | −50.7% | 79.7% |
| | 256 | 0.154 | −27.9% | 70.4% |
| | 512 (기본) | 0.214 [0.205, 0.222] | | 58.9% [57.9%, 60.0%] |
| | 1024 | 0.283 | +32.6% | 45.6% |
| | 제한 없음 | 0.519 [0.511, 0.528] | +144.2% | 0 |

- **N<sub>local</sub>은 신호를 거의 바꾸지 않는다.** 1에서 16까지 바꿔도 비율의 변화가 3% 안쪽이다. 같은 context의 후보 수는 중앙값이 45개여서 문턱 4에 걸리는 표본이 적다.
- **N<sub>scan</sub>은 신호를 크게 바꾼다.** 색인 묶음은 중앙값이 약 7,500개이고 표본의 95.6%에서 512개로 잘린다. 묶음 전체를 살피면 positive 비율이 0.214에서 0.519로 늘어난다. 기본 설정은 그 가운데 59%를 놓친다. N<sub>scan</sub> = 512는 계산량의 상한이면서 신호의 정의의 일부다.
- 이 표는 신호의 변화만 보여 준다. 설정을 바꿔 학습했을 때의 성능은 보여 주지 않는다.

**표 3. backbone별 적용.**

| backbone | critic 수 | 조회에 쓰는 정책 행동 | 그대로 두는 것 |
| --- | --- | --- | --- |
| DDPG | 1 | actor의 출력 | target, actor 갱신 |
| TD3 | 2 (같은 Ω<sub>i</sub>를 두 critic에 적용) | actor의 출력 | target smoothing, 지연된 actor 갱신 |
| SAC | 2 (같은 Ω<sub>i</sub>를 두 critic에 적용) | actor의 평균 행동(squashed mean) | 확률적 행동을 쓰는 actor·target 목적함수 |

가중은 critic 손실에만 적용한다. actor에도 가중을 줄 수 있지만 그러면 두 번째 목적함수가 함께 바뀌어, 손실 배정의 효과만 따로 볼 수 없다. 가중을 actor에만 주거나 둘 다에 주는 변형과 비교했을 때(DDPG, 세 과제, seed 1–5), 여섯 비교 모두에서 critic에만 줄 때의 평균 AUC가 가장 높았고 구간은 모두 0을 포함했다(부록).

---

## 4. 실험

### 4.1 설정

**표 4. 과제와 조건.**

| 과제 | 에피소드 길이 | 학습 step | backbone | seed |
| --- | --- | --- | --- | --- |
| FetchPickAndPlace-v4 (FPP) | 50 | 1M | DDPG, TD3, SAC | 1–5 |
| Meta-World DrawerOpen | 200 | 2M | DDPG, TD3 | 1–5 |
| Meta-World DrawerClose | 200 | 2M | DDPG, TD3 | 1–5 |

- **공통 조건.** future HER(relabeling 확률 0.8), 균일 replay, UTD 1. 한 조건 안에서 HER와 SABER는 같은 replay·relabeling 코드를 쓰고, 방법별로 따로 조정한 설정은 없다. 의도한 차이는 critic 손실의 계수뿐이다.
- **평가.** 정해진 step마다 결정적 정책으로 20 에피소드를 평가한다.
- **지표.** 주 지표는 평가 성공률 곡선의 정규화 면적(success AUC)이다. 학습 속도와 유지되는 성능을 함께 담는다. 보조 지표는 마지막 1/4 구간의 AUC와 최종 성공률이다. 길이와 step 수가 다른 과제 사이에서는 AUC의 절댓값을 비교하지 않는다.
- **통계.** 분석 단위는 seed다. paired 비교는 같은 seed의 차이를 쓰고, 95% 신뢰구간은 percentile bootstrap 10,000회로 구한다. 구간이 0을 포함하면 방향만 서술하고 우열을 주장하지 않는다.
- **범위.** Drawer 과제의 SAC는 주 비교에 포함하지 않는다. 〔메모 1〕

### 4.2 균일 배정(HER)보다 나은가

**표 5. success AUC (평균 ± 표본 표준편차, seed 1–5).** 굵은 글씨는 그 조건에서 평균이 가장 높은 방법이다.

| 과제 | backbone | HER | SABER | HGR | PER |
| --- | --- | --- | --- | --- | --- |
| FPP | DDPG | 0.539 ± 0.125 | **0.609 ± 0.038** | 0.338 ± 0.149 | 0.460 ± 0.238 |
| FPP | TD3 | 0.372 ± 0.032 | **0.442 ± 0.035** | 0.367 ± 0.034 | 0.369 ± 0.034 |
| FPP | SAC | 0.471 ± 0.079 | 0.583 ± 0.030 | 0.484 ± 0.071 | **0.690 ± 0.046** |
| DrawerOpen | DDPG | 0.207 ± 0.287 | 0.754 ± 0.044 | 0.688 ± 0.142 | **0.825 ± 0.044** |
| DrawerOpen | TD3 | 0.127 ± 0.283 | 0.362 ± 0.338 | 0.371 ± 0.343 | **0.406 ± 0.374** |
| DrawerClose | DDPG | 0.251 ± 0.030 | 0.324 ± 0.082 | **0.349 ± 0.184** | 0.308 ± 0.049 |
| DrawerClose | TD3 | 0.329 ± 0.348 | 0.549 ± 0.422 | **0.602 ± 0.305** | 0.524 ± 0.379 |

**표 6. paired AUC 차이 (SABER − 비교 방법, 95% 신뢰구간, SABER가 높은 seed 수).** 굵은 글씨는 구간이 0을 포함하지 않는 칸이다.

| 과제 | backbone | SABER − HER | SABER − HGR | SABER − PER |
| --- | --- | --- | --- | --- |
| FPP | DDPG | +0.070 [−0.016, +0.193]<br>3/5 | **+0.271 [+0.197, +0.405]**<br>5/5 | +0.149 [−0.001, +0.349]<br>3/5 |
| FPP | TD3 | **+0.071 [+0.032, +0.095]**<br>4/5 | **+0.075 [+0.065, +0.085]**<br>5/5 | **+0.073 [+0.051, +0.096]**<br>5/5 |
| FPP | SAC | **+0.112 [+0.064, +0.161]**<br>5/5 | **+0.100 [+0.029, +0.159]**<br>4/5 | **−0.106 [−0.124, −0.085]**<br>0/5 |
| DrawerOpen | DDPG | **+0.546 [+0.340, +0.741]**<br>5/5 | +0.065 [−0.047, +0.219]<br>3/5 | **−0.071 [−0.104, −0.014]**<br>1/5 |
| DrawerOpen | TD3 | +0.235 [−0.058, +0.529]<br>3/5 | −0.009 [−0.489, +0.471]<br>3/5 | **−0.045 [−0.101, −0.002]**<br>1/5 |
| DrawerClose | DDPG | **+0.073 [+0.016, +0.144]**<br>4/5 | −0.025 [−0.225, +0.132]<br>3/5 | +0.016 [−0.059, +0.094]<br>2/5 |
| DrawerClose | TD3 | +0.220 [−0.216, +0.656]<br>2/5 | −0.053 [−0.470, +0.255]<br>2/5 | +0.025 [−0.365, +0.466]<br>2/5 |

**HER와의 비교.** SABER의 평균 AUC는 일곱 조건 모두에서 HER보다 높다. 구간이 0을 포함하지 않는 것은 네 조건이다(FPP–TD3, FPP–SAC, DrawerOpen–DDPG, DrawerClose–DDPG). 나머지 세 조건(FPP–DDPG, DrawerOpen–TD3, DrawerClose–TD3)은 구간이 0을 포함하므로 방향만 보고한다. 마지막 1/4 구간의 AUC도 일곱 조건 모두에서 SABER의 평균이 높다.

**가장 큰 차이와 그 성격.** 차이가 가장 큰 조건은 DrawerOpen–DDPG다(0.207 → 0.754, 최종 성공률 0.39 → 1.00). 이 조건에서 HER는 seed 5개 가운데 3개가 학습 내내 한 번도 성공하지 못했고, SABER는 5개 모두 성공에 이르렀다. DrawerOpen의 두 조건과 DrawerClose–TD3에서는 한 실행이 과제를 풀거나 끝까지 풀지 못하는 둘로 갈린다(HER와 SABER의 seed별 최종 성공률이 모두 0이거나 0.85 이상이다). 그래서 이 조건들에서 평균의 차이는 대체로 "풀린 실행의 수"의 차이다. seed 5개로 추정한 값이라는 점을 함께 읽어야 한다(5절).

**추가 확인.** FPP–TD3는 seed를 10개로 늘려도 같은 방향이었다(+0.047 [+0.008, +0.078], 10개 중 8개에서 SABER가 높음). HER의 미래 목표 색인 방식을 바꾼 민감도 실험에서는 seed 5개의 평균 차이가 +0.067 [−0.007, +0.142]로, 방향은 같았고 구간은 0을 포함했다. seed별 값은 부록에 있다.

### 4.3 표본 추출을 바꾸는 방법과 비교하면 어떤가

PER와 HGR은 minibatch에 무엇이 들어오는지를 바꾸고, SABER는 들어온 것의 계수를 바꾼다. 개입하는 지점이 다르므로 이 비교는 같은 조건에서 변수 하나만 바꾼 대조가 아니다. 서로 다른 설계의 성능을 나란히 놓은 것이다.

- **HGR.** SABER의 평균 AUC는 FPP의 세 backbone과 DrawerOpen–DDPG에서 높고, 구간이 0을 포함하지 않는 것은 FPP의 세 조건이다. DrawerOpen–TD3와 DrawerClose의 두 조건에서는 HGR의 평균이 높으며 구간은 모두 0을 포함한다.
- **PER.** SABER의 평균은 FPP–DDPG, FPP–TD3, DrawerClose의 두 조건에서 높고, 그중 구간이 0을 포함하지 않는 것은 FPP–TD3 하나다. PER는 FPP–SAC와 DrawerOpen의 두 조건에서 높으며, 세 조건 모두 구간이 0을 포함하지 않는다.
- **지표에 따라 순서가 바뀌는 조건.** DrawerClose–TD3에서 전체 AUC는 SABER가 높고(0.549 대 0.524), 마지막 1/4 AUC는 PER가 높다(0.583 대 0.534).

정리하면, 표본 추출의 우선순위화와 손실 배정 가운데 어느 한쪽이 모든 과제·backbone·지표에서 앞서지 않는다. SABER는 PER를 대체하는 방법이 아니라 다른 지점에 개입하는 방법이다.

### 4.4 이득은 support 신호에서 오는가

4.2절의 차이가 SABER의 조회에서 오는지, 아니면 "일부 표본에 2배 가중을 준다"는 사실만으로 생기는지를 가르기 위해 대조군 네 가지를 만들었다. 각 대조군은 SABER에서 요소 하나만 바꾼다. 과제는 FPP, DrawerOpen, DrawerClose이고 backbone은 DDPG, seed는 1–5다.

**표 7. SABER − 대조군의 paired AUC 차이 (95% 신뢰구간, DDPG, seed 1–5).** 양수는 SABER가 높다는 뜻이다. 굵은 글씨는 구간이 0을 포함하지 않는 칸이다.

| 대조군 | 바꾼 것 | 유지한 것 | FPP | DrawerOpen | DrawerClose |
| --- | --- | --- | --- | --- | --- |
| Replay-Action Query | 조회에 정책 행동 대신 replay 행동을 쓴다 | context, 개수 조건, 가중 형태 | +0.011 [−0.028, +0.059] | **+0.436 [+0.121, +0.729]** | +0.049 [−0.006, +0.128] |
| Shuffled-Policy Query | minibatch 안에서 정책 행동을 섞어 표본과의 짝을 끊는다 | 정책 행동들의 집합 | +0.043 [−0.002, +0.085] | +0.105 [−0.080, +0.335] | +0.033 [−0.063, +0.119] |
| Random-Support | SABER가 정한 개수 k만큼을 minibatch 전체에서 무작위로 고른다 | 높은 가중의 개수와 가중 분포 | **+0.056 [+0.014, +0.101]** | +0.047 [−0.042, +0.136] | +0.048 [−0.004, +0.115] |
| Context-Eligible Count-Matched | 개수 조건을 통과한 표본 가운데 k개를 무작위로 고른다 | 위에 더해 context 조건 | +0.033 [−0.006, +0.076] | +0.149 [−0.042, +0.442] | +0.030 [−0.033, +0.092] |

- **방향.** 열두 칸 모두에서 SABER의 평균이 높다.
- **확실성.** 구간이 0을 포함하지 않는 것은 두 칸이다(DrawerOpen의 Replay-Action Query, FPP의 Random-Support).
- **가장 엄격한 대조군.** Context-Eligible Count-Matched는 SABER와의 차이가 "정책 행동의 칸이 차지되어 있는가" 하나만 남도록 만든 것이다. 세 과제 모두 SABER의 평균이 높지만 구간은 모두 0을 포함한다.

따라서 이 결과는 "정책 행동의 칸에 맞춘 배정이 기여한다"는 설명과 방향이 맞지만, 그것이 이득의 유일한 원인임을 확립하지는 않는다. 또한 Random-Support와 Count-Matched의 개수 k는 SABER의 규칙으로 정해지므로, 이들은 support 계산 전체를 뺀 기준선이 아니라 개수를 맞춘 대조군이다.

### 4.5 왜 support인가: 오차 기반 배정과의 비교

리뷰에서 가장 직접적인 질문은 "가중을 올릴 표본을 고르는 기준이 왜 support여야 하는가"였다. 가장 가까운 대안은 오차가 큰 표본을 고르는 것이다. 이 절은 두 실험으로 답한다. 하나는 제출본의 보충 자료에 있던 대조이고, 다른 하나는 새로 한 배정 비교다.

**제출본에 있던 대조: TD-error weighting.** 균일 replay를 유지하고 critic 손실 계수를 TD error의 크기로 정하는 대조군이다. 네 조건 모두에서 SABER의 평균 AUC가 높고, 구간은 모두 0을 포함한다.

**표 8. SABER와 TD-error weighting (평균 ± 표본 표준편차, seed 1–5).** 〔메모 10〕

| 조건 | SABER | TD-error weighting | SABER − TD-error weighting (95% 신뢰구간) |
| --- | --- | --- | --- |
| FPP–DDPG | 0.609 ± 0.038 | 0.568 ± 0.069 | +0.041 [−0.018, +0.123] |
| DrawerOpen–DDPG | 0.754 ± 0.044 | 0.715 ± 0.090 | +0.038 [−0.015, +0.091] |
| DrawerClose–DDPG | 0.324 ± 0.082 | 0.313 ± 0.098 | +0.011 [−0.079, +0.074] |
| FPP–SAC | 0.583 ± 0.030 | 0.544 ± 0.068 | +0.040 [−0.016, +0.095] |

이 대조에는 한계가 있다. TD-error weighting의 계수는 연속값이어서(오차의 0.6제곱에 비례하고 평균의 2배에서 자른다) 가중을 더 받는 표본의 수와 계수의 분포가 SABER와 다르다. 신호의 차이와 가중 형태의 차이가 섞여 있다.

**새 실험: 배정 비교.** <span class="new">신규</span> 그래서 높은 가중을 받는 **개수와 가중의 형태를 완전히 같게 두고, 어느 표본이 받는지만** 바꾼 세 방법을 비교했다.

매 업데이트에서 context의 개수 조건을 통과한 minibatch 위치의 집합을 E, 그 가운데 support-positive인 위치의 수를 k라고 하자.

| 방법 | E 안에서 높은 가중을 받는 k개 |
| --- | --- |
| SABER | support-positive인 위치 |
| Context-Eligible Random | 균일하게 무작위로 뽑은 위치 |
| TD-error Top-k | 갱신 전 TD error의 절댓값이 큰 위치 |

세 방법 모두 가중은 2 대 1이고, 평균을 1로 정규화하며, critic 손실에만 적용한다. 각 실행은 자신의 정책과 buffer에서 E와 k를 계산한다. Context-Eligible Random은 4.4절의 Context-Eligible Count-Matched와 같은 규칙이다. 이 절은 그 대조군에 오차 기반 대안을 더하고 seed를 10개로 늘린 것이다. 〔메모 2〕

**표 9. 배정 비교 (평균 ± 표본 표준편차, seed 1–10).**

| 조건 | 방법 | AUC | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG (2M) | SABER | **0.653 ± 0.248** | 0.89 | 0.89 | 9/10 |
| | Context-Eligible Random | 0.516 ± 0.359 | 0.70 | 0.70 | 7/10 |
| | TD-error Top-k | 0.535 ± 0.380 | 0.69 | 0.70 | 7/10 |
| FPP–TD3 (1M) | SABER | **0.401 ± 0.060** | 0.68 | 0.84 | 7/10 |
| | Context-Eligible Random | 0.378 ± 0.055 | 0.63 | 0.83 | 6/10 |
| | TD-error Top-k | 0.354 ± 0.034 | 0.54 | 0.63 | 2/10 |

**표 10. paired AUC 차이 (seed 1–10, bootstrap 10,000회).** 보정 구간은 두 비교에 대한 Bonferroni 97.5% 구간이다.

| 조건 | 비교 | 평균 차이 | 95% 신뢰구간 | 보정 구간 | SABER가 높은 seed |
| --- | --- | --- | --- | --- | --- |
| DrawerOpen–DDPG | SABER − Random | +0.137 | [−0.127, +0.384] | [−0.163, +0.415] | 7/10 |
| DrawerOpen–DDPG | SABER − TD-error Top-k | +0.118 | [−0.055, +0.325] | [−0.071, +0.361] | 4/10 (낮음 5, 같음 1) |
| FPP–TD3 | SABER − Random | +0.023 | [−0.016, +0.057] | [−0.021, +0.061] | 7/10 |
| FPP–TD3 | SABER − TD-error Top-k | +0.047 | **[+0.003, +0.087]** | [−0.004, +0.092] | 7/10 |

**결과.** 두 조건 모두에서 SABER의 평균 AUC가 가장 높다. 네 비교 가운데 95% 구간이 0을 포함하지 않는 것은 FPP–TD3의 TD-error Top-k 비교 하나이고, 두 비교를 보정하면 그 구간도 0을 포함한다. DrawerOpen–DDPG에서는 두 구간 모두 0을 포함하며, TD-error Top-k와의 비교는 seed별로 방향이 갈린다(높음 4, 낮음 5, 같음 1).

**두 기준은 같은 표본을 고르는가.** DrawerOpen–DDPG의 SABER 실행에서, support-positive인 위치와 TD-error 상위 k개가 겹치는 비율은 0.504였다. 무작위로 골랐을 때 기대되는 겹침은 0.427이다. 두 기준은 우연보다 조금 더 겹치지만, 고르는 표본의 절반가량이 다르다.

**이 실험이 말하는 것과 말하지 않는 것.**

- 말하는 것: support 기준은 오차 크기 기준과 다른 표본을 고르며, 개수와 가중 형태를 같게 맞춘 두 조건에서 관측된 평균은 support 쪽이 높다.
- 말하지 않는 것: support 기준이 무작위 배정이나 오차 기반 배정보다 낫다는 것. 구간의 대부분이 0을 포함한다. 또한 세 방법 모두 SABER의 조회로 E와 k를 정하므로, support 계산 전체가 필요한지를 시험한 것도 아니다. 〔메모 3〕

### 4.6 신호는 무엇을 고르는가

학습 중 minibatch를 주기적으로 기록해 ψ의 성질을 측정했다. 기록은 gradient나 표본 추출에 영향을 주지 않는다. seed 안에서 먼저 평균한 뒤 seed를 단위로 집계했다.

**표 11. support 신호의 진단 (seed 1–5).**

| 조건 | support-positive 비율 | TD error와의 상관 | 오차 상위 10%에서의 농축 | 오차 비 (positive / negative) | 한 번 갱신 뒤 오차 감소의 비 (positive / negative) |
| --- | --- | --- | --- | --- | --- |
| FPP–DDPG | 0.367 | 0.116 | 1.41배 | 1.42 | 2.39 |
| FPP–TD3 | 0.219 | 0.128 | 1.67배 | 1.62 | 3.30 |
| FPP–SAC | 0.197 | 0.143 | 1.83배 | 1.74 | 3.94 |
| DrawerOpen–DDPG | 0.417 | 0.084 | 1.38배 | 1.16 | 1.79 |
| DrawerClose–DDPG | 0.298 | 0.104 | 1.53배 | 1.42 | 2.94 |

표의 열은 왼쪽부터 다음 네 가지 질문에 답한다.

1. **신호가 한쪽으로 쏠리지 않는가.** support-positive 비율은 0.20–0.42다. 거의 항상 켜지거나 거의 항상 꺼지는 신호가 아니다.
2. **TD error의 다른 이름인가.** 아니다. support-positive 표본은 오차가 큰 쪽에 다소 많지만(상위 10%에서 1.4–1.8배), 이진 지표와 오차 크기의 상관은 0.08–0.14로 약하다. 4.5절의 겹침 측정과 같은 방향이다.
3. **가중이 의도대로 작동하는가.** target을 고정하고 critic을 한 번 갱신했을 때, support-positive 표본의 오차 감소가 negative 표본의 1.8–3.9배였다. 25개 실행 모두에서 positive 쪽의 감소가 더 컸다. 이것은 가중이 의도한 표본의 학습을 실제로 늘린다는 확인이며, 성능 이득의 원인을 보인 것은 아니다.
4. **과제의 어느 단계에서 켜지는가.** Drawer 과제에서 표본의 대부분은 서랍이 이미 열리거나 닫힌 마지막 단계에 속하는데(DrawerOpen 73.0%, DrawerClose 74.7%), 이 단계의 support-positive 비율이 가장 낮다(0.306, 0.212). 접근 단계에서는 0.745, 0.549다. SABER는 표본이 몰려 있는 마지막 단계보다 접근과 접촉 단계에 학습을 더 배정한다.

### 4.7 계산 비용

업데이트 횟수가 같다고 해서 걸리는 시간이 같은 것은 아니다. 같은 하드웨어에서 FPP–TD3의 한 구간(seed 1, 20k–100k step)을 측정했을 때 HER는 초당 124.0 step, SABER는 41.4 step을 처리했다. 학습 step 하나에 8.1 ms와 24.1 ms가 걸렸고, 차이의 대부분은 support 조회와 가중 계산(15.0 ms, SABER 전체의 62.3%)이다. 이 논문의 성능 비교는 환경 step과 업데이트 횟수를 맞춘 것이며, 같은 시간 예산에서의 비교가 아니다.

**같은 계산 시간으로 바꿔 보면.** <span class="new">신규</span> 위 측정으로 step을 계산 시간으로 환산했다(step당 시간이 학습 내내 일정하다고 가정). HER가 100만 step을 마치는 2.24시간 동안 SABER는 약 33만 step을 진행한다. SABER의 첫 평가부터 그 시각까지를 공통 시간 창으로 놓고 성공률 곡선의 정규화 면적을 비교했다.

| FPP–TD3, seed 1–5 | HER | SABER | SABER − HER (95% 신뢰구간) |
| --- | --- | --- | --- |
| 같은 step 기준 AUC (표 5, 표 6) | 0.372 | 0.442 | +0.071 [+0.032, +0.095] |
| 같은 시간 기준 AUC | 0.378 | 0.104 | **−0.274 [−0.297, −0.252]** |
| 공통 창 끝 시각의 성공률 | 0.84 | 0.28 | **−0.560 [−0.676, −0.420]** |

- 같은 시간 기준에서는 다섯 seed 모두 HER가 높다. 구간은 paired bootstrap 100,000회다.
- step당 시간의 비(SABER / HER)를 1.0부터 3.0까지 바꿔 가며 계산하면, 평균 차이가 양수인 것은 비가 1.1일 때까지다. 측정한 구현의 비는 2.99다.
- 따라서 지금의 구현에서 SABER의 이득은 step 기준의 이득이고, 계산 시간 기준의 이득이 아니다. step 기준의 이득이 시간 기준에서도 남으려면 SABER의 step당 시간이 HER의 1.1배 안쪽이어야 한다.
- HER를 100만 step 넘게 돌린 실행이 없어서, SABER가 100만 step을 마치는 시각(6.70시간)에서의 비교는 하지 않았다. 〔메모 11〕

---

## 5. 한계

- **표본 수.** 주 비교는 조건마다 seed 5개다. DrawerOpen의 두 조건과 DrawerClose–TD3는 실행이 풀리거나 끝까지 실패하는 둘로 갈려 seed 사이의 분산이 크고, 일곱 조건 가운데 세 조건의 구간이 0을 포함한다. 〔메모 4〕
- **원인의 분리.** 대조 실험(4.4, 4.5절)에서 관측 평균은 일관되게 SABER 쪽이지만 구간의 대부분이 0을 포함한다. 정책 행동의 칸에 맞춘 배정이 이득의 원인이라는 것은 확립되지 않았다.
- **조회 범위.** ψ는 살핀 후보(최대 512개) 안에서의 판정이다. FPP–TD3에서 색인 묶음 전체를 살피면 positive 비율이 0.214에서 0.519로 늘어난다(3.4절). 후보를 고르는 방식이 신호의 뜻을 바꾸며, 512가 알맞은 값이라는 근거는 제시하지 못한다.
- **수작업 context.** context의 구성과 이산화 경계는 과제마다 손으로 정했다. 다른 과제로 옮길 때 다시 설계해야 한다. 학습으로 확인한 설정 민감도는 행동 구간 수 K뿐이고, N<sub>local</sub>과 N<sub>scan</sub>은 신호의 변화만 확인했다(3.4절).
- **비용.** 현재 구현에서는 조회 때문에 학습 step당 시간이 HER의 약 3배다. 같은 계산 시간으로 비교하면 FPP–TD3에서 HER가 높다(4.7절).
- **범위.** 시뮬레이션 조작 과제 세 개와 backbone 세 개다. Drawer 과제의 SAC는 주 비교에 없다. 〔메모 1〕 또한 SABER는 replay에 없는 좋은 행동을 찾지 못하므로 탐색 문제는 다루지 않는다.
- **기존 방법과의 관계.** PER가 SABER보다 높은 조건이 세 개 있다. PAL처럼 손실 쪽에서 오차를 쓰는 방법과의 직접 비교는 본문에 없다. 〔메모 5〕

---

## 6. 결론

HER가 목표와 표본을 정한 뒤에도, 뽑힌 residual들 사이에 critic 학습을 어떻게 나눌지는 정해지지 않은 채 남는다. SABER는 이 지점에 개입한다. 같은 국소 상황에서 정책 행동의 구간이 replay에 관찰됐는지를 조회하고, 그런 표본의 critic 손실 계수를 높인다. 표본, relabeling, target, actor, 업데이트 횟수는 그대로다.

일곱 조건 모두에서 SABER의 평균 success AUC는 HER보다 높았고, 네 조건에서 구간이 0을 포함하지 않았다. 대조 실험의 방향은 support 신호가 기여한다는 설명과 맞지만 이를 확립하지는 못했다. PER, HGR과의 순위는 조건에 따라 달랐다. 손실 배정은 표본 선택과 다른 지점에 개입한다. 둘을 함께 쓴 경우는 시험하지 않았다. 어떤 조건에서 어떤 신호가 유효한지를 더 큰 표본으로 가리는 것이 다음 과제다.

---

## 부록 구성 (목록)

- A. context의 이산화 경계와 구현 세부(색인 유지, 중복 제거)
- B. 학습 설정 전체와 실행 환경
- C. seed별 결과, Hit90, 마지막 1/4 AUC, 최종 성공률
- D. FPP–TD3의 10-seed 확장과 HER 색인 방식 민감도
- E. 설정 민감도: 행동 구간 수 K, N<sub>local</sub>과 N<sub>scan</sub>의 신호 통계
- F. 대조 실험 4종의 정의와 seed별 결과, TD-error weighting의 정의, actor·critic 가중 범위
- G. 배정 비교의 프로토콜, seed별 결과, 겹침 진단
- H. 진단의 정의와 단계별 표
- I. 실행 시간 측정, 같은 계산 시간 기준의 비교
- J. 그 밖의 참고 비교(HER 없는 replay, AER, 높은 replay 비율, REDQ)

---

## 저자 메모 (본문이 아님)

정해야 하거나 영어 원고에서 조심해야 할 곳이다.

1. **Drawer SAC 문장.** AAAI 원고는 "Drawer SAC의 matched cohort가 없다"고 썼다. 지금은 리뷰 이후에 돌린 Drawer SAC 결과가 있으므로 그 문장을 그대로 쓸 수 없다. 이 초안은 "주 비교에 포함하지 않는다"로만 적었다. 부록에 넣을지, 언급하지 않을지 정해야 한다.
2. **seed 범위가 표마다 다르다.** DrawerOpen–DDPG의 SABER 평균이 표 5에서는 0.754(seed 1–5), 표 9에서는 0.653(seed 1–10)이다. 같은 조건의 값이 다르게 보이므로 표마다 seed 범위를 적었다. 리뷰어는 seed 1–10의 HER 비교를 물을 수 있다(+0.251 [−0.068, +0.544]).
3. **배정 비교의 seed 11–20.** DrawerOpen–DDPG의 같은 실험을 seed 11–20으로 돌린 결과(이 PC에만 있음)는 방향이 반대다. SABER − TD-error Top-k가 −0.301 [−0.530, −0.084]이고, seed 1–20을 합치면 −0.091 [−0.237, +0.051]이다. 본문은 seed 1–10만 쓴다. 부록에서 다룰지 정해야 한다.
4. **확장 seed.** 본문에는 AAAI 결과만 넣기로 했다. 리뷰 이후의 확장 seed 결과를 부록에 표로 넣을지는 아직 정하지 않았다.
5. **PAL, APER.** 리뷰가 요구한 비교다. 본문에는 없다. PAL은 DrawerOpen–DDPG 10쌍 결과가 `main`에 있고(SABER − PAL +0.107 [−0.153, +0.358]), FPP–TD3의 PER·HGR·PAL 비교(seed 11–30)는 12-07에 시작했다.
6. **3.3절의 수위.** 이 초안은 가설을 "성능이 더 빨리 오른다"로만 썼다. "정책 행동에서 critic이 더 정확해진다"는 표현은 쓰지 않았다. 리뷰 이후의 측정에서 지지되지 않았기 때문이다.
7. **Tail의 표현.** "최근 512개"라고 쓰지 않는다. 색인 순서의 끝이고, 정확한 최근 순서가 아니다.
8. **그림.** 그림 1은 새로 그린 초안이다(`figures/build_fig1_method.py`). AAAI 그림에 있던 pipeline 상자는 뺐다. 알고리즘 1이 같은 내용을 줄 단위로 보여 주기 때문이다. 그림 안의 글자는 영어 원고에 그대로 쓰려고 영어로 두었다. 나머지 그림(학습 곡선, seed별 차이, 배정 비교)은 아직 넣지 않았다.
9. **4.5절의 범위.** 배정 비교는 두 조건(DrawerOpen–DDPG, FPP–TD3)을 모두 넣었다. 하나만 넣을 수도 있다.
10. **표 8.** 제출본에서는 보충 자료에 있던 표다. "왜 support인가"에 답하는 자료여서 본문으로 올렸다. 빼도 4.5절은 성립한다.
11. **같은 계산 시간 비교(4.7절).** 2026-12-15에 기존 학습 곡선과 제출 보충 자료의 step당 시간으로 계산했다. 본문의 표는 seed 1–5다. seed 11–30(20쌍)도 같은 결론이다(−0.273 [−0.297, −0.254], 20개 seed 모두 HER가 높음). 그림은 seed 11–30으로 그려 두었고(`figures/fig_equal_time.png`) 아직 넣지 않았다. 리뷰가 물은 항목이고 SABER에 불리한 결과다. 본문에 둘지 부록으로 내릴지, 그림을 넣을지 정해야 한다.
12. **신호 통계(3.4절)와 민감도 실험.** 3.4절의 표는 seed 11–30의 저장본으로 계산했다. 본문에는 AAAI 결과만 넣기로 한 것과 어긋나므로 부록으로 내릴 수 있다. 학습으로 본 민감도(N<sub>scan</sub> 완료, K 진행 중, λ 예약. 모두 FPP–TD3 seed 11–30)는 아직 초안에 넣지 않았다. N<sub>scan</sub> 128 / 256 / 1024는 HER와 구별되지 않았고, 1024는 기본값보다 낮았다(−0.031 [−0.061, −0.001], 세 변형을 보정한 구간은 0 포함). K와 λ가 끝나면 부록 E와 3.4절의 K 문장을 함께 고친다. 이 결과들을 실으면 같은 seed의 HER·SABER 20쌍이 기준으로 함께 실린다(메모 4).

## 수치 출처

| 내용 | 파일 |
| --- | --- |
| 표 5, 표 6 | `paper/supplementary_artifacts/primary_seed_results/aggregate_metrics.csv`, `paired_statistics.csv` |
| 표 7 | `paper/supplementary_artifacts/mechanism_controls_ddpg/paired_statistics.csv` |
| 표 9, 표 10, 겹침 | `origin/main`의 `ICML_27/experiments/draweropen_ddpg_saber_vs_random_vs_td_topk/`와 `fpp_td3_saber_vs_random_vs_td_topk/`의 `results/outputs/analysis/report.json`, `extended_summary.json` |
| 표 8 | `paper/tables/supplementary_td_error_weighting_table.tex` (제출 보충 자료의 표) |
| 표 11 | `paper/supplementary_artifacts/technical_supplement/diagnostic_cohort_summary.csv` (seed 1–5 행), `paper/supplementary_artifacts/phase_seed_results/phase_cohort_counts.csv` (primary) |
| 3.4절의 actor·critic 가중 범위, K 민감도 | `paper/tables/supplementary_actor_scope_table.tex`, `supplementary_action_bin_sensitivity_table.tex` |
| 4.2절의 10-seed 확장, 색인 민감도 | `experiment_FPP/paper_artifacts/fpp_td3_her_vs_saber_n10_1m/`, `fpp_td3_inclusive_future_her_sensitivity_1m/` |
| 3.4절의 N<sub>local</sub>·N<sub>scan</sub> 신호 통계 | `ICML2027/paper_artifacts/fpp_td3_offline_analyses_20261215/analysis_nlocal.json`. 규칙은 `ICML2027/experiments/fpp_td3_offline_analyses_20261215/PROTOCOL_ko.md` 3절 |
| 4.7절의 step당 시간 | `paper/technical_supplement.tex`의 실행 시간 측정. 초당 step 수는 `paper/supplementary_artifacts/technical_supplement/runtime_summary.csv`의 `dedicated` 행 |
| 4.7절의 같은 계산 시간 비교 | `ICML2027/paper_artifacts/fpp_td3_offline_analyses_20261215/analysis_equal_time.json`의 `seeds1_5`. 규칙은 `ICML2027/experiments/fpp_td3_offline_analyses_20261215/PROTOCOL_ko.md` 4절 |

- DrawerOpen–DDPG의 진단 수치는 제출 PDF와 결과 파일의 값(0.417, 1.16, 1.79, 73.0%, 0.306)을 썼다. `paper/main_final.tex`의 값은 낡았다.
- DrawerClose–DDPG의 SABER − HER 구간 상한은 결과 파일의 값(0.144)을 썼다. 제출 PDF에는 0.143으로 적혀 있다.
- 표 8, actor·critic 가중 범위, K 민감도, 4.7절의 수치는 제출 보충 자료의 표와 본문에서 옮겼다. 결과 파일의 칸까지는 추적하지 않았다.
