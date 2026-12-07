# SABER: 희소 보상 사후 경험 재생을 위한 지지 기반 적응형 벨만 오차 재가중

AAAI-27 최종 제출본 한국어판 · 원문 표기: 익명 제출

[제출 PDF](SABER_Support_Conditioned_Adaptive_Bellman_Error_Reweighting.pdf) · [LaTeX 원문](main_final.tex)

> 가독성 검토를 위한 본문 번역이다. 원문의 절 순서, 수식 번호, 실험 결과와 결론을 유지했다. 보충자료와 제출 이후의 후속 실험은 이 번역에 포함하지 않았다.

## 초록

사후 경험 재생(Hindsight Experience Replay, HER)은 실제로 달성한 목표로 다시 라벨링하여, 실패한 궤적을 목표 조건부 학습 데이터로 바꾼다. 기존 확장 연구가 주로 목표 선택, 리플레이 샘플링, 타깃 구성 방식을 수정한 것과 달리, 우리는 재라벨링과 샘플링이 고정된 이후에 크리틱 손실의 가중치를 어떻게 배분할지 연구한다. SABER는 국소 리플레이 지지를 이용해 벨만 잔차 제곱의 가중치를 적응적으로 바꾸는 크리틱 전용 학습 목적함수다. 어떤 전이의 상태·목표·잔여 길이(horizon) 문맥에 충분한 경험이 있고, 그 안에서 현재 정책과 일치하는 행동이 관찰되면 그 전이에 더 큰 가중치를 부여한다. 현재 정책이 제안한 행동은 지지 여부를 조회하는 데에만 사용하며, 벨만 회귀는 여전히 리플레이에 저장된 행동에서 수행한다.

SABER는 HER 재라벨링, 균일 리플레이, 액터 업데이트, 벨만 타깃, 신경망 구조, 환경 스텝당 업데이트 비율(UTD)을 바꾸지 않는다. FetchPickAndPlace에서 UTD=1로 맞춰 학습했을 때, DDPG·TD3·SAC의 정규화 성공률 AUC가 0.070~0.112 향상되었다. DrawerOpen의 DDPG에서는 평균 AUC가 0.207에서 0.754로, 평균 최종 성공률이 0.390에서 1.000으로 증가했다. 통제 비교, 제거 실험, 진단을 통해 SABER를 다른 손실 가중치 배분 방식과 구별하고 그 지지 신호의 특성을 분석했다. 이 결과는 HER 파이프라인이나 업데이트 예산을 바꾸지 않고도, HER 이후의 크리틱 손실 재가중이라는 별도의 설계 선택으로 성능을 크게 높일 수 있음을 보여준다.

## 1. 서론

희소 보상 목표 조건부 강화학습의 핵심 과제는 성공 궤적이 드물 때에도 유용한 학습 신호를 얻는 것이다. HER는 실패한 경험의 목표를 실제로 달성한 목표로 바꿔 이 문제에 대응한다(Andrychowicz 외, 2017). 하지만 표준 HER 액터–크리틱은 샘플링과 재라벨링이 고정된 뒤, 뽑힌 모든 벨만 잔차에 같은 계수를 부여한다. 이 균일한 목적함수는 오프폴리시 액터–크리틱의 구조적 불일치를 반영하지 않는다. 크리틱은 과거 리플레이 행동에서 학습하는 반면, 액터는 현재 정책이 제안하는 행동에서의 크리틱 값을 이용해 업데이트되기 때문이다.

따라서 어떤 표본의 잔차가 액터 업데이트와 얼마나 관련되는지는 액터가 지금 제안하는 행동 주변에 리플레이 경험이 얼마나 있는지에 따라 달라질 수 있다. 벨만 오차가 비슷한 두 재라벨링 표본을 생각해 보자. 한 표본의 상태·목표·잔여 길이 문맥에서는 리플레이에 현재 정책 행동과 같은 국소 행동 영역에 속하는 행동이 있지만, 다른 표본의 문맥에서는 그렇지 않다. 두 잔차를 똑같이 다루면 국소 지지의 이러한 관찰 가능한 차이를 반영하지 못한다. 그렇다고 지지가 확인되지 않은 표본을 제거해야 한다거나, 지지가 가치의 정확도나 불확실성을 추정한다는 뜻은 아니다. 여기서 제안하는 원칙은 더 제한적이다. 샘플링된 전이와 벨만 타깃을 모두 유지하면서, 액터가 크리틱을 조회하는 행동 근처에 리플레이 근거가 있는 표본에 상대적으로 더 많은 크리틱 학습 비중을 배분한다.

![그림 1. HER 이후의 국소 지지 조회와 크리틱 가중치 배분](figures/saber_pipeline_weighting.png)

**그림 1.** SABER는 동일 문맥에서 현재 정책 행동을 지지하는 리플레이가 있는지 조회하여 HER 이후 크리틱 잔차의 가중치를 조정한다. 모든 표본을 유지한다.

우리는 HER 이후에 적용하는 크리틱 전용 목적함수인 SABER(Support-Conditioned Adaptive Bellman Error Reweighting)를 제안한다. SABER는 이산화된 상태·목표·잔여 길이 문맥이 같은 리플레이 행동 중 현재 정책 행동과 같은 구간(bin)에 속하는 행동이 있는지 검사한다. 지지가 확인된 표본의 잔차에 더 큰 가중치를 주고, 미니배치 평균 가중치가 1이 되도록 정규화한다. 현재 정책 행동은 지지 조회에만 사용하고, 회귀는 그대로 리플레이 행동에서 수행한다. 재라벨링, 리플레이 샘플링, 보상, 벨만 타깃, 액터 최적화, 신경망 구조, 업데이트 예산은 바뀌지 않는다. 어떤 전이를 미니배치에 넣을지 바꾸는 리플레이 우선순위화와 달리, SABER는 미니배치 구성을 유지하고 샘플링과 재라벨링 이후에 크리틱 잔차의 계수만 바꾼다.

동일 조건으로 비교한 일곱 과제·백본 조합 모두에서 표준 HER보다 평균 정규화 성공률 AUC가 높았으며, 그중 네 조합에서는 쌍별 신뢰구간이 0을 제외했다. FetchPickAndPlace에서는 DDPG·TD3·SAC 모두에서 개선이 관찰되었다. DrawerOpen의 DDPG에서는 평균 AUC가 0.207에서 0.754로 올라 개선 폭이 특히 컸다. 진단 결과, TD 오차가 큰 표본에서 지지 양성 표본이 상대적으로 많이 나타나지만, 지지 신호를 TD 오차만으로 환원할 수는 없다. 지지 양성 표본은 크리틱을 한 번 업데이트한 뒤 잔차도 일관되게 더 크게 감소했다. 한편 HGR 및 PER와 비교한 순위는 과제와 백본에 따라 달랐다. 따라서 SABER는 리플레이 우선순위화를 언제나 대체하는 방법이 아니라, 손실을 배분하는 별도의 방식이다.

기여는 다음 세 가지다.

- HER 이후 크리틱 손실의 가중치 배분을 목표 선택, 리플레이 우선순위화, 타깃 구성과 구별되는 설계 선택으로 정식화한다.
- HER 파이프라인을 바꾸지 않고 현재 정책 행동에 대한 국소 지지로 벨만 잔차를 재가중하는 크리틱 전용 목적함수 SABER를 제안한다.
- DDPG·TD3·SAC에서 동일 조건의 기준 방법, 통제 변형, 메커니즘 진단을 통해 SABER를 평가하고, 개선과 과제별 한계를 함께 밝힌다.

## 2. 관련 연구

보편 가치 함수 근사기(Universal Value Function Approximators)는 목표 간 일반화를 정식화하며(Schaul 외, 2015), 최근 연구에서는 목표 재라벨링이 표본 효율을 높이는 조건을 이론적으로 분석했다(Zheng 외, 2024). HER에 대한 여러 연구는 학습 과정의 서로 다른 단계를 수정한다. Hindsight Goal Generation(HGG)은 단기 도달 가능성과 원하는 목표를 향한 진전 사이의 균형을 맞추는 목표를 생성한다(Ren 외, 2019). Curriculum-Guided Hindsight Experience Replay(CHER)는 목표의 근접성과 가상 목표의 다양성을 고려한 커리큘럼으로 사후 경험을 선택한다(Fang 외, 2019). Energy-Based Prioritization(EBP)은 물체 궤적의 에너지로 에피소드에 우선순위를 부여한다(Zhao와 Tresp, 2018). Hindsight Goal Ranking(HGR)은 시간차(TD) 오차에 따라 에피소드와 전이·미래 목표 쌍 모두에 우선순위를 부여하고, 두 단계의 중요도 보정을 적용한다(Luu와 Yoo, 2021). Multi-Step Hindsight Experience Replay(MHER)는 재라벨링된 다단계 리턴을 사용한다(Yang 외, 2023). ARCHER는 사후 재라벨링 보상의 크기를 조정하고(Lanka와 Wu, 2018), USHER는 확률적 환경에서 사후 재라벨링이 유발하는 가치 편향을 보정한다(Schramm 외, 2023).

일반적인 리플레이 방법은 HER와 독립적으로 어떤 경험을 더 활용할지 조정한다. Prioritized Experience Replay(PER)는 TD 오차를 기준으로 표본을 추출하고 중요도 보정을 적용한다(Schaul 외, 2016). 적절한 변환을 적용하면 비균일 샘플링과 균일 샘플링에서의 손실 함수가 같은 기대 기울기를 만들 수 있다(Fujimoto, Meger와 Precup, 2020). Regret Minimization Experience Replay는 벨만 오차, 현재 정책과의 일치 정도, 가치의 정확도를 바탕으로 우선순위를 도출한다(Liu 외, 2021). Attentive Experience Replay(AER)는 에이전트의 현재 상태와 얼마나 유사한지를 기준으로 전이를 선택한다(Sun, Zhou와 Li, 2020). Remember and Forget for Experience Replay(ReF-ER)는 현재 정책과 크게 동떨어진 표본의 영향을 줄이면서, 액터가 리플레이 행동에 가까워지도록 정규화한다(Novati와 Koumoutsakos, 2019).

행동 지지는 오프라인 강화학습에서도 중요하다. BCQ는 정책 행동을 배치의 행동 분포에 가깝게 제한하고, BEAR는 지지를 일치시키는 방식으로 벨만 백업에 사용하는 행동을 제한하며, CQL은 분포 밖 행동에 대한 가치를 보수적으로 정규화한다(Fujimoto, Meger와 Precup, 2019; Kumar 외, 2019, 2020). 반면 SABER는 HER와 함께 온라인으로 학습하며, 액터나 벨만 타깃을 제한하지 않고 리플레이 행동에서 계산한 잔차의 계수를 배분할 때만 국소 지지를 사용한다.

보다 직접적으로 관련되는 크리틱 재가중 방법들은 서로 다른 신호를 학습한다. Experience Replay with Likelihood-Free Importance Weights는 리플레이 분포에 대한 현재 정책 분포의 밀도 비율을 추정한다(Sinha 외, 2022). Distribution Correction(DisCor)은 추정한 타깃 정확도에 따라 표본을 재가중한다(Kumar, Gupta와 Levine, 2020). ReenGAGE는 목표 조건부 크리틱 학습에 기울기 기반 지식 증류를 추가한다(Levine과 Feizi, 2023). 이 방법들과 비교할 때 SABER의 차이는 실제로 개입하는 지점과 지지 신호에 있다. HER 재라벨링과 리플레이 샘플링이 고정된 뒤 미니배치 구성, 보상, 타깃, 액터 목적함수를 유지하고, 별도로 학습하지 않는 표본별 현재 정책 행동 지지 판정을 크리틱 손실 계수에만 사용한다. 밀도 비율, 타깃 오차 모델, 보조 타깃은 사용하지 않는다.

## 3. SABER

### 3.1 문제 정식화와 HER 이후의 크리틱 손실 배분 문제

유한 길이의 목표 조건부 마르코프 결정 과정 $\mathcal M=(\mathcal S,\mathcal A,\mathcal G,P,r,\gamma,H)$을 고려한다. 시점 $t$에서 환경 상태는 $s_t\in\mathcal S$이며, 에이전트는 관측 $o_t=\omega(s_t)$를 받는다. 원하는 목표는 $g\in\mathcal G$다. 목표 조건부 입력은 $x_t=(o_t,g)$이며, 정책과 크리틱은 각각 $\pi_\theta(a\mid x)$와 $Q_{\phi_k}(x,a)$로 표기한다. $m:\mathcal S\rightarrow\mathcal G$는 상태를 그 상태에서 달성한 목표에 대응시키는 함수다. 환경은 다음과 같은 희소 목표 조건부 보상을 제공한다.

$$
r(s_t,a_t,s_{t+1},g)=
\begin{cases}
0, & d\!\left(m(s_{t+1}),g\right)\leq\epsilon_g,\\
-1, & \text{otherwise}.
\end{cases}
\tag{1}
$$

성공 궤적이 드물면 원래의 희망 목표로 수집한 리플레이에는 성공에서 직접 얻는 학습 신호가 거의 없다.

한 에피소드에 상태 $s_0,\ldots,s_T$가 있고 전이의 인덱스는 $t=0,\ldots,T-1$이라 하자. 우리가 구현한 미래 목표 HER(Andrychowicz 외, 2017)에서는 재라벨링 대상으로 뽑힌 전이에 대해, 뒤에 저장된 전이 $u$를 하나 추출하고 그 전이의 다음 상태에서 달성한 목표를 사용한다.

$$
\begin{aligned}
u &\sim \operatorname{Unif}\{t+1,\ldots,T-1\},\\
\tilde g_i &= m(s_{u+1}),\\
\tilde r_i &= r(s_t,a_t,s_{t+1},\tilde g_i).
\end{aligned}
\tag{2}
$$

선택할 수 있는 미래 전이가 없거나 어떤 전이가 재라벨링 대상으로 뽑히지 않으면 원래의 희망 목표를 유지한다. 최종 신경망 입력은 $x_i=(o_i,\tilde g_i)$와 $x_i'=(o_i',\tilde g_i)$다. 백본 $\mathsf A$에서 재라벨링과 보상 재계산 이후의 표준 벨만 타깃을 $y_i^{\mathsf A}$라 하자. 크리틱 $k$에 대해 리플레이 행동에서 계산하는 벨만 잔차는 다음과 같다.

$$
\delta_{ik}=Q_{\phi_k}(x_i,a_i^r)-y_i^{\mathsf A}.
\tag{3}
$$

여기서 $a_i^r$은 리플레이에 저장된 행동이다. 균일하게 샘플링하여 재라벨링한 미니배치 $B$가 주어졌을 때, 표준 HER 크리틱 목적함수는 다음과 같다.

$$
\mathcal L_Q^{\mathrm{HER}}=
\frac{1}{|B|}\sum_{i\in B}\sum_{k=1}^{n_Q}\delta_{ik}^2.
\tag{4}
$$

따라서 리플레이 샘플링과 재라벨링이 고정되면, 뽑힌 모든 잔차에 동일한 명시적 계수가 붙는다.

HER는 학습에 어떤 목표와 보상을 쓸지 정하지만, 그렇게 얻은 미니배치 안에서 잔차마다 크리틱의 학습 비중을 어떻게 배분할지는 정하지 않는다. 이 빈틈은 오프폴리시 액터–크리틱 학습에서 중요할 수 있다. 크리틱은 리플레이 행동 $a_i^r$에서 벨만 타깃에 회귀하지만, 액터는 현재 정책 행동 $a_i^\pi$에서 크리틱을 조회해 정책을 개선하기 때문이다. 그 조회 행동 근처에 리플레이 근거가 어느 정도 있는지는 관측으로 구성한 상태·목표 문맥에 따라 다를 수 있다. 그래서 우리는 재라벨링된 미니배치와 벨만 타깃을 고정한 채, $a_i^\pi$에 대한 관찰 가능한 국소 리플레이 지지를 크리틱 손실 가중치 배분에 사용할 수 있는지 묻는다.

이 질문에는 리플레이 근거와 리플레이 기반 크리틱 목적함수가 모두 필요하므로, SABER는 리플레이 기반 오프폴리시 액터–크리틱 학습을 대상으로 한다. 이를 세 가지 대표 연속 제어 백본에 적용한다. DDPG는 결정론적 액터와 하나의 크리틱을 사용한다(Lillicrap 외, 2016). TD3는 결정론적 액터, 두 개의 크리틱, 타깃 정책 평활화, 지연된 액터 업데이트를 사용한다(Fujimoto, van Hoof와 Meger, 2018). SAC는 엔트로피로 정규화하는 확률적 액터와 두 개의 크리틱을 사용한다(Haarnoja 외, 2018). 이 백본들은 각각 대표적인 결정론적·확률적 오프폴리시 구조이며, SABER에 필요한 리플레이 기반 크리틱 업데이트를 포함한다. SABER는 각 백본의 벨만 타깃, 부트스트랩 규칙, 액터 목적함수를 그대로 유지한다.

### 3.2 SABER 개요와 개입 지점

SABER는 표본별 크리틱 손실을 정하는 목적함수이며, 신경망 계층이나 리플레이 샘플러가 아니다. 그림 1처럼 균일 리플레이, HER 재라벨링, 보상 재계산, 타깃 구성을 마친 뒤 크리틱 손실을 하나의 값으로 집계하기 전에 적용한다. 각 재라벨링 표본에 대해, 문맥이 같은 리플레이 행동이 현재 정책 행동의 구간을 점유하는지 조회한다. 여기서 얻은 정규화 가중치를 원래 리플레이 행동에서의 벨만 잔차에 적용한다. 샘플링된 전이, 재라벨링된 목표, 보상과 타깃은 모두 그대로 유지한다.

### 3.3 현재 정책 행동에 대한 국소 지지

표본 $i$에 대해, SABER는 에이전트가 관측한 입력에서 과제별 이산 상태·목표·잔여 길이 문맥을 구성한다. 이를 전체 지지 문맥 키로 나타낸다.

$$
c_i=C(o_i,\tilde g_i,h_i).
\tag{5}
$$

여기서 $h_i$는 남은 길이(remaining horizon)다. 이 문맥에서 '상태'는 시뮬레이터만 아는 상태 $s_i$가 아니라 관측 $o_i$에서 얻는 과제 관련 상태 특징을 가리킨다. 4절에서 평가한 조작 과제의 전체 키는 과제의 진행 단계, 에이전트와 물체의 상호작용, 목표를 기준으로 한 기하 관계, 그리퍼 상태, 남은 길이를 요약한다. 구체적으로 FetchPickAndPlace에서는 조작 단계, 손과 물체 사이의 거리, 물체와 목표 사이의 거리, 물체 높이, 그리퍼가 벌어진 간격, 남은 길이를 사용한다. Drawer 과제에는 상호작용 단계, 손과 손잡이 사이의 거리, 손잡이와 목표 사이의 거리, 서랍이 열리는 축 위에서의 손잡이 위치, 그리퍼 상태, 남은 길이를 사용한다. 이 특징들은 과제별로 정해 둔 구간을 이용해 이산화한다.

조회 비용을 제한하기 위해 먼저 전체 키의 구성 요소 중 일부로 만든 저차원 **간이 검색 키** $C^{\mathrm{ret}}(o,h)$를 사용한다. 이 키는 후보 리플레이 슬롯을 가져오는 데에만 쓰인다. $\mathbf J_i^{\mathrm{ret}}$은 질의의 간이 검색 키에 대해 관리되는 인덱스가 반환하는, 현재 유효하고 중복이 없는 슬롯의 순서 있는 목록이다. 인덱스 순서에 따라 무효 항목과 중복 슬롯 식별자를 제거하고, 유효한 첫 등장을 남긴다. SABER는 최대 $N_{\mathrm{scan}}$개의 후보를 검사한다.

$$
S_i=\operatorname{Tail}_{N_{\mathrm{scan}}}\!\left(\mathbf J_i^{\mathrm{ret}}\right),
\qquad |S_i|\leq N_{\mathrm{scan}}.
\tag{6}
$$

목록의 끝은 인덱스가 유지하는 결정적인 순서에서의 끝이며, 시간상 가장 최근이라는 뜻은 아니다. 간이 검색 키는 인덱싱에 쓰는 장치이지 지지 기준 그 자체가 아니다. 후보에는 다음과 같이 전체 지지 문맥 키를 이용한 필터를 적용한다.

$$
I_i=\left\{j\in S_i:C(o_j,\tilde g_i,h_j)=C(o_i,\tilde g_i,h_i)\right\}.
\tag{7}
$$

이 등식은 각 구성 요소가 정확히 같은지를 나타낸다. 후보의 이산화된 전체 키에서 모든 구성 요소가 질의의 대응 요소와 일치하는 경우에만 후보를 남긴다. 비교 양쪽에 질의의 재라벨링 목표 $\tilde g_i$를 사용하므로, 후보가 원래 저장하고 있던 희망 목표로 문맥을 맞추지 않는다.

행동의 각 차원을 환경에서 허용하는 범위에 맞춰 정규화하고 $K$개 구간으로 나눈다. 여기서 $b_K(a)$는 이렇게 얻은 다차원 행동 구간을 뜻하며, $\mathcal U_i$는 국소 문맥에서 리플레이 행동이 점유하는 구간의 집합이다.

$$
\mathcal U_i=\left\{b_K(a_j^r)\mid j\in I_i\right\}.
\tag{8}
$$

$n_i=|I_i|$라 하면 SABER의 지지 지시변수는 다음과 같다.

$$
\psi_i=
\mathbf 1\!\left\{n_i\geq N_{\mathrm{local}}\right\}
\mathbf 1\!\left\{b_K(a_i^\pi)\in\mathcal U_i\right\}.
\tag{9}
$$

첫째 조건은 국소 문맥에 경험이 충분해야 함을 뜻한다. 둘째 조건은 그 문맥에서 현재 정책 행동이 속한 구간이 관찰되었는지 검사한다. 주요 실험의 설정은 다음과 같다.

$$
K=5,\qquad N_{\mathrm{scan}}=512,\qquad N_{\mathrm{local}}=4.
\tag{10}
$$

DDPG와 TD3는 결정론적 액터의 행동을 $a_i^\pi$로 사용한다. SAC는 지지 조회에서만 액터 평균에 스쿼싱을 적용한 결정론적 행동을 사용하며, 표준 액터 목적함수와 타깃에서는 확률적으로 추출한 행동을 유지한다. 이 지시변수는 Q값이나 TD 오차를 사용하지 않는다. 행동 구간 점유 여부를 확인하는 이진 검사이며, 벨만 잔차 계산에서 $a_i^r$을 현재 정책 행동으로 바꾸지 않는다.

### 3.4 정규화된 크리틱 전용 목적함수와 백본 통합

SABER는 표본마다 다음 원시 가중치를 부여한다.

$$
w_i^{\mathrm{raw}}=1+\lambda_S\psi_i.
\tag{11}
$$

이 가중치를 미니배치 평균으로 나누어 정규화한다.

$$
\bar w_B=\frac{1}{|B|}\sum_{j\in B}w_j^{\mathrm{raw}},
\qquad
\Omega_i=\frac{w_i^{\mathrm{raw}}}{\max(\epsilon_w,\bar w_B)}.
\tag{12}
$$

여기서 $\epsilon_w=10^{-8}$은 수치 계산을 위한 안전장치다. 평가에 사용한 모든 변형에서 원시 가중치가 1 이상이므로 실제 계산에는 영향을 주지 않는다. 주요 방법의 설정은 $\lambda_S=1$이다. 따라서 지지가 확인된 표본과 확인되지 않은 표본의 원시 가중치는 각각 2와 1이다. 지지 양성 표본 비율을 $p_B=|B|^{-1}\sum_{i\in B}\psi_i$라 하면 다음과 같다.

$$
\Omega_i=
\begin{cases}
\dfrac{1+\lambda_S}{1+\lambda_S p_B}, & \psi_i=1,\\[2mm]
\dfrac{1}{1+\lambda_S p_B}, & \psi_i=0.
\end{cases}
\tag{13}
$$

이 식은 가중치 배분이 어떻게 달라지는지 보여준다. 지지 양성 표본에는 상대적으로 큰 가중치를 주고, 지지 음성 표본도 양의 가중치로 업데이트에 남겨 두며, 미니배치의 평균 계수는 1로 유지한다. 모든 표본의 지시변수가 같은 값을 가지면 정규화 결과 모든 표본에서 $\Omega_i=1$이 된다.

SABER의 크리틱 목적함수는 다음과 같다.

$$
\mathcal L_Q^{\mathrm{SABER}}=
\frac{1}{|B|}\sum_{i\in B}\Omega_i\sum_{k=1}^{n_Q}\delta_{ik}^{2}.
\tag{14}
$$

DDPG에서는 $n_Q=1$, TD3와 SAC에서는 $n_Q=2$다. 두 크리틱을 사용하는 백본에서는 두 잔차 제곱에 같은 $\Omega_i$를 적용한다. 따라서 SABER는 표본, 타깃, 보조 손실을 추가하지 않고, 기존 잔차의 기울기 항에 붙는 상대 계수만 바꾼다. 평균을 1로 맞추는 정규화는 계수의 평균을 제어한다. 가중치가 잔차의 크기와 상관될 수 있으므로, 이 정규화가 손실의 수치나 기울기 노름을 그대로 유지한다는 뜻은 아니다.

주요 변형에서는 크리틱에만 가중치를 적용한다.

$$
\mathcal L_\pi^{\mathrm{SABER}}=\mathcal L_\pi^{\mathsf A}.
\tag{15}
$$

HER 이후 벨만 손실 가중치 배분의 효과를 분리하기 위해 크리틱에만 가중치를 준다. 액터에도 가중치를 적용할 수 있지만, 그러면 또 하나의 학습 목적함수를 바꾸게 된다. 따라서 DDPG, TD3, SAC의 기존 액터 업데이트 규칙을 유지한다. 이것이 크리틱에만 가중치를 적용하는 편이 성능상 최적이라는 뜻은 아니다.

SABER의 한 번의 업데이트는 다음과 같이 진행된다. 리플레이에서 전이를 균일하게 뽑고, 미래 목표 HER를 적용하여 보상을 다시 계산한다. 백본의 기존 벨만 타깃을 만든 뒤 현재 정책 행동의 국소 지지를 조회하고, $\psi_i$, $w_i^{\mathrm{raw}}$, $\Omega_i$를 계산한다. $\mathcal L_Q^{\mathrm{SABER}}$로 크리틱을 업데이트한 다음, 백본의 기존 액터 및 타깃 신경망 업데이트를 수행한다. HER 확률, 리플레이 샘플링, 신경망 구조, 옵티마이저, 탐색 과정, 벨만 타깃, UTD는 변하지 않는다.

마지막으로 지지 양성은 구간 점유 여부를 나타내는 이진 대리 지표이지, 행동 밀도, 불확실성, 타깃 정확도, 타깃 분산의 추정값은 아니다. SABER는 $a_i^\pi$에서 크리틱을 회귀시키거나, 탐색 방식을 바꾸거나, 리플레이에 없는 유용한 행동을 찾아내지 않는다.

## 4. 실험

### 4.1 공통 실험 절차

**과제, 비교 조합, 학습 절차.** 다중 목표 로봇 벤치마크(Plappert 외, 2018)의 FetchPickAndPlace-v4(FPP, 에피소드 길이 50, 환경 스텝 100만)를 DDPG·TD3·SAC로 평가한다. Meta-World(Yu 외, 2020)의 DrawerOpen 및 DrawerClose(에피소드 길이 200, 환경 스텝 200만)는 DDPG·TD3로 평가한다. 주요 비교에서는 시드 1–5를 방법 간에 짝지어 사용하고, 3절에 정의한 미래 목표 재라벨링 규칙과 명목 재라벨링 확률 $p_{\mathrm{HER}}=0.8$, UTD=1을 적용한다. 동일 조건의 HER와 SABER는 같은 리플레이 및 재라벨링 코드를 사용하므로, 의도한 차이는 표본별 크리틱 손실 계수뿐이다. Drawer 과제의 SAC에서는 완전한 HER–SABER 쌍별 비교 결과가 없어 관련 주장을 하지 않는다. 당시 확보된 DrawerOpen SAC+HER는 다섯 시드 모두 성공률이 0에 머물렀고, 짝을 이루는 SABER 실행과 DrawerClose SAC 결과는 수집되지 않았다. 희소 보상은 HER(Andrychowicz 외, 2017)를 따르며, 각 백본의 타깃과 정책 업데이트는 DDPG(Lillicrap 외, 2016), TD3(Fujimoto, van Hoof와 Meger, 2018), SAC(Haarnoja 외, 2018)를 따른다. 과제와 백본이 같은 쌍별 비교에서는 공통 연속 제어 설정을 고정하고 방법별로 다시 튜닝하지 않았다. 세부 설정값, 구현, 실행 이력은 보충자료에 제시한다.

![그림 2. 왼쪽부터 FetchPickAndPlace, DrawerOpen, DrawerClose](figures/experimental_task_panels.png)

**그림 2.** 실험 과제를 보여주기 위해 시뮬레이터에서 렌더링한 예시다. 각 패널은 평가 롤아웃을 보여주는 것이 아니다.

**평가와 통계.** 체크포인트마다 정책을 결정론적으로 실행해 20개 에피소드에서 평가한다. 쌍별 분석에는 양쪽에 정확히 같은 평가 스텝만 사용하며, 평활화, 보간, 결측값 대체를 하지 않는다. 공통 평가 구간 전체의 정규화 성공률 AUC를 주요 지표로 사용한다. 이 지표는 상호작용 예산을 고정한 상태에서 학습 속도와 성능 유지 정도를 함께 반영한다. 마지막 4분기 성공률 AUC는 학습 후반부의 보조 지표다. 환경 스텝 예산의 마지막 25%, 즉 FPP에서는 75만~100만, Drawer 과제에서는 150만~200만 스텝에 같은 정규화 사다리꼴 적분을 적용한다. 최종 성공률도 보조 지표다. Hit90(성공률이 처음으로 $0.9$ 이상인 체크포인트)과 거기에 도달한 시드 수는 보충자료에 제시한다. 시드 평균과 표본 표준편차를 보고한다. 쌍별 비교에는 같은 시드의 결과 차이와 10,000회 재표집한 백분위 부트스트랩 95% 신뢰구간을 사용한다. 에피소드 길이나 학습 예산이 다른 과제 간에는 AUC 절대값을 비교하지 않는다.

### 4.2 주요 비교

**비교 설정.** HER는 목표 재라벨링으로 학습 신호가 희소한 문제를 다룬다. 학습 비중은 파이프라인의 여러 단계에서 다시 배분할 수 있다. HGR은 TD 오차로 에피소드와 전이·미래 목표 쌍에 우선순위를 부여하고 두 단계의 중요도 보정을 적용한다(Luu와 Yoo, 2021). PER는 TD 오차 우선순위에 따라 리플레이 전이를 샘플링하고, 학습에 따라 강도를 조정하는 중요도 보정을 적용한다(Schaul 외, 2016). SABER는 이 두 선택을 그대로 유지하고, 샘플링과 재라벨링을 마친 미니배치 안에서 크리틱 손실 계수만 바꾼다. 따라서 각 방법이 개입하는 HER 액터–크리틱 파이프라인의 지점은 서로 다르다.

균일 리플레이 아래에서 지지 기반과 TD 오차 기반 크리틱 손실 가중치를 비교한 추가 DDPG 및 SAC 통제 실험은 보충자료에 보고한다. AER(Sun, Zhou와 Li, 2020), 높은 리플레이 비율의 HER, REDQ-HER 변형(Chen 외, 2021; Hiraoka, 2023)은 HER 사용 여부, 업데이트 예산 또는 신경망 구조도 바꾸므로, 규모 확장에 관한 보조 비교로 보충자료에 둔다.

표 1은 모든 과제·백본 조합의 최종 성공률, 전체 구간 성공률 AUC, 마지막 4분기 성공률 AUC를 요약한다. 학습 속도와 신뢰성을 보완하는 지표인 Hit90과 도달 시드 수는 보충자료에 제시한다. 그림 3은 세 백본에서 FPP 학습의 진행 양상을 보여준다.

**표 1.** 시드 1–5를 짝지어 수행한 HER 이후의 주요 비교(평균 ± 표본 표준편차). 최종 성공률은 마지막 체크포인트에서의 성공률이다. AUC와 FQ-AUC는 각각 전체 구간과 마지막 4분기의 정규화 성공률 AUC다. 마지막 열은 같은 시드에서 SABER의 전체 구간 AUC에서 HER의 값을 뺀 쌍별 차이와 10,000회 재표집한 백분위 부트스트랩 95% 신뢰구간을 표시한다. 각 과제·백본 조합에서 지표별 평균이 가장 높은 값은 동률을 포함해 굵게 표시했다. 모든 방법에 HER가 포함되므로 반복되는 HER+ 접두어는 생략했다.

| 과제 | 백본 | 방법 | 최종 성공률 | AUC | FQ-AUC | HER 대비 ΔAUC (95% CI) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| FPP | DDPG | **SABER (제안 방법)** | **0.960 ± .042** | **0.609 ± .038** | **0.961 ± .014** | +0.070 [−0.016, 0.193] |
| FPP | DDPG | HER | 0.940 ± .042 | 0.539 ± .125 | 0.910 ± .101 | |
| FPP | DDPG | HGR | 0.540 ± .365 | 0.338 ± .149 | 0.481 ± .258 | |
| FPP | DDPG | PER | 0.780 ± .438 | 0.460 ± .238 | 0.766 ± .403 | |
| FPP | TD3 | **SABER (제안 방법)** | **0.970 ± .045** | **0.442 ± .035** | **0.804 ± .103** | +0.071 [0.032, 0.095] |
| FPP | TD3 | HER | 0.840 ± .188 | 0.372 ± .032 | 0.607 ± .076 | |
| FPP | TD3 | HGR | 0.610 ± .198 | 0.367 ± .034 | 0.534 ± .049 | |
| FPP | TD3 | PER | 0.660 ± .204 | 0.369 ± .034 | 0.562 ± .074 | |
| FPP | SAC | **SABER (제안 방법)** | **0.990 ± .022** | 0.583 ± .030 | **0.986 ± .011** | +0.112 [0.064, 0.161] |
| FPP | SAC | HER | 0.790 ± .288 | 0.471 ± .079 | 0.735 ± .247 | |
| FPP | SAC | HGR | 0.760 ± .251 | 0.484 ± .071 | 0.664 ± .217 | |
| FPP | SAC | PER | **0.990 ± .022** | **0.690 ± .046** | **0.986 ± .011** | |
| DrawerOpen | DDPG | **SABER (제안 방법)** | **1.000 ± .000** | 0.754 ± .044 | **0.987 ± .018** | +0.546 [0.340, 0.741] |
| DrawerOpen | DDPG | HER | 0.390 ± .534 | 0.207 ± .287 | 0.393 ± .538 | |
| DrawerOpen | DDPG | HGR | 0.900 ± .224 | 0.688 ± .142 | 0.982 ± .027 | |
| DrawerOpen | DDPG | PER | 0.990 ± .022 | **0.825 ± .044** | 0.982 ± .021 | |
| DrawerOpen | TD3 | **SABER (제안 방법)** | 0.590 ± .539 | 0.362 ± .338 | **0.598 ± .546** | +0.235 [−0.058, 0.529] |
| DrawerOpen | TD3 | HER | 0.190 ± .425 | 0.127 ± .283 | 0.200 ± .447 | |
| DrawerOpen | TD3 | HGR | 0.580 ± .531 | 0.371 ± .343 | 0.597 ± .545 | |
| DrawerOpen | TD3 | PER | **0.600 ± .548** | **0.406 ± .374** | 0.596 ± .544 | |
| DrawerClose | DDPG | **SABER (제안 방법)** | 0.280 ± .251 | 0.324 ± .082 | 0.277 ± .100 | +0.073 [0.016, 0.143] |
| DrawerClose | DDPG | HER | 0.160 ± .182 | 0.251 ± .030 | 0.250 ± .093 | |
| DrawerClose | DDPG | HGR | 0.080 ± .091 | **0.349 ± .184** | 0.226 ± .052 | |
| DrawerClose | DDPG | PER | **0.460 ± .363** | 0.308 ± .049 | **0.340 ± .063** | |
| DrawerClose | TD3 | **SABER (제안 방법)** | 0.590 ± .539 | 0.549 ± .422 | 0.534 ± .485 | +0.220 [−0.216, 0.656] |
| DrawerClose | TD3 | HER | 0.350 ± .480 | 0.329 ± .348 | 0.284 ± .365 | |
| DrawerClose | TD3 | HGR | 0.500 ± .457 | **0.602 ± .305** | 0.460 ± .381 | |
| DrawerClose | TD3 | PER | **0.600 ± .548** | 0.524 ± .379 | **0.583 ± .510** | |

![그림 3. FPP의 DDPG, TD3, SAC별 성공률 학습 곡선](figures/primary_fpp_backbone_learning_curves.png)

**그림 3.** FetchPickAndPlace에서 DDPG, TD3, SAC의 주요 비교 학습 곡선이다. 실선은 짝지은 시드 1–5에서 결정론적으로 평가한 평균 성공률이고, 음영은 표본 표준편차다. DDPG와 TD3는 정확히 1만 스텝 간격의 평가점을 사용하며, SAC는 정확히 일치하는 5만 스텝 간격의 평가점을 사용한다. 평활화나 보간은 적용하지 않았다. 대응하는 전체 구간 AUC, 마지막 4분기 AUC 및 최종 성공률은 표 1에 제시한다.

**동일 조건의 HER 비교.** 일곱 조합 모두에서 SABER의 평균 전체 구간 AUC가 대응하는 HER보다 높았으며, 네 조합에서 쌍별 95% 신뢰구간이 0을 제외했다(표 1). FPP TD3 설정을 고정하고 짝지은 시드를 10개로 확장했을 때 평균 차이는 +0.0467(95% CI [0.0085, 0.0783])이었다. 10쌍 중 8쌍에서 SABER가 더 높았다. 미래 목표 후보 범위를 넓히는 방식(inclusive future-goal convention)에서는 다섯 시드의 평균 개선이 +0.0674(95% CI [−0.0068, 0.1416])였고, 주요 규칙에서는 +0.0708이었다. 관찰된 평균 차이의 방향은 같지만, 이는 동등성 비교가 아니다. DrawerOpen DDPG의 개선 폭은 0.207에서 0.754로 가장 컸다. 마지막 4분기 AUC는 일곱 조합 모두에서 SABER가 더 높았다. 시드별 확인 실험과 민감도 결과는 보충자료에 보고한다.

**HGR 비교.** HGR와 SABER는 HER 학습에서 서로 다른 배분 결정을 다룬다. HGR은 어떤 사후 경험을 업데이트에 넣을지 바꾸지만, SABER는 이미 선택된 경험 각각이 크리틱 학습에 기여하는 상대적 비중을 바꾼다. SABER의 평균 전체 구간 AUC는 세 FPP 백본 모두와 DrawerOpen DDPG에서 더 높았다. HGR은 DrawerOpen TD3에서 약간 높았고, DrawerClose의 두 백본에서도 더 높았다. 다만 DrawerClose의 마지막 4분기 AUC에서는 SABER가 더 높게 관찰되었다. DDPG는 0.277 대 0.226, TD3는 0.534 대 0.460이었다. 이 학습 후반부 차이의 쌍별 신뢰구간은 0을 포함한다. 따라서 이 결과는 안정성이 더 높거나 보편적 순위가 정해진다는 강한 근거라기보다, 순위가 지표와 과제에 따라 달라짐을 보여준다. 기록된 구현에서는 평가한 모든 조합에서 HGR의 처리량이 SABER보다 낮았다. 하드웨어에 의존하는 이 측정값은 별도로 보고하고, 성능 주장에는 사용하지 않는다.

**PER 비교.** 일곱 조합에서 PER와 SABER의 순위는 엇갈렸다. 평균 전체 구간 AUC는 FPP DDPG, FPP TD3, DrawerClose의 두 백본에서 SABER가 높았고, FPP SAC 및 DrawerOpen의 두 백본에서 PER가 높았다. DrawerClose TD3에서는 지표에 따른 차이도 나타났다. 전체 구간 AUC는 SABER가 0.549 대 0.524로 높았으나, 마지막 4분기 AUC는 PER가 0.583 대 0.534로 높았고, 평균 최종 성공률도 PER가 0.600 대 0.590으로 근소하게 높았다. PER는 리플레이 분포를 바꾸고 중요도를 보정하기 때문에, 손실 배분만 맞춘 통제군이라기보다 더 넓은 범위의 리플레이 선택 개입이다. 따라서 리플레이 우선순위화와 크리틱 손실 배분 어느 쪽도 모든 과제, 백본, 지표에서 일관되게 우세하지 않다.

### 4.3 진단 계측

진단 로그 기록은 기울기 항을 추가하지 않으며, 리플레이 샘플링, 학습 목적함수, 파라미터 업데이트 순서를 바꾸지 않는다. FPP에서는 DDPG·TD3·SAC 각각의 시드 1–5에서 환경 1만 스텝마다 미니배치 하나를 통째로 기록한다. 백본당 진단 배치는 500개이고, 총 1,500개다. DrawerOpen과 DrawerClose의 DDPG에는 주요 비교의 다섯 시드 진단 조합을 사용한다. 각 스냅샷의 수치는 시드 내에서 먼저 평균하고, 시드를 독립적인 분석 단위로 삼는다.

**지지 활성화.** 먼저 학습 중 SABER의 지지 조건이 얼마나 자주 충족되는지 측정한다. 지지 양성률은 기록된 표본 중 $\psi_i=1$인 표본의 비율이다. 진단한 다섯 조합에서 양성률은 FPP SAC의 0.197부터 DrawerOpen DDPG의 0.417까지였다. 따라서 지시변수는 거의 항상 또는 거의 전혀 활성화되지 않는 대신, 각 미니배치에서 무시하기 어려운 크기의 부분집합을 꾸준히 구별한다. 조합별 전체 추정치는 보충자료에 보고한다.

**높은 TD 오차에서의 지지 양성 집중.** 다음으로 지지와 업데이트 전 벨만 잔차의 절대값 $\lvert\delta_i^{\mathrm{pre}}\rvert$의 관계를 살펴본다. FPP에서 이진 지시변수와의 피어슨 상관계수는 0.116~0.143으로 낮았다. 반면 TD 오차 상위 10%의 지지 양성률은 전체 양성률의 1.409~1.828배였다. DrawerOpen과 DrawerClose에서 지지 양성 표본의 잔차를 음성 표본의 잔차로 나눈 비율은 각각 1.16배와 1.42배였고, 각 조합에서 다섯 시드 모두 같은 방향이었다. 즉 오차가 큰 표본에 지지 양성 표본이 더 많이 나타나지만, 지지 여부가 TD 오차 순위 그 자체는 아니다.

**크리틱 1회 업데이트 후 잔차 감소.** 지지에 따른 가중치가 의도한 크리틱 업데이트에 영향을 주는지 확인하기 위해, 벨만 타깃을 고정한 채 같은 미니배치에서 크리틱을 한 번 업데이트하고 $\lvert\delta_i^{\mathrm{pre}}\rvert-\lvert\delta_i^{\mathrm{post}}\rvert$를 측정한다. 지지 양성 표본의 감소량을 지지 음성 표본의 감소량으로 나눈 비율은 FPP DDPG·TD3·SAC에서 각각 2.39배, 3.30배, 3.94배, DrawerOpen과 DrawerClose에서 각각 1.79배와 2.94배였다. 백본과 시드를 조합한 25개 실행 모두에서 지지 양성 표본의 잔차 감소량이 더 컸다. 이 결과는 SABER가 지지 신호를 이용해 한 번의 크리틱 업데이트에서 의도한 대로 학습 비중을 재배분했음을 확인한다. 정확히 어떤 표본에 가중치를 배정했는지가 독립적으로 기여하는지는 이어지는 제거 실험에서 평가한다.

**과제 단계에 따른 배분.** 마지막으로 재라벨링된 학습 목표를 기준으로 과제 진행 단계를 정하고, Drawer 과제의 어느 단계에서 지지가 활성화되는지 살펴본다. 서랍을 열거나 닫은 완료 단계는 각각 기록된 표본의 73.0%와 74.7%를 차지하지만, 지지 양성률은 각각 0.306과 0.212로 가장 낮았다. 따라서 SABER는 대다수 표본이 속한 완료 단계보다 접근과 서랍 상호작용 단계에서 더 자주 활성화된다. 단계의 전체 정의, 표본 수 및 시드별 결과는 보충자료에 보고한다.

### 4.4 메커니즘 제거 실험

주요 비교는 SABER의 성능 개선을 보여주지만, 그 개선이 지지 조회 자체, 뽑힌 문맥과 조회의 짝짓기, 또는 큰 크리틱 가중치를 배치하는 위치 중 무엇에서 비롯되는지는 알려주지 않는다. FPP, DrawerOpen, DrawerClose에서 DDPG 시드 1–5를 짝지어 네 가지 통제군을 평가한다. SABER의 학습 예산, HER 및 리플레이 절차, 지지 하이퍼파라미터, 크리틱에만 적용하는 범위, UTD 비율, 평가 절차를 유지한다. 표 2는 SABER에서 각 통제군을 뺀 쌍별 AUC 차이다. 양수인 값은 SABER가 더 높음을 뜻한다.

**리플레이 행동으로 조회(Replay-Action Query).** 지지 조회에서만 $a_i^\pi$를 $a_i^r$로 바꾼다. 문맥, 표본 수 기준, 가중치 계산, 리플레이 행동에서의 회귀, 액터 목적함수는 유지한다. 샘플링된 전이는 여전히 자신의 국소 리플레이 후보에 있으므로, 제한된 검색 범위에 포함되면 그 전이가 자신의 리플레이 행동을 스스로 지지할 수 있다. 세 과제 모두에서 SABER가 더 높았고, 신뢰구간이 0을 제외한 것은 DrawerOpen뿐이었다(표 2). 이는 어떤 행동을 조회하는지가 학습에 실질적인 영향을 줄 수 있음을 보여준다.

**섞은 정책 행동으로 조회(Shuffled-Policy Query).** 각 현재 정책 행동이 원래 표본에 남지 않도록 미니배치 안에서 순열을 적용한다. 행동의 중복을 보존하는 집합은 동일하지만, 표본과 조회 행동의 대응은 깨진다. 섞인 행동은 지지 조회에만 사용되며, 거기서 얻은 가중치는 원래 리플레이 행동의 잔차에 붙는다. 세 과제 모두 평균은 SABER가 높았으나 모든 신뢰구간에 0이 포함되었다. 리플레이 행동 또는 섞은 정책 행동으로 조회하면 지지 양성의 개수도 달라질 수 있다. 따라서 이 비교는 개수를 맞춘 상태에서의 정렬 효과가 아니라, 조회하는 행동과 표본·조회 짝짓기 변경의 전체 효과를 검증한다.

**무작위 지지(Random-Support).** 업데이트마다 통제군 실행의 현재 미니배치와 리플레이 상태에 SABER의 지지 규칙을 적용한다. 이렇게 얻은 반사실적 지지 마스크를 $M$, 그 양성 개수를 $k=\sum_i M_i$라 한다. 이후 미니배치 전체에서 복원 없이 균일하게 정확히 $k$개를 뽑아 큰 가중치를 준다. 이 방식은 SABER 규칙이 만드는 지지 양성 개수와 원시·정규화 가중치 분포를 맞추되, 큰 가중치가 부여되는 위치를 고를 때 개별 표본의 문맥 적격성과 행동 구간 소속 조건을 제거한다. SABER의 평균은 세 과제 모두에서 높았고, FPP에서는 신뢰구간이 0을 제외했다. $k$는 여전히 SABER의 지지 규칙으로 결정되므로, 이 통제군은 양성 개수를 맞춘 비교군이지 지지 계산이 없는 기준선은 아니다.

**문맥 적격 표본에서 개수를 맞춘 무작위 배정(Context-Eligible Count-Matched).** 이보다 엄격한 통제군은 SABER의 국소 문맥 표본 수 기준을 충족하는 적격 집합 $E$에서만, 복원 없이 같은 개수 $k$의 표본을 뽑는다. 따라서 문맥 적격성도 일치시키며, 의도한 알고리즘 차이는 현재 정책 행동 구간의 소속 여부만 남는다. 세 과제 모두에서 SABER의 평균이 더 높았으나 모든 신뢰구간이 0을 포함했다. 이러한 방향은 구간 소속에 따른 가중치 배정이 기여할 가능성과 부합한다. 하지만 정확한 지지 구간 소속이 유일한 인과적 메커니즘임을 독립적으로 입증하지는 못한다.

**표 2.** 짝지은 DDPG 시드 1–5에서 SABER의 정규화 성공률 AUC에서 각 통제군의 값을 뺀 쌍별 차이다(쌍별 부트스트랩 95% CI). Open과 Close는 각각 DrawerOpen과 DrawerClose이며, 양수는 SABER가 더 높음을 뜻한다.

| 통제군 | FPP | Open | Close |
| --- | ---: | ---: | ---: |
| Replay-Action Query | +0.011 [−0.028, 0.059] | +0.436 [0.121, 0.729] | +0.049 [−0.006, 0.128] |
| Shuffled-Policy Query | +0.043 [−0.002, 0.085] | +0.105 [−0.080, 0.335] | +0.033 [−0.063, 0.119] |
| Random-Support | +0.056 [0.014, 0.101] | +0.047 [−0.042, 0.136] | +0.048 [−0.004, 0.115] |
| Context-Eligible Count-Matched | +0.033 [−0.006, 0.076] | +0.149 [−0.042, 0.442] | +0.030 [−0.033, 0.092] |

### 4.5 현재 평가 범위와 후속 연구

평가는 시뮬레이션의 세 조작 과제와 주요 비교의 다섯 시드로 제한되며, Drawer 과제의 SAC에 대해서는 동일 조건의 비교 결과가 없다. SABER는 과제별 이산 문맥, 고정된 지지 임계값, 제한된 리플레이 검색 범위에 의존한다. 또한 UTD를 맞춘 비교에서는 반영되지 않는 지지 조회 비용이 있다. 현재 정책에서 유용한 행동이 리플레이에 없을 때의 탐색 문제는 해결하지 않는다. 앞으로 적응적인 지지 표현, 더 효율적인 검색, 더 다양한 과제, 더 큰 규모의 평가를 살펴볼 필요가 있다.

## 5. 결론

우리는 HER 이후 적용되는 크리틱 전용 목적함수 SABER를 제안했다. 현재 정책 행동의 국소 리플레이 지지에 따라 벨만 손실 계수를 재배분하면서, 리플레이 샘플링, HER 재라벨링, 벨만 타깃, 액터 목적함수, 신경망 구조, UTD를 바꾸지 않는다. 일곱 과제·백본 조합 모두에서 SABER의 평균 정규화 성공률 AUC가 대응하는 HER보다 높았다. 진단에서는 지지 신호가 의도한 대로 크리틱의 학습 비중을 재배분하는 것을 확인했다. 일부 조건에서는 HGR이나 PER의 성능이 더 좋았다. 이는 크리틱 손실 재가중이 리플레이 우선순위화를 늘 대체하기보다는 보완함을 보여준다. 따라서 샘플링하고 재라벨링한 경험 자체가 같더라도, 크리틱이 어떤 학습 신호에 더 큰 비중을 두는지를 바꿔 HER 기반 학습을 개선할 수 있다.

## 참고문헌

- Andrychowicz, M.; Wolski, F.; Ray, A.; Schneider, J.; Fong, R.; Welinder, P.; McGrew, B.; Tobin, J.; Abbeel, P.; and Zaremba, W. 2017. Hindsight Experience Replay. *Advances in Neural Information Processing Systems*, 30, 5048–5058. Curran Associates, Inc.
- Chen, X.; Wang, C.; Zhou, Z.; and Ross, K. 2021. Randomized Ensembled Double Q-Learning: Learning Fast Without a Model. *International Conference on Learning Representations*.
- Fang, M.; Zhou, T.; Du, Y.; Han, L.; and Zhang, Z. 2019. Curriculum-Guided Hindsight Experience Replay. *Advances in Neural Information Processing Systems*, 32, 12623–12634. Curran Associates, Inc.
- Fujimoto, S.; Meger, D.; and Precup, D. 2019. Off-Policy Deep Reinforcement Learning without Exploration. *Proceedings of the 36th International Conference on Machine Learning*, Proceedings of Machine Learning Research 97, 2052–2062. PMLR.
- Fujimoto, S.; Meger, D.; and Precup, D. 2020. An Equivalence between Loss Functions and Non-Uniform Sampling in Experience Replay. *Advances in Neural Information Processing Systems*, 33, 14219–14230. Curran Associates, Inc.
- Fujimoto, S.; van Hoof, H.; and Meger, D. 2018. Addressing Function Approximation Error in Actor-Critic Methods. *Proceedings of the 35th International Conference on Machine Learning*, Proceedings of Machine Learning Research 80, 1587–1596. PMLR.
- Haarnoja, T.; Zhou, A.; Abbeel, P.; and Levine, S. 2018. Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *Proceedings of the 35th International Conference on Machine Learning*, Proceedings of Machine Learning Research 80, 1861–1870. PMLR.
- Hiraoka, T. 2023. Efficient Sparse-Reward Goal-Conditioned Reinforcement Learning with a High Replay Ratio and Regularization. arXiv:2312.05787.
- Kumar, A.; Fu, J.; Soh, M.; Tucker, G.; and Levine, S. 2019. Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction. *Advances in Neural Information Processing Systems*, 32. Curran Associates, Inc.
- Kumar, A.; Gupta, A.; and Levine, S. 2020. DisCor: Corrective Feedback in Reinforcement Learning via Distribution Correction. *Advances in Neural Information Processing Systems*, 33, 18560–18572. Curran Associates, Inc.
- Kumar, A.; Zhou, A.; Tucker, G.; and Levine, S. 2020. Conservative Q-Learning for Offline Reinforcement Learning. *Advances in Neural Information Processing Systems*, 33, 1179–1191. Curran Associates, Inc.
- Lanka, S.; and Wu, T. 2018. ARCHER: Aggressive Rewards to Counter Bias in Hindsight Experience Replay. arXiv:1809.02070.
- Levine, A.; and Feizi, S. 2023. Goal-Conditioned Q-learning as Knowledge Distillation. *Proceedings of the AAAI Conference on Artificial Intelligence*, 37, 8500–8509.
- Lillicrap, T. P.; Hunt, J. J.; Pritzel, A.; Heess, N.; Erez, T.; Tassa, Y.; Silver, D.; and Wierstra, D. 2016. Continuous Control with Deep Reinforcement Learning. *International Conference on Learning Representations*.
- Liu, X.-H.; Xue, Z.; Pang, J.; Jiang, S.; Xu, F.; and Yu, Y. 2021. Regret Minimization Experience Replay in Off-Policy Reinforcement Learning. *Advances in Neural Information Processing Systems*, 34, 17604–17615. Curran Associates, Inc.
- Luu, T. M.; and Yoo, C. D. 2021. Hindsight Goal Ranking on Replay Buffer for Sparse Reward Environment. *IEEE Access*, 9, 51996–52007.
- Novati, G.; and Koumoutsakos, P. 2019. Remember and Forget for Experience Replay. *Proceedings of the 36th International Conference on Machine Learning*, Proceedings of Machine Learning Research 97, 4851–4860. PMLR.
- Plappert, M.; Andrychowicz, M.; Ray, A.; McGrew, B.; Baker, B.; Powell, G.; Schneider, J.; Tobin, J.; Chociej, M.; Welinder, P.; Kumar, V.; and Zaremba, W. 2018. Multi-Goal Reinforcement Learning: Challenging Robotics Environments and Request for Research. arXiv:1802.09464.
- Ren, Z.; Dong, K.; Zhou, Y.; Liu, Q.; and Peng, J. 2019. Exploration via Hindsight Goal Generation. *Advances in Neural Information Processing Systems*, 32. Curran Associates, Inc.
- Schaul, T.; Horgan, D.; Gregor, K.; and Silver, D. 2015. Universal Value Function Approximators. *Proceedings of the 32nd International Conference on Machine Learning*, Proceedings of Machine Learning Research 37, 1312–1320. PMLR.
- Schaul, T.; Quan, J.; Antonoglou, I.; and Silver, D. 2016. Prioritized Experience Replay. *International Conference on Learning Representations*.
- Schramm, L.; Deng, Y.; Granados, E.; and Boularias, A. 2023. USHER: Unbiased Sampling for Hindsight Experience Replay. *Proceedings of the 6th Conference on Robot Learning*, Proceedings of Machine Learning Research 205, 2073–2082. PMLR.
- Sinha, S.; Song, J.; Garg, A.; and Ermon, S. 2022. Experience Replay with Likelihood-free Importance Weights. *Proceedings of the 4th Annual Learning for Dynamics and Control Conference*, Proceedings of Machine Learning Research 168, 110–123. PMLR.
- Sun, P.; Zhou, W.; and Li, H. 2020. Attentive Experience Replay. *Proceedings of the AAAI Conference on Artificial Intelligence*, 34, 5900–5907.
- Yang, Y.; Yang, R.; Lyu, J.; Yan, J.; Luo, F.; Luo, D.; Li, X.; and Li, L. 2023. Multi-Step Hindsight Experience Replay with Bias Reduction for Efficient Multi-Goal Reinforcement Learning. *Proceedings of the 2023 International Conference on Frontiers of Robotics and Software Engineering*, 144–156. IEEE.
- Yu, T.; Quillen, D.; He, Z.; Julian, R.; Hausman, K.; Finn, C.; and Levine, S. 2020. Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning. *Proceedings of the Conference on Robot Learning*, Proceedings of Machine Learning Research 100, 1094–1100. PMLR.
- Zhao, R.; and Tresp, V. 2018. Energy-Based Hindsight Experience Prioritization. *Proceedings of the 2nd Conference on Robot Learning*, Proceedings of Machine Learning Research 87, 113–122. PMLR.
- Zheng, S.; Bai, C.; Yang, Z.; and Wang, Z. 2024. How Does Goal Relabeling Improve Sample Efficiency? *Proceedings of the 41st International Conference on Machine Learning*, Proceedings of Machine Learning Research 235, 61246–61266. PMLR.
