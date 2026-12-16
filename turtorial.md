# GBP의 update weight와 자세 공분산

## 자세 증분을 계산하고 반영하는 방법

변수 $i$는 현재 자세 $x_i$의 접공간에서 prior와 들어온 메시지를 모두 합산한다. 각 메시지의 정보행렬을 $\Lambda_{f\to i}$, 정보벡터를 $\eta_{f\to i}$라고 하면 belief의 정보행렬과 정보벡터는 다음과 같다.

$$
\Lambda_i=\Lambda_{\mathrm{prior},i}+\sum_{f\in\mathcal N(i)}\Lambda_{f\to i},
\qquad
\eta_i=\eta_{\mathrm{prior},i}+\sum_{f\in\mathcal N(i)}\eta_{f\to i}.
$$

이 정보로 자세 증분 $\Delta_i$를 계산한다. `update_weight`를 $\alpha$라고 하면, 계산된 증분을 자세에 적용하는 단계에서 $\alpha$를 곱한다. [자세 갱신 코드](solver/my_gbp_cpp/src/graph.cpp#L290)

$$
\Lambda_i\Delta_i=\eta_i,
\qquad
x_i^+=x_i\boxplus(\alpha\Delta_i).
$$

예를 들어 현재 위치가 $1\,\mathrm{m}$이고 계산된 증분이 $2\,\mathrm{m}$라면, $\alpha=1$일 때 새 위치는 $3\,\mathrm{m}$, $\alpha=0.5$일 때는 $2\,\mathrm{m}$다.

## 공분산을 계산하는 방법

자세를 갱신한 뒤에는 이미 계산한 belief의 정보행렬을 **새 자세의 접공간으로 옮긴다.** 새 접공간의 미소 증분을 이전 접공간의 좌표로 변환하는 자코비안을 $J$라고 하면, 새 기준점에서의 정보행렬과 공분산은 다음과 같다. [접공간 변환 코드](solver/my_gbp_cpp/src/variable.cpp#L33)

$$
\Lambda_i^+=J^\top\Lambda_i J,
\qquad
\Sigma_i^+=(\Lambda_i^+)^{-1}.
$$

1차원 유클리드 공간에서는 기준점을 옮겨도 $J=1$이다. 위 예에서 정보량이 $\Lambda_i=4\,\mathrm{m}^{-2}$였다면, 자세 증분을 절반만 반영해도 분산은 $1/4=0.25\,\mathrm{m}^2$다.

UTIAS 예제처럼 SE(2) 자세를 다루면, $\alpha$에 따라 새 자세가 달라지고 접공간 변환 $J$도 달라질 수 있다. 현재 반복에서는 기존 belief를 새 기준점에 맞춰 표현한다. 다음 반복에서는 재선형화 조건을 만족한 팩터가 새 자세를 사용해 정보행렬과 메시지를 다시 계산한다. 따라서 관측과 오도메트리의 **입력 공분산이 같아도**, 반복 중 추정되는 **belief 공분산**은 달라질 수 있다. [동기식 반복 순서](solver/my_gbp_cpp/src/graph.cpp#L309)

## UTIAS 비교 실험에서의 의미

Huber는 큰 관측 잔차의 정보량을 줄여 목적함수를 바꾼다. `update_weight`는 같은 목적함수에서 한 번에 반영하는 자세 증분의 크기를 조절한다.

현재 UTIAS 배치 GBP는 Huber를 끄고 `UPDATE_WEIGHT=0.5`를 사용한다. 이 설정으로 2,000회 실행했을 때 전체 제곱오차 cost는 $439.3738$로 수렴해 GTSAM batch와 수치 오차 범위에서 일치했다. 멀티로봇 GBP는 로봇 내부 갱신과 로봇 간 메시지 교환 직후의 자세 갱신에 모두 `UPDATE_WEIGHT=1.0`을 사용한다. [배치 GBP 설정](<example/UTIAS data/my_gbp/main.py#L23>) · [멀티로봇 GBP 설정](<example/UTIAS data/my_gbp_multirobot/main.py#L23>)
