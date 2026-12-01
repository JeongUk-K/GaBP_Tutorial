# my_gbp_cpp

Python `my_gbp`의 belief 평균 선형화와 동기식 메시지 패싱을 C++17, Eigen, OpenMP로 구현합니다. 잔차와 analytic Jacobian은 팩터가 제공합니다. Euclidean과 SE(2)의 접공간, prior, 재선형화 조건, `eta_damping`과 Python CSV 이력을 지원합니다.

## 빌드

Eigen 3.4와 OpenMP를 지원하는 C++ 컴파일러가 필요합니다. 저장소 루트에서 가상환경을 활성화하고 실행합니다.

```bash
python -m pip install numpy nanobind
cmake -S solver/my_gbp_cpp -B build/my_gbp_cpp -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build/my_gbp_cpp --parallel 2
cmake --install build/my_gbp_cpp --prefix "$VIRTUAL_ENV"
```

C++ 라이브러리만 빌드할 때는 설정 명령에 `-DMY_GBP_BUILD_PYTHON=OFF`를 추가합니다. 라이브러리 타깃은 `my_gbp_cpp`이고 공개 헤더는 `my_gbp_cpp/gbp.hpp`입니다.

## Python에서 실행

```python
from solver.my_gbp_cpp import FactorGraph

graph = FactorGraph(eta_damping=0.0)
pose = graph.add_variable(1, prior_mean=[0.0], prior_cov=[[2.0]])
graph.add_factor([pose], lambda x: x, [1.0], [[1.0]], jac_fn=lambda x: [[1.0]])
converged, iterations, history = graph.solve()
print(pose.mean, pose.cov)
```

Euclidean 변수만 연결하면 두 콜백은 변수 값을 이어 붙인 벡터를 받습니다. SE(2) 변수가 포함되면 변수 등록 순서대로 상태 튜플을 받습니다. SE(2) 상태는 `3×3` 변환행렬이며 Jacobian은 오른쪽 접공간 증분 `[rho_x, rho_y, theta]`에 대해 계산합니다. Jacobian의 행은 잔차 성분, 열은 팩터에 연결한 변수 순서대로 놓습니다.

`add_variable(initial_cov=...)`는 변수의 초기 공분산을 정하고, 이후 새로 연결되는 팩터에는 연결 시점의 공분산으로 첫 cavity 메시지를 초기화합니다. 첫 메시지 계산 이후에는 일반 cavity 계산을 사용합니다. 고정 prior는 `prior_cov` 또는 `weak_std`로 별도로 설정합니다.

콜백 평가는 호출 스레드에서 진행합니다. OpenMP는 이전 메시지에서 새 메시지를 계산하는 팩터 단계와 변수별 belief 갱신 단계에 적용합니다. `OMP_NUM_THREADS`로 스레드 수를 지정할 수 있습니다.

`prune_before(first_variable_id)`는 주어진 ID보다 먼저 등록한 변수와 그에 연결된 팩터를 제거합니다. 남은 변수의 ID, 자세, 공분산과 남은 팩터의 메시지를 유지합니다. `synchronous_iteration(update_weight=...)`으로 접공간 증분의 반영 비율을 설정할 수 있으며, 기본값은 `1.0`입니다.

## 검증

다음 테스트는 두 솔버에 같은 analytic Jacobian을 넣고 메시지, 평균, 공분산과 최적화 이력을 비교합니다. 기존 toy 전체 그래프와 슬라이딩 윈도우 문제도 포함합니다. 참조 Python 솔버를 불러오는 테스트에 SciPy가 필요합니다.

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s solver/my_gbp_cpp/tests
OMP_NUM_THREADS=4 python -m unittest discover -s solver/my_gbp_cpp/tests
```
