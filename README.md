# Gaussian Belief Propagation 튜토리얼

이 저장소는 Gaussian Belief Propagation(GBP)으로 여러 로봇의 궤적을 추정하는 튜토리얼입니다. `gsolver`는 변수와 팩터 사이의 메시지 갱신을 수행하고, `gabp`는 거리·방위각 팩터와 다중 로봇 그래프를 Python에서 사용할 수 있게 합니다. 작은 합성 그래프에서 메시지 패싱을 살펴본 뒤, UTIAS MR.CLAM 실데이터에서 GBP와 GTSAM을 비교합니다.

## 의존성 설치

아래 명령은 Ubuntu 22.04, GCC 11, CMake 3.22, Python 3.10 환경을 기준으로 합니다. 빌드에는 C++17 컴파일러, OpenMP, yaml-cpp, Python 개발 헤더가 필요합니다.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git ca-certificates pkg-config \
    libyaml-cpp-dev python3 python3-dev python3-venv

git clone --recurse-submodules https://github.com/JeongUk-K/GaBP_Tutorial.git
cd GaBP_Tutorial

python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib Pillow
```

Git 서브모듈은 `solver/gsolver`와 `solver/gtsam`의 소스 버전을 고정합니다. 이미 저장소를 클론했다면 프로젝트 루트에서 `git submodule update --init --recursive`를 실행합니다. 이후 명령도 프로젝트 루트에서 실행합니다. 새 터미널에서는 먼저 `source .venv/bin/activate`를 실행합니다.

<details>
<summary>GitHub ZIP으로 받은 경우</summary>

압축을 푼 디렉터리에서 서브모듈에 해당하는 소스를 준비합니다.

```bash
git clone https://github.com/rvp-group/gsolver.git solver/gsolver
git -C solver/gsolver checkout --detach 18f2919f4d0468976bf80fbe5eeafda1637f33f0

git clone https://github.com/borglab/gtsam.git solver/gtsam
git -C solver/gtsam checkout --detach 93859425e7501c925d1c6e86a0c819286ebf5653
```

</details>

## gsolver와 gabp 빌드

```bash
cmake -S . -B build/gabp -DCMAKE_BUILD_TYPE=Release \
    -DGABP_BUILD_PYTHON=ON -DBUILD_TESTING=OFF \
    -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build/gabp --config Release --target gabp --parallel 2
cmake --install build/gabp --config Release --component gabp-python --prefix "$VIRTUAL_ENV"
python -c 'import gabp, gsolver; print(gabp.__file__); print(gsolver.__file__)'
```

CMake가 Eigen, Rerun C++ SDK와 Apache Arrow, Python 바인딩용 nanobind를 가져오므로 첫 빌드에는 인터넷 연결이 필요합니다. 설치하면 `gabp`와 `gsolver`를 같은 가상환경에서 불러올 수 있습니다. 별도 경로에 체크아웃한 gsolver 소스를 쓰려면 첫 CMake 명령에 `-DGSOLVER_SOURCE_DIR=/absolute/path/to/gsolver`를 추가합니다.

## 1. `toy_example`에서 GBP 배우기

### 전체 그래프에서 메시지 패싱

[기본 예제](example/toy_example/gsolver/multirobot_example.py)는 로봇 3대의 0초부터 20초까지 1초 간격의 자세를 추정합니다. 각 로봇의 시작 자세에 오프셋을 더하고, 편향이 있는 오도메트리로 초기 궤적을 만듭니다. 전체 구간의 변수와 팩터를 등록한 뒤 GBP를 실행합니다.

```bash
OMP_NUM_THREADS=2 python example/toy_example/gsolver/multirobot_example.py
```

1. `build_graph()`에서 시각별 로봇 상태를 `SE3PoseVel` 변수 노드로 만들어 `graph.add_pose()`로 등록합니다.
2. `graph.add_factor()`로 아래 제약을 연결합니다. 로봇 간 관측은 관측자의 자세, 관측 대상의 자세 순서로 연결합니다.

   | 팩터 | 연결하는 변수 | 사용하는 정보 |
   | --- | --- | --- |
   | Prior | 첫 번째 로봇의 시작 자세 | 초기 기준과 그 불확실성 |
   | Odometry | 같은 로봇의 연속 두 자세 | 두 시각 사이의 상대 운동 |
   | `RangeBearingFactor` | 관측자와 같은 시각의 다른 로봇 | 로봇 사이의 거리와 방위각 |
   | `LandmarkRangeBearingFactor` | 관측한 로봇의 자세 하나 | 고정된 랜드마크 XY 좌표와 거리·방위각 관측 |

3. `solve()`에서 `graph.iterate()`를 30번 호출합니다. 한 번 호출할 때 팩터가 변수로 메시지를 보내고, 변수는 받은 메시지로 평균과 공분산을 갱신한 뒤 팩터로 보낼 메시지를 계산합니다.

스크립트는 로봇별 최종 `x`, `y`, `yaw`를 출력하고, 같은 폴더에 `multirobot_iterations.gif`를 저장합니다. GIF에서 실선은 오도메트리 연결, 파선은 로봇 간 관측, 점선은 랜드마크 관측을 나타냅니다. 자세마다 표시되는 타원은 XY 공분산을 나타냅니다.

### 슬라이딩 윈도우에서 메시지 패싱

[슬라이딩 윈도우 예제](example/toy_example/gsolver/multirobot_sliding_winddow_example.py)는 0초부터 20초까지 1초 간격으로 자세와 관측을 그래프에 추가합니다. 로봇마다 최근 5개 시각의 자세를 유지하고, 매 시각마다 GBP 메시지 패싱을 5회 수행합니다.

```bash
OMP_NUM_THREADS=2 python example/toy_example/gsolver/multirobot_sliding_winddow_example.py
```

`simulate()`를 따라 읽으면 현재 추정 자세와 오도메트리로 새 자세를 초기화하는 과정, `graph.prune_before()`가 컷오프보다 오래된 자세와 연결 팩터를 제거하는 과정, 새 관측으로 윈도우 안의 상태를 갱신하는 과정을 볼 수 있습니다. 같은 폴더의 `multirobot_sliding_window.gif`에 전체 참 궤적과 현재 윈도우의 추정 자세가 함께 표시됩니다.

두 합성 예제는 같은 기준 궤적, 오도메트리, 거리·방위각 관측과 공분산을 사용합니다. 문제 파라미터는 각 스크립트 상단에 정의되어 있습니다. 두 랜드마크의 XY 좌표는 팩터에 상수로 전달하며, GIF에서는 별표로 표시합니다.

### gsolver, GTSAM, my_gbp_cpp 비교

[GTSAM을 빌드](#gtsam-빌드)한 뒤 `toy_example/gtsam/`에서 전체 그래프와 슬라이딩 윈도우 예제를 각각 실행할 수 있습니다. 각 파일 상단에 문제 파라미터가 있고, 같은 폴더에 추정 궤적과 XY 주변 공분산을 보여주는 GIF가 생성됩니다.

```bash
python example/toy_example/gtsam/multirobot_example.py
python example/toy_example/gtsam/multirobot_sliding_winddow_example.py
```

비교 스크립트는 해당 gsolver 예제의 문제 설정을 세 솔버에 적용하고, 전체 및 로봇별 XY RMSE와 같은 전체 그래프로 평가한 최종 팩터 비용을 출력합니다. 슬라이딩 윈도우 모드에서는 gsolver 예제의 반복 횟수를 함께 적용하며, 마지막 윈도우에 남은 팩터의 비용도 출력합니다. 실행 전 [my_gbp_cpp Python 바인딩을 빌드하고 설치합니다](solver/my_gbp_cpp/README.md#빌드).

```bash
OMP_NUM_THREADS=2 python example/toy_example/comparision_full.py
OMP_NUM_THREADS=2 python example/toy_example/comparision_window.py
```

`comparision_full.py`는 전체 그래프를 비교하고, `comparision_window.py`는 슬라이딩 윈도우를 비교합니다. GTSAM의 `UPDATE_WEIGHT`와 `my_gbp`의 `ETA_DAMPING`은 각 모드의 솔버 예제에서 읽습니다.

전체 그래프 비교는 각 솔버 예제의 `ITERATIONS`를 사용하며, UTIAS 비교와 같은 반복 횟수 및 최적화·출력·전체 실행 시간도 출력합니다. 각 솔버 폴더의 `results/full/`에 `states.csv`, `cost.csv`, `iteration_states.csv`, `trajectory.png`, `iterations.gif`, `metrics.json`을 저장하고, 통합 cost 그래프는 `example/toy_example/results/full_graph_cost.png`에 저장합니다. `--no-history`를 붙이면 반복 CSV/GIF 저장을 생략하고, 최종 궤적 PNG와 metrics JSON 및 통합 cost 그래프를 저장합니다.

<details>
<summary>로봇 두 대로 작은 그래프 직접 만들기</summary>

로봇 번호는 0부터 시작합니다. 첫 로봇에 prior와 오도메트리를 추가하고, 두 번째 로봇으로 향하는 거리·방위각 관측을 첫 로봇의 그래프에 등록합니다.

```bash
OMP_NUM_THREADS=2 python - <<'PY'
import numpy as np
import gabp
import gsolver


def transform(x, y):
    matrix = np.eye(4)
    matrix[:2, 3] = (x, y)
    return matrix


def make_pose(node_id, t, x, y):
    state = gsolver.SE3PoseVelValue()
    state.pose = transform(x, y)
    state.vel = np.zeros(6)
    return gsolver.SE3PoseVel(node_id, state, 0.1 * np.eye(12), t)


graph = gabp.MultiRobotGraph(robot_count=2)
a0 = make_pose('a0', 0.0, 0.0, 0.0)
a1 = make_pose('a1', 1.0, 1.1, 0.0)
b1 = make_pose('b1', 1.0, 1.0, 2.2)
graph.add_pose(0, 0.0, a0)
graph.add_pose(0, 1.0, a1)
graph.add_pose(1, 1.0, b1)

prior = gsolver.SE3PoseVelPrior('prior', transform(0.0, 0.0), 0.01 * np.eye(6))
odom = gsolver.SE3PoseVelPoseVel('odom', transform(1.0, 0.0), 0.05 * np.eye(6))
observation = gabp.RangeBearingFactor('a1_sees_b1', np.array([2.0, np.pi / 2]), np.diag([0.05, 0.03]))
graph.add_factor(0, prior, a0)
graph.add_factor(0, odom, a0, a1)
graph.add_factor(0, observation, a1, b1)

graph.iterate()
graph.prune_before(1.0)
graph.iterate()
print('두 번째 로봇의 추정 XY', b1.mu.pose[:2, 3])
PY
```

</details>

### `my_gbp_cpp`로 실행

`toy_example/my_gbp/`의 두 예제는 [my_gbp_cpp Python 바인딩](solver/my_gbp_cpp/README.md#빌드)으로 C++ 솔버를 호출합니다. 자세는 SE(2)로 표현하고, 랜드마크의 XY 좌표는 고정합니다. 각 팩터에 analytic Jacobian을 전달합니다. 팩터는 연결된 변수의 현재 belief 평균에서 선형화하며, 메시지를 보낼 때는 수신 팩터의 기여를 뺀 cavity를 사용합니다.

```bash
OMP_NUM_THREADS=2 python example/toy_example/my_gbp/multirobot_example.py
OMP_NUM_THREADS=2 python example/toy_example/my_gbp/multirobot_sliding_winddow_example.py
```

첫 예제는 전체 그래프에서 `ITERATIONS`회 반복합니다. 두 번째 예제는 최근 5개 시각의 그래프를 다시 구성하고, 이전에 계산한 자세를 초기값으로 넣어 윈도우마다 5회 반복합니다. 두 예제 모두 전체 XY RMSE와 전체 그래프의 팩터 비용을 출력하고, 실행 파일 옆에 추정 궤적과 기준 궤적을 담은 GIF를 저장합니다.

## 2. UTIAS MR.CLAM 실데이터에서 솔버 비교

UTIAS 예제는 저장소의 [MR.CLAM Dataset 1](dataset/MRCLAM1/MRCLAM_Dataset1)을 사용합니다. gsolver, GTSAM, my_gbp_cpp로 전체 그래프와 슬라이딩 윈도우를 실행할 수 있습니다. `Landmark_Groundtruth.dat`의 XY 좌표를 알려진 지도 위치로 사용하므로, 랜드마크 관측 팩터는 관측한 로봇 자세 하나만 제약합니다.

### GTSAM 빌드

GTSAM 예제와 솔버 비교를 실행하려면 같은 가상환경에 GTSAM을 설치합니다. GTSAM은 소스에 포함된 Eigen, METIS, pybind11을 사용합니다.

```bash
python -m pip install -r solver/gtsam/python/dev_requirements.txt
cmake -S solver/gtsam -B build/gtsam -DCMAKE_BUILD_TYPE=Release \
    -DGTSAM_BUILD_PYTHON=ON -DGTSAM_BUILD_TESTS=OFF \
    -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF \
    -DGTSAM_UNSTABLE_BUILD_PYTHON=OFF -DGTSAM_WITH_TBB=OFF \
    -DGTSAM_USE_BOOST_FEATURES=OFF -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF \
    -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
    -DPYTHON_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build/gtsam --config Release --target python-install --parallel 2
python -c 'import gtsam; print(gtsam.__file__)'
```

설치된 Python 패키지가 네이티브 라이브러리를 참조할 수 있도록 `build/gtsam` 디렉터리를 보관합니다.

### 문제 설정과 실행

세 솔버는 [problem_param.xml](example/UTIAS%20data/problem_param.xml)에서 같은 데이터 구간과 관측을 읽습니다. `start_time`은 모든 로봇의 데이터가 공통으로 존재하는 구간의 시작점으로부터의 오프셋입니다. `duration`은 실행 구간, `window`는 슬라이딩 윈도우 길이, `odom_dt`와 `landmark_dt`는 각각 자세와 랜드마크 관측의 샘플링 간격입니다. 시간 단위는 초이며, 팩터의 불확실성은 미터와 도 단위의 표준편차로 입력합니다.

각 실행 스크립트의 상단에서 반복 횟수 `solve_iter`를 설정합니다. gsolver는 `message_weight`로 새 변수→팩터 메시지의 반영 비율을, GTSAM은 `update_weight`로 Gauss–Newton 증분의 반영 비율을 정합니다. [my_gbp_cpp](solver/my_gbp_cpp/README.md#빌드)는 SE(2)와 analytic Jacobian을 사용하며, `eta_damping`은 이전 정보벡터의 반영 비율입니다. 윈도우가 이동하면 빠진 자세와 연결 팩터를 제거하고 남은 자세와 메시지를 이어서 사용합니다.

```bash
OMP_NUM_THREADS=2 python "example/UTIAS data/gsolver/main.py"
python "example/UTIAS data/gtsam/main_sliding_window.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/my_gbp/main_sliding_window.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/comparision_window.py"
```

각 스크립트는 단독으로 실행할 수 있습니다. `comparision_window.py`는 세 슬라이딩 윈도우 예제를 순서대로 실행한 뒤 전체 및 로봇별 XY RMSE, 전체 그래프 비용(`Full graph cost`), 최적화 시간과 윈도우당 평균 시간, 출력 및 전체 실행 시간을 표로 보여줍니다. 전체 그래프 비용은 윈도우에서 빠진 자세를 포함한 전체 최종 궤적에서 공통 prior, 오도메트리와 관측 팩터의 비용을 합산한 값입니다. 전체 XY RMSE는 모든 로봇의 추정 자세를 합쳐 계산하고, 최적화 시간은 반복 갱신 구간을 측정합니다.

전체 구간을 한 번에 풀려면 각 솔버의 `main_full.py`를 실행합니다. XML의 `start_time`과 `duration`으로 선택한 자세와 팩터를 모두 등록하고, 전체 그래프에서 `solve_iter`회 갱신합니다.

my_gbp_cpp 예제는 gsolver와 동일하게 새 자세의 초기 메시지 공분산에 `0.1 * I`를 사용합니다. 메시지 결합에 사용하는 약한 고정 prior의 표준편차는 `weak_prior_std`로 별도로 설정합니다. 전체 그래프에서 자세 증분을 반영하는 비율은 `main_full.py`의 `update_weight`에서 설정합니다.

```bash
OMP_NUM_THREADS=2 python "example/UTIAS data/gsolver/main_full.py"
python "example/UTIAS data/gtsam/main_full.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/my_gbp/main_full.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/comparison_full.py"
```

`comparison_full.py`는 세 솔버의 전체 그래프 예제를 실행하고, 각 예제에서 설정한 반복 횟수와 비용, RMSE, 실행 시간을 비교합니다.
초기 상태(0회차)부터의 전체 팩터 비용을 `example/UTIAS data/results/full_graph_cost.png`에 저장합니다. `--no-history`로 실행해도 이 비교 그래프는 저장됩니다.

### 실행 결과와 반복 이력

단독 실행은 각 실행 스크립트의 `save_iteration_history`를 사용합니다. 두 비교 스크립트는 [comparision_window.py](example/UTIAS%20data/comparision_window.py)의 `History_param`을 세 솔버에 적용합니다. 명령행의 `--history` 또는 `--no-history`가 파일의 기본값보다 우선합니다.

| 이력 옵션 | 실행 중 출력 및 저장 |
| --- | --- |
| `False` / `--no-history` | 최종 요약을 터미널에 출력하고 `trajectory.png`에 전체 추정 궤적과 참 궤적을 그립니다. |
| `True` / `--history` | 최종 요약과 `trajectory.png`에 더해 최종 자세와 참 자세(`states.csv`), 반복별 비용(`cost.csv`), 반복별 자세(`iteration_states.csv`), 반복 과정(`iterations.gif`)을 저장합니다. |

슬라이딩 윈도우 결과는 `example/UTIAS data/` 아래 각 솔버 폴더의 `results/`에 저장됩니다. 전체 그래프 결과는 각 솔버의 `results/full/`에 저장됩니다. 이전 실행의 파일도 폴더에 남습니다.

## C++ 라이브러리만 빌드

```bash
cmake -S . -B build-cpp -DCMAKE_BUILD_TYPE=Release \
    -DGABP_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF
cmake --build build-cpp --config Release --target gabp_factors gabp_multirobot_graph --parallel 2
```

관측 팩터는 `gabp_factors`를, 다중 로봇 그래프 관리는 `gabp_multirobot_graph`를 링크합니다. 관련 헤더는 [include/factors](include/factors)와 [include/multirobot](include/multirobot)에 있습니다. 데이터셋 영상 스크립트 [animate_mrclam.py](dataset/MRCLAM1/animate_mrclam.py)를 별도로 실행하려면 `python -m pip install imageio-ffmpeg`를 추가로 실행합니다.
