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
print('두 번째 로봇의 추정 XY', b1.mu.pose[:2, 3])
PY
```

</details>

## 1. `toy_example`에서 로봇별 그래프 비교

[공통 문제](example/toy_example/util/problem.py)에서 로봇 3대는 각각 `(0, 0, 0)`, `(1, 1, 0)`, `(1, 0, 0)`에서 시작합니다. 각 로봇은 조향각을 바꿔 세 번 이동하며 시작을 포함해 자세를 4개씩 가집니다. 편향된 오도메트리로 초기 궤적을 만들고, 각 시각에 서로 거리와 방위각을 관측합니다. 비용은 로봇 1의 첫 자세 prior 1개, odometry 9개, 방향별 로봇 관측 24개로 계산합니다.

| 예제 | 그래프와 반복 방식 |
| --- | --- |
| `gtsam_ADMM` | 로봇별 GTSAM 그래프를 순차 갱신하고 공유 XY를 ADMM으로 합의합니다. 로봇 간 관측과 합의 팩터는 TBB 지원 GTSAM에서 병렬 선형화할 수 있습니다. |
| `gtsam` | 모든 로봇의 자세를 한 그래프에 두고 Gauss–Newton으로 배치 최적화합니다. |
| `my_gbp` | 한 그래프 안에서 C++ GBP 메시지와 belief를 OpenMP로 갱신합니다. |
| `my_gbp_multirobot` | 로봇 그래프를 순차 실행하고 각 그래프 내부는 OpenMP로 갱신합니다. 외부 라운드에서 로봇 간 가우시안 메시지를 교환합니다. |

각 솔버는 `build_graph.py`로 그래프를 만들고 `main.py`로 단독 실행할 수 있습니다. 반복 횟수는 각 `main.py` 상단에 있습니다. 가상환경에 [GTSAM](#gtsam-빌드), [ADMM 바인딩](#로봇별-gtsam과-admm-합의), [my_gbp_cpp 바인딩](solver/my_gbp_cpp/README.md#빌드)을 설치합니다.

```bash
python example/toy_example/run_all.py
python example/toy_example/multirobot.py
python example/toy_example/gbp.py --internal-iters 500 --internal-iters-per-exchange 1 10 100
```

단일 그래프는 `INTERNAL_ITERS`만큼 갱신합니다. 분할 그래프의 기본 설정은 외부 교환 1회 전 각 로봇의 내부 반복 10회(`INTERNAL_ITERS_PER_EXCHANGE`), 전체 외부 교환 50회(`EXTERNAL_ITERS`)입니다. 세 로봇이 순차로 각각 한 번씩 갱신하면 내부 반복 1회입니다.

`run_all.py`는 네 솔버를 누적 내부 반복 수로, `multirobot.py`는 두 분할 솔버를 외부 교환 횟수로 비교합니다. `gbp.py`는 모든 설정에 누적 내부 반복 500회를 적용하고, 분할 GBP의 교환 간격 1·10·100회를 비교합니다. 전체 내부 반복 수가 교환 간격의 배수가 아니면 마지막 블록은 남은 내부 반복만 수행합니다.

비교별 결과 폴더 `example/toy_example/results/{run_all,multirobot,gbp}/`에 `summary.csv`, `full_graph_costs.csv`, `full_graph_cost.png`가 저장됩니다. 솔버별 `iteration_costs.csv`에는 내부 갱신 직후와 외부 교환 직후의 비용을 기록합니다. 전체 그래프 비용은 prior, odometry, 거리·방위각 관측 항의 합으로 계산합니다. 자세 이력 CSV와 GIF는 `--history`로 저장합니다.

## 2. UTIAS MR.CLAM 실데이터에서 솔버 비교

UTIAS 전체 그래프 예제는 저장소의 [MR.CLAM Dataset 1](dataset/MRCLAM1/MRCLAM_Dataset1)을 사용합니다. `Landmark_Groundtruth.dat`의 XY 좌표를 알려진 지도 위치로 사용하므로, 랜드마크 관측 팩터는 관측한 로봇 자세 하나만 제약합니다.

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

솔버는 [util/problem_param.xml](example/UTIAS%20data/util/problem_param.xml)에서 같은 데이터 구간과 관측을 읽습니다. `start_time`은 모든 로봇의 데이터가 공통으로 존재하는 구간의 시작점으로부터의 오프셋입니다. `duration`은 실행 구간이며, `odom_dt`와 `landmark_dt`는 각각 자세와 랜드마크 관측의 샘플링 간격입니다. 시간 단위는 초이며, 팩터의 불확실성은 미터와 도 단위의 표준편차로 입력합니다. 공통 데이터 로딩, 이력 저장, 시각화 코드는 `util/`에 있습니다.

### 전체 그래프와 CPU 병렬화 비교

| 예제 | 그래프와 실행 방식 |
| --- | --- |
| `gtsam/main.py` | 전체 로봇을 단일 그래프에 두고 Gauss–Newton으로 최적화 |
| `my_gbp/main.py` | 전체 로봇을 단일 GBP 그래프에 두고 그래프 내부를 OpenMP로 갱신 |
| `gtsam_ADMM/main.py` | 로봇별 GTSAM 그래프를 순차 갱신한 뒤 외부 XY 합의 |
| `my_gbp_multirobot/main.py` | 로봇별 그래프를 순차 갱신하고 각 그래프 내부에서 OpenMP를 사용한 뒤 외부 메시지 교환 |

```bash
python "example/UTIAS data/run_all.py" --threads 1 8 --repeats 3
python "example/UTIAS data/run_all.py" --solvers gtsam_ADMM my_gbp_multirobot --threads 1 4 8
```

`run_all.py`는 실행을 하나씩 진행합니다. Linux에서는 실행별로 같은 CPU 집합을 할당하고 OpenMP 스레드 수를 설정합니다. 각 구성은 공통 XML에서 같은 문제를 만들고, 같은 누적 내부 반복을 수행합니다. `--internal-iters`는 누적 반복 수이고 `--internal-iters-per-exchange`는 분할 솔버의 교환 간격입니다. 비교 곡선의 비용은 모든 내부 반복에서 기록합니다.

`results/run_all/`에 전체 비용 곡선, 시간 비교 그림, 반복 실행별 CSV와 중앙값 요약 CSV를 저장합니다. 최적화 시간은 내부 반복과 외부 교환에 걸린 시간의 합입니다. 프로세스 전체 시간과 그래프 구성 시간은 별도 열로 기록합니다.

### gsolver를 포함한 전체 그래프 비교

`comparison_full.py`는 gsolver, GTSAM 배치, 단일 그래프 GBP의 `main.py`를 차례대로 실행합니다. 각 파일에서 반복 횟수와 솔버 설정을 조정할 수 있습니다.

```bash
OMP_NUM_THREADS=2 python "example/UTIAS data/gsolver/main.py"
python "example/UTIAS data/gtsam/main.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/my_gbp/main.py"
OMP_NUM_THREADS=2 python "example/UTIAS data/comparison_full.py"
```

`comparison_full.py`는 비용, RMSE, 실행 시간을 비교하고 초기 상태부터의 전체 팩터 비용을 `example/UTIAS data/results/full_graph_cost.png`에 저장합니다. `--no-history`로 실행해도 이 비교 그래프는 저장됩니다.

### 로봇별 GTSAM과 ADMM 합의

로봇마다 로컬 GTSAM 그래프를 풀고, 거리·방위각 관측에 필요한 상대 로봇의 XY 복사본을 합의시킵니다. 기존 GTSAM Python 환경에서 ADMM 합의 모듈을 빌드한 뒤 예제를 실행합니다.

```bash
python -m pip install nanobind
cmake -S src/gtsam/admm -B build/gtsam_admm -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build/gtsam_admm --parallel 2
cmake --install build/gtsam_admm --prefix "$VIRTUAL_ENV"
```

`gtsam_ADMM/build_graph.py`에서 모든 자세를 로봇별 그래프에 먼저 등록하고, 첫 외부 교환에서 공유 XY 복사본을 추가합니다. `main.py`와 `comparison_pallel.py`에서 각 로봇의 GTSAM 최적화를 순차 실행합니다. 각 라운드에서는 로컬 Gauss–Newton 스텝을 마친 뒤 공유 XY를 모아 ADMM 합의를 수행합니다.

```bash
python "example/UTIAS data/gtsam_ADMM/main.py" --internal-iters-per-exchange 10 --external-iters 20
```

`results/gtsam_ADMM/`에 최종 궤적과 `iteration_costs.csv`를 저장합니다. CSV에는 누적 내부 반복 수, 외부 교환 횟수, 공통 cost와 교환 직후의 primal·dual residual이 포함됩니다. 공통 cost는 prior, odometry, 관측 팩터로 계산합니다.

`comparison_pallel.py`는 GTSAM + ADMM과 로봇별 my_gbp_cpp를 두 프로세스에서 동시에 실행합니다. 기본 반복 횟수는 파일 상단의 `EXTERNAL_ITERS`와 `INTERNAL_ITERS`에서 설정합니다.

```bash
OMP_NUM_THREADS=2 python "example/UTIAS data/comparison_pallel.py"
```

`results/parallel_comparison/`에 RMSE·cost 비교표, 외부 반복별 공통 cost의 CSV와 PNG, 솔버별 실행 로그와 궤적을 저장합니다. `--external-iters`와 `--internal-iters`로 두 솔버의 반복 횟수를 함께 바꿀 수 있고, `--history`로 개별 반복 이력과 GIF를 저장할 수 있습니다. 실행 시간은 두 프로세스가 같은 머신에서 동시에 실행됐을 때의 값입니다.

`robot_iteration_cost.csv`에는 초기 상태, 각 내부 스텝 직후, 각 외부 교환 직후의 로봇별 비용이 들어갑니다. `internal_iter`는 해당 외부 라운드에서의 내부 스텝 번호입니다. 공통 비용의 prior·odometry는 자세 소유자에게, 랜드마크·로봇 간 관측은 관측자에게 배정합니다. `local_graph_cost`는 GTSAM에서 XY 복사본과 합의 패널티를 포함한 로컬 그래프 비용, GBP에서 로컬 팩터와 변수 prior의 energy입니다. `consensus_penalty_cost`는 GTSAM + ADMM의 로컬 비용에 포함된 항입니다. 로봇별 비용을 평가하는 시간은 `Optimizer time`과 별도로 측정합니다.

### 실행 결과와 반복 이력

각 솔버의 명령행에서 `--history` 또는 `--no-history`로 반복 이력 저장 여부를 선택합니다. `run_all.py --history`는 실행 구성별 첫 시도의 이력을 저장합니다.

| 이력 옵션 | 실행 중 출력 및 저장 |
| --- | --- |
| `False` / `--no-history` | 최종 요약을 터미널에 출력하고 `trajectory.png`에 전체 추정 궤적과 참 궤적을 그립니다. |
| `True` / `--history` | 최종 요약과 `trajectory.png`에 더해 최종 자세와 참 자세(`states.csv`), 반복별 비용(`cost.csv`), 반복별 자세(`iteration_states.csv`), 반복 과정(`iterations.gif`)을 저장합니다. |

네 솔버 벤치마크에서 쓰는 `main.py`의 결과는 공통 `results/` 아래에 저장됩니다. `comparison_full.py`의 개별 솔버 결과와 gsolver 단독 실행 결과는 해당 솔버 폴더의 `results/full/`에 저장됩니다.

## C++ 라이브러리만 빌드

```bash
cmake -S . -B build-cpp -DCMAKE_BUILD_TYPE=Release \
    -DGABP_BUILD_PYTHON=OFF -DBUILD_TESTING=OFF
cmake --build build-cpp --config Release --target gabp_factors gabp_multirobot_graph --parallel 2
```

관측 팩터는 `gabp_factors`를, 다중 로봇 그래프 관리는 `gabp_multirobot_graph`를 링크합니다. gsolver 연동 코드는 [include/gsolver](include/gsolver)와 [src/gsolver](src/gsolver), GTSAM용 ADMM 코드는 [include/gtsam/admm](include/gtsam/admm)와 [src/gtsam/admm](src/gtsam/admm)에 있습니다. 데이터셋 영상 스크립트 [animate_mrclam.py](dataset/MRCLAM1/animate_mrclam.py)를 별도로 실행하려면 `python -m pip install imageio-ffmpeg`를 추가로 실행합니다.

my_gbp_cpp의 팩터와 다중 로봇 구현, Python 바인딩은 [solver/my_gbp_cpp](solver/my_gbp_cpp)에 있습니다. 솔버를 설치한 뒤 GaBP_Tutorial 루트에서 참조 Python 솔버와 toy 예제를 사용하는 통합 테스트를 실행할 수 있습니다.

~~~bash
OMP_NUM_THREADS=4 python -m unittest discover -s tests/my_gbp_cpp_integration
~~~
