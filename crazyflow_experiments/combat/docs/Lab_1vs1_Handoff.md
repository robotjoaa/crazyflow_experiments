# Combat Sim2Real — Lab 1 vs 1 검증 전달 가이드

> **기준 레포지토리 및 커밋 버전**
> - **Repository**: `https://github.com/robotjoaa/crazyflow_experiments.git` (브랜치: `combat`)
> - **기준 커밋 (`origin/combat`)**: `70373a7c8e21af1113a75cf4b9f674f2f793b2b8` (`70373a7`, 2026-12-30, `"add rerun visualizer"`)
>   - `CombatAgent`, `Mission`, `MockBackend`, `accel_limit=3.0`, `power_cap=True`, `lab_1vs1*` / `lab_2vs2*` 맵, `mappo_lab_1vs1_strong` 체크포인트 로드(`hardware=True`) 및 **`RerunViewer`, `RunRecorder`, `ReplayBackend`, `TickResult.info["fired"]`** 가 모두 포함되어 있습니다.
>   - *(참고: 직전 커밋 `ff3919a` 기준 환경에서는 `RerunViewer`/`RunRecorder`가 없으며, 사격 이벤트는 `step.result.shots`를 사용합니다.)*

본 문서는 `crazyflow_experiments.combat.sim2real` 패키지(`CombatAgent` + `Mission`)를 실제 랩 환경(`cf2x_L250` + LED 링, 5 × 4 × 3 m 아레나)에서 **1 vs 1**으로 우선 검증하기 위한 실행 세팅, 연동 방법 및 데이터 수집 가이드입니다.

- **단기 목표**: 기존 랩 제어 루프에서 `Mission` + `RerunViewer` 인터페이스를 통해
  1. **비전투 호버/라이프사이클(Step 0)**,
  2. **체크포인트 없는 휴리스틱 1 vs 1(Step 1)**,
  3. **`accel_limit=3.0`이 적용된 학습 정책 1 vs 1(Step 2)**
  을 실시간 Rerun 시각화·녹화(`.rrd` / `.npz`)와 함께 순차 검증하고, 추후 2 vs 2 / 2 vs 3 확장과 Domain Randomization(DR) 고도화에 필요한 실측 로그를 확보합니다.

---

## 1. 환경 설치 및 사전 확인

### 1.1 설치
- **레포지토리 내에서 Pixi 사용 시 (권장)**:
  `combat-deploy` 환경은 CPU 전용 경량 패키지(`numpy`, `scipy`, `jax==0.11.1`, `torch` CPU, `rerun-sdk`)만 포함하며, Crazyflow/MuJoCo/CUDA를 요구하지 않습니다.
  ```bash
  pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy python <lab_script.py>
  ```
- **랩 전용 Python 환경에 `pip`로 설치 시**:
  ```bash
  pip install "crazyflow_experiments[combat-runtime] @ git+https://github.com/robotjoaa/crazyflow_experiments.git@combat"
  ```
  > **필수 환경변수 (`pip` 설치 시 반드시 설정)**
  > ```bash
  > export SCIPY_ARRAY_API=1
  > export JAX_PLATFORMS=cpu
  > ```
  > (`SCIPY_ARRAY_API=1`이 없으면 JAX 배열의 쿼터니언 변환에서 오류가 발생합니다.)

### 1.2 비행 전 드라이런 (시뮬레이터 없이 검증)
```bash
# combat-deploy 환경에서 체크포인트 단독 실행 (이상 드론 기준)
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy \
  python crazyflow_experiments/combat/examples/own_loop.py \
  saves/combat/mappo_lab_1vs1_strong_seed0_2026-12-30_13-42-15
```
*(학습 환경 `combat`이 설치된 머신이라면 `examples/mission_in_crazyflow.py`로 Crazyflow 물리 위에서 전체 이륙→교전→퇴장→착륙을 미리 확인할 수 있습니다.)*

---

## 2. 아레나, 좌표계 및 펌웨어 필수 세팅

### 2.1 아레나 및 이륙 패드 배치 (1 vs 1)
- **아레나 크기 (= 기본 지오펜스)**: **5.0 × 4.0 × 3.0 m** (`x ∈ [-2.5, 2.5]`, `y ∈ [-2.0, 2.0]`, `z ∈ [0.0, 3.0]`, 빈 공간)
  - 벽면 외곽에 최소 **0.3 m 이상**의 물리적 여유 공간(그물/벽/천장)과 아레나 경계까지의 모캡 커버리지가 확보되어야 합니다.
- **드론 배치 및 배열 순서** (항상 **아군 먼저, 적군 나중**):

| 인덱스 | 팀 (`faction`) | 이륙 패드 (`z=0`) | 비행 시작 포즈 (`start_pos`) | 시작 `yaw` |
|---:|---|---|---|---|
| `0` | `ally` (아군) | `(-1.8, 0.0, 0.0)` m | `(-1.8, 0.0, 1.5)` m | `0.0` rad (`+x` 방향) |
| `1` | `enemy` (적군) | `(+1.8, 0.0, 0.0)` m | `(+1.8, 0.0, 1.5)` m | `3.14` rad (`-x` 방향) |

### 2.2 배열 규약 및 단위 변환
- **좌표계**: 단일 오른손 월드 좌표계(world frame, `+z` 상방), 모든 입출력은 **SI 단위** (`m`, `m/s`, `rad`, `rad/s`).
- **쿼터니언**: **scalar-last `(qx, qy, qz, qw)`** (body-to-world).
- **입력 `Snapshot`** (30 Hz 매 틱 전달):
  - `pos (2, 3)`: 모캡 위치 (`m`)
  - `vel (2, 3)`: 온보드 EKF 속도 (`m/s`)
  - `quat (2, 4)`: 온보드 EKF 자세 (`xyzw`, 단위 노름 허용오차 `1e-3`)
  - `valid (2,)`: 센서 유효/최신 여부 (`bool`). `False`·NaN·단위 노름 이탈 시 `Mission`이 자동 중단 및 안전 착륙으로 전환합니다.
- **출력 `step.setpoint` `(2, 16)`**:
  - 열 순서: `[x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz]` (`ax=ay=az=0`, `wx=wy=0`, `wz=yaw_rate`)
  - **cflib `send_full_state_setpoint` 변환 주의**:
    - 위치·속도는 `m`, `m/s` 그대로, 쿼터니언은 `xyzw` 그대로 전달
    - **body rate `(wx, wy, wz)`는 `rad/s → deg/s` 변환**이 필요하며, **yaw rate 부호(`+`/`-`)는 프로펠러 제거 벤치에서 1회 검증**해야 합니다.

### 2.3 Crazyflie 펌웨어 필수 설정 및 시뮬레이터 정합 확인 (Preflight)
1. **추정기/제어기**:
   - `stabilizer.estimator = 2` (Kalman EKF)
   - `stabilizer.controller = 2` (Mellinger)
2. **Mellinger 질량 보정 (`ctrlMel.mass`, 필수 — Preflight 수정 필요)**:
   - 기본 펌웨어 질량(`0.029` kg) 그대로 비행하면 LED 링 포함 `cf2x_L250`(`0.0328 + 0.0033 = 0.0361` kg)이 **호버에서 약 −0.15 m/s로 침강**합니다.
   - Preflight에서 **`ctrlMel.mass`를 배터리+LED 링+마커 포함 실측 비행 질량**(미측정 시 `0.0361` kg)으로 **반드시 수정**해야 합니다. (`setpoint_anchor="reference"`와 함께 Option C를 구성)
3. **모터 출력 제한 및 배터리 보상 (랩 펌웨어 확인 완료)**:
   - **`powerDistributionCap` 활성화 확인**: 시뮬레이터 `lab.yaml`의 `power_cap: true`와 일치 (상단 포화 시 토크 유지, 4개 모터 일괄 하향).
   - **`motorPowerSet.idleThrust = 0` 확인**: 시뮬레이터 `power_cap: true`의 최소 모터 출력(idle thrust 0)과 일치.
   - **Brushed 배터리 전압 보상 상시 작동 확인**: 저전압 구간에서도 호버 추력을 유지하기 위해 펌웨어가 PWM을 자동 상향 보상합니다. 단, PWM 상한(65535)은 고정이므로 전압이 떨어질수록 상단 여유(headroom)가 줄어들어 `powerDistributionCap`에 더 빨리 도달합니다(학습에서는 `dr_thrust`로 포화 여유 편차를 흡수).
4. **LED 링 커스텀 펌웨어 (장착 시, 선택)**:
   - `combat/firmware/` 패치 적용 시 `ring.effect = 19`, `combat.team` (`0`: 아군 파랑, `1`: 적군 빨강), `combat.hp` (`[0, 1]`), `combat.attackCount` (사격 시 +1 증가 → 헤드라이트 150 ms 점멸).

---

## 3. 단계별 1 vs 1 검증 시나리오

모든 단계는 동일한 `Mission` 루프를 사용하며, **`agent` 생성 부분만 교체**해 단계적으로 진행합니다.

### 사용 가능한 1 vs 1 맵 비교
| 맵 | 유닛 타입 | 최대 속도 | HP / 데미지 | 쿨다운 | 사거리 | 비고 |
|---|---|---:|---:|---:|---:|---|
| `lab_1vs1_strong` | `STRONG_DRONE` vs `STRONG_DRONE` | `0.6 m/s` | `70 / 24` | `1.21 s` | `0.8 m` | **권장 1순위** (저속·추력 여유 큼, 3타 킬) |
| `lab_1vs1` | `DRONE` vs `DRONE` | `0.8 m/s` | `45 / 12` | `0.61 s` | `1.0 m` | 기본 속도 (`2 vs 3` 목표 유닛과 동일 스펙) |

### Step 0 — 비전투 호버 & 라이프사이클 검증 (체크포인트 불필요)
- **목적**: 이륙(0.4 m/s) → 시작 포즈 핸드오버(±0.1 m, ±0.3 rad, <0.1 m/s 15틱 유지) → **10초간 호버(침강 없음 확인)** → 자동 종료 후 벽면 퇴장존 이동 및 착륙 검증.
- **설정**:
  ```python
  agent = sim2real.make(
      "lab_1vs1_strong",          # 또는 "lab_1vs1"
      policy="stop",              # 아군 정지/호버
      ids=["cf1", "cf2"],
      ticks_per_step=6,           # 5 Hz 의사결정, 30 Hz 셋포인트
      enemy_policy_mode="passive",# 적군도 호버, 사격 없음
      setpoint_anchor="reference",
      accel_limit=3.0,
      episode_limit=50,           # 50 decisions @ 5 Hz = 10 s
  )
  ```

### Step 1 — 휴리스틱 vs 휴리스틱 1 vs 1 (체크포인트 불필요)
- **목적**: 학습 정책 없이 **전투 룰 + ORCA3D 충돌 회피 + 사격/HP 감소 + 사망 드론 퇴장(`RETIRING`) 중 생존 드론 회피(`avoid` 마스크)** 를 실기에서 검증.
- **설정**:
  ```python
  agent = sim2real.make(
      "lab_1vs1_strong",            # 1차: 0.6 m/s 안정 확인 후 2차로 "lab_1vs1" (0.8 m/s) 확인
      policy="smax",                # 아군 SMAX 휴리스틱
      ids=["cf1", "cf2"],
      ticks_per_step=6,
      enemy_policy_mode="heuristic",# 적군 공격-이동 휴리스틱
      smax_scan_range=4.0,          # 5 m 아레나에서 아군이 적을 놓치지 않고 교전하도록 설정
      setpoint_anchor="reference",
      accel_limit=3.0,
      episode_limit=150,            # 30 s (lab_1vs1은 100 = 20 s)
  )
  ```

### Step 2 — 학습 정책 1 vs 1 (`accel_limit=3.0`)
- **목적**: DR로 학습된 `actor.th` 체크포인트를 실제 드론에 올려 폐루프 전투 실증.
- **기본 체크포인트**:
  - `saves/combat/mappo_lab_1vs1_strong_seed0_2026-12-30_13-42-15`
    - 최신 `lab` + `strong_1vs1` 프리셋(`accel_limit=3.0`, `power_cap=True`, `dr_rotor=0.3`, 20M 스텝 MAPPO) 학습본.
    - 512 에피소드 평가: vs `heuristic` **승률 99.8% / 추락 0.000 / min sep 0.394 m**, vs `smax` **96.3% / 추락 0.000**, `hardware=True` 별도 오버라이드 없이 통과.
    - *(참고: 구버전 `mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14`를 사용할 경우에만 `accel_limit=3.0` 오버라이드를 명시해야 합니다.)*
- **설정**:
  ```python
  agent = sim2real.load(
      "saves/combat/mappo_lab_1vs1_strong_seed0_2026-12-30_13-42-15",
      hardware=True,              # cf2x_L250, led_ring, 5 Hz, controller_mass, reference anchor 검사
      ids=["cf1", "cf2"],
  )
  ```

---

## 4. Lab 제어 루프 연동 예시 (`Mission` + `Snapshot`)

```python
import time
import numpy as np
from crazyflow_experiments.combat import sim2real

DRONE_IDS = ["cf1", "cf2"]  # [ally, enemy] 순서 고정

def build_agent() -> sim2real.CombatAgent:
    # Step 0 / Step 1 / Step 2 중 선택
    return sim2real.load(
        "saves/combat/mappo_lab_1vs1_strong_seed0_2026-12-30_13-42-15",
        hardware=True,
        ids=DRONE_IDS,
    )

def warmup_jit(agent: sim2real.CombatAgent, mission: sim2real.Mission) -> None:
    """이륙 전 CPU JAX JIT 컴파일을 미리 끝내 비행 중 스톨을 방지합니다.

    `CombatAgent`(의사결정 틱, 중간 틱, 종료 판정)와 `Mission`(퇴장용 ORCA)의
    모든 jitted 함수를 실행한 뒤, 같은 인스턴스를 `mission.start(real_snap)`으로
    다시 시작하면 캐시된 컴파일 결과를 그대로 사용합니다.
    """
    pads = np.array([[u.start_pos[0], u.start_pos[1], 0.0] for u in agent.spec.units])
    yaw = np.array([u.start_yaw for u in agent.spec.units])
    mock = sim2real.MockBackend(pads, yaw)
    mission.start(mock.snapshot())
    active_ticks = 0
    for _ in range(200):
        out = mission.step(mock.snapshot())
        mock.fly(out.setpoint)
        if out.result is not None:
            active_ticks += 1
            if active_ticks > agent.spec.ticks_per_step:
                break
        if out.done:
            break
    mission.abort("warmup")
    mission.step(mock.snapshot())  # RETIRING 경로의 ORCA JIT 컴파일

# 1) 초기화 및 JIT 워밍업 (워밍업한 agent/mission 인스턴스를 그대로 사용)
agent = build_agent()
mission = sim2real.Mission(agent)
warmup_jit(agent, mission)

# 2) 실제 비행 시작 (드론 2대가 패드 z=0에 대기 중)
# measure_all_drones() -> {"cf1": (pos_3, vel_3, quat_xyzw_4), "cf2": (...)}
t0 = time.monotonic()
snap = agent.snapshot_from(measure_all_drones(), t=0.0)
mission.start(snap)

max_hp = np.array([u.hp for u in agent.spec.units], dtype=np.float32)
attack_counts = np.zeros(len(DRONE_IDS), dtype=np.int32)
period = 1.0 / agent.spec.game_freq  # 1/30 s
next_tick = time.monotonic()

# Rerun 실시간 시각화 + .rrd/.npz 동시 저장 (비블로킹 백그라운드 스레드)
# - 같은 PC에서 보기: mode="live"
# - 별도 모니터링 PC로 보내기: mode="connect", addr="<viewer_pc_ip>:9876"
# - 화면 없이 녹화만: mode="off"
# - 가상 장애물 표시(Stage 2): virtual_obstacles=True
with sim2real.RerunViewer(
    mission,
    mode="live",
    record="results/combat/lab_1vs1.rrd",
    raw_record="results/combat/lab_1vs1.npz",
) as viewer:
    while True:
        t_tick_start = time.monotonic()
        step = mission.step(snap)
        tick_compute_ms = (time.monotonic() - t_tick_start) * 1000.0

        # Phase별 명령 전송
        for i, drone_id in enumerate(agent.spec.ids):
            phase = step.phases[i]
            if phase in (sim2real.Phase.LANDED, sim2real.Phase.CRASHED):
                stop_motors(drone_id)
            elif phase == sim2real.Phase.FAULT_LANDING:
                firmware_land(drone_id)  # 측정 유실 드론: 펌웨어 자체 착륙
            else:
                send_full_state_setpoint(drone_id, step.setpoint[i])

        # 비블로킹 시각화 + 원시 로그 저장 (진단값 diagnostics는 선택)
        viewer.log(
            snap,
            step,
            diagnostics={
                "tick_duration_ms": tick_compute_ms,
                # "pose_age_ms": pose_age_ms,  # shape (N,) 또는 스칼라
                # "battery_v": vbat,           # shape (N,)
            },
        )

        # 이벤트 콘솔 출력
        for e in step.events:
            who = "mission" if e.unit is None else agent.spec.ids[e.unit]
            pname = "" if e.phase is None else e.phase.name
            print(f"[{e.tick / 30:6.2f}s] {who:>7} {pname:<13} {e.reason}")

        # 전투 상태 추출 (LED 링 업데이트용)
        if step.result is not None:
            hp_ratio = np.asarray(agent.state.hp, dtype=np.float32) / max_hp
            fired = np.asarray(step.result.info["fired"], dtype=bool)
            attack_counts += fired.astype(np.int32)
            # update_led_ring(drone_id, hp_ratio[i], attack_counts[i])  # 변화 있을 때만 전송

        # 오퍼레이터 긴급 중단 시: mission.abort("operator")

        if step.done:
            break

        next_tick += period
        sleep_s = next_tick - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)
        snap = agent.snapshot_from(measure_all_drones(), t=time.monotonic() - t0)
```

### Rerun 시각화 및 오프라인 리플레이 빠른 명령
- **시뮬레이션으로 Rerun 화면 미리 확인**:
  ```bash
  pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat \
    python crazyflow_experiments/combat/examples/mission_in_crazyflow.py \
    saves/combat/mappo_lab_1vs1_strong_seed0_2026-12-30_13-42-15 \
    --viewer live --realtime --record results/combat/sim_1vs1.rrd --raw-record results/combat/sim_1vs1.npz
  ```
- **저장된 실기 `.npz` 로그를 오프라인 Rerun 뷰어에서 재생 / `.rrd`로 변환**:
  ```bash
  pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy \
    python -m crazyflow_experiments.combat.sim2real.viewer results/combat/lab_1vs1.npz \
    --viewer live --realtime
  ```
  *(가상 장애물 맵 로그를 반투명 와이어프레임으로 보려면 `--virtual-obstacles` 추가)*

### 운용 중 주요 안전 규칙 (`Mission` 기본 동작)
- **자동 중단 조건**: 측정 무효(`valid=False` / NaN / 쿼터니언 비단위), 지오펜스 이탈(5 × 4 × 3 m), 이륙·핸드오버 15초 초과, `mission.abort(reason)` 호출.
- **추락 감지**: `HOLD`/`ACTIVE`/`RETIRING` 중 고도 `0.05 m` 미만 시 `CRASHED` 전환(모터 정지). 기본값은 전투 계속 진행이며, 추락 즉시 전체 중단하려면 `sim2real.LifecycleConfig(abort_on_crash=True)`를 전달합니다.
- **퇴장존**: 사망 드론은 벽면 0.4 m 안쪽의 빈 퇴장존으로 0.55 m/s로 이동 후 착륙하며, 20초 내 미도달 시 제자리 착륙합니다.

---

## 5. Domain Randomization 실측 현황 (2026-12-04 기준) 및 추가 측정 항목

기존 단일 드론 실기 로그(`real_results/2026-12-04/`, `cf01`, 6개 비행 + `mocap.jsonl`, `ctrlMel.mass=0.029`, unlabeled single marker)에서 **이미 확인된 값**과, 해당 로그만으로는 **확인할 수 없어 이번에 추가로 측정해야 할 항목**을 구분했습니다.

### 5.1 기존 `real_results/2026-12-04`에서 이미 확인된 값 (재측정 불필요)

| 파라미터 | `lab.yaml` 추정값 | 2026-12-04 실측 분석 결과 | DR 시사점 |
|---|---|---|---|
| **배터리 전압 보상 & 상단 추력 여유 저하 (`thrust_scale`, `dr_thrust`)** | `1.0`, `±0.05` | Brushed 배터리 보상이 추력을 유지하기 위해 호버 PWM을 상향: `3.5–3.7V` **0.753** → `3.4–3.5V` **0.785** → `3.3–3.4V` **0.810** → `3.2–3.3V` **0.832** → `3.0–3.2V` **0.847** (상단 여유 25%→15% 축소, 유효 최대 추력 비 약 `0.98→0.87`). 모터 불균형 `m1/m3` vs `m2/m4` 약 `0.15` PWM | 배터리 보상으로 호버 추력은 유지되나 **최대 가용 추력 여유가 약 −12% 이상 축소**됨 → `dr_thrust: 0.05`보다 더 넓은 범위로 포화 여유를 DR하고, 저전압 안전 임계치를 관리해야 함 |
| **센서 노이즈 (`obs_noise`)** | `[0.001, 0.02, 0.005]` | 정지 모캡(220 Hz, 3초) pos std **`0.05–0.17 mm`**; 10초 호버 EKF vel std **`0.005–0.014 m/s`**, roll/pitch/yaw std **`0.0038–0.0054 rad`** (`0.22–0.31°`) | 현재 `lab.yaml` 값이 실측과 매우 잘 부합(충분히 보수적) |
| **EKF 텔레메트리 지연 (`telemetry_delay`)** | `0.01 s` | 수신 나이 차 `motion_age - mocap_age` **p50 5–6.5 ms / p95 15–16.5 ms**, 모캡 미분속도 대비 `estimated_vz` 위상 지연 **~0–20 ms** | 현재 `0.01 s` (10 ms) 설정이 실측 범위와 일치 |
| **안정 호버 잔류 속도 (`init_vel_noise`)** | `0.05 m/s` | 안정 호버 구간 잔류 속도 **p50 `0.016–0.027 m/s`, p95 `0.037–0.090 m/s`** | `0.05 m/s`는 합리적이나 `0.4 m/s` 이륙 직후 핸드오버 값은 1 vs 1에서 재확인 권장 |
| **호스트 루프 지터 (`tick_jitter`, 1대 기준)** | `0.1` (±10%) | 50 Hz(20 ms) 루프 p95 지터 **0.5%**로 안정적이나, 간헐적 스파이크(**max 56–109 ms**) 관측 | 다중 드론(2→5대)에서 스파이크 빈도만 추가 확인 |

### 5.2 `2026-12-04`에서 확인할 수 없어 새로 측정이 필요한 항목 (요약)

| 측정 항목 | 왜 2026-12-04에서 확인 불가했는가 | 반영되는 파라미터 | 측정 단계 |
|---|---|---|---|
| **1. 실측 비행 질량 & 드론 5대 개체 편차** | 12/4 로그에는 펌웨어 설정값(`ctrlMel.mass=0.029`)만 있고 실제 저울 질량 및 타 기체(`cf02~cf05`) 편차가 없음 (미보정으로 호버 z가 −5.5~−6.0 cm 처짐) | `drones.toml` (`mass`), `ctrlMel.mass`, `dr_mass` | 비행 전 저울 (~2분) |
| **2. 순수 명령 지연 (`cmd_delay`, 1대 vs 2대 vs 5대)** *(동기화 연구상 승률에 가장 큰 영향)* | 12/4 CSV에 드론 수신 타겟(`ctrltarget.*`) 에코가 없어 라디오 지연과 기체 동역학(총 80–180 ms)을 분리할 수 없었고, 1대 기준이라 다중 드론 라디오 경합 지연도 미확인 | `ENV_KWARGS.cmd_delay` | 벤치 (프로펠러 제거) |
| **3. Rigid-body yaw 추종·부호 & `ctrlMel.mass` 보정 호버** | 12/4는 단일 마커(위치만 `extpos` 전송) + `yaw=0°` 고정 + `ctrlMel.mass=0.029`였음 | yaw rate 부호, `controller_mass`, `init_vel_noise` | 벤치 + Step 0 호버 |
| **4. 5 × 4 × 3 m 경계 모캡 커버리지 & 다중 드론 지터/패킷 드롭** | 12/4는 원점 ±0.5 m 범위, 1대 비행이었음 | 지오펜스 안전성, `tick_jitter`, 라디오 구성 | 수동 이동 + Step 1/2 |
| **5. `accel_limit=3.0` + yaw 동반 30 Hz 전투 기동 시 모터 포화** | 12/4는 50 Hz, 1–2 m/s², yaw=0 단독 기동이었음 | `accel_limit`, `dr_rotor`, 최소 배터리 전압 | Step 1/2 비행 로그 |

---

### 5.3 미확인 5개 항목 세부 측정 절차

#### 측정 1. 실측 비행 질량 & 개체 편차 (`mass`, `ctrlMel.mass`, `dr_mass`)
- **준비**: 0.1 g 단위 전자저울, 실제 전투에 투입할 드론 전체(2대, 가능하면 2 vs 3용 5대 전체).
- **절차**:
  1. 각 드론을 **실제 비행 상태 그대로** 조립(기체 + 프로펠러 + LED 링 덱 + 완충 배터리 + 모캡 마커/강체 마운트)해 무게 $m_i$ (g)를 측정합니다.
  2. 가능하면 LED 링 덱 단독 무게 $m_{\text{ring}}$도 1회 확인합니다(기본값 `3.3 g`).
- **파라미터 산출**:
  - 비행 질량 평균: $\bar{m} = \text{mean}(m_i)$ → 펌웨어 preflight `ctrlMel.mass = \bar{m}` (kg)
  - `combat/config/drones.toml`의 `[cf2x_L250] mass`: $\bar{m} - m_{\text{ring}}$ (kg, `led_ring=True`가 링 질량을 별도로 더하기 때문)
  - `dr_mass`: $\max_i |m_i - \bar{m}| / \bar{m} + 0.02$ (예: 35.5~37.0 g 분포라면 약 `0.05`~`0.07`)

#### 측정 2. 순수 명령 지연 `cmd_delay` (1대 / 2대 / 4~5대 비교)
- **목적**: 동기화 연구(`sync_study.py`)에서 정책 승률에 유의미한 영향을 주는 **유일한 지연 파라미터**를 라디오 대수별로 실측합니다.
- **환경 (프로펠러 제거 필수)**:
  - `stabilizer.controller = 2`, `stabilizer.estimator = 2`.
  - 실제 비행과 **동일한 통신 부하**를 걸어둡니다: 호스트→드론 30 Hz `send_full_state_setpoint` + `extpose` 송신(50~100 Hz), 드론→호스트 EKF 로그 블록 수신(50~100 Hz).
- **절차**:
  1. cflib `LogConfig`(주기 `10 ms` = 100 Hz)에 `ctrltarget.z`, `ctrltarget.vz`를 등록합니다. *(펌웨어 TOC에 `ctrltarget.z`가 없으면 `ctrltargetZ.z` 또는 `ctrltarget.x`로 대체)*
  2. 30 Hz 루프로 `send_full_state_setpoint`을 계속 전송하면서, **1초마다** 명령 `pos.z`를 `0.0 → 1.0 → 0.0`으로 총 **20회 스텝 전환**하고, 매 전환의 호스트 전송 시각 $t_{\text{send}}$ (`time.monotonic()`)를 기록합니다.
  3. 로그 콜백에서 `ctrltarget.z`가 임계치(0.5)를 처음 넘긴 패킷의 호스트 수신 시각 $t_{\text{echo}}$ (`time.monotonic()`)를 기록합니다.
  4. **지연 계산**:
     - 왕복 지연: $\text{RTT}_k = t_{\text{echo},k} - t_{\text{send},k}$
     - `RTT`에는 업링크 명령 지연(`cmd_delay`) + 로그 샘플링 대기(평균 $\frac{1}{2} T_{\log} = 5\text{ ms}$) + 다운링크 지연(`motion_age`의 일부, 12/4 기준 ~5–10 ms)이 포함됩니다.
     - 보수적 상한은 `RTT`, 순수 `cmd_delay` 추정치는 $\text{RTT} - \frac{1}{2}T_{\log} - t_{\text{down}} \approx \text{RTT}/2$ 로 보고, **p50 / p95 / max**를 모두 기록합니다.
  5. **1대 → 2대(1vs1) → 4~5대(2vs2/2vs3, 사용할 Crazyradio 개수 및 채널 배치 명시)** 로 늘려 반복 측정합니다.
  6. *(보너스 확인 — 펌웨어 워치독)*: 30 Hz 셋포인트 전송을 갑자기 멈췄을 때 모터 커맨드(`motor.m1~m4`)가 0으로 떨어지기까지의 시간도 함께 기록하면 안전 타임아웃 기준으로 활용할 수 있습니다.

#### 측정 3. Rigid-body 좌표·yaw 부호 정합성 & `ctrlMel.mass` 보정 호버
- **Part A — 벤치 좌표/부호 검증 (프로펠러 제거)**:
  1. 드론에 rigid body 마커를 붙이고 `extpose`를 스트리밍하면서, 손으로 월드 `+x`, `+y`, `+z` 방향으로 각 0.5 m 이동 → `Snapshot.pos`가 동일한 축·양(+) 부호로 변하는지 확인.
  2. 드론을 위에서 보았을 때 **반시계 방향(CCW)으로 +90° 회전** → `Rotation.from_quat(snap.quat).as_euler("xyz")[2]`가 `+1.57 rad`로 증가하는지 확인.
  3. **Yaw rate 명령 부호 검증**: `send_full_state_setpoint`에 `yaw_rate = +60 deg/s` (양수)를 전송했을 때, 드론의 `ctrltarget.yaw` 증가 방향(또는 프로펠러 제거 상태의 모터 대각 쌍 `m1/m3` vs `m2/m4` 출력 변화)이 **CCW(+yaw)** 방향인지 확인. 만약 시계 방향(CW)으로 반응하면 랩 백엔드의 cflib 전송 직전에서 **1회만 부호를 반전**(`-np.rad2deg(wz)`)합니다.
- **Part B — `ctrlMel.mass` 보정 호버 & 핸드오버 확인 (Step 0 비행)**:
  1. 측정 1의 비행 질량을 `ctrlMel.mass`에 설정한 뒤 Step 0 (`stop` vs `passive`, 10초 호버)을 비행합니다.
  2. **확인 지표**:
     - 호버 중 `mean(pos.z - setpoint.z)`가 2026-12-04(−5.5~−6.0 cm) 대비 **±2 cm 이내**로 줄었는지 확인.
     - `HOLD → ACTIVE` 핸드오버 전환 시점 전후 1초의 `||pos - start_pos||`, `||vel||` (p95 → `init_vel_noise`), `|yaw - start_yaw|` 기록.

#### 측정 4. 5 × 4 × 3 m 경계 모캡 커버리지 & 다중 드론 지터/패킷 드롭
- **Part A — 모캡 커버리지 점검 (프로펠러 제거, 수동 이동)**:
  1. Rigid body가 장착된 드론을 들고 5 × 4 × 3 m 아레나의 **벽면 4면과 8개 꼭짓점**(`x = ±2.5`, `y = ±2.0`, `z = 0.3~2.8 m`), 그리고 벽면 안쪽 0.4 m 퇴장존 라인(`x = ±2.1`, `y = ±1.6`)을 천천히 왕복합니다.
  2. 이동 중 `mocap_age > 50 ms`인 유실 구간, 위치 점프(>0.1 m/frame), 또는 2대 이상일 때 rigid body ID 스왑이 발생하는 위치가 있는지 기록합니다.
  3. 유실 구간이 있으면 아레나 크기(또는 `geofence`)를 안전한 내부 영역으로 축소하거나 모캡 카메라 각도를 조정합니다.
- **Part B — 다중 드론 루프 지터 및 패킷 드롭**:
  - 2대(Step 1/2 비행) 및 4~5대(측정 2 벤치 동시 연결)에서 30 Hz 제어 루프의 `dt = t_mono[k] - t_mono[k-1]`와 `mission.step()` 계산 시간을 로깅해 **p50 / p95 / max `dt`**, **33.3 ms 대비 초과(>40 ms) 횟수**, `mocap_age` / `ekf_age`의 p95·max를 기록합니다.

#### 측정 5. 30 Hz + `accel_limit=3.0` + yaw 동반 전투 기동 시 모터 포화 & 추종 오차
- **절차**:
  1. **Step 1 (휴리스틱 1 vs 1)** (`lab_1vs1_strong` 0.6 m/s → `lab_1vs1` 0.8 m/s) 및 **Step 2 (학습 정책 1 vs 1)** 비행 중 아래 항목을 30 Hz(또는 50 Hz)로 로깅합니다(`RerunViewer`의 `diagnostics`에 넘기면 `.npz`에 자동 저장됨).
     - `motor.m1`~`motor.m4` (65535로 정규화), `pm.vbat`, `stabilizer.roll/pitch/yaw`, `pos`, `setpoint`
  2. **분석 지표**:
     - 상단 포화 비율(`max(m1..m4) >= 0.99`) 및 최대 연속 포화 시간(s)
     - 하단 컷오프 발생 여부(`min(m1..m4) <= 0.01`) 및 기동 중 최대 기울기 `max(|roll|, |pitch|)`
     - 위치 추종 오차 `||pos - setpoint.pos||`의 p50 / p95 / max
     - `pm.vbat` 구간별 추종 오차 변화 → 추종이 무너지기 시작하는 **최소 안전 전압 기준선** 도출
  3. **조정 기준**: 만약 `accel_limit=3.0`에서 연속 상단 포화(>0.5 s), 하단 컷오프, 또는 과도한 기울기(>35°)가 발생하면 `accel_limit=2.5` 또는 `2.0`으로 낮춰 동일 Step 1/2를 재비교합니다.

---

### 5.4 측정 결과 회신 템플릿

아래 값만 채워서 `.npz` 비행 로그와 함께 공유해 주시면 바로 DR 프리셋과 2 vs 2 / 2 vs 3 학습에 반영할 수 있습니다.

```yaml
# Lab characterization summary (fill measured values)
drones_tested: ["cf1", "cf2"]   # 가능하면 5대 전체
mass_with_ring_g: [36.1, 36.4]  # 측정 1: 비행 상태 무게 (g)
led_ring_mass_g: 3.3            # LED 링 단독 무게 (g, 확인 시)

cmd_delay_ms:                   # 측정 2: ctrltarget 에코 기준 RTT (p50 / p95 / max)
  1_drone: {p50: null, p95: null, max: null}
  2_drones: {p50: null, p95: null, max: null}
  5_drones: {p50: null, p95: null, max: null}
  radios_used: 1                # 사용한 Crazyradio 개수 및 드론 분배
  watchdog_stop_ms: null        # 스트림 중단 후 모터 정지까지 시간 (ms)

yaw_rate_sign: 1.0              # 측정 3: +yaw_rate가 CCW면 +1.0, 반전 필요 시 -1.0
hover_z_err_after_mass_cm: null # ctrlMel.mass 보정 후 호버 z 오차 (cm)
handover_residual_vel_p95_mps: null  # HOLD->ACTIVE 시점 잔류 속도 p95 (m/s)

arena_mocap_ok: true            # 측정 4: 5x4x3 m 경계/퇴장존 유실 없음 여부
loop_dt_ms_2drones: {p50: null, p95: null, max: null}

combat_1vs1_accel3:             # 측정 5: Step 1/2 비행 결과
  map: "lab_1vs1_strong"
  top_sat_ratio: null           # max(m1..m4) >= 0.99 비율
  bottom_cutoff_events: 0       # min(m1..m4) <= 0.01 발생 횟수
  max_tilt_deg: null
  tracking_err_p95_m: null
  min_safe_vbat_v: null
```

### 5.5 권장 로그 저장 방식 (`RunRecorder` / `RerunViewer` 자동 저장)
4장 코드처럼 `RerunViewer(..., raw_record="results/combat/<run>.npz")`를 켜면 `t`, `pos`, `vel`, `quat`, `valid`, `setpoint`, `phases`, `hp`, `fired`, `events`, `agent.manifest`가 **표준 `.npz` 포맷으로 자동 저장**되며, `viewer.log(..., diagnostics={...})`로 아래 추가 진단 키를 함께 넘기면 그대로 저장되어 추후 3D 리플레이(`ReplayBackend`) 및 DR 분석에 바로 사용할 수 있습니다.
- `tick_duration_ms` (스칼라), `loop_dt_ms` (스칼라)
- `battery_v` `(N,)`, `motor_pwm` `(N, 4)`, `mocap_age_ms` `(N,)`, `ekf_age_ms` `(N,)`, `ctrltarget_z` `(N,)`
