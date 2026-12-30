# Combat Sim2Real — Lab 1 vs 1 검증 전달 가이드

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
  pip install "crazyflow_experiments[combat-runtime] @ git+<repository_url>@combat"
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
  saves/combat/mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14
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

### 2.3 Crazyflie 펌웨어 필수 설정 (Preflight)
1. **추정기/제어기**:
   - `stabilizer.estimator = 2` (Kalman EKF)
   - `stabilizer.controller = 2` (Mellinger)
2. **Mellinger 질량 보정 (`ctrlMel.mass`, 필수)**:
   - 기본 펌웨어 질량(`0.029` kg) 그대로 비행하면 LED 링 포함 `cf2x_L250`(`~0.0361` kg)이 **호버에서 약 −0.15 m/s로 침강**합니다.
   - Preflight에서 **`ctrlMel.mass`를 배터리+LED 링+마커 포함 실측 비행 질량**(미측정 시 `0.0361` kg)으로 설정해야 합니다. (`setpoint_anchor="reference"`와 함께 Option C를 구성)
3. **LED 링 커스텀 펌웨어 (장착 시, 선택)**:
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
- **바로 사용 가능한 기존 체크포인트**:
  - `saves/combat/mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14`
    - `lab_1vs1_strong` 20M 스텝 MAPPO 학습본, `hardware=True` 통과, 시뮬레이션 `accel_limit=3.0` 기준 승률 100% / 추락 0.
    - *(주의: 해당 체크포인트는 `accel_limit` 도입 직전 학습본이므로 로드 시 반드시 `accel_limit=3.0`을 명시해야 합니다. 이후 `power_cap=True`, `accel_limit=3.0`, `dr_rotor=0.3`으로 재학습한 `lab_1vs1` / `lab_1vs1_strong` 체크포인트로 교체 시에도 아래 코드는 동일합니다.)*
- **설정**:
  ```python
  agent = sim2real.load(
      "saves/combat/mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14",
      hardware=True,              # cf2x_L250, led_ring, 5 Hz, controller_mass, reference anchor 검사
      ids=["cf1", "cf2"],
      accel_limit=3.0,            # 급기동 플립/모터 포화 방지 (필수)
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
        "saves/combat/mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14",
        hardware=True,
        ids=DRONE_IDS,
        accel_limit=3.0,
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
    saves/combat/mappo_lab_1vs1_strong_seed0_2026-11-30_18-53-14 \
    --viewer live --record results/combat/sim_1vs1.rrd --raw-record results/combat/sim_1vs1.npz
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

## 5. Domain Randomization 고도화를 위한 추가 실측 항목 & 측정 방법

현재 [lab.yaml](file:///home/sisrel/pjw/crazyflow_experiments/crazyflow_experiments/combat/config/presets/lab.yaml)에는 `# measure`로 표시된 추정치들이 들어가 있습니다. 아래 항목들을 **1 vs 1 검증 과정과 간단한 사전 점검**에서 함께 측정해 공유해 주시면, 2 vs 2 / 2 vs 3 학습의 DR 범위를 훨씬 정확하게 맞출 수 있습니다.

### 우선순위 1 — 영향이 가장 크며 간단한 실측 항목

| 측정 항목 | 반영되는 시뮬레이션/DR 파라미터 | 현재 추정값 | 측정 방법 |
|---|---|---|---|
| **1. 드론 실측 비행 질량** (배터리+LED 링+마커 포함, 5대 각각) | `config/drones.toml` (`mass`), `ctrlMel.mass`, `dr_mass` | `36.1 g`, `dr_mass: 0.05` | 0.1 g 단위 전자저울로 사용할 드론 전체(5대) 무게 측정 → 평균·최소·최대 기록 (소요 ~2분). |
| **2. 호버 PWM & 배터리 강하 폭** (`motor.m1~m4`, `pm.vbat`) | `config/drones.toml` (`thrust_scale`), `dr_thrust` | `thrust_scale: 1.0`, `dr_thrust: 0.05` | **별도 추력 스탠드 없이 Step 0 호버 로그로 측정 가능**: 완충 직후(예: 3.6 V+)와 3~4분 비행 후(예: 3.3 V) 각 10초 호버 시 `motor.m1~m4`(65535 대비 비율)와 `pm.vbat` 기록. 모델 예측 호버 PWM(~0.74)과 비교해 실제 `thrust_scale` 및 배터리 강하에 따른 `dr_thrust` 범위 산출. (모터 4개 간 불균형 편차도 함께 확인) |
| **3. 명령 지연 (`cmd_delay`)** *(동기화 연구상 승률에 영향을 주는 핵심 지연)* | `ENV_KWARGS.cmd_delay` | `0.02 s` | **벤치 테스트 (프로펠러 제거)**: 호스트에서 `send_full_state_setpoint`으로 `z` 또는 `vz` 스텝 명령을 보낸 시각(`t_send`)과, cflib 로그 블록으로 `ctrltarget.z` / `ctrltarget.vz` 변화가 수신된 시각(`t_echo`)을 측정 → 지연 분포(p50/p95) 확인. **1대 / 2대 / 4~5대 동시 연결 시** 지연 증가 여부를 비교하면 2 vs 3 DR에 매우 유용. |

### 우선순위 2 — Step 0~2 비행 로그에서 자동으로 추출 가능한 항목

매 틱 아래 데이터를 `.npz` 또는 CSV로 함께 저장해 주시면 추가 비행 없이 그대로 분석 가능합니다.

| 측정 항목 | 반영되는 DR 파라미터 | 현재 추정값 | 측정 방법 |
|---|---|---|---|
| **4. 핸드오버 잔류 속도·자세 오차** | `init_vel_noise`, `INIT_NOISE`, `LifecycleConfig.handover_*` | `0.05 m/s` | Step 0~2에서 `HOLD → ACTIVE` 전환 직전/직후 1초 구간의 `pos - start_pos`, `vel`, `yaw - start_yaw` 기록. |
| **5. 모캡 및 EKF 측정 노이즈** | `obs_noise = [pos_std, vel_std, att_std]` | `[0.001, 0.02, 0.005]` | 드론을 바닥에 정지시킨 상태에서 **60초간** 모캡 `pos`와 EKF `vel`, `quat` 로깅 → 각 축 표준편차 계산. |
| **6. EKF 텔레메트리 지연 (`telemetry_delay`)** | `ENV_KWARGS.telemetry_delay` | `0.01 s` | Step 1/2 비행 로그에서 모캡 위치의 시간 미분 속도와 EKF `stateEstimate.vx/vy/vz`의 cross-correlation으로 위상 지연 측정. (호스트 기준 `t_pos - t_ekf` 타임스탬프 차이도 함께 기록) |
| **7. 루프 틱 지터 (`tick_jitter`)** | `ENV_KWARGS.tick_jitter` | `0.1` (±10%) | 30 Hz 제어 루프에서 매 틱 실제 경과 시간 `dt = t_mono[k] - t_mono[k-1]` 및 `mission.step()` 실행 시간 기록. |
| **8. `accel_limit=3.0` 하 모터 포화 및 추종 오차** | `accel_limit`, `dr_rotor` | `3.0 m/s²`, `dr_rotor: 0.3` | Step 1/2 비행 중 `motor.m1~m4`의 상한(65535)/하한(0) 도달 비율, 최대 roll/pitch, `pos - setpoint.pos` 오차 및 `pm.vbat` 기록 → 3.0 m/s²가 실기에서 안전한지(또는 2.0~2.5로 낮춰야 하는지)와 추종이 무너지는 최소 배터리 전압 기준선 확인. |

### 권장 로그 저장 포맷 (추후 Rerun 리플레이 공용)
비행 종료 시 아래 배열을 `.npz` 파일 하나로 저장해 두면, Rerun visualizer 완성 후 **실기 비행을 그대로 3D 리플레이하고 Crazyflow 시뮬레이션과 1:1 비교**할 수 있습니다.
- `t_mono (T,)`, `dt (T,)`, `tick_compute_ms (T,)`
- `pos (T, N, 3)`, `vel (T, N, 3)`, `quat (T, N, 4)`, `valid (T, N)`
- `setpoint (T, N, 16)`, `phases (T, N)`, `hp (T, N)`, `shots (T, N)`
- *(가능 시 추가)* `vbat (T, N)`, `motor_pwm (T, N, 4)`, `mocap_age (T, N)`, `ekf_age (T, N)`, `ctrltarget_pos (T, N, 3)`
- 메타데이터: `agent.manifest` (JSON)
