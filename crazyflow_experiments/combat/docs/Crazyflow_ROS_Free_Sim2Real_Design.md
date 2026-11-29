# Crazyflow-native ROS-free Sim2Real package

**Status:** proposed implementation specification — not a validated hardware stack.

## 1. Objective and scope

Build one installable Python package and one launch entry point for deploying Crazyflow-trained recurrent policies, without ROS2, DDS, Crazyswarm2 nodes or RViz. Preserve asynchronous hardware communication and the training environment contract. Use Rerun for live monitoring and timestamped experiment recordings; no custom interactive GUI is required.

Source baseline: *Drone combat on Crazyflow*, 25 November 2026, pp. 3–12 (environment and actor contract), pp. 14–28 (model gaps and sim2real requirements). The existing document describes a Crazyswarm2-based deployment; this specification proposes replacing its middleware and hardware adapter, not claiming that the replacement already exists. Crazyflow is pinned at `d28ec70` in the source document. Inspect the actual repositories and checkpoint configuration before implementing interfaces.

### Design principles

- One package does not mean one thread or one process.
- Share definitions and pure computations with Crazyflow; do not import the simulated physics loop into the hardware runtime.
- Preserve asynchronous I/O, but use coherent snapshots for each logical tick.
- Keep onboard estimation and Mellinger control in firmware.
- Make recording and visualization optional, nonblocking consumers of state.
- Start in replay or shadow mode; hardware actuation must require explicit enablement and validated safety behavior.

## 2. Proposed architecture

```mermaid
flowchart TD
    CF[Crazyflow training and checkpoint export] --> CORE[Shared environment contract]
    CORE --> SIM[Crazyflow JAX backend]
    CORE --> RT[Standalone runtime]
    M[OptiTrack receiver] --> W[Timestamped world snapshots]
    W --> RT
    W --> IO[cflib hardware adapter]
    RT --> P[Recurrent actor worker]
    P --> RT
    RT --> S[Safety and lifecycle arbitration]
    S --> IO
    IO --> H[Crazyradio / Crazyflie firmware]
    H --> IO
    IO --> S
    RT --> R[Rerun recording / live viewer]
    W --> R
```

The hardware adapter is the sole owner of radio connections and command publication. The runtime is the sole owner of logical tick state. Motion capture and telemetry callbacks publish measurements rather than modifying runtime state directly. Rerun never owns control state or determines flight behavior.

## 3. Repository layout

Prefer a sibling package within `crazyflow_experiments/combat/` initially, so the existing Pixi workspace and parity fixtures can be reused. Extract shared code only after tests establish the current behavior. The following names are proposed, not existing paths.

```text
crazyflow_experiments/combat/
  env.py                     # existing JAX environment
  drone.py                   # existing simulation dynamics
  torch_actor.py             # existing exported actor loader
  weights.py                 # existing conversion utilities
  maps/                      # canonical map and unit definitions
  combat_common/
    contract.py              # action IDs, feature ordering, constants
    scenario.py              # validated scenario schema
    types.py                 # backend-neutral data structures
  sim2real/
    __main__.py              # CLI, default replay/shadow mode
    config.py
    runtime.py               # tick scheduler and state ownership
    state.py                 # immutable snapshots and mailboxes
    policy.py                # actor adapter and recurrent state
    mocap/
      receiver.py            # NatNet adapter
      transforms.py
      estimator.py
    hardware/
      interface.py           # transport protocol
      crazyflie.py           # cflib adapter
      mock.py                # bench/replay adapter
    lifecycle.py
    safety.py
    recording.py             # Rerun producer/consumer adapter
    replay.py
  configs/sim2real/
    example.yaml
  tests/sim2real/
    test_contract.py
    test_snapshots.py
    test_scheduler.py
    test_replay.py
    test_faults.py
```

Keep the existing training entry point working. Avoid making PyTorch, cflib or Rerun mandatory imports for the JAX training path. Conversely, the deployment package should not require MJX or a GPU merely to receive and display poses. Add optional dependency groups or a separate Pixi environment for deployment; pin versions after compatibility tests.

## 4. Sharing fundamentals with Crazyflow

| Concern | Existing source | Proposed approach |
|---|---|---|
| Scenario and unit types | `maps.py`, `maps/` | Canonical schema and shared fixtures |
| Observation/action contract | `env.py`, `geometry.py` | Extract constants and feature schema; parity-test backend implementations |
| Actor | `torch_actor.py`, `weights.py` | Reuse exported actor loader and checkpoint metadata |
| Physics | `drone.py` | Simulation only; hardware supplies measured state |
| Geometry and numerical kernels | `geometry.py`, `orca.py` | Audit pure functions and dependencies before choosing reuse or a backend adapter |
| Rendering | `mujoco_scene.py`, `render.py` | Reuse asset definitions where practical; Rerun renders measured state |
| Existing mocap | CrazySim `scripts/mocap.py` | Adapt receiver and calibration, remove ROS and hard-coded configuration |

Do not force NumPy and JAX implementations into one abstraction if doing so breaks JIT, vmap or training throughput. Share schemas, constants and test fixtures first. Where a numerical implementation must differ, compare both backends on identical recorded inputs. The runtime should consume the existing policy interface through a reviewed adapter rather than changing checkpoint semantics.

### Contract verification

The PDF specifies `10 + n_enemies` actions, eight movement/turn mask features, seven features per observed other unit, own HP, 2 m sight normalization, and per-agent recurrent state. Validate exact feature ordering, dtype, shape, agent order, masking, previous-action and agent-ID inputs against the checkpoint and source code. Preserve checkpoint decision cadence. Note that masks may depend on attitude even when angular rates are absent from the actor observation.

Record the checkpoint hash, scenario hash, code revision and dependency versions in every run. Reject incompatible checkpoints rather than silently padding, truncating or reordering inputs.

## 5. Asynchronous runtime

### 5.1 Execution domains

| Domain | Schedule | Ownership |
|---|---|---|
| Mocap receiver | Native sensor rate, event driven | Latest complete frame |
| Radio adapter | I/O callbacks and scheduled sends | Connections, external pose, telemetry, commands |
| Runtime tick | 30 Hz target | Logical state and command arbitration |
| Actor worker | 30 / ticks_per_step Hz | Inference request/result; committed hidden state managed by runtime |
| Safety supervision | Independent of inference | Latched faults and actuation permission |
| Rerun worker | Bounded asynchronous stream | Visualization and recording |

Use threads for blocking I/O and existing cflib callbacks. Use a separate process for recording and optionally inference if profiling demonstrates contention. Use a spawn-based multiprocessing context and initialize device libraries in the owning process. Do not pass USB handles or live actor objects across processes. A single CLI starts and supervises workers.

### 5.2 Data exchange

- Latest-value mailboxes: complete mocap frames, telemetry snapshots, inference requests/results, visualization snapshots.
- Bounded event queues: lifecycle transitions, faults and diagnostic events. Define overflow handling explicitly; critical faults must also be latched independently of the queue.
- Commands: timestamped, generation-tagged and expiring; never indefinitely retransmit a stale command.
- Cross-process messages: serializable snapshots or shared memory with explicit synchronization. A `threading.Lock` does not synchronize independent processes.

A world snapshot includes sequence number, source timestamp, local monotonic receipt time, frame identifier, stable rigid-body IDs, poses, estimated velocities and validity flags. Publish only after the frame is assembled. Copy or freeze arrays before publishing. Do not mix obstacle and drone geometry from unrelated updates without an explicit age/skew policy.

### 5.3 Timing and decision boundaries

Use monotonic absolute deadlines, not repeated `sleep(period)` after work. Track lateness and skip expired scheduling slots rather than executing a burst of historical ticks. Never block the runtime on rendering, disk I/O or an unbounded inference wait.

At each decision boundary, associate an inference request with episode ID, decision index, observation snapshot ID and deadline. Accept only matching, timely results. Commit the corresponding recurrent hidden state only when the result is accepted; reject stale results after resets. Allow at most one outstanding inference per actor instance unless a reviewed protocol explicitly supports more.

The training simulator advances only when stepped; hardware advances continuously. Inference latency therefore introduces a real observation-to-action delay. Define and measure that delay rather than claiming exact timing parity. A missed decision must enter a configured, validated fallback, not silently extend action validity. Continue independent I/O and supervision during inference. Do not attempt to reproduce firmware control loops off-board.

### 5.4 Timing budget

The nominal tick period is 33.33 ms. The PDF specifies 100 Hz position and 500 Hz attitude control in firmware; these are not Python scheduling targets. Measure p50/p95/p99/max tick duration, deadline misses, pose age, inference latency, radio queue age and actual packet intervals. Python on ordinary Linux is soft real-time. No hard deadline or radio throughput is guaranteed by this design.

## 6. Hardware and motion capture interfaces

Use the official `cflib` library for connection management, external pose input, firmware telemetry and parameter access. Treat the existing Crazyswarm2 stack as the reference for communication behavior. Audit firmware compatibility, estimator initialization, command-mode transitions, watchdog behavior and radio contention before replacing it. The `Swarm` abstraction is not a complete substitute for a swarm scheduler.

Use a single NatNet receiver for OptiTrack (the source document uses UDP 1511). Configure rigid-body mapping and calibration externally. Validate axis directions, units, quaternion ordering and yaw convention with known physical movements. Track source and local timestamps separately; only compare clocks after establishing their relationship. Estimate velocity from valid timestamped samples, with bounded filtering and explicit reset behavior.

Track all configured physical objects and validate the measured arena before enabling flight. The source arena is 10 × 6 × 4 m with 0.8 m gate openings; the referenced physical level-2 safety box is 5 × 3 × 2 m. This mismatch is an unresolved deployment blocker, not a visualization scaling issue. Do not silently substitute nominal geometry for lost physical tracking.

## 7. Safety and lifecycle requirements

Implement and test lifecycle management separately from policy inference. Define explicit disarmed, preflight, takeoff, active, recovery, landing, landed and fault states. Only a reviewed hardware adapter may translate authorized state transitions into firmware commands. Keep physical occupancy separate from logical episode participation; landing confirmation alone does not establish that a zone is physically vacant.

A stale or invalid pose, communication loss, invalid geometry, estimator fault, missed deadlines or operator abort must inhibit normal policy commands. Recovery must depend on available estimator and communication capabilities; hovering or landing cannot be assumed safe when tracking is lost. Establish firmware-side timeout behavior and an independent operator stop mechanism. Host threads cannot protect against total host or radio failure.

The PDF proposes a pose-age limit of one control period (about 33 ms); treat this as an initial requirement to validate against actual sensor and radio timing. Define tested thresholds in configuration. Do not perform deliberate airborne fault injection until bench and supervised low-risk tests have passed. No live multi-drone combat actuation is included in the initial implementation scope.

## 8. Rerun-first visualization and recording

Rerun replaces RViz and the proposed Viser dashboard. It provides a live 3D scene, time-series plots and timeline-based recording inspection. No custom GUI controls are needed. Use the Rerun Python SDK with a pinned version; exact logging and viewer connection APIs must be verified against that version.

### 8.1 Entity hierarchy

```text
/world
  /arena
    /bounds
    /objects/<object_id>
    /landing_zones/<zone_id>
  /drones/<drone_id>
    /pose
    /mesh
    /trajectory
    /measured_velocity
    /tracking_status
    /telemetry/battery
    /telemetry/pose_age_ms
    /lifecycle
  /diagnostics
    /tick_duration_ms
    /deadline_misses
    /inference_latency_ms
    /radio_queue_age_ms
  /events
```

Use static logging for nominal geometry and mesh assets; time-varying transforms for measured poses. Establish one right-handed world convention and verify quaternion conversion. Distinguish measured and nominal geometry visually. Log tracking validity explicitly and clear or mark invalid entities instead of displaying stale poses as current. Keep trajectory history bounded in the live producer.

### 8.2 Recording architecture

```text
Runtime / mocap / telemetry
         │ immutable diagnostic snapshots
         ▼
Bounded visualization queue
         ▼
Rerun worker process ──► live viewer
         └────────────► local .rrd recording
```

The viewer may disconnect or crash without affecting control. Save recordings locally even when the viewer is disabled. Use a single recording ID per run, a common monotonic elapsed-time timeline, and logical tick/decision indices for correlation. Preserve raw sensor timestamps as data fields. Log queue drops and recording gaps; do not claim lossless recording if the queue can overflow. A run manifest should accompany the `.rrd` file. For deterministic regression replay, also retain structured raw inputs in a versioned format; a visualization recording alone is not necessarily sufficient.

Suggested modes: `--viewer live`, `--viewer off`, `--record PATH`. A Rerun blueprint can define a 3D view alongside timing, battery and tracking plots. The first milestone should display live mocap with no radio actuation.

## 9. Configuration and CLI

Proposed configuration (illustrative, not a flight-ready scenario):

```yaml
mode: shadow
checkpoint: null
scenario: null
mocap:
  server: null
  data_port: 1511
  world_transform: null
  rigid_bodies: {}
  max_pose_age_ms: null
runtime:
  tick_hz: 30
  ticks_per_step: null  # load from checkpoint
  inference_deadline_ms: null
hardware:
  enabled: false
  drones: []
recording:
  backend: rerun
  viewer: live
  output_dir: results/sim2real
```

Reject unresolved required fields before hardware enablement. Never infer calibration, radio addresses or safety thresholds. Keep simulation-only and hardware-only options distinct.

Proposed CLI (to implement):

```bash
python -m sim2real --config configs/sim2real/example.yaml --mode replay
python -m sim2real --config configs/sim2real/example.yaml --mode shadow
```

Replay uses recorded inputs and a mock adapter; shadow mode uses live measurements but cannot actuate. Hardware enablement should be a separate reviewed milestone, not an accidental default.

## 10. Implementation roadmap and acceptance tests

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| 0 | Audit existing Crazyflow/CrazySim sources | Document actual APIs, dependencies and checkpoint contract |
| 1 | Shared schemas and replay fixtures | Existing training tests unchanged; contract parity on recorded inputs |
| 2 | Mocap and immutable snapshots | Correct calibration, coherent frames, invalid/stale detection |
| 3 | Rerun live viewer and recording | Live poses and telemetry, offline timeline replay, viewer failure isolated |
| 4 | Async runtime with mock hardware | No blocking on slow inference; stale results rejected; deadlines measured |
| 5 | cflib bench adapter | Propellers removed; connection, telemetry and watchdog behavior verified |
| 6 | Reviewed lifecycle and safety integration | Fault tests and supervised non-combat single-drone validation |
| 7 | Passive multi-drone validation | Radio throughput and coordination measured against Crazyswarm2 baseline |

### Required automated tests

- Schema and checkpoint compatibility; deterministic fixture comparison against the existing environment.
- Concurrent snapshot publication, stable ID mapping, timestamp skew and invalid tracking.
- Delayed, duplicated and out-of-order inference results; recurrent reset and episode generation handling.
- Runtime overruns, queue overflow, worker crash and viewer disconnect using mock hardware.
- Safety latch persistence and rejection of expired commands in the mock adapter.
- Replay reproducibility, recording metadata and diagnostic timeline alignment.

## 11. Decisions and unresolved questions

- **Recommended:** one package, multiple execution domains; Rerun only for visualization; cflib as the initial hardware adapter candidate; retain Crazyswarm2 as a comparison baseline.
- **Not yet verified:** actual source import boundaries, exact Rerun/cflib APIs for the installed versions, radio bandwidth, clock synchronization, physical arena dimensions, estimator recovery behavior and timing thresholds.
- **Model gap:** the PDF reports approximately 0.19 s simulated rotor spin-up time constant and a slower vertical response than the original PyBullet model. Physical system identification is needed before drawing conclusions about hardware tracking parity.
- **Scope:** this is a software architecture and non-actuating integration plan, not an implementation of physical combat or a flight authorization. No source code has been modified or hardware tested.

## 12. References

- User-provided *Drone combat on Crazyflow*, pp. 3–12, 14–28.
- Crazyflow: https://learnsyslab.github.io/crazyflow/
- Crazyflie Python library: https://github.com/bitcraze/crazyflie-lib-python
- Rerun documentation: https://rerun.io/docs
- Crazyswarm2: https://github.com/IMRCLab/crazyswarm2

External references are navigation pointers, not claims of a current source-code audit.
