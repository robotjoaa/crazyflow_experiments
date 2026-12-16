# Combat sim2real package: revised design, interface and milestones

**Status:** plan, revision 2 (2026-11-28). No code written yet. This revises
`Crazyflow_ROS_Free_Sim2Real_Design.md` (the "spec") against the combat code on branch `combat`
(fc4c202) and the CrazySim combat application in `~/pjw/ros2_ws/src/crazyswarm2_application`
(0ba7fe8). It organizes the inputs and outputs that the "Notes for sim2real" of
`Drone combat on Crazyflow` ask for.

**Decisions taken (2026-11-28):**

- The physical arena need not be level2. The first flights use an empty arena. Obstacles are added
  later at adjustable nominal poses, and tracking their poses is deferred.
- Simulation and hardware both use the brushed **cf2x_L250**. The LED ring's extra mass and inertia
  are covered by **domain randomization** in the training environment, which joins the milestones.
- The JAX game logic matches pybullet. What remains open is whether the **step synchronization**
  (one synchronous tick in training against continuous, asynchronous hardware) matters. It gets
  its own study.
- Position comes from mocap. Velocity and orientation come from the onboard EKF.
- The enemies are physical drones, flown by the scripted heuristic (`enemy_policy_mode`
  `heuristic`).
- The lab arena is the unscaled (factor 1) map size, **5 × 4 × 3 m** (x, y, z).
- The LED ring deck weighs 3.3 g (33 × 33 × 5.5 mm) and mounts under the Crazyflie, facing down.
- Scenarios grow from **1 vs 1** and **2 vs 1** to **2 vs 2**. Enough Crazyradios are available.
- Hardware checkpoints decide at **5 Hz** (`ticks_per_step = 6`). Game ticks, ORCA and setpoints
  stay at 30 Hz.
- The custom LED firmware is lost and is **rewritten** (2.6). This time its source lives in this
  repository.
- The 5 × 4 × 3 m arena **is the geofence** (3.1).
- The first flights start from the **map's fixed start poses**. Domain randomization absorbs the
  errors left after takeoff.

## 1. What the audit found

### 1.1 Confirmed

| Claim | Where it holds |
| --- | --- |
| `10 + n_enemies` actions, 0 noop, 1 stop, 2–7 moves, 8–9 turns, 10+ attacks | `geometry.N_BASE_ACTIONS`, `env.action_targets`, CrazySim `smac_discrete_v1.yaml` |
| Observation `8 + 7·E + 7·(A−1) + 1`, distances and offsets over the 2 m sight, dyaw over π, HP over max HP | `env._observe`, `env.obs_size` |
| Recurrent state per ally, zeroed at episode start | `torch_actor.CombatActor.initial_hidden`, `policy.TrainedPolicy.reset` |
| Actions are masked through logits, not concatenated to the input | `torch_actor.UNAVAILABLE`, `CombatActor.forward` |
| Game ticks at 30 Hz, decisions every `ticks_per_step` ticks | `drone.CTRL_FREQ`, `CombatEnv.ticks_per_step` |
| Mellinger in firmware at 100/500 Hz | `drone.build_sim`, `deploy/crazyflie.py` sets `stabilizer.controller = 2` |
| `cf2x_L250` is available in the pinned Crazyflow | `crazyflow/drones/cf2x_L250.xml` at d28ec70, `sysid/config_drones.toml [cf2x_L250]` |
| LED firmware contract `ring.effect = 19`, `combat.team`, `combat.hp`, `combat.attackCount` | CrazySim `scripts/smaclike_hp_handlers.py::CombatLedRingHandler` |

### 1.2 Corrected

1. **The observation depends on ORCA's output.** `_observe` measures positions and dyaw from
   `obs_pos = pos + v_orca·dt` and `obs_heading`, the direction of the ORCA velocity (the yaw only
   while the unit stands still). It does not use the measured pose. Whoever builds the observation
   therefore has to run the JAX ORCA3D of `orca.py`. CrazySim's C++ ORCA planner
   (`src/handler/planning.cpp`) cannot be part of the policy path.
2. **The command to the firmware is a full-state setpoint, not a velocity setpoint.** Training
   sends Mellinger `drone.state_setpoint`: position `p + v/30`, velocity `v`, zero acceleration,
   yaw `ψ + r/60`, rates `(0, 0, r)`. cflib's `commander.send_full_state_setpoint` carries exactly
   these fields (m, m/s, quaternion xyzw, rates in **deg/s**). CrazySim's `cmd_velocity_world`
   puts the firmware's position loop in velocity mode, which is not the setpoint the policy
   trained on.
3. **Moves are in the unit's heading frame, and CrazySim validated a different contract.**
   SimpleCAAviary (line 936) and the JAX port rotate the move directions by the unit's yaw. CrazySim's
   `smac_discrete_v1.yaml` declares `action_frame: world`, and its scenarios use it. The new package
   follows SimpleCAAviary. CrazySim validation results with world-frame moves do not carry over.
4. **Agent ID input.** Only GPAE appends the one-hot ally ID, and only when
   `OBS_WITH_AGENT_ID` (False in `gpae_rnn.yaml`). The MAPPO actor never gets it, because MAPPO's
   `OBS_WITH_AGENT_ID: True` applies to the critic's world state only. Neither actor gets the last
   action. `torch_actor.py` already applies this from `actor.th`'s spec.
5. **The checkpoint holds the decision rate, but no versions.** `actor.th` stores `map_name`,
   `obs_size`, `n_actions`, `n_agents`, `hidden_size` and the full training `config`, including
   `ENV_KWARGS`, where `ticks_per_step` lives. It does not store the code revision, the Crazyflow
   revision, the drone model or a map hash. The run manifest has to add them.
6. **`deploy/crazyflie.py` is not ROS-free.** It imports `rclpy` and `drone_estimators`'
   `ROSConnector`. Its cflib patterns can be reused: Kalman reset, `stabilizer.estimator = 2`,
   `controller = 2`, `send_full_state_setpoint`, `extpos.send_extpose`, high-level land and the
   emergency-stop packet. It sends zero body rates, while training sends the yaw rate.
7. **Dead units leave ORCA.** ORCA's `active` mask is `alive`, which is harmless in simulation
   because the dead are parked 1 km down. A dead drone in the air is still a physical obstacle.
   The game core gets a separate `avoid` mask, defaulting to `alive` for simulation parity.
   CrazySim has the same gap: `_trigger_exit_sequence` removes the unit from its faction and
   `mission_capable = false` takes it out of planning.

### 1.3 CrazySim, as found

| Part | What it does | Consequence |
| --- | --- | --- |
| `scripts/mocap.py` `MultiMocapWrapper` | One UDP socket on 1511, rigid-body ID → name, a hard-coded 3-point calibration (origin, +x, +y points in OptiTrack coordinates), an extra −90° rotation about X on the orientation (Motive's Y-up body frame), wxyz quaternions, no timestamps, no staleness, `valid` never reset | Keep the calibration math. Move the points to a calibration file, add frame timestamps and an age check, convert to xyzw at the boundary. |
| `GP.opti_mocap.parse_frame_of_data` | The NatNet parser `mocap.py` imports | **Not found** under `~/pjw`. Write a minimal NatNet rigid-body parser, or use IMRCLab's `motioncapture` Python bindings (the library under `motion_capture_tracking`); verify which works with the lab's Motive version. |
| `scripts/smaclike_aviary.py` `_main_loop` | ROS timer at `control_rate_hz` (launch default 10 Hz, scenarios 30 Hz), shuffled unit order, `prepare_velocity` per unit, cooldown in Python | — |
| C++ `crazyswarm_app` | ORCA and **laser hit resolution** (`do_laser_action`) on its own `planning_rate` timer, HP fed back through `mission_capable` | The game is split over two clocks and two processes. The order commands → lasers → physics of training is not guaranteed. This is the synchronization problem, see 3.6. |
| `yaw_rate_sign: -1.0` and the server's `-degrees(yaw_rate)` | Sign fixed per backend | The new cflib backend converts once: rad/s CCW positive → deg/s with the firmware's sign, checked on the bench. |
| `_find_safe_zone`, `_trigger_exit_sequence` | Dead unit → nearest wall, goto, hold 1 s, land | Replaced by configured landing zones in the lifecycle. |
| `CombatLedRingHandler` | Sets the LED parameters through `/crazyflie_server/set_parameters` | The same parameters through `cf.param.set_value`. |
| Custom firmware (`src/modules/src/combat.c`, `src/deck/drivers/src/ledring12.c`, `src/modules/src/Kbuild`) | Defines the `combat` parameter group and ring effect 19 | **Lost.** `~/pjw/CrazySim/crazyflie-firmware` is at a clean 6a4d2d00 with no `combat.c`, no Kbuild entry, and no combat effect in `ledring12.c`, and no `.c` file under `~/pjw` defines `combatEffect`. It is rewritten to the spec of 2.6 (milestone F). |

### 1.4 Remaining deployment gaps

- **Arena and map.** The current checkpoints train on level2 at `track_scale = 2`, a
  10 × 6 × 4 m arena. Hardware gets **lab maps** at factor 1, 5 × 4 × 3 m, empty first:
  `lab_1vs1`, `lab_2vs1`, `lab_2vs2`. Later they get obstacles at nominal poses from the scenario,
  adjustable between runs and not tracked. Policies for them are trained on the cf2x_L250 with
  domain randomization. If obstacles will move between runs, the training randomizes their
  placement, or a policy is trained per layout. At factor 1 the level2 gate opening (0.4 m)
  equals the ORCA diameter of a 0.3 m unit, so the first obstacles should be poles or boxes,
  not gates.
- **Scale of the fight.** Level2's start lines sit 8 m apart, and the lab is 5 m long. With 2 m
  sight and an 0.8 m/s speed, the lab maps place the factions about 3–4 m apart, so they meet
  within a few seconds. `episode_limit = 100` decisions at 5 Hz is 20 s, as in the README. The
  heuristic-vs-heuristic table of milestone 2 checks that episodes end decisively at that size.
- **Takeoff hand-over.** `reset` starts the drones hovering at their start poses. On hardware a
  takeoff ends in hover first, and the game starts from the measured poses. `init_vel_noise`
  already exists to train for the residual motion.
- **Model.** Switching to cf2x_L250 replaces the cf2_cs body. The pybullet comparison then stops
  being the reference for flight, while it stays the reference for game logic. The L250's
  spin-up (`rotor_dyn_coef_simple` 6.89 against 7.71 for P250) should be compared with a
  `sysid/` step response of the real drone with the LED ring.

## 2. Revised design

### 2.1 Decisions that differ from the spec

| Spec | Revision | Reason |
| --- | --- | --- |
| Share schemas, keep separate NumPy and JAX numerics where needed | **Run the existing JAX game logic on the CPU, extracted from `env.py` into a pure core** | Parity by construction. It matches pybullet already. |
| Actor worker thread or process with async results | **Synchronous tick: snapshot → game → actor → setpoints, in one thread** | A 128-wide GRU for ≤ 5 agents takes well under 1 ms on the CPU. It also keeps one clock for the whole game, the thing CrazySim lacked. |
| Rerun worker process | **Rerun on a consumer thread fed by a bounded queue, plus a raw log** | The Rerun SDK already batches in the background. The raw log is the replay source of truth. |
| C++ ORCA and command layer from CrazySim | **ORCA, command preparation, lasers, HP and cooldown all in the Python core** | See 1.2 (1)–(3) and 1.3. |
| Hardware adapter sends commands | **The package also forwards mocap poses to each Crazyflie (`send_extpose`)** | Without ROS nothing else feeds the onboard EKF. This stream is safety-critical. |
| Tracked gates and obstacles at preflight | **Deferred.** Nominal obstacle poses from the scenario, checked by the operator | Decision of 2026-11-28 |
| `combat_common/` + `sim2real/` | **`combat/game/` + `combat/sim2real/`** | `crazyflow_experiments/core/` already exists. |

What stays from the spec: one package with several execution domains, cflib as the radio,
Rerun for viewing, replay and shadow modes before any actuation, coherent per-tick snapshots,
monotonic deadlines, latched faults, and rejecting incompatible checkpoints.

### 2.2 Layers

```text
            training                                     sim2real (new)
   ┌──────────────────────────────┐   ┌─────────────────────────────────────────────┐
   │ CombatEnv  (env.py)          │   │ CombatAgent  — importable façade            │
   │   = game core + Crazyflow    │   │   = game core + ally policy + enemy script  │
   │   + domain randomization     │   │     + decision cadence                      │
   └──────────────┬───────────────┘   └──────────────┬──────────────────────────────┘
                  │                                  │
          ┌───────▼──────────────────────────────────▼───────┐
          │ combat/game  — pure JAX, CPU or GPU, no sim      │
          │   GameState, observe(), decide(), tick(), commit │
          │   uses orca.py, geometry.py, neighbors.py, maps  │
          └──────────────────────────────────────────────────┘
                                                     │ Backend protocol
       ┌─────────────┬──────────────┬────────────────┼─────────────┬──────────────┐
       │ CrazyflowBk │ ReplayBk     │ MockBk         │ MocapShadow │ CflibBk      │
       │ sim-in-loop │ recorded log │ fake drones    │ live mocap, │ radio, props │
       │ + async     │              │ + fault inj.   │ no radio    │ off → on     │
       │   timing    │              │                │             │              │
       └─────────────┴──────────────┴────────────────┴─────────────┴──────────────┘
         HybridBk (staging only): some units physical, the rest simulated by Crazyflow
```

The runtime (scheduler, lifecycle, safety and recording) sits between `CombatAgent` and a backend.
Training imports only `combat/game`. Someone who wants only "combat rules + inference" imports
`CombatAgent` and drives it from their own loop.

On hardware every unit, ally and enemy, is a physical drone. The allies act from the trained
actor, the enemies from the heuristic inside the game core, as in training. `HybridBackend` is only
a staging step (milestone 10) that lets one physical drone play against simulated ones first.

### 2.3 Extracting the game core

`CombatEnv._tick` read the simulator in three places: `pos`, `vel` and `quat` at the start of a
tick, then the physics step and the parking. `_observation` read `quat` once, for `can_turn`.
Everything else is game state. As built in milestone 1 (`combat/game/core.py`):

```python
GameState(step, hp, cooldown, alive, takeoff, unit_pos, unit_heading, target, avail,
          last_action, ally_collision, enemy_collision, obs_pos, obs_heading,
          obs_collision, obs_active, enemy_policy, attack_point)  # CombatState = GameState + sim

game = CombatGame(map_name, ticks_per_step=..., enemy_policy_mode=..., ...)  # the rules of a map

game.initial_state(unit_pos, unit_heading, attack_point)  -> GameState
game.decide(key, gs, ally_actions, quat)                  -> Decision(unit_act, target, collision,
                                                                       enemy_policy)
game.tick(key, gs, unit_act, target, collision, pos, vel, quat, avoid=None)
                                                          -> gs', TickOutput(setpoint (N,16),
                                                             pref_vel, pref_yaw_rate, orca_vel,
                                                             attacking, hit_reward, ally_crashed,
                                                             crashed)
game.commit(gs', pos_next, quat_next)                     -> gs''  # poses after the tick
game.over(gs), game.retarget(gs)                          # freeze and re-target later ticks
game.end_decision(gs, ally_actions, enemy_policy)
game.observe(gs, quat)                                    -> obs (A, obs_size), world_state, avail
game.observe_enemies(gs, quat), game.heuristic_actions(key, memory, gs, team, quat)
game.outcome(gs, hit_reward, ally_crashed)                -> reward, done, ally_done, info
```

`CombatEnv` is `decide → [tick → state_control → sim_step → park → commit] × K → observe`, with
the game's attributes delegated, so its API is unchanged. `step_record` returns the `TickOutput`
of every tick besides what `step_ticks` returns. `tick` takes contacts and deaths on the poses at
its start, as before, so everything but the units' poses is decided before the physics.

The game keeps the fixed logical `dt = 1/30` (rule 1 of 3.6). It is not a parameter: ORCA3D is
built for it, and the synchronization study perturbs the physics (substeps, latency), not the
game's clock.

Dependencies of `combat/game`: `numpy`, `scipy` (maps), `jax` and `flax.struct`. No `crazyflow`,
`jaxmarl`, `mujoco` or `torch`, which `tests/test_combat_game.py` checks.

### 2.4 Drone model and domain randomization in `CombatEnv`

New opt-in options, defaults reproducing today's env bit for bit (same rule as the roadmap: new
draws through `fold_in(key, k)` with new `RESET_STREAMS` / `STEP_STREAMS` entries):

| Option | Values | Effect |
| --- | --- | --- |
| `drone_model` | `cf2_cs` (default), `cf2x_L250` | `drone.build_sim` applies the cf2_cs body, or keeps Crazyflow's `cf2x_L250` as is (32.8 g body; its Mellinger assumes 29 g, like the firmware) |
| `led_ring` | bool | Adds the deck as a payload the controller does not know: +3.3 g, +4 % roll/pitch and +2 % yaw inertia (`drone.led_ring_inertia`) |
| `dr_mass`, `dr_inertia`, `dr_thrust`, `dr_rotor` | bound `b` in [0, 1) | Per drone and episode, uniform scale in [1 − b, 1 + b] of the mass, the diagonal inertia (per axis), the thrust curve and the rotor dynamics coefficients. The rotors start at each drone's own hover speed (`drone.hover_rotor_vel`) |
| `obs_noise` | (pos m, vel m/s, attitude rad) std | Gaussian noise on what the game reads, drawn from Crazyflow's rng key and step counter, so one snapshot is one draw: the commit after a tick and the next tick see the same measurement |
| `telemetry_delay` | s, ≤ one tick | Velocity and attitude are sampled that much before the end of the tick, position at the end: the EKF older than the mocap |
| `cmd_delay` | s, any | The setpoint reaches the drones that much late, in 1/1500 s physics steps: the previous setpoint flies meanwhile. The remainder within a tick sets the phase against the firmware's 100 Hz loop |
| `tick_jitter` | share of a tick, < 1 | Each tick's physics runs up to that share more or fewer steps, while the game still counts 1/30 s |
| `drone_config` | path or None | A file of the layout of `config/drones.toml`: the cf2_cs model, the LED ring, measured overrides of the cf2x_L250 (mass, inertia, thrust scale). The place for the values of milestone L |
| `controller_mass` | kg, `nominal` or None | The mass Mellinger's feed-forward assumes; `nominal` is the model's flying mass with the ring (2.4.1) |
| `setpoint_anchor`, `anchor_bound` | `measured` or `reference`, m | Game options: setpoints from the measurement (original) or from a held reference that re-anchors beyond the bound (2.4.1) |

**The LED ring as a payload.** The deck is always on the hardware, so it shifts the nominal model,
and the randomization covers the uncertainty around it rather than the deck itself:

| Quantity | cf2x_L250 | With the 3.3 g ring | Change |
| --- | --- | --- | --- |
| Mass | 32.8 g | 36.1 g | +10 % |
| Ixx, Iyy | 2.395e-5 kg m² | ≈ 2.5e-5: plate `m·a²/12` ≈ 3e-7, plus the parallel-axis term for ~15 mm below the CoM ≈ 7e-7 | ≈ +4 % |
| Izz | 3.235e-5 kg m² | ≈ 3.30e-5: plate `m·(a²+b²)/12` ≈ 6e-7 | ≈ +2 % |
| CoM | — | ≈ 1.4 mm lower | Neglected, the model has no CoM offset |
| Hover thrust share | `thrust_max = 0.12 N` per motor in `config_drones.toml` (verify per motor) | 0.354 N of 0.48 N, **about 74 %**, against 67 % without the ring | Less climb authority |

The last row matters most. With a thrust-to-weight ratio of about 1.36, `move_up` at 0.8 m/s and
aggressive attack climbs may saturate the motors. Milestone 2 checks the climb response of the L250
with the payload against a `sysid/` flight. If it saturates, lower the vertical speed in the unit
types of the lab maps, rather than training on a climb the drone cannot fly.

The parameters are per-episode leaves of `state.sim` (`SimData.params` is part of the pytree, so
per-world draws work under `vmap`). The noise and delays live in `CombatEnv`, not in Crazyflow's
pipeline, because they act at the 30 Hz game rate. The training config gains `ENV_KWARGS` entries
for them, so `actor.th` records the randomization a checkpoint trained with.

#### 2.4.1 Finding: the cf2x_L250 sinks under the game's setpoints

Every tick's setpoint is the measured position plus one tick of the commanded velocity
(`state_setpoint`). The position the controller is asked to hold therefore moves with the drone:
no position error builds up, and nothing corrects a steady force error. cf2_cs never shows it,
because its controller is given the true mass. The stock cf2x_L250's Mellinger assumes 29 g, like
the firmware, against a 32.8 g body, and the LED ring makes it 36.1 g (`lab_check.py`, lab_1vs1):

| | hover drift | vz below the command (stop / climb / east) | height lost in 2 s east | saturation |
|---|---|---|---|---|
| cf2_cs | 0 m/s | 0 / 0 / 0 m/s | 0.12 m | 0 % |
| cf2x_L250 | −0.09 m/s | 0.09 / 0.10 / 0.09 m/s | 0.39 m | 0 % |
| cf2x_L250 + LED ring | −0.15 m/s | 0.15 / 0.17 / 0.15 m/s | 0.63 m | 0 % |

The drone flies a constant ~0.15 m/s below whatever vertical velocity ORCA commands: it sinks at
that rate on `stop`, climbs that much slower on `move_up` (it does climb; an earlier version of this
table started the climb from a teleported pose and wrongly showed it falling) and loses height in
level flight. The shortfall is the thrust deficit over the position loop's damping: the controller's
gravity feed-forward is 29 g × g = 0.285 N against 36.1 g × g = 0.354 N, and the missing 0.070 N
balances against `kd_z = 0.5 N/(m/s)` (plus `kp_z`·v/60 from the tick's setpoint lead) at
0.070 / 0.52 ≈ 0.13 m/s, the remaining 0.02 m/s from the controller's linear thrust-to-PWM map
against the quadratic thrust curve. The position integrator cannot help: its input is reset with
the setpoint every tick, and its clip (`ki_z · 0.4 = 0.02 N`) is below the deficit anyway.
SMAX allies on the lab maps crash 0.1–0.7 times per episode (min separation 0.10 m) where cf2_cs
never crashes. Giving the controller the true 36.1 g leaves −0.023 m/s, and 5 % more than the truth
+0.010 m/s: the drift follows any mass or thrust error. The real drones will do the same with the same setpoints. Options, to decide before milestone 4:

- **A. Calibrate the controller's mass:** the flying mass with the ring in the sim's Mellinger, and
  the firmware's mass parameter at preflight on hardware.
- **B. Anchor the setpoint to a reference:** the setpoint's position integrates the commanded
  velocity from a held reference instead of restarting at the measurement every tick, re-anchored
  when it strays beyond a bound.
- **C. Both.**

**Decided and built (2026-11-29): C.** `CombatEnv(controller_mass="nominal")` gives Mellinger the
flying mass (model plus ring, the randomization stays unknown to it), and
`CombatGame(setpoint_anchor="reference", anchor_bound=0.2)` holds a per-drone `ref_pos` in the game
state: each tick's setpoint starts at it, it advances by the tick's commanded velocity, and it jumps
back to the measured position beyond 0.2 m or for a dead drone. Both are opt-in, the defaults stay
bit-identical, and the golden fixture gained `lab_hardware_t6` (every lab option, C included). On
hardware, C means the agent's reference anchor plus the firmware's Mellinger mass set at preflight.
`contract.HARDWARE` requires both of a hardware checkpoint.

| ringed cf2x_L250, lab_1vs1 | hover drift | vz below the command (stop / climb / east) |
|---|---|---|
| stock | −0.150 m/s | 0.154 / 0.172 / 0.153 m/s |
| A only | −0.022 m/s | 0.023 / 0.040 / 0.028 m/s |
| B only | −0.031 m/s (a 6 cm sag that then holds) | 0.000 / 0.010 / 0.042 m/s |
| C | −0.005 m/s | 0.000 / −0.001 / −0.028 m/s |
| C, controller told 5 % too little | −0.011 m/s | 0.000 / −0.002 / −0.020 m/s |

#### 2.4.2 Finding: the ringed cf2x_L250 has little thrust headroom

C removes the drift, but not the crashes on the lab maps. Every crash of a ringed L250 is into the
floor, after the drone flips or loses height with its motors at their limit: under C at the game's
0.8 m/s, a motor is commanded at its limit in **32 %** of live drone-ticks (cf2_cs: 1.2 %). The
model's `thrust_max` of 0.12 N per motor (the value of `sysid/config_drones.toml`) gives a ringed
drone a thrust-to-weight ratio of 1.36, so hover takes 74 % of full thrust, against 1.95 for
cf2_cs. Slower units help but do not cure it (SMAX allies against heuristic enemies, lab_2vs2,
256 episodes):

| ringed L250 with C | unit speed 0.8 m/s | 0.65 m/s | 0.55 m/s |
|---|---|---|---|
| ally / enemy crashes per episode | 0.45 / 0.29 | 0.19 / 0.12 | 0.09 / 0.07 |
| motor commanded at its limit | 32 % | 20 % | 18 % |

**Mechanism (traced 2026-12-02, `plots/combat/thrust_headroom.png`).** All 202 crashes in 96
episodes of lab_2vs2 are flips (tilt 90–170°), never a drone sinking level into the floor. The
sequence is the same each time: a turn or a dive takes vertical thrust, the drone falls faster than
commanded (−1.0 against −0.5 m/s), the controller brakes, and all four motors are commanded at
their limit while the real rotor speeds lag behind (spin-up). With every motor at full, none can
push harder to hold the attitude: the next tilt correction is not met, the drone passes 60–90° in a
tenth of a second, the controller then cuts the motors (thrust now points sideways or down) and the
drone falls at 3–4 m/s. The firmware's `powerDistributionCap`, which lowers all motors together to
keep their differences, was tested in place of Crazyflow's per-motor clip: no change (ally crashes
0.449 against 0.445 per episode), because once all four are saturated there is no difference to
keep. So this is not a simulator artifact of the mixing; it is the margin itself.

**The setpoints are valid, the drone cannot fly them (verified 2026-12-02).** Up to the crash the
setpoints are finite, their quaternions unit, their speed ≤ 0.8 m/s and yaw rate ≤ 57 °/s. What
they ask for is the problem: the commanded velocity jumps by up to 0.8 m/s from one 1/30 s tick to
the next (asked acceleration median 3.1, p95 12.8, max 19.7 m/s²), while a ringed L250 has 3.5 m/s²
upward. The same game on stronger drones crashes far less (ally crashes per episode: ringed L250
0.445, no ring 0.414, thrust × 1.2 0.121, × 1.4 0.176, cf2_cs 0.004), and one crash replayed
open loop with every other drone parked flips the same way and hits the floor 0.04 s earlier than
in the game (`results/combat/crash_ringed_L250_alone.mp4`), so neither other drones nor downwash
are involved. A pure vertical reversal (0.8 m/s down to 0.8 m/s up) saturates the motors but stays
level; the flips need a turn and a hard climb together.

**Decided: `accel_limit` (built 2026-12-02).** `CombatGame(accel_limit=a)` moves each tick's
commanded velocity toward ORCA's by at most `a / GAME_FREQ` (in norm) and advances the setpoint's
position by it; ORCA, observations, lasers and rules keep ORCA's velocity, dead drones hold at once.
Off by default (golden fixture unchanged); the `lab` preset sets 3.0 m/s². Outside the checkpoint
contract, so a run trained without it loads with `sim2real.load(run, accel_limit=3.0)`
(lab_2vs2, SMAX allies vs heuristic, ringed L250 under C, 256 episodes):

| `accel_limit` (m/s²) | none | 6 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| ally / enemy crashes per episode | 0.445 / 0.293 | 0.234 / 0.184 | 0.074 / 0.059 | 0.008 / 0.008 | 0 / 0 |
| won | 31.6 % | 31.2 % | 29.3 % | 36.3 % | 32.8 % |
| closest approach | 0.15 m | 0.30 m | 0.27 m | 0.32 m | 0.34 m |

The trained `mappo_lab_1vs1_strong` run (trained without the limit) wins 98.8 % with 0.012 ally
crashes per episode without it, and 100 % with no crash at 4, 3 and 2 m/s².

**ORCA and the limit (checked 2026-12-03).** The limited command is no longer ORCA's pick, so it
can leave ORCA's planes. Replaying every tick's ORCA planes (lab_2vs2, SMAX allies, 64 episodes,
planes rebuilt as ORCA builds them, violation depth in m/s beyond a plane):

| | no limit | `accel_limit` 3 |
|---|---|---|
| command deeper than ORCA's pick, drone planes | 0 (identical) | 0.85 % of drone-ticks, extra depth median 0.016, p95 0.19, max 0.63 m/s |
| the same, wall planes | 0 | 0.51 %, median 0.008, p95 0.17, max 0.34 m/s |
| flown velocity outside drone planes | 6.4 %, p95 depth 0.48 m/s | 4.5 %, p95 depth 0.24 m/s |
| flown velocity outside wall planes | 18.7 % | 11.4 % |
| closest surface gap of two drones; 1st percentile | 0.006 m; 0.150 m | 0.035 m; 0.145 m |
| inside ORCA's padded radius (+0.1 m) | 0.26 % of pair-ticks | 0.18 % |
| bodies overlapping | never | never |

ORCA's guarantee never held for the drones as such: the planes assume the drone flies the picked
velocity at once, and the flown velocity already left them in 6.4 % of ticks without the limit,
deeper than the limit adds. ORCA rebuilds its planes every tick from the measured velocity, so the
limit's deviation is corrected the next tick like the controller's lag. With the limit the flown
velocities violate less and the drones come no closer.

**Three options under comparison (built 2026-12-03, verification in progress).**

| Option | Options of `CombatGame` / `CombatEnv` | The command |
|---|---|---|
| 1 | map's `least_violation`, no limit | ORCA's pick, which the ringed L250 often cannot fly |
| 2 | `accel_limit=3.0` (`accel_mode="clip"`, the `lab` preset) | ORCA's pick moved into reach afterwards; can leave the planes |
| 3 | `accel_limit=3.0, accel_mode="orca"` | ORCA3D chooses among the reachable velocities: the last command ± 0.1 m/s (two shells of 256 directions, the last command and the step toward the preferred velocity, capped at the unit speed), least violation of its planes first, then closest to the preferred velocity. Observations and rules use that velocity. |

`lab_1vs1_obstacles` (one 0.3 × 0.3 × 3 m pillar between the starts) and `lab_2vs2_obstacles` (one
in each lane, 0.9 m gap) test them with obstacles; arena maps take `obstacles` boxes. A first look,
heuristic allies vs heuristic enemies, ringed L250 under C, 64 episodes, so only a preview:

| map | ally / enemy crashes per episode, option 1 | option 2 | option 3 |
|---|---|---|---|
| lab_2vs2 | 0.406 / 0.266 | 0 / 0.031 | 0 / 0.016 |
| lab_1vs1_obstacles | 0.453 / 0.234 | 0.016 / 0.047 | 0 / 0.016 |
| lab_2vs2_obstacles | 0.641 / 0.891 | 0.094 / 0.031 | 0.062 / 0.078 |

Still to do (steps 3–6): the full matrix with the `lab` preset's randomization and delays, crash
causes and closest approach to obstacles, the scripted stress scenarios, then the choice.

**Lab z-axis tests (2026-12-04, `real_results/2026-12-04/`).** Hover takes 0.75 of full PWM at
3.55 V, as the model's thrust-to-weight of 1.36 predicts, rising to 0.80–0.83 at 3.2–3.35 V. m1 and m3
run about 0.15 above m2 and m4 in every flight, so m3 saturates first. It hit full PWM in the
reversal, both xz-circles and suite cases 2–8 at only 1–2 m/s² on low batteries. At the top limit,
the real drone lags but keeps its attitude (tilt under about 20°). The one violent event came from the
bottom limit: in the r = 0.3 m xz-circle, after 0.9 s at the top, the reference turned downward,
motors dropped to zero for 0.1 s, and the drone pitched to 40° and fell at 0.7 g before it recovered.

**Motor cap (`power_cap`).** The real drone keeps its attitude at the top limit because the
firmware's `powerDistributionCap` lowers all four motors by the excess of the highest, giving up thrust
but keeping torque. Crazyflow's Mellinger clips each motor alone, as pybullet does, so a saturated
drone loses its torque and flips. `CombatEnv(power_cap=True)` (`drone.cap_motors`, on in the `lab`
preset, off by default so that cf2_cs and the golden fixture stay as they were) limits the motors as
the firmware does. With it, most of the sim's flips disappear (crashes per episode ally / enemy, SMAX
allies vs heuristic enemies, 256 episodes, ringed L250, no randomization):

| map | accel limit | clip (stock) | cap (firmware) |
|---|---|---|---|
| lab_2vs2 | none | 0.441 / 0.277 | 0.004 / 0.020 |
| lab_2vs2 | 3 m/s² | 0.016 / 0.004 | 0 / 0 |
| lab_2vs2_obstacles | none | 0.727 / 0.812 | 0.066 / 0.117 |
| lab_2vs2_obstacles | 3 m/s² | 0.051 / 0.027 | 0.023 / 0.020 |

The flips that motivated `accel_limit` were mostly an artifact of the clip. The limit stays in the
preset for a different reason: the lab showed the real drone saturating at much lower accelerations
than the model predicts (motor imbalance, battery sag), and saturation makes it lag, which in turn
leads to bottom-limit events.

**The bottom-limit event in the sim.** The sim replays the r = 0.3 m circle's logged setpoints on a ringed
L250 with the firmware's conditions (29 g controller mass, no acceleration feed-forward, 50 Hz). Thrust
×0.94 matches that flight's hover PWM (0.785 against 0.789):

| | top limit | bottom limit | peak tilt | max error |
|---|---|---|---|---|
| real | 1.21 s from 0.84 s | 0.22 s from 1.91 s, m1 and m4 at 0 | 40° at 2.03 s | 0.34 m |
| sim, cap, ×0.94 | 1.58 s from 0.84 s | from 1.95 s, m1 and m4 lowest (0.18) | 55° at 1.95 s | 0.42 m |
| sim, cap, ×1.0 | 0.60 s | none | 45° | 0.31 m |
| sim, clip, ×0.94 | 1.75 s | 0.83 s, all four | flips (180°) | 1.85 m |

With the cap and the flight's thrust, the sim plays the event out in the same order, on the same motor
pair, at the same time, somewhat harder (55° against 40°). With the clip it flips where the real drone
did not. Remaining differences: the sim's lowest motor command is `pwm_min` = 7000 (0.107), the
firmware's is 0. The sim's rotors follow their command with a time constant of about 0.13 s up
(`rotor_dyn_coef`) and a similar, quadratic one down, which no lab log can check yet because the logs
hold commands, not rotor speeds. The sim also has no motor imbalance.

**Decision (2026-12-10): robust rather than tailored.** Several drones fly, so the policy must be robust
to their spread rather than fitted to one of them. The motor floor follows the firmware: with
`power_cap` the idle thrust is zero (`drone.firmware_motor_limits`). The replay then commands at
least 0.09, never zero; tilt (55°) and error (0.42 m) are unchanged, so the floor does not explain the
gap. The rotor time constant is randomized, not identified: `dr_rotor` 0.3 in the `lab` preset, ±30 %
on `rotor_dyn_coef`. The motor imbalance of one drone is not modeled; the firmware does not know it
either. Crashes per episode (ally / enemy), SMAX allies, cap with idle thrust zero, 256 episodes:

| map | accel limit | dr_rotor 0 | dr_rotor 0.3 |
|---|---|---|---|
| lab_2vs2 | none | 0.012 / 0.008 | 0.184 / 0.203 |
| lab_2vs2 | 3 m/s² | 0 / 0 | 0 / 0 |
| lab_2vs2_obstacles | none | 0.086 / 0.188 | 0.258 / 0.285 |
| lab_2vs2_obstacles | 3 m/s² | 0.020 / 0.016 | 0.023 / 0.012 |

Slower motors bring the crashes back without the limit but not with it: the acceleration limit is
what keeps the setpoints flyable over the spread of motors. Next: an upward limit separate from the
horizontal one, and battery sag as a thrust scale per episode.

Still to do: **measure the real thrust** of a ringed drone (L2: thrust stand,
`sysid/extract_thrust_from_video.py`). `thrust_scale` in `drones.toml` takes the measured ratio to
the model's 0.12 N per motor; it is a measurement, not a tuning knob. F4 checks the limit on the
real drones.

The hardware checkpoints train with `spawn_mode = map`, the fixed start poses the first flights
use. The map mode's start offsets (±0.1 m in x and y, ±0.5 rad yaw, `env.INIT_NOISE`) and
`init_vel_noise` (set to the hover residual measured in milestone 9) stand for the takeoff
hand-over error. If the measured error is larger, widen them rather than switching to a random
spawn.

### 2.6 Combat LED firmware (rewrite)

**Behavior**, as the original:

1. **Color by team.** Allies blue, enemies red. A dead unit's ring is off.
2. **HP as a lit arc.** `n_on = ceil(12 · hp)` of the 12 LEDs are lit, for `0 < hp ≤ 1`. `hp` is
   the health share. 12 o'clock is the drone's heading (body +x). Lost LEDs go dark one by one
   **clockwise, starting at 1 o'clock**, so the heading LED at 12 o'clock is the last one lit.
   For example, hp 2/3 lights 8 LEDs: 1 to 4 o'clock are dark, 5 o'clock round to 12 o'clock stay
   lit. `ceil` keeps at least the heading LED lit while the unit is alive. 45-hp drones hit for 12
   show 12, 9, 6, 3 and 0 LEDs.
3. **Headlight on every attack.** The deck's headlight (the white front LEDs,
   `ring.headlightEnable` in upstream) flashes on every shot the unit fires and has no other
   meaning. Every change of
   `combat.attackCount` switches it on for `combat.flashMs` (default 150 ms, three ring refreshes),
   then off. The effect owns the headlight while it runs, and the operator switch
   `ring.headlightEnable` is ignored meanwhile.

The ring is fixed to the body, so the heading needs no estimator: "12 o'clock" is a fixed LED
index. The deck mounts **under** the Crazyflie facing down. Viewed from above, its index order is
therefore mirrored, and which index sits at +x depends on the mounting. Both are parameters, set
once per drone after a bench check, so they need no reflash.

**Interface:**

| Name | Type | Meaning |
| --- | --- | --- |
| `ring.effect` | uint8 (existing) | `19` selects the combat effect, the next free index after upstream's 19 effects (0–18) |
| `combat.team` | uint8 | 0 ally (blue), 1 enemy (red) |
| `combat.hp` | float | Health share in [0, 1]. 0 means dead, ring off. |
| `combat.attackCount` | uint16 | Any change triggers a headlight flash: one shot fired |
| `combat.flashMs` | uint16 | Headlight on-time per shot, default 150 ms |
| `combat.ledHeading` | uint8 | LED index at the heading, 12 o'clock |
| `combat.ledClockwise` | int8 | +1 if increasing index runs clockwise viewed from above, −1 otherwise |
| `combat.brightness` | uint8 | Level of the team colour, 0–255, default 64 |

**Firmware version.** The official `crazyflie-firmware` release tag pinned is the one Bitcraze
released with the `cflib` version pinned in `combat-deploy`. They are released in pairs with the
same tag, so a cflib bump means a firmware rebuild with the patch. It is not the CrazySim SITL fork.

**Files** (written, `combat/firmware/`; the getters are declared in `ledring12.c`, so no header is added), on top of that release:

- `src/modules/src/combat.c` (+ `src/modules/interface/combat.h`): the `combat` param group and
  read-only getters, nothing else.
- `src/deck/drivers/src/ledring12.c`: `combatEffect(buffer, reset)` appended to `effectsFct[]`,
  reading the getters on each 50 ms ring refresh.
- `src/modules/src/Kbuild`: `obj-y += combat.o`.

**Keeping it this time.** The three files live in this repository as
`crazyflow_experiments/combat/firmware/combat_led.patch`, with a `build_firmware.sh` that clones
the pinned release, applies the patch with the repository's `git apply --reverse --check` idiom,
builds `cf2_defconfig` with the LED ring deck enabled, and flashes over the radio bootloader
(`cfloader flash cf2.bin stm32-fw -w <uri>`). The firmware tag, the patch hash and the build's
version string go into the run manifest, and preflight reads `ring.neffect` and the `combat`
params to refuse a drone with other firmware.

**Host side:** `sim2real/leds.py` writes `combat.team` and full HP at preflight, `combat.hp` on
every HP change, `attackCount` on every shot the drone fires (`TickOutput.shots`, hit or miss), and `ring.effect`
back to 0 after landing. All writes
are event-driven `cf.param.set_value` calls that never feed back into the game state.

### 2.7 Package layout

```text
crazyflow_experiments/combat/
  game/                      # pure rules, imported by env.py and sim2real (milestones 0-1)
    contract.py  core.py
  env.py                     # CombatEnv = game + Crazyflow + randomization (API unchanged)
  drone.py                   # + drone_model
  orca.py geometry.py neighbors.py heuristic.py maps.py maps/   # unchanged, used by game/
  maps/lab_*.json            # NEW, lab arena maps, empty and with nominal obstacles
  torch_actor.py             # unchanged, the runtime's actor (PyTorch only)
  firmware/                  # NEW, combat_led.patch + build_firmware.sh (2.6)
  sim2real/                  # NEW
    __init__.py              # CombatAgent, Scenario, types
    types.py                 # UnitMeasurement, Snapshot, TickOutput, Setpoint, events
    contract.py              # checkpoint ↔ scenario check, run manifest
    agent.py                 # CombatAgent
    policies.py              # TorchActorPolicy, ScriptedPolicy (stop, moves, smax), ReplayPolicy
    backends/
      base.py  crazyflow.py  replay.py  mock.py  mocap.py  cflib.py  hybrid.py
    mocap/natnet.py  mocap/calibration.py
    estimate.py              # joins mocap position with EKF velocity and attitude
    runtime.py  lifecycle.py  safety.py  recording.py  viewer.py  leds.py
    __main__.py              # python -m crazyflow_experiments.combat.sim2real --config ...
  config/sim2real/*.toml     # scenarios, TOML like the rest of the repository
```

**Pixi:** add a `combat-deploy` environment to `combat/pixi.toml`, with `JAX_PLATFORMS=cpu`, CPU
jax, torch-cpu, `cflib` and `rerun-sdk`, pinned after milestone 7, and no CUDA, mujoco or jaxmarl.
That forces the boundary: if `sim2real` imports `env.py`, the environment fails to import.
`backends/crazyflow.py` needs Crazyflow and runs in the `combat` environment instead.

## 3. Inputs and outputs of the sim2real module

All quantities are SI, in one right-handed world frame `world` (x, y, z up, the lab map's frame).
Angles are in rad and rates in rad/s. Quaternions are scalar-last `xyzw`, as scipy and Crazyflow
use them. Unit conversions to deg/s, mm, wxyz or firmware quaternion compression happen **once**,
inside the backend that needs them.

### 3.1 Static inputs, loaded once and frozen before takeoff

| Input | Source | Used by | Actor sees it? |
| --- | --- | --- | --- |
| Map: arena box, obstacle boxes at nominal poses, ORCA spheres or wall planes, attack points | `maps.load_map(name)`, a lab map | Rules: ORCA, `can_move`, lasers, contacts, enemy goals | Through masks only |
| Unit types: HP, damage, cooldown, speed, turn rate, attack range, radius | `maps/units/*.json` via the map | Rules, normalization | HP/max HP |
| Game options: `ticks_per_step`, `enemy_policy_mode = heuristic`, `orca_fallback`, `episode_limit` | `actor.th` `config.ENV_KWARGS`. The scenario may override only non-contract keys. | Rules, cadence | No |
| Checkpoint: algo, sizes, n_agents, hidden size, agent-ID flag, `drone_model`, randomization | `actor.th` | Policy, contract check (for hardware, rejects `drone_model ≠ cf2x_L250`, `led_ring` off, `ticks_per_step ≠ 6`, or a map other than the scenario's) | — |
| Unit ↔ drone mapping: unit index → `{uri, mocap_id, team, led}` | Scenario | Backends | No |
| World calibration: origin, +x, +y points in mocap coordinates, body-frame correction | Calibration file (CrazySim's 3-point method) | Mocap backend | No |
| Start pads (one per drone, on the floor below its map start pose), landing zones (one per drone, the start pads by default) | Scenario, start poses from the map | Lifecycle | No |
| Hand-over tolerance: position, yaw and speed within which a hovering drone counts as at its start pose | Scenario, at most the training's `INIT_NOISE` and `init_vel_noise` | Lifecycle | No |
| Geofence: the lab map's arena box, 5 × 4 × 3 m | The map (one source, never a second number) | Safety | No |
| Safety limits: max pose age, max telemetry age, max command age, max tilt, min battery, tick budget | Scenario, no defaults for hardware | Safety | No |

**The 5 × 4 × 3 m box as the geofence.** Yes, the arena box can be the geofence, and the lab maps
use the same box, so the game and safety can't disagree. In normal play drones never reach it:
ORCA's wall planes hold them `radius + 2·pad = 0.25 m` inside, and `can_move` masks moves toward
the walls. A drone that crosses it has failed the game's own constraints, and safety stops it.
The 5 × 4 × 3 m is clear space (decided 2026-11-28), and three conditions keep the box safe to use:

- **Clearance outside the box.** A drone at 0.8 m/s stopping at ~3 m/s² travels ~0.1 m, plus
  latency and overshoot. The clear space must keep ≥ 0.3 m between the box faces and anything
  hard (nets, walls, ceiling, cameras). This is checked once when the box is marked out in the
  mocap frame (milestone 6), not assumed.
- **Mocap coverage up to the faces.** Position must stay valid at the box's edges and corners,
  checked in milestone 6.
- **Per lifecycle state.** The floor is a face of the box, so takeoff and landing are exempt below
  the map's `MIN_FLIGHT_HEIGHT` (0.3 m), and only on their own pad's column.
| Run manifest: code rev, crazyflow rev, map hash, checkpoint hash, firmware version, package versions | Generated | Recording | No |

Required fields that are missing or `null` reject hardware modes. Calibration, radio addresses
and thresholds are never inferred.

### 3.2 Dynamic input per tick: `Snapshot`

```text
Snapshot
  seq: int                  # monotonically increasing
  t_mono: float             # local monotonic time the snapshot was assembled
  units: UnitMeasurement[N] # in game unit order: allies first, then enemies
  operator: OperatorFlags   # abort, pause (latched by safety, not consumed by the game)

UnitMeasurement
  valid: bool
  pos: (3,) m               # mocap rigid body, calibrated
  vel: (3,) m/s             # onboard EKF stateEstimate.vx/vy/vz
  quat: (4,) xyzw           # onboard EKF attitude (stateEstimate.q* or the compressed quat)
  t_pos, t_ekf: float       # mocap frame time and telemetry receipt time, local monotonic
  quat_mocap: (4,) xyzw     # what was sent as extpose, cross-check of the EKF
  ang_vel_body: (3,) rad/s  # gyro, safety and recording only
  battery_v: float | nan
  flight_state: enum        # from lifecycle, not from the game
```

**The game core consumes `pos`, `vel` and `quat` of every unit, nothing else.** `pos` and `vel`
feed ORCA, move commands, lasers and contacts. `quat` feeds `can_turn` (roll and pitch below
0.2 rad), the heading through `maca_heading`, the laser muzzle and direction, and the contacts.
Everything else goes to safety and recording.

Sources, as decided:

| `Snapshot` field | Hardware source | Rate, latency (to measure) | `CombatEnv` equivalent |
| --- | --- | --- | --- |
| `pos` | Mocap, also sent to the EKF as extpose | Mocap frame rate, a few ms | `state.sim.states.pos[0, i]` |
| `vel` | EKF, cflib log block | Log rate (e.g. 100 Hz), radio latency | `state.sim.states.vel[0, i]` |
| `quat` | EKF, cflib log block, mocap orientation fused through extpose | Same block as `vel` | `state.sim.states.quat[0, i]` |
| dead unit's pose | Measured as for live units, used only in the `avoid` mask | — | park spot, `drone.park_spots` |

`vel` and `quat` come in **one log block**, so they share a timestamp. Whether all fields fit one
26-byte block (floats, or the firmware's compressed `stateEstimateZ` variables) is checked on the
bench. Position and attitude reach the snapshot with different ages. `estimate.py` keeps both and
reports the skew, and the synchronization study (3.6) decides whether it must extrapolate.

### 3.3 Internal state owned by `CombatAgent`

`GameState` (2.3), the recurrent hidden state per ally, the decision index, the tick index within
the decision, the episode ID and the PRNG key. The key is split per tick and logged, so lasers fire
in a replayable order. Nothing outside the agent mutates them. `reset(start: Snapshot, key)`
builds the `GameState` from the measured start poses, mirroring `CombatEnv.reset` with no
offsets: the kd-tree is empty and the first heading is `[roll, pitch]`, a kept quirk.

### 3.4 Outputs

Per decision (every `ticks_per_step = 6` ticks, 5 Hz):

| Output | Shape / type | Consumer |
| --- | --- | --- |
| `obs` | (A, obs_size) float32 | Recording, actor |
| `avail` | (A, n_actions) bool | Recording, actor |
| `logits` | (A, n_actions) | Recording |
| `ally_actions` | (A,) int | Game, recording |
| `enemy_targets` | (E,) int, from the heuristic | Game, recording |
| `world_state` | (state_size,) | Recording only, the critic is not deployed |

Per tick (30 Hz), as `TickOutput`:

| Output | Content | Consumer |
| --- | --- | --- |
| `pref_vel`, `pref_yaw_rate` | Command preparation before ORCA, m/s and rad/s | Recording |
| `orca_vel` | Collision-free velocity, m/s | Setpoint, recording, observation (`obs_pos`) |
| `setpoint[i]` | `Setpoint(pos, vel, acc=0, quat, rates=(0,0,r), t_valid_until, tick_seq)`, identical to `drone.state_setpoint` | Backend: cflib full state, or Crazyflow `state_control` |
| `shots` | `(shooter, target, hit_unit, damage)` | Events, LED `attackCount`, viewer |
| `kills`, `crashed` | Units dead this tick, by laser or by virtual contact | Lifecycle (retire), events |
| `hp`, `cooldown`, `alive` | After the tick | LED `combat.hp`, viewer, recording |
| `episode_end` | `win \| loss \| draw \| aborted` | Lifecycle (land all) |
| `reward` | As in training | Recording, comparison with sim |

Setpoints carry an expiry of one tick plus margin. A backend never re-sends an expired setpoint:
it holds the last position (hover) and reports the miss.

Lifecycle requests, from runtime to backend, separate from setpoints: `arm`, `takeoff(h)`,
`hold(pos)`, `retire(unit, zone)`, `land(unit)`, `stop(unit)`. A unit's setpoints are forwarded only
while its lifecycle state is `ACTIVE`. A unit killed in the game becomes `RETIRING`, flies to its
zone under lifecycle control, and stays in ORCA's `avoid` mask until `LANDED`. LED writes are
event-driven from the game state and never feed back into it.

### 3.5 One tick on hardware

```text
t_k  snapshot S_k: latest mocap frame + latest EKF block per drone, ages checked
     safety.check(S_k)                         → may latch FAULT, then lifecycle takes over
     if k % K == 0:  obs, _, avail = game.observe(gs, S_k.quat)
                     acts       = actor(obs, avail, hidden)
                     dec        = game.decide(key, gs, acts, S_k.quat)   # enemy heuristic inside
                     target, collision = dec.target, dec.collision
     else:           target, collision = game.retarget(gs)
     gs, out = game.tick(key, gs, dec.unit_act, target, collision,
                         S_k.pos, S_k.vel, S_k.quat, avoid=airborne)
     backend.send(out.setpoint for ACTIVE units)
     recorder.put(S_k, obs?, acts?, out)       → non-blocking, drops counted
t_k+1  S_k+1 → game.commit(gs, S_k+1.pos, S_k+1.quat), then as above; after the K-th tick
       game.end_decision and game.outcome
```

With `K = 6` the actor runs on every sixth tick, at 5 Hz. The five ticks in between reuse the
decision's actions as `CombatEnv`'s `later_tick` does: they rescan for ORCA's collision flags, drop
targets that died, re-run command preparation and ORCA on the new snapshot, fire lasers, and send
a fresh setpoint. The setpoint stream therefore stays at 30 Hz with current poses, even though the
policy holds one action for 200 ms. The enemy heuristic also decides only on decision ticks, as
in training.

### 3.6 Step synchronization

Training runs one tick as an atomic, ordered transaction: measure → commands → ORCA → lasers →
exactly 1/30 s of physics → contacts → next measurement. Every unit sees the same instant. On
hardware the drones fly continuously, and the tick only samples them:

| Source of asynchrony | In training | On hardware |
| --- | --- | --- |
| Command latency | 0: the setpoint acts at the tick start | Snapshot → compute → radio → firmware: 5–30 ms, to measure |
| Measurement age and skew | 0, one instant for all units and fields | Mocap `pos` newer than EKF `vel`/`quat`. Drones' telemetry arrives at different times. |
| Tick period | Exactly 1/30 s | Python scheduling jitter, missed ticks |
| Phase to the firmware loop | Setpoint at a 100 Hz position-loop boundary | Arrives anywhere within the firmware's 10 ms period |
| Ordering of game events | Lasers on the tick-start poses, before physics | Lasers on `S_k`, while drones are already moving on the previous setpoint |
| Setpoint lead | `p + v/30` assumes the setpoint holds for exactly one tick | The lead is relative to a pose that is already `latency` old |

The single-owner tick of 3.5 removes the CrazySim problem, the game split over two processes with
two clocks. What remains is the physical asynchrony above. Three rules keep it bounded:

1. **Logical time.** The game advances by a fixed `dt = 1/30` per tick, which is what cooldowns and
   ORCA's horizon assume, never by measured wall time. Overruns are skipped slots, counted, and
   beyond a budget they fault the run.
2. **One snapshot per tick.** Every unit's measurement is taken from the same assembly instant.
   Stale fields fail the age check rather than being reused.
3. **Measure, then reproduce in simulation.** The Crazyflow backend runs the same `CombatAgent` with
   the hardware's measured latency, skew, jitter and phase. That answers whether synchronization
   matters, before flight and per checkpoint.

At 5 Hz decisions the asynchrony splits into two levels. Decision latency (observation to
action) has a 200 ms budget, and a 10–30 ms delay is a small fraction of it. Tick latency
(snapshot to setpoint) still acts every 33 ms on ORCA, the setpoint lead and the laser
geometry, and it is the level most likely to matter. The study therefore sweeps both separately.

The study (milestone 3) compares, per checkpoint and against the synchronous baseline: win, loss
and draw rate, crashes per episode, minimum separation, ORCA fallback rate, observation
divergence along one rollout, and setpoint tracking error. It sweeps tick latency 0–100 ms, decision
latency 0–200 ms, telemetry skew 0–50 ms, tick jitter ±20 %, and the phase, all at
`ticks_per_step = 6`. If any of them moves the metrics beyond the seed
noise, it becomes a training randomization (2.4: `action_delay_ticks`, `tick_jitter`, noise),
or a compensation such as extrapolating `pos` by `vel · age` or leading the setpoint by the latency.
Compensations are opt-in and tested in simulation first.


#### 3.6.1 Results (2026-11-28)

`sync_study.py` on the two 5 Hz `level2_2vs2` checkpoints (cf2_cs, SMAX enemies, 4 m scan, random
spawns), 512 paired episodes per setting; differences beyond twice their standard error count
(full tables in `results/combat/sync_study.md`):

| setting | MAPPO won % (Δ ± 2se) | GPAE won % (Δ ± 2se) |
|---|---|---|
| synchronous | 81.6 | 71.7 |
| cmd 10 / 20 / 33 ms | +0.4 / +1.8 / +1.0 (±4.8) | −2.9 / −5.7 / **−9.8** (±5.8) |
| cmd 50 / 100 ms | −2.7 / **−14.8** (±5.2) | **−7.4** / **−17.2** (±5.9) |
| telemetry 10 / 20 / 33 ms | +4.5 / +0.6 / +2.7 | −0.4 / −2.3 / −0.4 |
| jitter 10 / 20 % | +2.3 / +1.6 | −3.1 / −2.7 |
| noise ×1 / ×4 (1 mm, 0.02 m/s, 5 mrad) | +2.0 / +0.6 | −0.6 / +4.7 |
| realistic (cmd 20 ms, telemetry 10 ms, jitter 10 %, noise ×1) | +2.9 | **−9.4** |

- **Command delay is the one that matters.** The setpoint lead `p + v/30` assumes it acts at once;
  late, the drone tracks a stale target. GPAE degrades from 33 ms, MAPPO only at 100 ms. Crashes
  stay near zero (≤ 0.008 per episode) and the 5th-percentile separation above 0.32 m everywhere,
  so delay costs fights, not safety, at these levels.
- **Telemetry age, tick jitter and sensor noise do not matter** up to one tick, 20 % and 4× the
  expected noise. Single episodes diverge from their synchronous twin within 1–8 decisions, so
  outcomes, not trajectories, are the comparison.
- **Consequences:** train the lab checkpoints with `cmd_delay` at the latency measured on the
  bench (milestone 7, expected 10–30 ms), plus `obs_noise`, `telemetry_delay` and `tick_jitter` at
  their measured values, which cost nothing. No compensation is needed yet. Re-run the study on the
  lab checkpoints (milestone 4), since these checkpoints fly cf2_cs on level2. `cmd_delay` is fixed
  per env (a static number of physics steps); drawing it per episode would need a dynamic switch
  step, an extension if a single measured value is not enough.

## 4. Milestones

Each milestone has an acceptance gate and does not start before the previous gate passed, except
where noted. Nothing but the firmware flash of milestone F is transmitted to a drone before
milestone 7, and the propellers stay off until milestone 9. The training track (milestones 2 and 4)
and the firmware track (F) run in parallel with the software track.

| # | Milestone | Deliverable | Gate |
| --- | --- | --- | --- |
| 0 | **Freeze the contract** — *done 2026-11-28* | `combat/golden_reference.py` → `tests/data/combat_golden.npz` (2.8 MB): 9 configurations (level2 2 vs 2 with every enemy mode, 1 and 6 ticks per step, a random spawn, test_2vs3 heuristic and smax), 20 episodes of 30 s each, allies mixing the SMAX heuristic with 25 % random available actions. Per tick drone state (pos, vel, quat, ang_vel, rotor_vel) and game state (hp, cooldown, alive, target, unit and observation poses, collision flags), per decision actions, obs, avail, world state, reward, done. Bitwise digests per decision and per field, full arrays of episode 0. Recorded on the CPU, valid on that platform only. `combat/game/contract.py` owns the rates, action IDs, heading-frame directions and feature layouts, and `env.py`, `geometry.py`, `maps.py`, `drone.py` import them from it. Tests: `test_combat_contract.py`, `test_combat_golden.py` (`COMBAT_GOLDEN_FULL=1` for all 9). | Passed: a second recording reproduces every digest, so does the env after the contract wiring, and the combat suite passes (201 tests). Episodes include wins, losses, draws and 1.6–3.5 deaths each. The setpoint is not recorded directly, since the env does not expose it. It is covered through the next tick's drone state and `obs_pos` (ORCA's velocity), and milestone 1 adds `TickOutput.setpoint` to the fixture. |
| 1 | **Extract `combat/game`** — *done 2026-11-28* | `combat/game/core.py`: `GameState`, `Decision`, `TickOutput` and `CombatGame` (the rule methods moved verbatim from `env.py`), `state_setpoint` and `park_spots` moved from `drone.py`. `CombatEnv` rebuilt on them, `avoid` mask defaulting to `alive`, `step_record` for the tick outputs. Golden fixture re-recorded with the setpoints (`tick/setpoint`, `pref_vel`, `pref_yaw_rate`, `orca_vel`, `attacking`), 3.5 MB. Tests: `test_combat_game.py`. | Passed: the refactored env reproduces the milestone 0 fixture bit for bit (9 configurations), and the re-recording leaves all 21 old fields of every episode unchanged. Combat suite passes. Steps/s on the GPU (128 envs): 38,819 → 38,766 (level2), 6,858 → 6,862 (6 ticks), 34,138 → 34,216 (test_2vs3), within noise. The core imports no crazyflow, jaxmarl, mujoco or torch. |
| 2 | **cf2x_L250 and domain randomization** — *built 2026-11-28, C added 2026-11-29* | `drone_model`, `led_ring`, `dr_*`, `obs_noise`, `telemetry_delay`, `cmd_delay`, `tick_jitter` in `CombatEnv` (2.4), all opt-in. `arena` maps and `lab_1vs1`, `lab_2vs1`, `lab_2vs2` (5 × 4 × 3 m, empty, walls as planes, `least_violation`, `DRONE` units, factions 3.6 m apart at 1.5 m). `lab_check.py` → `results/combat/lab_check.md`. Tests: `test_combat_physics.py`. | Passed: defaults bit-identical to the golden fixture (9 configurations), every option tested. No motor reaches its limit in the single manoeuvres of `lab_check.py`, but in combat the commanded motors do (2.4.2). Sinking (2.4.1) solved with C (`controller_mass`, `setpoint_anchor`). Thrust headroom of the ringed L250 (2.4.2) handled by `accel_limit` 3 m/s² in the `lab` preset, real thrust still to measure. The sysid comparison with a real flight is still to do. |
| 3 | **`CombatAgent`, Crazyflow backend, synchronization study** — *done 2026-11-28* | `sim2real/`: `types.py` (`Snapshot`, `StartPoses`, `TickResult`), `contract.py` (`game_for`, `check`, `manifest`), `policies.py` (PyTorch and flax actors, SMAX heuristic, script), `agent.py` (`CombatAgent`), `backends/crazyflow.py` (the env's physics and perturbations, no game), `evaluate.py`, `sync_study.py` → `results/combat/sync_study.md`. Tests: `test_combat_agent.py`. | Passed: the agent on the backend reproduces `CombatEnv` bit for bit, with the 5 Hz MAPPO checkpoint for all 107 decisions of an episode (PyTorch and flax actors alike) and with SMAX allies, also under the hardware model with every deterministic perturbation. Agent tick 1 ms median, 2–5 ms p99 on the CPU. Study (3.6.1): telemetry age, jitter and noise do not matter; command delay does, from 33 ms for GPAE and at 100 ms for MAPPO. |
| P | **Importable runtime package** — *done 2026-11-29* | `sim2real.load(run, seed, hardware, ids)`, `load_actor`, `CrazyflowBackend.from_run`, `AgentSpec`/`UnitSpec`, `Snapshot.from_arrays`, `agent.snapshot_from`, `reset(snapshot[, start])`, `step` (alias `tick`), `InvalidSnapshot`, `API_VERSION` 1.0 in the manifest. `sim2real.make(map, policy="smax" | "stop" | actions | Policy)` for agents without a checkpoint, the `Policy` protocol, and a manifest that names the policy and the game options. `flax.struct` replaced by `game/pytree.py`, so the runtime needs numpy, scipy, JAX and PyTorch only. `combat-runtime` extra and package data in `pyproject.toml`; `combat-deploy` environment (`train`/`runtime` features, the `combat` environment unchanged). `examples/own_loop.py`, `examples/replay_in_crazyflow.py`, `docs/Sim2Real_Quickstart.md`. Tests: `test_combat_runtime.py`, `test_combat_deploy.py`. | Passed: `combat-deploy` holds no crazyflow, jaxmarl, mujoco, CUDA or flax, imports the package and runs the own-loop example to the end of an episode. The quick-start loop reproduces `CombatEnv` bit for bit. Bad snapshots are refused, naming the drone, with the agent unchanged. A built wheel carries the 37 map files. All 10 golden configurations reproduce. |
| L | **Lab characterization** (lab track, before 4, see 6.1) | Weights, thrust curves, sysid flights, mocap noise and coverage, radio latency of the real drones, written into `lab_drones.toml`. | Every simulation parameter the lab checkpoints train with (2.4) is a measured value with its spread, not a guess. 2.4.2 decided. |
| 4 | **Train hardware checkpoints** (training track, after 2, 3 and L; presets ready: `train --algo mappo --preset lab [--preset strong_1vs1]`, fill the `measure` entries of `config/presets/lab.yaml` first) | MAPPO and GPAE per lab map (1 vs 1, 2 vs 1, 2 vs 2) with `cf2x_L250`, `led_ring`, `ticks_per_step = 6`, the randomization, and the perturbations the study selected, against `heuristic` enemies. | Win rate in the perturbed Crazyflow backend within an agreed margin of the synchronous one. |
| 5 | **Recording, replay and viewer** | Versioned raw log (`.npz` per run + manifest), `ReplayBackend`, Rerun logging with the spec's entity tree, `--viewer live\|off --record`. | Replaying a log reproduces its outputs exactly. Killing the viewer does not change a run. |
| 6 | **Live mocap, shadow mode** | NatNet receiver (parser or `motioncapture`), calibration from CrazySim's 3-point method in a file, frame timestamps, `MocapShadowBackend`. Drones carried by hand, the game and the actor run, nothing is sent. | Axis and yaw sign checked with known translations and rotations. Lost body detected within the configured age. Frame rate and latency measured. |
| 7 | **Runtime, mock hardware, cflib bench (propellers off)** | `runtime.py` (monotonic deadlines, skipped slots), `MockBackend` with fault injection, `safety.py` latches. Then `CflibBackend`: param setup as `deploy/crazyflie.py`, extpose forwarding, one EKF log block with `vel` + `quat` + battery, full-state setpoints with the yaw rate converted once, high-level land, emergency stop, LED parameters. | Mock fault tests: slow policy, stale pose, stale telemetry, duplicate or out-of-order frames, queue overflow, viewer crash, abort, expired setpoints never re-sent. Bench: radio budget per Crazyradio (setpoints 30 Hz, extpose, log), the drone-to-radio assignment for 2 and 4 drones, the firmware's setpoint timeout on this firmware, send-to-echo latency (feeds the study), E-stop with the host process killed. |
| F | **Combat LED firmware** — *sources written 2026-11-29* | `combat/firmware/`: modified `ledring12.c` (effect 19, `combatEffect`), new `combat.c` (`combat` parameter group), `Kbuild`, `combat_led.diff` and a README (GPL-3.0, as the firmware). For the lab's firmware, the CrazySim fork at `6a4d2d00` (`combat_led.diff`); the same change against upstream `d794c5ca` (`combat_led_upstream_d794c5ca.diff`, applies to releases 2025.12, 2026.04, 2026.08). | Done here: host syntax check of `combat.c`, host test of `combatEffect` (LED counts, 1 o'clock first, both orientations, 150 ms flash). Left: build on `6a4d2d00`, flash one drone, bench test: team colours, `n_on` for hp = 1, 2/3, 1/2, 1/12, 0, the arc's direction, `ledHeading` against body +x, a flash per `attackCount` change. |
| 8a | **Lifecycle in simulation** — *done 2026-11-29* | `sim2real/lifecycle.py`: `Mission`, `Phase` (GROUNDED, TAKEOFF, HOLD, ACTIVE, RETIRING, LANDING, LANDED, FAULT_LANDING, CRASHED), `LifecycleConfig`, exit zones along the walls chosen away from the drones in the air, retiring drones on their own ORCA3D, `agent.step(snapshot, avoid=airborne)` so the game keeps clear of them. `backends/mock.py` (ideal drones, `stale`/`stuck`/`push`), `CrazyflowBackend.reset(on_pads=True)` and `fly(setpoint, park=None)`. `examples/mission_in_crazyflow.py`. Tests: `test_combat_lifecycle.py`. | Passed: every transition and fault path in tests (nominal, invalid measurement, geofence, crash with and without abort, retire timeout, takeoff timeout, operator abort); six Crazyflow missions of the lab drones under C end with every drone on the floor, closest approach in the air 0.36–0.48 m (radii sum 0.3 m). Floor crashes of the L250 in the fight are gone with `accel_limit` (2.4.2). |
| 8b | **Lifecycle on the bench** (after 5, 6, 7) | 8a's `Mission` on the cflib backend, driven by the mocap of hand-held drones, propellers off: arming, motor cut-off on LANDED/CRASHED, the firmware landing for FAULT_LANDING. | Every transition and fault path observed in the log: pose loss, telemetry loss, radio loss, geofence, low battery, abort. Hand-over refuses a drone outside its tolerance. |
| 9 | **Supervised non-combat flight, one drone** | Propellers on, low speed, empty arena. (a) takeoff, hover, land. (b) scripted moves and turns through `CombatAgent` (`stop` policy, no enemies). (c) mocap loss at low height. | Tracking error vs. the Crazyflow backend on the same action sequence (`utils/errors.py`). Measured latency and skew match the values used in the study. No unhandled fault. |
| 10 | **1 vs 1, physical ally against a simulated enemy** (staging) | `HybridBackend` on `lab_1vs1`: the enemy is a Crazyflow drone under the heuristic, the physical drone flies the 1 vs 1 checkpoint. | Episodes end with no safety event. Win/loss and crash rates are consistent with the perturbed sim run. |
| 11 | **1 vs 1 physical, no lasers, then with lasers** | Two physical drones. First the ally on `stop`/move scripts and the enemy attack-moving on the heuristic with a new opt-in "no fire" game option, ORCA only. Then a virtual kill and a retire while the other keeps flying. Then the trained ally with lasers on and LED rings. | Separation never below the ORCA radius, the retiring drone stays in `avoid` until landed. Separate review before lasers go on. |
| 12 | **2 vs 1, then 2 vs 2** | Three, then four physical drones, the same sequence as 11 per scenario (no fire first). | Radio budget held with all drones, separation and retire as in 11, outcome rates consistent with the perturbed sim. |
| 13 | **Obstacles** | Poles or boxes at nominal poses in the scenario and the lab map, adjusted between runs. Tracking deferred. | Repeat 10–12 with obstacles. A policy trained on that layout, or on randomized layouts. |

## 5. The importable package (milestone P)

### 5.1 What another researcher should write

```python
from crazyflow_experiments.combat import sim2real

agent = sim2real.load("saves/combat/<run>", seed=0)  # game + actor of the run, contract checked
agent.spec        # units in order, factions, map, rates, frames and units of every array
snapshot = sim2real.Snapshot.from_arrays(pos, vel, quat)  # (n, 3) m, (n, 3) m/s, (n, 4) xyzw
agent.reset(snapshot)                                       # start poses from the first snapshot
while True:
    result = agent.step(snapshot)        # once per tick, 30 Hz; the actor acts every 6th tick
    fly(result.setpoint)                 # (n, 16) full-state setpoints, SI, world frame
    if result.done:                      # result.outcome: won, lost or draw
        break
    snapshot = sim2real.Snapshot.from_arrays(*measure())
```

Two lower levels stay available: `sim2real.load_actor(run)` for those who build the observation
themselves (actions from `obs`, `avail` and the recurrent state, PyTorch only, as
`torch_actor.py` today), and `sim2real.CrazyflowBackend.from_run(run, **physics)` to try the loop
above in simulation before any drone, with the randomization and delays of 2.4.

### 5.2 What exists and what is missing

| Needed | State after milestone 3 | Work in P |
|---|---|---|
| Game without a simulator | `game/core.py`, imports jax, flax, scipy, numpy only | — |
| Agent on measured drones | `CombatAgent`, bit-identical to `CombatEnv` | Rename `tick` → `step`, keep `tick` as an alias |
| One call to get going | Caller assembles `game_for`, `TorchActorPolicy`, `CombatAgent`, a key | `sim2real.load(run, hardware=False, seed=0, **game_overrides)` |
| Start poses | `StartPoses` comes from the backend only | `reset(snapshot)` derives them: positions and `[roll, pitch]` from the snapshot, attack points from the map |
| Input from plain arrays | `Snapshot` needs `seq`, `t`, `valid` | `Snapshot.from_arrays(pos, vel, quat, valid=None, t=None)`, sequence numbered by the agent |
| Input validation | None: `valid` is ignored, shapes unchecked | Shapes, dtypes, finite values, unit quaternions (renormalized within 1e-3, refused beyond), monotonic `seq`. Any invalid drone: refuse the step with a `ValueError` naming the drone, never act on it (the runtime of milestone 7 turns that into a safety stop) |
| Unit order and IDs | Implicit, allies first | `agent.spec.units`: index, faction, unit type, start pose. An optional `ids=` mapping of the caller's drone names to units |
| Documentation of every array | Scattered docstrings | `agent.spec` and a quick-start page: frames, units, quaternion order, setpoint layout, rates |
| Install | Only the `combat` pixi workspace: CUDA JAX, JaxMARL, MuJoCo, wandb | Optional extra `combat-runtime` (numpy, scipy, jax CPU, flax, torch CPU) in the root `pyproject.toml`, and a `combat-deploy` environment in `combat/pixi.toml`, `JAX_PLATFORMS=cpu` |
| Package data | `maps/*.json`, `maps/tracks/*`, `maps/units/*` read from the source tree | Declared as package data, so a wheel carries them |
| Import boundary | Tested for `game/core.py` | Test that `sim2real` imports in `combat-deploy` without crazyflow, jaxmarl, mujoco; Crazyflow only for `CrazyflowBackend` |
| Versioning | `actor.th` FORMAT/VERSION; no API version | `sim2real.__version__`, `contract.API_VERSION` in the manifest; the golden fixture guards the rules |
| Examples | Tests only | `examples/replay_in_crazyflow.py` (load, backend, run an episode) and `examples/own_loop.py` (plain arrays in, setpoints out) |

Nothing in P depends on hardware, and nothing in milestones 5–13 is needed for it. P is the
milestone to do next for the import use case. Milestone 5 (recording and replay) is the natural
follow-up, since it lets other researchers hand back logs of their runs.

### 5.3 Boundaries to keep

- The package returns setpoints in SI units and the world frame. Conversions to a radio protocol
  (cflib's mm, deg/s, compressed quaternions) belong to a backend, never to the agent.
- The agent keeps no time. A caller calls `step` once per 1/30 s, and the agent treats every call as
  one tick, as rule 1 of 3.6 says.
- A checkpoint that does not fit the game raises in `load`, with all mismatches listed.

## 6. Lab validations for the experiments

Grouped by what each validation needs, in the order they can run. Every measurement is written to
one file, `combat/config/lab_drones.toml` (per drone: ID, weight, thrust curve, radio, rigid body),
and the column *feeds* says which simulation option or safety threshold it sets.

### 6.1 Characterize the drones (milestone L, before training the lab checkpoints)

| # | Validation | How | Pass / output | Feeds |
|---|---|---|---|---|
| L1 | Weight of every drone with ring and battery | Scale, 0.1 g | Mean and spread | `controller_mass`, `dr_mass`, firmware mass parameter |
| L2 | Thrust curve per drone with ring | Thrust stand, `sysid/extract_thrust_from_video.py`, full and half-charged battery | `thrust_max` per motor, curve, battery sag | Model `rpm2thrust`, `dr_thrust`; decides 2.4.2 |
| L3 | Hover, step and climb responses | `sysid/collect_data.py` flights, then `fit_simplified_model.py` | Rotor time constant, vertical response vs. `lab_check.py` | `dr_rotor`, model check of `cf2x_L250` |
| L4 | Battery endurance at hover and in combat-like flight | Timed flights, `pm.vbat` log | Usable minutes, voltage at which thrust falls short | Episode length, battery safety threshold |
| L5 | Firmware Mellinger mass parameter | Set and read it back with cflib, hover with and without | Name verified on the pinned firmware, hover drift with it | Option A on hardware |

### 6.2 Bench, propellers off (milestones F, 6, 7, 8)

| # | Validation | How | Pass / output | Feeds |
|---|---|---|---|---|
| B1 | LED firmware | Flash, set `combat.*` | 2.6 behaviour, 1 o'clock dark first, headlight per shot | LED output |
| B2 | Mocap calibration and frames | 3-point calibration, move a drone along +x, +y, +z, turn it +yaw | Signs and units right, yaw sign right | Calibration file |
| B3 | Mocap coverage of the 5 × 4 × 3 m box | Carry a drone along the faces and into the corners | No dropout inside the box | Geofence (3.1) |
| B4 | Mocap noise and latency | Static drone 60 s, frame timestamps | Position std, frame rate, latency | `obs_noise` (position), pose-age limit |
| B5 | Onboard estimate against mocap | Hand-held motion with extpose streaming | EKF velocity and attitude noise and lag | `obs_noise` (velocity, attitude), `telemetry_delay` |
| B6 | Radio budget | 1, 2 and 4 drones per radio at 30 Hz setpoints, extpose, one log block | Packet loss, achieved rates, drone-to-radio assignment | Radio layout |
| B7 | Command latency | Send a setpoint, watch its echo in the log | Latency distribution | `cmd_delay` (the one that matters, 3.6.1) |
| B8 | Firmware watchdog | Stop sending | Time to level-out and to motor stop on this firmware | Command-age limit |
| B9 | Emergency stop | Kill the host process mid-stream | Motors stop | Safety sign-off |
| B10 | Lifecycle and faults | Hand-held drones through every transition, injected losses | Every fault path in the log | Safety sign-off |

### 6.3 Supervised flight (milestones 9–13)

| # | Validation | How | Pass / output | Feeds |
|---|---|---|---|---|
| F1 | Takeoff to the map start pose, hand-over | One drone, start pad | Within `INIT_NOISE`, residual speed | `init_vel_noise` |
| F2 | Hover hold with option C | `stop` policy for 60 s, with and without the reference anchor | Drift ≈ 0 with C, about −0.15 m/s without (2.4.1) | Confirms C |
| F3 | Scripted moves and turns | The same action script on the drone and through `CrazyflowBackend` | Tracking error (`utils/errors.py`) vs. simulation | Model and randomization check |
| F4 | Thrust headroom in combat moves | Script of the most demanding moves (climb + attack turns) at the lab unit speed | No motor at its limit for long, no flip | Lab unit speed (2.4.2) |
| F5 | Mocap loss | Occlude at low height | Safety stop as designed | Safety sign-off |
| F6 | 1 vs 1 against a simulated enemy | `HybridBackend` | Outcomes consistent with the perturbed simulation | Go for physical enemies |
| F7 | 1 vs 1, 2 vs 1, 2 vs 2 physical, lasers off, then on | Milestones 11, 12 | Separation above the ORCA radius, retire to landing zones, outcomes vs. simulation | Experiments |
| F8 | Obstacles | Milestone 13 | As F7 with obstacles | Experiments |

Each flight records the manifest, the snapshots, the agent's decisions and setpoints, and the
lifecycle events (milestone 5), so a run can be replayed through the same agent and compared with
the Crazyflow backend on the same inputs.

## 7. Open questions

None at the moment. Settled on 2026-11-28: the headlight only flashes on every attack (2.6, 3),
and the firmware tag follows the cflib version `combat-deploy` uses (2.6). The measurements the
milestones call for (latency, skew, radio budget, setpoint timeout, climb saturation, clearance)
will raise the next questions.
