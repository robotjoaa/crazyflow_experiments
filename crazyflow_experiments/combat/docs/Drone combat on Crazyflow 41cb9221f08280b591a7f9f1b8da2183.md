# Drone combat on Crazyflow

A multi-agent drone combat environment for JaxMARL, ported from the pybullet `SimpleCAAviary` of
maddpg_drone (`dr` branch, b3b26ab) to the Crazyflow simulator. 

Two teams of quadrotors fight with virtual lasers. The allies are the learning agents, and the enemies follow scripted policies.

MAPPO (JaxMARL 0.2.0) and GPAE train on it, and the trained actors export to PyTorch.

Everything lives in `crazyflow_experiments/combat/` and runs in its own pixi workspace:

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat <command>
```

## Contents

1. [Module map](about:blank#module-map)
2. [One environment step](about:blank#one-environment-step)
3. [Drones and physics](about:blank#drones-and-physics)
4. [Game rules](about:blank#game-rules)
5. [Observations, actions, reward](about:blank#observations-actions-reward)
6. [Enemy policies](about:blank#enemy-policies)
7. [Maps and unit types](about:blank#maps-and-unit-types)
8. [Start positions](about:blank#start-positions)
9. [Environment options](about:blank#environment-options)
10. [Training, replay and export](about:blank#training-replay-and-export)
11. [Measured behaviour](about:blank#measured-behaviour)
12. [Deviations from the pybullet original](about:blank#deviations-from-the-pybullet-original)
13. [Notes for sim2real](about:blank#notes-for-sim2real)
14. [Tests](about:blank#tests)

## Module map

| Module | Role |
| --- | --- |
| `env.py` | `CombatEnv`, the JaxMARL `MultiAgentEnv`, its `CombatState`, and `CombatLogWrapper` |
| `drone.py` | The cf2_cs quadrotor on Crazyflow, Mellinger state control, parking of dead drones |
| `orca.py`  | JAX port of smaclike’s ORCA3D collision avoidance, with optional wall planes |
| `geometry.py`  | Attitude, targeting cone, laser ray test, contacts, action masks, `can_move`  |
| `neighbors.py`  | Dense replacement of smaclike’s kd-tree neighbour queries |
| `heuristic.py`  | The SMAX heuristic policy in 3D, for enemies and as a scripted ally baseline |
| `spawn.py`  | Random start layouts (uniform, reflect, surround) and their validity checks |
| `maps.py`, `maps/`  | Map, obstacle preset, race track and unit type loading |
| `mujoco_scene.py`  | The MuJoCo scene of a map, for rendering, and an alternative MJX collision route |
| `render.py` | Videos of scripted or trained episodes |
| `train.py`, `config/`, `baselines/` | Training entry point, configs, vendored MAPPO and GPAE |
| `policy.py` | A trained actor acting in `CombatEnv`, and `run_env`, the env a run trained in |
| `torch_actor.py`, `weights.py` | PyTorch actor format `actor.th` and its exact flax conversion |
| `*_reference.py` | Scripts that recorded the pybullet and smaclike reference data of the parity tests |

## One environment step

`CombatEnv` describes one episode in one Crazyflow world (`n_worlds=1`). Trainers batch it with`jax.vmap`. `step_env` is jitted, and JaxMARL’s `step` wraps it with automatic reset.

A step is one decision of allies and enemies. `ticks_per_step` game ticks of 1/30 s carry it out,
as SMAX’s `world_steps_per_env_step` does. The default of 1 tick is the original 30 Hz game.

1. **Decision, once per step.**
    - Ally actions become commands.
    - SMAX enemies choose actions from their own observations.
    - Scripted enemies keep or pick their targets.
2. **Every tick, with the decision’s commands:**
Ticks after the first rescan for ORCA’s collision flags and drop targets that died earlier in
the step. Once a faction is wiped out, the remaining ticks leave the state unchanged.
    1. Each unit computes a preferred velocity and turn rate from its command. ORCA3D makes the velocities collision free.
    2. Lasers fire in a random order, on the poses at the start of the tick.
    3. Mellinger tracks the ORCA velocity for one tick, as a full state setpoint. The physics runs
    50 substeps at 1500 Hz.
    4. Drones touching another drone, a box, a gate or the ground die.
3. **Once after the last tick:** observations, action masks, the reward (summed over the ticks)
and termination.

Dead drones are parked 1 km below the arena (`drone.PARK_Z`), where they hover until the episode
ends. They leave the world for lasers, contacts and sensing, as lsy_drone_racing does with its
disabled drones.

`step_ticks` returns the same step as `step_env` plus the state after every tick, which the
renderer uses to draw 30 fps videos at any decision rate.

Randomness comes only from the keys of `reset` and `step`. Each draw uses its own stream,
`fold_in(key, k)` with `k` from `RESET_STREAMS` or `STEP_STREAMS`, so adding a draw leaves the
existing ones unchanged.

## Drones and physics

`drone.py` builds Crazyflow (pinned at `d28ec70`) sims of the cf2_cs quadrotor of
gym_pybullet_drones:

- **Model:** starts from Crazyflow’s `cf2x_P250`, with cf2_cs’s body and motors.
    - Mass 0.035 kg, with the inertia pybullet assembles from the URDF links.
    - Thrust and yaw torque coefficients `kf`, `km` of the URDF.
    - The motor range maps DSLPIDControl’s PWM range [20000, 65535] to RPM.
- **Kept from Crazyflow:** the rotor dynamics, drag and integrator of `cf2x_P250`, and the
firmware Mellinger gains.
- **Control:** the policy and ORCA run at 30 Hz. Each decision becomes a state setpoint:
Mellinger tracks it at 100 Hz (position) and 500 Hz (attitude), on physics at 1500 Hz, as on a
Crazyflie in CrazySim.
    - position `pos + vel / 30`,
    - velocity `vel`,
    - yaw `yaw + yaw_rate / 60`.
- **Floor clip:** a replacement of Crazyflow’s `clip_floor_pos` leaves the parked drones alone.
It’s spliced in with `replace_fn` on the step pipeline.

`reset` places the drones hovering at their start poses, as `_preResetAction` of pybullet combat environment does, rather than taking off from the ground. Starts at or below 1 m are lifted by 1 m.

## Game rules

| Rule | Implementation |
| --- | --- |
| **Collision avoidance** | Every live unit, ally and enemy, flies through ORCA3D (`orca.py`), a faithful port of smaclike’s sampled ORCA. It builds one plane per neighbour, samples candidates on two speed shells, and picks the admissible candidate closest to the preferred velocity. |
| **ORCA fallback** | When no candidate is admissible, `rvo` (original) trades time to collision against the distance to the preferred velocity. `least_violation` picks the candidate with the smallest plane violation, which backs overlapping units out. Track maps use `least_violation`. |
| **Walls** | Presets give ORCA the arena walls as spheres, as the original does. Tracks give them as six half-space planes, which is faster and doesn’t push drones off sphere bumps. |
| **Attack** | An attack command flies a unit toward its target, turns it to face the target, and fires once the target is inside its attack range and a cone of ±60° azimuth and elevation. |
| **Laser** | An analytic segment test against pybullet’s shapes: 32-sided prism hulls of the drones, boxes, the ground box. The laser hits the first body. Obstacles block lasers, gate openings don’t. |
| **Cooldown** | A unit fires when its cooldown restarts after the decrement (smaclite semantics). |
| **Contacts** | Hull against hull, box and ground, with pybullet’s margins. A live drone touching anything dies. |
| **Sight** | Units see others within `SIGHT_RANGE = 2` m, centre to centre, through the neighbour query. ORCA’s collision flags hide units, as in the original. |
| **End** | All enemies dead (win), all allies dead (loss), or `episode_limit` decisions (draw). |

## Observations, actions, reward

|  | Content |
| --- | --- |
| **Ally observation** | 8 masks of the six moves and two turns. Then, for each enemy, 7 features: attackable, distance, dx, dy, dz, dyaw, health. Then the same 7 features for each other ally, and the unit’s own health. Scaled by the 2 m sight, zero for units out of sight. |
| **World state** (critic) | Per ally: health, cooldown, position offset from the arena centre scaled by the half extents, dyaw. Per enemy: the same without cooldown. One-hot last actions of the allies. |
| **Actions** | 0 noop, 1 stop, 2–7 move along ±y, ±x, ±z of the unit’s heading frame, 8–9 turn left and right, 10+ attack enemy k. |
| **Masks** | Moves that `can_move` would carry into an obstacle or wall are masked, and turns are masked while the drone tilts too far. An attack is available while the enemy is visible and its squared distance is within the attack range. Dead allies may only noop. |
| **Reward** | Shared by all allies: damage dealt plus 10 per kill plus 200 for the win. Damage and kills the enemies deal count at −0.5×, and an ally crash costs 10 × 0.5. The sum is normalised by its maximum and scaled by 20. |

The observation and action layouts follow SMAC/SMAX, so the SMAX heuristic and the JaxMARL
baselines apply as they are. `get_enemy_obs` gives the enemies the same observation with the
factions swapped.

## Enemy policies

`enemy_policy_mode` selects the enemies:

- **`heuristic` (default):** smaclike’s scripted attack-move.
    - Enemies fly to their attack points.
    - They pick targets within an 8 m scan (four times the sight range, inherited from smaclike)
    and keep a target while it lives and stays in range or attacks back.
- **`smax`:** the SMAX heuristic of JaxMARL in 3D (`heuristic.py`), deciding from the enemy
observations.
    - It attacks the last attacked foe while it stays shootable, else the closest (or a random,
    `smax_attack_mode="random"`) shootable foe.
    - Otherwise it moves toward a random visible foe, or toward its default target: its start
    position mirrored through the arena centre.
    - `smax_scan_range` lets it follow foes beyond sight (see [Measured behaviour](about:blank#measured-behaviour)).
    - `smax_shoot=False` disables its attacks.
- **`weakest`:** smac-hard’s `attack_weakest` script.
    - Every enemy keeps its target while that ally lives, else attacks the live ally with the lowest
    health share (the first one on a tie), with global knowledge of positions.
    - The script’s 10 idle iterations at the start are left out.
- **`passive`:** enemies hover where they start and never attack.

All enemies decide only at the decision rate, the same as the allies, also with
`ticks_per_step > 1`.

## Maps and unit types

A map (`maps/<name>.json`) lists its unit groups, attack points, and either an obstacle preset or
a race track:

- **Preset maps** (`test_*`, `3_vs_3`, …) are unmodified copies of smaclike’s maps and obstacle
presets, the maps the EPyMARL runs trained on. Their boxes are cut into 0.4 m cubes that ORCA
sees as spheres.
- **Track maps** (`level2_*`) use lsy_drone_racing’s `level2` track (`maps/tracks/`, unmodified
copies from commit 295e8dc, MIT licence), scaled uniformly by `track_scale = 2`.
    - The arena is the track’s safety box, 10 × 6 × 4 m along x, y, z.
    - Each gate is four collision bars and a stand. The scaled 0.8 m opening is flyable, and
    lasers pass through it.
    - The poles are boxes.
    - ORCA sees the boxes through covering spheres of about 0.2 m cells and the walls as planes.
    - The map sets `"orca_fallback": "least_violation"`.

`map_size` is the arena extent along x, y, z for both kinds. One quirk is kept for presets: the
original’s `can_move` compares x with `map_size[1]`.

Unit types (`maps/units/`), all with damage 12, cooldown 0.61 s, speed 0.8 m/s, turn rate 1 rad/s
and size 0.3 m:

| Type | Hit points | Attack range |
| --- | --- | --- |
| `DRONE` | 45 | 1.0 m |
| `MEDIUM_DRONE` | 45 | 0.8 m |
| `WEAKER_DRONE` (addition, not in smaclike) | 30 | 0.8 m |
| `WEAK_DRONE` | 24 | 0.8 m |

`STRONG_DRONE` (70 hp, damage 24, cooldown 1.21 s, speed 0.6 m/s, range 0.8 m) is also
available.

The level2 maps all have two `DRONE` allies starting at (−4, ±0.8, 2):

| Map | Enemies |
| --- | --- |
| `level2_2vs2` | 2 `DRONE` |
| `level2_2vs2_medium` | 2 `MEDIUM_DRONE` |
| `level2_2vs3_equal` | 3 `DRONE` |
| `level2_2vs3_medium` | 3 `MEDIUM_DRONE` |
| `level2_2vs3` | 3 `WEAKER_DRONE` |

## Start positions

`spawn_mode` (`spawn.py`) picks the start layout of each reset:

| Mode | From | Layout |
| --- | --- | --- |
| `map` (default) | SimpleCAAviary | The map’s start poses, plus the original’s small random offsets |
| `uniform` | lsy_drone_racing | The map’s poses plus uniform offsets up to `spawn_noise` (±0.5, ±0.5, ±0.3 m, ±π) |
| `reflect` | SMACv2 | Allies anywhere in the −x half, enemies at their mirror images, facing each other. Enemies attack-move to the mirrored ally positions. |
| `surround` | SMACv2 | One faction near the centre, the other in four groups toward the corners, all facing the centre. Spacing scaled to the drones (±0.8 m). |
| `surround_and_reflect` | SMACv2 default | Either of the two, at random |

Each reset draws `spawn_tries` (64) candidate layouts in one batch and keeps the first valid one:
inside the walls by ORCA’s margin, clear of obstacles and of each other by ORCA’s radii, and
touching no box. If none is valid, the episode starts from the map’s poses. On level2, 92–100% of
resets find a valid layout in every mode.

## Environment options

All `CombatEnv` keyword arguments, settable in training as `ENV_KWARGS.<name>=<value>`:

| Option | Default | Meaning |
| --- | --- | --- |
| `map_name` | `test_2vs3` | A map of `maps/` (training sets it through `MAP_NAME`) |
| `episode_limit` | 600 | Decisions per episode |
| `ticks_per_step` | 1 | Game ticks of 1/30 s per decision (6 = 5 Hz decisions) |
| `freq`, `state_freq`, `attitude_freq` | 1500, 100, 500 | Physics and Mellinger rates in Hz |
| `orca_tie_to_velocity` | True | Break ORCA ties toward the current velocity (False sinks the drones, as the original) |
| `orca_fallback`  | the map’s | `rvo` or `least_violation` |
| `enemy_policy_mode` | `heuristic` | `heuristic`, `smax`, `weakest` or `passive` |
| `smax_attack_mode`, `smax_shoot` | `closest`, True | SMAX target choice, and whether SMAX units attack |
| `smax_scan_range` | None | Range within which SMAX units follow foes, None for sight only |
| `spawn_mode`, `spawn_noise`, `spawn_height`, `spawn_tries` | `map`, …, None, 64 | Start layouts, see above |
| `init_vel_noise`  | 0 | Uniform initial velocity noise in m/s, for a hand-over after takeoff |

Every option defaults to the original’s behaviour, except the ORCA tie fix and the track maps’
fallback. With `ticks_per_step=1`, one step matches the env from before the tick option was
added, bit for bit, from identical states.

## Training, replay and export

```bash
# Training, any config entry overridable as KEY=VALUE
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml train --algo mappo \
  MAP_NAME=level2_2vs2 TOTAL_TIMESTEPS=2e7 \
  ENV_KWARGS.enemy_policy_mode=smax ENV_KWARGS.smax_scan_range=4 \
  ENV_KWARGS.spawn_mode=surround_and_reflect

# Replay in the run's own env (map and ENV_KWARGS from the checkpoint); flags override single options
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python \
  crazyflow_experiments/combat/render.py --checkpoint saves/combat/<run> --episodes 5
```

**Training:**

- **Scripts:** `train.py` runs the unchanged `make_train` of the vendored scripts:
Their configs are `config/mappo_rnn.yaml` and `config/gpae_rnn.yaml`, 128 envs × 128 steps.
The vendored code only changes the environment and adds two logged statistics.
    - `baselines/mappo_rnn.py`, JaxMARL v0.2.0’s MAPPO for SMAX,
    - `baselines/gpae_rnn.py`, GPAE.
- **Logging:** wandb in `results/wandb`, with `returns`, `win_rate`, `episode_length` and
`allies_alive` per update.
    - They average the episodes that end in the update’s rollout.
    - The first update logs 0. Later updates without a finished episode log `nan`, a gap in the
    plots.
- **GPU memory:** the combat workspace sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.15` (overridable),
so several runs share one GPU. A default run peaks below 0.6 GiB.

**Replay and export:**

- **Run directory:** `saves/combat/<algo>_<map>_seed<seed>_<date>/` holds `actor.th`,
`critic.msgpack` and `config.yaml`.
- **`actor.th`:** the actor in PyTorch (`torch_actor.py`), with the architecture and config.
`weights.py` converts it exactly to the flax parameters that `policy.py` and `render.py` use.
- **`torch_actor.py`** depends only on PyTorch, for ones without JAX such as CrazySim:
    
    ```python
    actor = load_actor("saves/combat/<run>/actor.th")
    hidden = actor.initial_hidden()
    logits, hidden = actor(obs, hidden, avail)  # obs (allies, obs_size), avail (allies, n_actions)
    actions = logits.argmax(-1)
    ```
    
- **Videos:** `render.py` writes them to `results/combat/` at 30 fps, one frame per tick. Its
flags are `-policy stop|random|greedy|smax`, `-enemies`, `-spawn-mode`, `-ticks-per-step`,
`-orca-fallback`, `-checkpoint` and `-sample`.

## Measured behaviour

These figures come from scripted policies, not trained ones. 512 episodes per setting, standard
error about ±2.2% of a win rate.

- **Speed:** about 65k env steps/s on level2 with wall planes (44k with wall spheres), and 77–79k
on `test_2vs3`. Training ran at about 45k steps/s (MAPPO) and 100k steps/s (GPAE) after
compilation on level2, at 1 tick per step.
- **The fallback matters on track maps.** With `rvo`, enemies crashed 0.2 times per episode on
level2 with wall spheres and 0.9 with wall planes. With `least_violation` they crashed about
zero times with either.
- **The decision rate shapes the task.** At 30 Hz decisions, a 600-step episode is 20 s, and
`GAMMA = 0.99` looks about 3.3 s ahead. That is less than the time two teams need to close the
distance on level2. With `ticks_per_step = 6`, an episode of 100 decisions lasts 20 s and as
many decisions as SMAX’s (mean 72 on 2s3z).
- **SMAX against SMAX stalls without a scan.** Survivors fly to their mirrored default targets,
about 8 m apart, and with 2 m sight never meet again. On level2, 45% of 2 vs 2 episodes from the
map’s poses drew even at 40 s. `smax_scan_range = 4` (or 8) removes the draws, and wins and losses
settle near 50/50. The scan gives SMAX units, including scripted SMAX allies, information a
trained ally’s 2 m observation lacks.
- **Difficulty of the level2 maps.** Win / loss / draw of SMAX-heuristic allies with a 4 m scan,
`surround_and_reflect` starts, 30 Hz decisions, 600 steps:
    
    
    | Map | Against scripted `heuristic` enemies | Against SMAX enemies |
    | --- | --- | --- |
    | `level2_2vs2` | 40 / 55 / 5% | 47 / 47 / 7% |
    | `level2_2vs2_medium` | 84 / 15 / 1% | 82 / 13 / 6% |
    | `level2_2vs3_equal` | 9 / 88 / 3% | 15 / 78 / 7% |
    | `level2_2vs3_medium` | 54 / 41 / 5% | 51 / 35 / 14% |
    | `level2_2vs3` (`WEAKER_DRONE`) | 72 / 26 / 3% | 72 / 22 / 7% |
    
    The attack range dominates: 0.2 m less range turns the equal 2 vs 2 into 82–84% wins. The
    `weakest` script was no harder than the others (49% ally wins in the equal 2 vs 2 from the map’s
    poses, against 35–38%). From the map’s poses, 600 steps leave up to 22% draws in the 2 vs 2 and up to 35% in the 2 vs 3 medium, so random spawns or a longer limit decide more episodes.
    
- **Range asymmetry.** With `DRONE` allies against 0.8 m enemies, the allies hit first, at 0.99 m
against the enemies’ 0.76 m. A trained policy can learn to hold that band.

## Deviations from the pybullet original

- **Physics:** Crazyflow’s dynamics and Mellinger replace pybullet and DSLPIDControl. The drone
neither sinks in hover nor needs pybullet’s lagged thrust. The known open gap is Crazyflow’s rotor dynamics: a spin-up time constant of about 0.19 s makes the vertical response
about 4× slower than pybullet’s instant motors.
- **Dead drones** are parked out of the world instead of falling with their motors off.
- **ORCA:**
    - Ties break toward the current velocity, where the original sinks.
    - The kd-trees are dense queries.
    - Optional fallback and wall planes.
- **Cooldown:** a unit fires when its cooldown restarts, where the original skips one shot per
cooldown.
- **Episodes** also end at `episode_limit`, which the original left to a TimeLimit wrapper.
- **Additions:** random spawns, SMAX and `weakest` enemies, the scan range, multi-tick decisions,
track maps.

All of them are opt-in except the first five.

The parity tests (`tests/test_combat_geometry.py`, `test_combat_orca.py`, `test_combat_maps.py`)
check the port against reference data recorded from the originals: lasers agree with
`p.rayTest` on 99.7–99.9% of rays, contacts miss none of pybullet’s.

## Notes for sim2real

The Crazyflow `deploy/` package is a useful reference for radio connection, takeoff and
off-board state control, but it is not the deployment entry point for this project. CrazySim
already provides the hardware-facing path through Crazyswarm2:

`policy -> discrete action -> smaclike command -> preferred velocity/yaw -> C++ ORCA ->`
`crazyflie_server -> onboard controller`.

The same `combat_smac.launch.py` and scenario contract should therefore be used for simulation
and hardware. Hardware scenarios replace the UDP CrazySim URIs with radio URIs, select each
robot's `real_type`, enable motion capture, and retain the same map, action, observation and
combat parameters. Do not run Crazyflow's `deploy/crazyflie.py` and Crazyswarm2's
`crazyflie_server` against the same radio at the same time; exactly one process must own each
Crazyflie link.

### Control and policy boundary

- The policy outputs one of `10 + n_enemies` discrete actions. It does not command motors or
  attitude directly. The CrazySim command layer implements movement, target-facing attack
  turning, cooldown and action masking; the C++ application applies the final ORCA velocity
  before forwarding commands to the Crazyflie.
- A Crazyflow-exported recurrent `actor.th` can be used only after its observation layout,
  agent-ID/last-action inputs, action ordering and available-action mask are checked against the
  generated CrazySim contract. Hidden state is zeroed at combat start and retained per ally
  until the episode ends.
- Scripted action replay is the open-loop validation path. The final hardware path must be
  closed loop: construct observations from current motion-capture state, run the actor, mask
  invalid actions and execute the selected actions at the trained decision rate.
- Policy decisions and combat geometry run at 30 Hz unless the checkpoint says otherwise.
  Pose input must be newer than one control period. The onboard estimator/controller continues
  at firmware rate; the off-board loop must not try to reproduce the motor controller.

### Detailed runtime architecture

The deployment architecture should distinguish the complete **deployment world model** from the
smaller **actor observation** and the training-only **critic state**. These are not interchangeable:

```text
scenario YAML + map/unit files -----------------------+
tracked obstacle poses -------------------------------+----> deployment world model
mocap drone positions --------------------------------+                 |
mocap external pose -> onboard EKF pose/velocity ------+                 |
onboard IMU/EKF attitude, gyro and acceleration -------+                 |
HP, cooldown, visibility and previous actions ---------------------------+
                                                                           |
                                  +----------------------------------------+
                                  |  observation builder + action mask
                                  v
                            recurrent actor
                                  |
                           discrete actions
                                  v
                  smaclike command preparation
                                  |
                     preferred velocity/yaw
                                  v
                         C++ ORCA planner
                                  |
                 VelocityWorld on /cf_N/cmd_velocity_world
                                  v
                 crazyflie_server -> cflib -> CRTP -> firmware
```

The world model is the authoritative timestamped description of the physical game. The actor
receives only the subset and normalization used during training. ORCA receives metric positions,
velocities and geometry. Gyroscope and acceleration data belong in the world model for validation,
state estimation and safety monitoring even though the current combat actor and ORCA do not use
them directly.

#### Static world state

Static data is loaded once before takeoff and must not change silently during a run.

| Datum | Current source and processing | Canonical unit/frame | Current consumers | Direct actor input? |
| --- | --- | --- | --- | --- |
| Arena dimensions and centre | Scenario `map.size` and generated smaclike map | m, world frame | Boundary checks, critic-state normalization, RViz | No |
| Static obstacle geometry | `obstacle_preset` selects an environment YAML; C++ samples polygon edges into stationary ORCA neighbours | Position/size in m, orientation in rad, world frame | ORCA, movement checks, laser ray tests, RViz | No; affects masks and motion indirectly |
| Tracked obstacle nominal poses | Not integrated into the combat runtime yet | m and unit quaternion/rad, world frame | Required future preflight and live geometry update | No |
| Unit type | `unit_config/*.json` selected by each scenario robot | Enumerated type | Observation dimensions, action semantics and combat logic | No |
| HP, damage and energy limits | Unit JSON | HP/damage/energy are game scalars | Combat and normalization | Only normalized HP is observed |
| Speed and angular-speed limits | Unit JSON `speed`, `ang_speed` | m/s and rad/s | Command preparation and yaw-rate clipping | No |
| Attack/scan range and unit size | Unit JSON plus default scan range | m | Visibility, attack masks, hit geometry and ORCA radius | Indirectly through visibility/attack flags |
| Cooldown | Unit JSON | s | Attack cadence | Critic state only, not actor observation |
| Discrete action contract | `smac_discrete_v1.yaml` plus scenario overrides | Move offset in m; action IDs dimensionless | Actor output decoding and availability masks | Mask accompanies actor logits |
| ORCA configuration | Application trajectory parameters | Speed in m/s, radius/range in m, horizon in s, planning rate in Hz | C++ collision avoidance | No |
| Safe zones and approach points | Currently inferred from the nearest boundary; designated zones are still required | m, world frame | Dead/surviving drone exit queues | No |

Although obstacle poses and unit configuration are part of the deployment world model, adding
them directly to a trained actor would change its input shape and require retraining. With the
current policy contract they influence the actor only through relative unit features and action
availability.

#### Dynamic drone and combat state

All dynamic samples need a source timestamp, receive timestamp, validity flag and frame ID. A
single control tick should use a coherent snapshot rather than independently reading whichever
topic arrived most recently.

| Datum | Intended hardware source | Current implementation | Canonical unit/frame | Used now by |
| --- | --- | --- | --- | --- |
| Position | Raw mocap position, also sent to the onboard EKF as external pose | `motion_capture_tracking` publishes `/poses`; `crazyflie_server` forwards it to `extpos`. Combat then subscribes to `/cf_N/pose`, which contains the onboard `stateEstimate.{x,y,z}`, so it currently uses the mocap-informed EKF estimate rather than raw mocap directly | m, world frame | Relative observations, movement masks, attack geometry, ORCA, landing |
| Orientation | Onboard EKF/stabilizer attitude after external-pose fusion | `/cf_N/pose` is built from `stabilizer.roll/pitch/yaw`; degrees are converted to a quaternion, then the application converts it to roll/pitch/yaw | Quaternion unitless; internal angles rad; body attitude expressed in the world frame | Yaw-relative observations, attack cone, turn mask and yaw control |
| Linear velocity | Onboard EKF `kalman.statePX/PY/PZ`, with differentiated mocap as a possible monitor | `crazyflie_server` can publish these in `/cf_N/odom` in m/s. The application instead subscribes to `/cf_N/vel` (`Twist`), but the inspected Python and C++ servers do not publish that topic. Without another bridge, velocity remains its initialized zero value | m/s, world frame | Intended ORCA current velocity and traces; currently unreliable/zero without a bridge |
| Angular velocity | Board gyroscope | Available in the optional `/cf_N/odom` callback as `gyro.x/y/z`, but not subscribed by the combat node. Firmware and CrazySim expose these values in deg/s, and the callback currently copies them without converting them | Canonical form must be rad/s, body frame; convert with `rad/s = deg/s * pi / 180` before publishing ROS angular velocity | Safety/diagnostics only; turn availability currently uses roll/pitch, not gyro |
| Linear acceleration | Board accelerometer/IMU | Not included in default pose/odom blocks and not consumed by combat | m/s^2, body frame and optionally rotated world frame. Define whether gravity is included | Future safety, filtering and trace diagnostics; not actor/ORCA input |
| HP and alive/combat state | Authoritative off-board combat process | Updated from C++ laser-hit feedback and collision detection; normalized for observations and LED output | HP points and ratio `[0,1]` | Actor, critic, targeting, episode lifecycle |
| Cooldown | Off-board combat clock | Decremented once per 30 Hz game tick | s | Attack readiness and critic state |
| Visibility/neighbours | C++ range query after ORCA planning | `/agents` `PreObservation.visible_ally/enemy` cache with distance | Position/velocity in m and m/s; distance in m | Observation population, attack availability and heuristics |
| Last ally actions | Policy runner | Stored in PyBullet training; no online CrazySim policy runner yet | One-hot, dimensionless | Critic state; actor only if checkpoint has `obs_last_action=true` |
| RNN hidden state | Policy runtime | Created by the PyBullet evaluator; not yet owned by the CrazySim node | Dimensionless tensor, shape from checkpoint | Recurrent actor only |

The hardware adapter should therefore expose one canonical per-drone record such as:

```text
DroneState {
  stamp, valid, pose_age,
  position_world_m[3], velocity_world_mps[3],
  orientation_world_xyzw[4], angular_velocity_body_radps[3],
  linear_acceleration_body_mps2[3],
  hp, cooldown_s, combat_active, avoidance_active, flight_state
}
```

For the requested split, `position_world_m` should come from mocap, while orientation, velocity,
gyro and acceleration come from the onboard EKF/IMU. Because these sources have different delay
and rates, the adapter must transform them into the same world/body conventions and align or
interpolate them to the policy tick. The existing `/cf_N/pose` shortcut may remain as a fallback,
but it does not preserve that source distinction.

#### World state to actor observation

The current CrazySim node does **not** run a model online and does not yet implement an actor
observation builder. It executes heuristic or scripted actions. The required builder must exactly
reproduce `SimpleCAAviary.__get_agent_obs()` from the training stack.

For each live ally, the base CTDE observation is:

| Block | Features | Source and normalization |
| --- | --- | --- |
| Movement/turn flags | 6 move flags followed by CCW and CW turn flags | Binary values from `get_avail_actions`; map, minimum height, static obstacles, nearby units and roll/pitch constraints are evaluated before inference |
| Each enemy, 7 values | attackable, distance, `dx`, `dy`, `dz`, relative yaw, HP | Zero when not visible/dead; otherwise distance and XYZ offsets divided by the 2 m sight range, relative yaw divided by pi, HP divided by max HP |
| Each other ally, 7 values | visible, distance, `dx`, `dy`, `dz`, relative yaw, HP | Same normalization; `visible=1` for a populated slot |
| Own state | HP | `hp / max_hp` |

The base observation shape is
`8 + 7 * n_enemies + 7 * (n_allies - 1) + 1`. It contains no absolute map pose,
velocity, quaternion, gyro or acceleration. Examples are 16 values for 1-vs-1 and 37 values for
2-vs-3.

EPyMARL may append inputs after this base observation according to the checkpoint config:

- GPAE in this repository uses `obs_agent_id=false` and `obs_last_action=false`, so the actor
  receives only the base observation.
- MAPPO-RNN uses `obs_agent_id=true` and appends an `n_allies`-element one-hot agent ID. It uses
  `obs_last_action=false` in the current config.
- A checkpoint with `obs_last_action=true` additionally appends the previous action one-hot.
- Available actions are not concatenated to the actor tensor. They mask invalid logits before
  softmax/action selection.

The centralized critic's training state is different and is not required for deployment. It
contains six values per ally (`hp`, `cooldown`, normalized XYZ relative to map centre, relative
yaw), five per enemy (the same without cooldown), then the previous one-hot actions of every
ally. Its shape is `6 * n_allies + 5 * n_enemies + n_allies * n_actions`. Static obstacle poses,
velocity, orientation quaternion, gyro and acceleration are not in the current critic state.

#### Action, ORCA and crazyflie_server interface

The output side currently performs these transformations:

1. The actor or script selects a discrete action. Actions 2-7 create a target
   `current_position + move_amount * direction`; the default `move_amount` is 0.2 m in the world
   frame. A scenario may explicitly select yaw-relative body-frame movement. Actions 8-9 create
   a signed yaw-rate request. Action `10 + enemy_id` invokes target-following, facing and attack
   logic.
2. `MoveCommand.prepare_velocity()` converts target error to a preferred world velocity. It
   stops within 0.05 m and otherwise uses `min(max_velocity, 2 * distance)`, producing m/s.
   Attack movement uses the same function; turning produces rad/s.
3. Python publishes `crazyswarm_application/UserCommand` on `/user`. For an external
   `goto_velocity`, `goal` is in metres, `yaw` is degrees, and `yaw_rate` is rad/s. To preserve a
   preferred velocity, the current adapter sends `goal = current_position + preferred_velocity`,
   effectively using a one-second lookahead.
4. The C++ application receives that goal, computes `(goal - measured_position)` and caps its
   norm at `trajectory_parameters.max_velocity`. It then calls ORCA with the preferred velocity,
   each neighbour's measured position/velocity, the protected radius and sampled static
   obstacles. ORCA returns the collision-adjusted world velocity in m/s.
5. The C++ application publishes `crazyflie_interfaces/msg/VelocityWorld` on
   `/cf_N/cmd_velocity_world` at the planning rate:

   | Field | Meaning at ROS boundary | Unit |
   | --- | --- | --- |
   | `header.stamp` | Command generation time; the current server callback does not enforce it | ROS time |
   | `header.frame_id` | Currently unset; the velocity is implicitly in the application world frame | Should be `world` |
   | `vel.x/y/z` | ORCA-adjusted velocity setpoint | m/s |
   | `yaw_rate` | Signed yaw-rate setpoint | rad/s |

6. The hardware Python `crazyflie_server.py::_cmd_velocity_changed()` converts ROS yaw rate with
   `-degrees(msg.yaw_rate)` and calls cflib
   `send_velocity_world_setpoint(vx, vy, vz, yawrate)`. The cflib/CRTP API expects velocity in
   m/s and yaw rate in degrees/s. The leading minus sign is a backend convention conversion.
7. The CrazySim-specific Python server currently passes `msg.yaw_rate` directly to the same
   cflib method even though that method documents degrees/s. Combined with the scenario-level
   `yaw_rate_sign`, this makes yaw units/sign backend-dependent. Before hardware deployment,
   conversion must be owned by one backend adapter: keep rad/s with CCW-positive semantics
   everywhere above `crazyflie_server`, then convert exactly once to firmware degrees/s/sign.

`VelocityWorld` is a streaming low-level setpoint. Stop/no-op must continue publishing zero
velocity rather than stop the stream, and a stale-command watchdog should command hover/landing
instead of leaving the last nonzero setpoint active. The model, observation builder and ORCA
must never publish directly to cflib; `crazyflie_server` remains the transport boundary.

#### Implementation gaps before hardware inference

The architecture above deliberately distinguishes existing behavior from the required hardware
adapter. The remaining implementation work at this boundary is:

1. Add one timestamped world-state owner that joins raw mocap positions, onboard EKF/IMU data,
   combat state and the measured obstacle map into coherent 30 Hz snapshots.
2. Implement the exact actor observation and available-action builder described above, load the
   checkpoint contract, retain one recurrent hidden state per ally and reset it at episode start.
3. Replace or bridge the unresolved `/cf_N/vel` input. Either subscribe the combat stack to
   `/cf_N/odom` and convert its gyro fields to rad/s, or publish a canonical `Twist` from the
   state adapter. ORCA must not silently plan with zero measured velocity.
4. Feed measured obstacle poses into movement masks, laser geometry, ORCA and visualization from
   one versioned map snapshot.
5. Normalize yaw rate once at the backend boundary, set `header.frame_id`, and add command-age,
   pose-age and emergency-state checks before forwarding `VelocityWorld` to cflib.
6. Record the world-state snapshot, actor tensor, action mask, recurrent action, preferred
   velocity, ORCA output and transmitted setpoint on every policy tick. This is the minimum log
   needed to compare CrazySim and hardware without treating the policy-to-ORCA path as a black
   box.

### Motion capture and coordinate frames

`scripts/mocap.py` currently supplies `MocapWrapper` for one rigid body and
`MultiMocapWrapper` for a configured ID-to-name mapping. It parses the OptiTrack stream on UDP
1511 and applies a calibrated transform into the laboratory frame. Before deployment it should
be made a configured ROS-facing source rather than a second, parallel state system:

1. Put the server address/port, rigid-body IDs, names and the OptiTrack-to-world calibration in
   the scenario or a referenced mocap YAML. Remove the hard-coded drone, loop and calibration
   values from the deployment path.
2. Use one process to receive the OptiTrack stream. It should publish timestamped poses for all
   drones and tracked objects, while Crazyswarm2 forwards drone poses to the onboard estimator.
   Do not bind both `mocap.py` and `motion_capture_tracking` independently to UDP 1511.
3. Use one world frame for mocap, the scenario, ORCA, laser ray tests, RViz and safe zones.
   Validate axis direction, units, quaternion order and yaw sign with a measured translation and
   rotation before attaching propellers.
4. Record source timestamps and reject stale or invalid poses. A stale drone pose must stop new
   combat commands and trigger hover followed by controlled landing. It must never silently
   reuse an old pose for targeting or collision avoidance.
5. Estimate velocity from timestamped mocap samples with a bounded low-pass filter if the mocap
   system does not publish velocity. ORCA must use measured velocity, not only the last command.

### Tracked gates and obstacles

The physical track must be measured at startup. The approach should follow the deployment
checks in [`lsy_drone_racing/config/level2.toml`](https://github.com/learnsyslab/lsy_drone_racing/blob/main/config/level2.toml): real track objects are enabled, observed gate/obstacle poses are checked, and flight is refused when the layout is outside configured bounds.

- Extend the `MultiMocapWrapper` mapping to include every gate and obstacle rigid body, not only
  the drones. Store object type and dimensions separately from the measured pose: gates need
  position and orientation; the level-2 poles need position and their known radius/height.
- At preflight, require every configured physical object to have a fresh pose. Compare it with
  its nominal pose and allowed position/orientation tolerance, then build the C++ planning and
  laser geometry from that measured pose snapshot.
- Dynamic pose updates must update ORCA, movement masks, ray blocking and RViz together. A
  control tick must not combine a new drone pose with an old obstacle map.
- If any object is lost or moves outside its allowed tolerance during flight, freeze combat
  decisions and land. Falling back to nominal geometry while a real obstacle is present is not
  safe.
- The Crazyflow combat map scales level 2 by two, while the referenced real level-2 safety box
  is 5 x 3 x 2 m. Hardware must use an explicitly calibrated scale of one unless a physically
  enlarged track is built; never apply the simulation `track_scale=2` silently to mocap data.

### Dead-drone exit and landing

Simulation can park a dead drone outside the world; hardware cannot. CrazySim currently starts
an exit queue when HP reaches zero: move to a safe position near the closest map boundary,
hold, then land. For hardware, replace the inferred boundary point with designated landing
zones and make the lifecycle explicit:

1. Configure one or more landing zones and approach heights in the scenario. Zones must be
   inside the calibrated mocap volume, clear of track objects and normal combat paths, and large
   enough for the number of drones. Assign a unique free zone when a unit dies.
2. On death, immediately make the unit untargetable and disable its attacks, but keep its pose
   in ORCA and physical collision checks while it retreats. The present `mission_capable=false`
   path also causes planning to ignore the drone; deployment needs separate states such as
   `combat_active`, `avoidance_active` and `flight_state` so a dead but airborne drone remains a
   physical obstacle.
3. Command a bounded-speed route to the assigned approach point, require fresh mocap feedback
   and several consecutive in-tolerance samples, then hold and issue the firmware land command.
   Mark the zone free only after landing is confirmed by flight state and mocap altitude.
4. On route timeout, stale pose, excessive tracking error or an occupied zone, stop horizontal
   motion and perform a controlled land-in-place when the local footprint is clear. An emergency
   stop remains the operator's final override.
5. At normal combat end, stop policy decisions first and land surviving drones through the same
   allocator instead of allowing simultaneous uncoordinated descents.

### HP visualization with the LED ring

CrazySim already routes HP events through `scripts/smaclike_hp_handlers.py`. The
`CombatLedRingHandler` writes firmware parameters through
`/crazyflie_server/set_parameters`:

- `ring.effect = 19` selects the custom combat effect;
- `combat.team` selects ally/blue or enemy/red;
- `combat.hp` is the normalized HP value in `[0, 1]` and controls the number of lit LEDs;
- incrementing `combat.attackCount` triggers the attack/headlight indication.

Every physical Crazyflie needs the LED-ring deck and the matching custom firmware containing
the `combat` parameter group and effect 19. Preflight should verify that these parameters exist,
initialize team and full HP, and fail visibly if a drone has incompatible firmware. HP writes
remain event-driven from the authoritative off-board combat state; LED feedback must never
determine game state. Restore a neutral LED effect after landing. The no-propeller bench check is
`scripts/combat_ledring_test.py`.

### Deployment sequence and acceptance

1. Bench-test radio connection, firmware parameters, LED-ring behavior and emergency stop with
   propellers removed.
2. Validate the world transform and pose freshness for one drone. Compare mocap position/yaw
   with RViz and the generated scenario before takeoff.
3. Validate all gate and obstacle rigid bodies against the configured track and inspect the
   generated collision/ray geometry in RViz.
4. Fly one drone through takeoff, hover, designated-zone approach and landing without combat.
   Test mocap loss and timeout fallback deliberately.
5. Run multiple drones with passive policies. Kill one unit virtually and confirm that it stays
   in ORCA until landed, reaches its reserved zone, and does not receive further attacks.
6. Run heuristic combat, then scripted policy replay, then closed-loop recurrent policy
   inference. Log poses, pose age, observations, masks, actions, ORCA velocity, HP events,
   landing-state transitions and operator aborts for every run.

The Crazyflow [`deploy/`](https://github.com/learnsyslab/crazyflow_experiments/tree/main/crazyflow_experiments/deploy) code remains a reference for takeoff and hardware state-control patterns. Crazyswarm2 remains the owner of radio transport, estimator input, command publication and lifecycle management in this project.

## Tests

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml test   # tests/test_combat_*.py
```

185 tests cover:

- parity of geometry, ORCA, maps and contacts with the recorded originals,
- the environment’s seeding, observations, parking, ticks and policies,
- spawns, the track, the MuJoCo scene, actor conversion,
- end-to-end training and replay of both algorithms.
