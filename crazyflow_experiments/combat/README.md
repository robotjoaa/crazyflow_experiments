# Drone combat on Crazyflow

A multi-agent drone combat environment for JaxMARL, ported from the pybullet `SimpleCAAviary` of
maddpg_drone (`dr` branch, b3b26ab) to the Crazyflow simulator. Two teams of quadrotors fight with
virtual lasers. The allies are the learning agents, and the enemies follow scripted policies.
MAPPO (JaxMARL 0.2.0) and GPAE train on it, and the trained actors export to PyTorch.

Everything lives in `crazyflow_experiments/combat/` and runs in its own pixi workspace:

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat <command>
```

## Contents

1. [Module map](#module-map)
2. [One environment step](#one-environment-step)
3. [Drones and physics](#drones-and-physics)
4. [Game rules](#game-rules)
5. [Observations, actions, reward](#observations-actions-reward)
6. [Enemy policies](#enemy-policies)
7. [Maps and unit types](#maps-and-unit-types)
8. [Start positions](#start-positions)
9. [Environment options](#environment-options)
10. [Training, replay and export](#training-replay-and-export)
11. [Measured behaviour](#measured-behaviour)
12. [Deviations from the pybullet original](#deviations-from-the-pybullet-original)
13. [Notes for sim2real](#notes-for-sim2real)
14. [Tests](#tests)

## Module map

| Module | Role |
|---|---|
| `env.py` | `CombatEnv`, the JaxMARL `MultiAgentEnv`, its `CombatState`, and `CombatLogWrapper` |
| `drone.py` | The cf2_cs quadrotor on Crazyflow, Mellinger state control, parking of dead drones |
| `orca.py` | JAX port of smaclike's ORCA3D collision avoidance, with optional wall planes |
| `geometry.py` | Attitude, targeting cone, laser ray test, contacts, action masks, `can_move` |
| `neighbors.py` | Dense replacement of smaclike's kd-tree neighbour queries |
| `heuristic.py` | The SMAX heuristic policy in 3D, for enemies and as a scripted ally baseline |
| `spawn.py` | Random start layouts (uniform, reflect, surround) and their validity checks |
| `maps.py`, `maps/` | Map, obstacle preset, race track and unit type loading |
| `mujoco_scene.py` | The MuJoCo scene of a map, for rendering, and an alternative MJX collision route |
| `render.py` | Videos of scripted or trained episodes |
| `train.py`, `config/`, `baselines/` | Training entry point, configs, vendored MAPPO and GPAE |
| `policy.py` | A trained actor acting in `CombatEnv`, and `run_env`, the env a run trained in |
| `torch_actor.py`, `weights.py` | PyTorch actor format `actor.th` and its exact flax conversion |
| `*_reference.py` | Scripts that recorded the pybullet and smaclike reference data of the parity tests |

## One environment step

`CombatEnv` describes one episode in one Crazyflow world (`n_worlds=1`). Trainers batch it with
`jax.vmap`. `step_env` is jitted, and JaxMARL's `step` wraps it with automatic reset.

A step is one decision of allies and enemies. `ticks_per_step` game ticks of 1/30 s carry it out,
as SMAX's `world_steps_per_env_step` does. The default of 1 tick is the original 30 Hz game.

1. **Decision, once per step.**
   - Ally actions become commands.
   - SMAX enemies choose actions from their own observations.
   - Scripted enemies keep or pick their targets.
2. **Every tick, with the decision's commands:**
   1. Each unit computes a preferred velocity and turn rate from its command. ORCA3D makes the
      velocities collision free.
   2. Lasers fire in a random order, on the poses at the start of the tick.
   3. Mellinger tracks the ORCA velocity for one tick, as a full state setpoint. The physics runs
      50 substeps at 1500 Hz.
   4. Drones touching another drone, a box, a gate or the ground die.
   
   Ticks after the first rescan for ORCA's collision flags and drop targets that died earlier in
   the step. Once a faction is wiped out, the remaining ticks leave the state unchanged.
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

- **Model:** starts from Crazyflow's `cf2x_P250`, with cf2_cs's body and motors.
  - Mass 0.035 kg, with the inertia pybullet assembles from the URDF links.
  - Thrust and yaw torque coefficients `kf`, `km` of the URDF.
  - The motor range maps DSLPIDControl's PWM range [20000, 65535] to RPM.
- **Kept from Crazyflow:** the rotor dynamics, drag and integrator of `cf2x_P250`, and the
  firmware Mellinger gains.
- **Control:** the policy and ORCA run at 30 Hz. Each decision becomes a state setpoint:
  - position `pos + vel / 30`,
  - velocity `vel`,
  - yaw `yaw + yaw_rate / 60`.
  
  Mellinger tracks it at 100 Hz (position) and 500 Hz (attitude), on physics at 1500 Hz, as on a
  Crazyflie in CrazySim.
- **Floor clip:** a replacement of Crazyflow's `clip_floor_pos` leaves the parked drones alone.
  It's spliced in with `replace_fn` on the step pipeline.

`reset` places the drones hovering at their start poses, as `_preResetAction` does, rather than
taking off from the ground. Starts at or below 1 m are lifted by 1 m.

## Game rules

| Rule | Implementation |
|---|---|
| **Collision avoidance** | Every live unit, ally and enemy, flies through ORCA3D (`orca.py`), a faithful port of smaclike's sampled ORCA. It builds one plane per neighbour, samples candidates on two speed shells, and picks the admissible candidate closest to the preferred velocity. |
| **ORCA fallback** | When no candidate is admissible, `rvo` (original) trades time to collision against the distance to the preferred velocity. `least_violation` picks the candidate with the smallest plane violation, which backs overlapping units out. Track maps use `least_violation`. |
| **Walls** | Presets give ORCA the arena walls as spheres, as the original does. Tracks give them as six half-space planes, which is faster and doesn't push drones off sphere bumps. |
| **Attack** | An attack command flies a unit toward its target, turns it to face the target, and fires once the target is inside its attack range and a cone of ±60° azimuth and elevation. |
| **Laser** | An analytic segment test against pybullet's shapes: 32-sided prism hulls of the drones, boxes, the ground box. The laser hits the first body. Obstacles block lasers, gate openings don't. |
| **Cooldown** | A unit fires when its cooldown restarts after the decrement (smaclite semantics). |
| **Contacts** | Hull against hull, box and ground, with pybullet's margins. A live drone touching anything dies. |
| **Sight** | Units see others within `SIGHT_RANGE = 2` m, centre to centre, through the neighbour query. ORCA's collision flags hide units, as in the original. |
| **End** | All enemies dead (win), all allies dead (loss), or `episode_limit` decisions (draw). |

## Observations, actions, reward

| | Content |
|---|---|
| **Ally observation** | 8 masks of the six moves and two turns. Then, for each enemy, 7 features: attackable, distance, dx, dy, dz, dyaw, health. Then the same 7 features for each other ally, and the unit's own health. Scaled by the 2 m sight, zero for units out of sight. |
| **World state** (critic) | Per ally: health, cooldown, position offset from the arena centre scaled by the half extents, dyaw. Per enemy: the same without cooldown. One-hot last actions of the allies. |
| **Actions** | 0 noop, 1 stop, 2–7 move along ±y, ±x, ±z of the unit's heading frame, 8–9 turn left and right, 10+ attack enemy k. |
| **Masks** | Moves that `can_move` would carry into an obstacle or wall are masked, and turns are masked while the drone tilts too far. An attack is available while the enemy is visible and its squared distance is within the attack range, a quirk kept from the original. Dead allies may only noop. |
| **Reward** | Shared by all allies: damage dealt plus 10 per kill plus 200 for the win. Damage and kills the enemies deal count at −0.5×, and an ally crash costs 10 × 0.5. The sum is normalised by its maximum and scaled by 20. |

The observation and action layouts follow SMAC/SMAX, so the SMAX heuristic and the JaxMARL
baselines apply as they are. `get_enemy_obs` gives the enemies the same observation with the
factions swapped.

## Enemy policies

`enemy_policy_mode` selects the enemies:

- **`heuristic` (default):** smaclike's scripted attack-move.
  - Enemies fly to their attack points.
  - They pick targets within an 8 m scan (four times the sight range, inherited from smaclike)
    and keep a target while it lives and stays in range or attacks back.
- **`smax`:** the SMAX heuristic of JaxMARL in 3D (`heuristic.py`), deciding from the enemy
  observations.
  - It attacks the last attacked foe while it stays shootable, else the closest (or a random,
    `smax_attack_mode="random"`) shootable foe.
  - Otherwise it moves toward a random visible foe, or toward its default target: its start
    position mirrored through the arena centre.
  - `smax_scan_range` lets it follow foes beyond sight (see [Measured behaviour](#measured-behaviour)).
  - `smax_shoot=False` disables its attacks.
- **`weakest`:** smac-hard's `attack_weakest` script.
  - Every enemy keeps its target while that ally lives, else attacks the live ally with the lowest
    health share (the first one on a tie), with global knowledge of positions.
  - The script's 10 idle iterations at the start are left out.
- **`passive`:** enemies hover where they start and never attack.

All enemies decide only at the decision rate, the same as the allies, also with
`ticks_per_step > 1`.

## Maps and unit types

A map (`maps/<name>.json`) lists its unit groups, attack points, and either an obstacle preset or
a race track:

- **Preset maps** (`test_*`, `3_vs_3`, …) are unmodified copies of smaclike's maps and obstacle
  presets, the maps the EPyMARL runs trained on. Their boxes are cut into 0.4 m cubes that ORCA
  sees as spheres.
- **Track maps** (`level2_*`) use lsy_drone_racing's `level2` track (`maps/tracks/`, unmodified
  copies from commit 295e8dc, MIT licence), scaled uniformly by `track_scale = 2`.
  - The arena is the track's safety box, 10 × 6 × 4 m along x, y, z.
  - Each gate is four collision bars and a stand. The scaled 0.8 m opening is flyable, and
    lasers pass through it.
  - The poles are boxes.
  - ORCA sees the boxes through covering spheres of about 0.2 m cells and the walls as planes.
  - The map sets `"orca_fallback": "least_violation"`.

`map_size` is the arena extent along x, y, z for both kinds. One quirk is kept for presets: the
original's `can_move` compares x with `map_size[1]`.

Unit types (`maps/units/`), all with damage 12, cooldown 0.61 s, speed 0.8 m/s, turn rate 1 rad/s
and size 0.3 m:

| Type | Hit points | Attack range |
|---|---|---|
| `DRONE` | 45 | 1.0 m |
| `MEDIUM_DRONE` | 45 | 0.8 m |
| `WEAKER_DRONE` (addition, not in smaclike) | 30 | 0.8 m |
| `WEAK_DRONE` | 24 | 0.8 m |

`STRONG_DRONE` (70 hp, damage 24, cooldown 1.21 s, speed 0.6 m/s, range 0.8 m) is also
available.

The level2 maps all have two `DRONE` allies starting at (−4, ±0.8, 2):

| Map | Enemies |
|---|---|
| `level2_2vs2` | 2 `DRONE` |
| `level2_2vs2_medium` | 2 `MEDIUM_DRONE` |
| `level2_2vs3_equal` | 3 `DRONE` |
| `level2_2vs3_medium` | 3 `MEDIUM_DRONE` |
| `level2_2vs3` | 3 `WEAKER_DRONE` |

## Start positions

`spawn_mode` (`spawn.py`) picks the start layout of each reset:

| Mode | From | Layout |
|---|---|---|
| `map` (default) | SimpleCAAviary | The map's start poses, plus the original's small random offsets |
| `uniform` | lsy_drone_racing | The map's poses plus uniform offsets up to `spawn_noise` (±0.5, ±0.5, ±0.3 m, ±π) |
| `reflect` | SMACv2 | Allies anywhere in the −x half, enemies at their mirror images, facing each other. Enemies attack-move to the mirrored ally positions. |
| `surround` | SMACv2 | One faction near the centre, the other in four groups toward the corners, all facing the centre. Spacing scaled to the drones (±0.8 m). |
| `surround_and_reflect` | SMACv2 default | Either of the two, at random |

Each reset draws `spawn_tries` (64) candidate layouts in one batch and keeps the first valid one:
inside the walls by ORCA's margin, clear of obstacles and of each other by ORCA's radii, and
touching no box. If none is valid, the episode starts from the map's poses. On level2, 92–100% of
resets find a valid layout in every mode.

## Environment options

All `CombatEnv` keyword arguments, settable in training as `ENV_KWARGS.<name>=<value>`:

| Option | Default | Meaning |
|---|---|---|
| `map_name` | `test_2vs3` | A map of `maps/` (training sets it through `MAP_NAME`) |
| `episode_limit` | 600 | Decisions per episode |
| `ticks_per_step` | 1 | Game ticks of 1/30 s per decision (6 = 5 Hz decisions) |
| `freq`, `state_freq`, `attitude_freq` | 1500, 100, 500 | Physics and Mellinger rates in Hz |
| `orca_tie_to_velocity` | True | Break ORCA ties toward the current velocity (False sinks the drones, as the original) |
| `orca_fallback` | the map's | `rvo` or `least_violation` |
| `enemy_policy_mode` | `heuristic` | `heuristic`, `smax`, `weakest` or `passive` |
| `smax_attack_mode`, `smax_shoot` | `closest`, True | SMAX target choice, and whether SMAX units attack |
| `smax_scan_range` | None | Range within which SMAX units follow foes, None for sight only |
| `spawn_mode`, `spawn_noise`, `spawn_height`, `spawn_tries` | `map`, …, None, 64 | Start layouts, see above |
| `init_vel_noise` | 0 | Uniform initial velocity noise in m/s, for a hand-over after takeoff |

Every option defaults to the original's behaviour, except the ORCA tie fix and the track maps'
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
  - `baselines/mappo_rnn.py`, JaxMARL v0.2.0's MAPPO for SMAX,
  - `baselines/gpae_rnn.py`, GPAE.
  
  Their configs are `config/mappo_rnn.yaml` and `config/gpae_rnn.yaml`, 128 envs × 128 steps.
  The vendored code only changes the environment and adds two logged statistics.
- **Logging:** wandb in `results/wandb`, with `returns`, `win_rate`, `episode_length` and
  `allies_alive` per update.
  - They average the episodes that end in the update's rollout.
  - The first update logs 0. Later updates without a finished episode log `nan`, a gap in the
    plots.
- **GPU memory:** the combat workspace sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.15` (overridable),
  so several runs share one GPU. A default run peaks below 0.6 GiB.

**Replay and export:**
- **Run directory:** `saves/combat/<algo>_<map>_seed<seed>_<date>/` holds `actor.th`,
  `critic.msgpack` and `config.yaml`.
- **`actor.th`:** the actor in PyTorch (`torch_actor.py`), with the architecture and config.
  `weights.py` converts it exactly to the flax parameters that `policy.py` and `render.py` use.
- **`torch_actor.py`** depends only on PyTorch, for consumers without JAX such as CrazySim:
  ```python
  actor = load_actor("saves/combat/<run>/actor.th")
  hidden = actor.initial_hidden()
  logits, hidden = actor(obs, hidden, avail)  # obs (allies, obs_size), avail (allies, n_actions)
  actions = logits.argmax(-1)
  ```
- **Videos:** `render.py` writes them to `results/combat/` at 30 fps, one frame per tick. Its
  flags are `--policy stop|random|greedy|smax`, `--enemies`, `--spawn-mode`, `--ticks-per-step`,
  `--orca-fallback`, `--checkpoint`, `--sample` and `--views overall fpv`. Every episode is
  recorded once and drawn from each view, which gives the same result as the pybullet way of
  replaying the seed once per camera, because the rollout is deterministic. One episode writes
  `<name>_overall.mp4`, the arena from above, and `<name>_A0.mp4`, `<name>_A1.mp4`, ... These
  first person views look along each ally's yaw, with brackets on the units in the picture,
  border arrows towards the others, and a radar. The video then holds the end for 2 s with the
  winner and the survivors.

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
  many decisions as SMAX's (mean 72 on 2s3z).
- **SMAX against SMAX stalls without a scan.** Survivors fly to their mirrored default targets,
  about 8 m apart, and with 2 m sight never meet again. On level2, 45% of 2 vs 2 episodes from the
  map's poses drew even at 40 s. `smax_scan_range = 4` (or 8) removes the draws, and wins and losses
  settle near 50/50. The scan gives SMAX units, including scripted SMAX allies, information a
  trained ally's 2 m observation lacks.
- **Difficulty of the level2 maps.** Win / loss / draw of SMAX-heuristic allies with a 4 m scan,
  `surround_and_reflect` starts, 30 Hz decisions, 600 steps:

  | Map | Against scripted `heuristic` enemies | Against SMAX enemies |
  |---|---|---|
  | `level2_2vs2` | 40 / 55 / 5% | 47 / 47 / 7% |
  | `level2_2vs2_medium` | 84 / 15 / 1% | 82 / 13 / 6% |
  | `level2_2vs3_equal` | 9 / 88 / 3% | 15 / 78 / 7% |
  | `level2_2vs3_medium` | 54 / 41 / 5% | 51 / 35 / 14% |
  | `level2_2vs3` (`WEAKER_DRONE`) | 72 / 26 / 3% | 72 / 22 / 7% |

  The attack range dominates: 0.2 m less range turns the equal 2 vs 2 into 82–84% wins. The
  `weakest` script was no harder than the others (49% ally wins in the equal 2 vs 2 from the map's
  poses, against 35–38%). From the map's poses, 600 steps leave up to 22% draws in the 2 vs 2 and up
  to 35% in the 2 vs 3 medium, so random spawns or a longer limit decide more episodes.
- **Range asymmetry.** With `DRONE` allies against 0.8 m enemies, the allies hit first, at 0.99 m
  against the enemies' 0.76 m. A trained policy can learn to hold that band.

## Deviations from the pybullet original

- **Physics:** Crazyflow's dynamics and Mellinger replace pybullet and DSLPIDControl. The drone
  neither sinks in hover nor needs pybullet's lagged thrust. The known open gap is
  Crazyflow's rotor dynamics: a spin-up time constant of about 0.19 s makes the vertical response
  about 4× slower than pybullet's instant motors.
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
`p.rayTest` on 99.7–99.9% of rays, contacts miss none of pybullet's.

## Notes for sim2real

What the environment assumes, as a starting point for deployment:

- **Decisions are discrete commands, not motor or attitude commands.** The policy outputs one of
  `10 + n_enemies` actions per decision. Between policy and drone sit:
  - the attack command logic (`_prepare_velocity`),
  - ORCA3D, from all units' positions and velocities,
  - the state setpoint `pos + vel / 30`, which Mellinger tracks onboard.
  
  On hardware, the policy, commands and ORCA would run off-board and send full state setpoints to
  each Crazyflie's onboard Mellinger, as `control/state_controller.py` and `deploy/` do for the
  other experiments.
- **The game is virtual.** Lasers, hit points, cooldowns and contact deaths are computed from
  poses. The off-board loop needs the poses of every drone, e.g. from motion capture
  (`motion_capture_tracking` and `drone_estimators`, as in `sim2real/`), and has to run the same
  geometry at 30 Hz.
- **Observations** use positions and headings only, scaled by the 2 m sight. They contain no
  velocities or rates, so estimator noise enters through positions, headings and the target
  cone.
- **Rates:**
  - Policy and ORCA decide at 30 Hz, or 30 / `ticks_per_step` Hz for the decision.
  - ORCA and the setpoint still update every 1/30 s tick.
  - Mellinger runs at 100/500 Hz, the Crazyflie firmware rates.
- **Model gaps:**
  - The drone is cf2_cs (35 g) on Crazyflow's `cf2x_P250` rotor dynamics, with the open rotor-lag
    gap above. `sysid/` can identify the real drone, and `drone.py` takes its parameters in one
    place.
  - Episodes start with the drones hovering in the air: a hand-over after takeoff, for which
    `init_vel_noise` models residual motion.
- **Arena:** level2 scaled by 2 is 10 × 6 × 4 m with 0.8 m gate openings. The real flight space
  and gates must match, or the maps changed to the space available.
- **Policy deployment:** `actor.th` with `torch_actor.py` runs the trained recurrent actor
  without JAX. One call acts for all allies of one environment for one decision.
- **Dead drones** are parked out of the world in simulation. On hardware they must land or leave
  the arena, and stay out of other drones' ORCA, lasers and contact checks.

## Tests

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml test   # tests/test_combat_*.py
```

185 tests cover:
- parity of geometry, ORCA, maps and contacts with the recorded originals,
- the environment's seeding, observations, parking, ticks and policies,
- spawns, the track, the MuJoCo scene, actor conversion,
- end-to-end training and replay of both algorithms.
