# Running trained combat policies: `crazyflow_experiments.combat.sim2real`

This package runs a policy trained in the Crazyflow combat environment (`combat/env.py`) on drones
that you measure and command yourself. You give it the drones' positions, velocities and
attitudes once per game tick. It plays the game (commands, collision avoidance, lasers, hit points)
and runs the trained actor, and it returns the setpoint every drone should fly until the next tick.

The allies can also be played by the SMAX heuristic, a script or your own policy, without a
checkpoint (`make`). It does not talk to radios, keep time or keep drones safe. Those belong to your loop, and to the
runtime of the sim2real plan (`Combat_Sim2Real_Plan.md`, milestones 5–8) once it exists. **Do not
fly real drones with it yet:** the lab validations of section 6 of the plan come first.

## Evaluating a trained checkpoint

Four commands, all in the `combat` environment, each for one question. `<run>` is a run directory
of `saves/combat/`; every command builds the env the run trained in (map, enemies, drones,
perturbations) from its `config.yaml`.

```bash
P="pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat python crazyflow_experiments/combat"

# How good is it? Win / loss / draw, crashes, separation, over 512 batched episodes, next to the
# SMAX heuristic as the allies in the same env; --enemies tries other enemies, --synchronous drops
# the perturbations the run trained with
$P/sim2real/evaluate.py saves/combat/<run> --baseline [--enemies heuristic smax weakest] [--synchronous]

# How sensitive is it to the lab's timing? Command and telemetry delays, tick jitter and sensor
# noise one at a time against a synchronous baseline, flagged where they matter
$P/sim2real/sync_study.py saves/combat/<run> [--episodes 512]

# What does it do? Videos at 30 fps, one per view, in results/combat/
MUJOCO_GL=egl $P/render.py --checkpoint saves/combat/<run> --episodes 3

# Does it fly the whole lab mission through the deployment code? Takeoff from pads, the fight,
# retire and landing on Crazyflow, every transition logged
$P/examples/mission_in_crazyflow.py saves/combat/<run>
```

`evaluate.py` and `sync_study.py` write their tables, with json of the same numbers, to
`results/combat/`. The same seed draws the same episodes for every row, so rows compare on equal
terms. Before any flight, also check that the checkpoint fits the drones:
`sim2real.load(run, hardware=True)` refuses one that was not trained for them.

## Install

Inside this repository, the lean environment has everything the package needs (numpy, scipy, JAX
and PyTorch on the CPU) and nothing of the training stack:

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy python my_loop.py
```

Elsewhere, install the repository with the runtime extra, which pulls the same four libraries:

```bash
pip install "crazyflow_experiments[combat-runtime] @ git+<this repository>"
```

`CrazyflowBackend`, the simulated drones for trying the loop before any hardware, needs the
training environment `combat` instead.

## The loop

```python
from crazyflow_experiments.combat import sim2real

agent = sim2real.load("saves/combat/<run>", seed=0, ids=["cf1", "cf2", "cf3", "cf4"])
print(agent.spec)                     # Units, factions, arena, rates, array conventions

snapshot = sim2real.Snapshot.from_arrays(pos, vel, quat)   # The drones hovering at their starts
agent.reset(snapshot)
while True:
    result = agent.step(snapshot)     # Exactly once per tick, 1 / spec.game_freq = 1/30 s
    send(result.setpoint)             # One full-state setpoint per drone, see below
    if result.done:
        print(result.outcome)         # "won", "lost" or "draw" for the allies
        break
    snapshot = sim2real.Snapshot.from_arrays(*measure())
```

- `load` reads `actor.th` of a run directory, rebuilds the game the run trained in (map, decision
  rate, enemy policy, setpoint anchor) and refuses a checkpoint that does not fit it, listing every
  mismatch. Game options outside the contract, such as `episode_limit`, can be overridden as
  keywords. `hardware=True` also requires what the real drones need (cf2x_L250 with the LED ring,
  a calibrated controller mass, the reference-anchored setpoint, 5 Hz decisions).
- On the ringed cf2x_L250 the setpoints should ask for at most 3 m/s², or the drones flip in hard
  turns: `lab`-preset runs carry `accel_limit: 3.0`, an older run takes it as an override,
  `sim2real.load(run, hardware=True, accel_limit=3.0)` (plan 2.4.2).
  `accel_mode="orca"` lets ORCA choose among the reachable velocities instead of clipping its
  pick; it is under evaluation against the default `clip`.
- `step` is one game tick. The actor decides every `spec.ticks_per_step` ticks (6, i.e. 5 Hz, for
  the hardware checkpoints), and the game turns the decision into new setpoints every tick from the
  current measurement. `result.decision` holds the observations, masks and actions on decision
  ticks.
- `seed` fixes the game's random choices (laser order, enemy choices), so a run is reproducible
  from its inputs. `agent.manifest` records the code revision, the checkpoint and map hashes and
  the package versions; store it with every run.

## Agents without a checkpoint: heuristics, scripts, your own policy

`make` builds the same agent for a map, with the allies played by a policy you choose:

```python
game = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}

agent = sim2real.make("lab_2vs2", policy="smax", **game)          # The SMAX heuristic
agent = sim2real.make("lab_2vs2", policy="stop", **game)          # Every ally holds its pose
agent = sim2real.make("lab_2vs2", policy=[[2, 2], [8, 9]], **game)  # One row of actions per decision
agent = sim2real.make("lab_2vs2", policy=MyPolicy(), **game)       # Your own, see below
```

The loop is the same as above. The keywords are the options of `CombatGame` (decision rate, enemy
policy, SMAX scan range and attack mode, setpoint anchor, episode limit), so a heuristic baseline
plays exactly the game a checkpoint trained in when you give it the same options. The SMAX
heuristic reads `smax_scan_range` and `smax_attack_mode` for the allies as for `smax` enemies.
`agent.manifest` names the policy and records the game options in place of a checkpoint.

The enemies are always scripted, inside the game, whatever plays the allies:
`enemy_policy_mode` is `heuristic` (smaclike's attack-move, the default), `smax`, `weakest`
(focus the weakest ally) or `passive` (hover, never fire).

A policy of your own is any object with these two methods (`sim2real.Policy`):

```python
class MyPolicy:
    def reset(self, state):
        return None                       # Any carry: recurrent state, memory

    def act(self, key, obs, avail, carry, state, quat):
        actions = avail.argmax(axis=1)    # obs (allies, obs_size), avail (allies, n_actions)
        return actions, carry             # One available action per ally, ints
```

`act` runs at every decision with the observations and action masks of `game/contract.py`. `state`
(the game state) and `quat` (the measured attitudes) are passed on for policies that need more
than the observation, as the SMAX heuristic does. A scripted action is played as given, also an
unavailable one, as `CombatEnv.step` plays it.

## The drones' lifecycle: takeoff, hand-over, retire, land

`Mission` runs every drone that the game does not: from its pad to its start pose, the hand-over
to the agent, and out of the fight again.

```python
mission = sim2real.Mission(agent)              # agent from load() or make()
mission.start(snapshot)                        # every drone on its pad below its start pose
while True:
    out = mission.step(snapshot)               # once per tick, like agent.step
    send(out.setpoint)                         # every drone, in every phase
    if out.done:                               # every drone landed (or crashed)
        break
    snapshot = measure()
```

- **Takeoff and hand-over:** each drone climbs from its pad to its map start pose at 0.4 m/s and
  holds there. Once every drone has been within 0.1 m, 0.3 rad and 0.1 m/s of its pose for 15
  ticks, the agent is reset from that snapshot and the fight starts.
- **Dead drones leave the fight:** a unit that dies retires to an exit zone along the arena's walls
  (0.4 m inside them), chosen to be far from the other drones in the air and from the zones already
  taken, flies there at 0.55 m/s under its own collision avoidance, and lands. Until it has landed
  it stays an obstacle for everyone's collision avoidance, the game's included. At the end of the
  fight the survivors retire the same way. `Mission(agent, zones=...)` sets your own exit zones,
  e.g. outside the combat map where the clear space allows.
- **Faults abort the fight:** an invalid measurement of a drone (stale, missing, not finite, a bad
  quaternion), a drone outside the geofence (the arena by default), or the hand-over not
  happening within 15 s; and `mission.abort(reason)` for the operator. The game stops, the drones
  with good measurements retire and land, and a drone whose measurement failed lands where it was
  last seen (on hardware, the firmware's own landing). A drone that cannot reach its zone within
  20 s lands where it is.
- **Crashes:** a drone that hits the floor while holding, fighting or retiring is `CRASHED`, its
  motors off; the fight goes on, as the game counts a ground contact as the unit's death.
  `LifecycleConfig(abort_on_crash=True)` stops the fight instead.
- `out.phases` gives every drone's `Phase`, `out.events` and `mission.events` the transitions
  with their reasons. All speeds, tolerances and timeouts are in `LifecycleConfig`.

`sim2real.MockBackend(pads, yaw)` gives ideal drones with faults to inject (`stale`, `stuck`,
`push`) to try the mission without a simulator, and `CrazyflowBackend.reset(key, on_pads=True)` with
`backend.fly(setpoint)` flies it in Crazyflow (`examples/mission_in_crazyflow.py`).

The mission computes setpoints only. Keeping the tick rate, the radio, the motors' arming and
cut-off, and the independent safety stop are the runtime's (milestone 7), not yet built.

## Arrays and conventions

| | Shape | Content |
|---|---|---|
| `pos` | (n, 3) | Positions in m, world frame (the map's: right-handed, z up, arena in `spec.arena`) |
| `vel` | (n, 3) | Velocities in m/s, world frame |
| `quat` | (n, 4) | Attitudes as scalar-last quaternions (x, y, z, w), body to world |
| `valid` | (n,) | Whether each measurement is fresh. Optional, all True by default |
| `result.setpoint` | (n, 16) | x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz: SI units, world frame, body rates in rad/s. The command of a Mellinger full-state setpoint |
| `result.alive` | (n,) | Units still in the fight. A dead unit's drone holds its pose: retire and land it |

Rows are units in game order, allies first: `spec.units` lists them with their faction, hit
points, laser range, speed and the map's start pose. With `ids`, `agent.snapshot_from({"cf1":
(pos, vel, quat), ...})` builds the snapshot from measurements keyed by your drone names; a missing
drone is marked invalid.

Convert the setpoint to your radio protocol in one place only. For cflib's
`send_full_state_setpoint`, positions and velocities go in metres as they are and the body rates in
degrees per second.

## What the agent refuses

Every snapshot is checked before the agent acts on it: shapes, finite values, quaternions of unit
norm (within 1e-3, renormalized), every `valid` flag, and sequence numbers that move forward (the
first `step` may repeat the `reset` snapshot). A bad snapshot raises `sim2real.InvalidSnapshot`
naming the drones, and the agent stays as it was, so your loop can stop the drones and decide what
comes next. It never acts on a measurement it cannot trust.

## The two lower levels

```python
actor = sim2real.load_actor("saves/combat/<run>")   # Only the trained actor, PyTorch
actions, hidden = actor(obs, avail)                 # obs (allies, obs_size), avail (allies, n_actions)
actions, hidden = actor(obs, avail, hidden)         # Then pass the recurrent state on
```

for observations built elsewhere, with the layout of `game/contract.py`; and

```python
backend = sim2real.CrazyflowBackend.from_run("saves/combat/<run>", cmd_delay=0.02)
start, snapshot = backend.reset(jax.random.key(0))
agent.reset(snapshot, start)
...                                    # agent.step(snapshot), then snapshot = backend.step(result)
```

for simulated drones, with the env's physics and the lab perturbations of the plan (section 2.4).
Without perturbations this loop reproduces `CombatEnv` bit for bit.

## Real-time visualization and recording (Rerun)

`RerunViewer` replaces RViz with a non-blocking 3D arena view, HP/separation/diagnostics plots, and
an event log on a dedicated background thread (bounded queue, drops oldest frames instead of
stalling a 30 Hz control loop):

```python
with sim2real.RerunViewer(
    mission,                                   # or bare CombatAgent
    mode="live",                               # "live", "connect" (addr=...), "serve", or "off"
    record="results/combat/run.rrd",           # optional Rerun recording
    raw_record="results/combat/run.npz",       # optional raw log for deterministic ReplayBackend
    virtual_obstacles=False,                   # True draws obstacles as translucent wireframes
) as viewer:
    while True:
        out = mission.step(snapshot)
        viewer.log(snapshot, out, diagnostics={"tick_duration_ms": dt_ms})
        if out.done:
            break
        snapshot = measure()
```

Replay a recorded `.npz` log offline in Rerun (or through `sim2real.ReplayBackend.from_file(path)`):

```bash
pixi run --manifest-path crazyflow_experiments/combat/pixi.toml -e combat-deploy \
    python -m crazyflow_experiments.combat.sim2real.viewer results/combat/run.npz --viewer live
```

## Examples

- `combat/examples/own_loop.py`: plain arrays in, setpoints out, on ideal drones; runs in
  `combat-deploy`.
- `combat/examples/replay_in_crazyflow.py`: a checkpoint through the agent on Crazyflow's drones,
  with `--cmd-delay`, `--telemetry-delay` and `--tick-jitter`; runs in `combat`.
- `combat/examples/mission_in_crazyflow.py`: full lab mission in Crazyflow with `--viewer`,
  `--record`, `--raw-record` and `--virtual-obstacles`; runs in `combat`.

## Versions

`sim2real.__version__` is the version of this interface (`Snapshot`, `TickResult`, `AgentSpec`,
`load`). The game's rules are pinned by the golden fixture of the repository, so a checkpoint
plays the same game in training, in simulation through this package and on drones.
