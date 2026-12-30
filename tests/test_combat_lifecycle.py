"""The lifecycle around a combat episode (milestone 8a): takeoff, hand-over, retire, land, faults."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import pytest

from tests.conftest import module_requires_env

module_requires_env("combat")

import jax  # noqa: E402

from crazyflow_experiments.combat import sim2real  # noqa: E402
from crazyflow_experiments.combat.sim2real.backends.mock import MockBackend  # noqa: E402
from crazyflow_experiments.combat.sim2real.lifecycle import (  # noqa: E402
    AIRBORNE,
    ON_GROUND,
    LifecycleConfig,
    Mission,
    Phase,
)

if TYPE_CHECKING:
    from crazyflow_experiments.combat.sim2real.lifecycle import MissionStep

GAME = {"ticks_per_step": 6, "enemy_policy_mode": "smax", "smax_scan_range": 4.0}


def mission_on_mock(config: LifecycleConfig | None = None) -> tuple[Mission, MockBackend]:
    """A mission of SMAX allies on lab_2vs2, the ideal drones on pads below their start poses."""
    agent = sim2real.make("lab_2vs2", policy="smax", seed=0, **GAME, setpoint_anchor="reference")
    pads = np.array([u.start_pos for u in agent.spec.units])
    pads[:, 2] = 0.0
    mock = MockBackend(pads, np.array([u.start_yaw for u in agent.spec.units]))
    return Mission(agent, config), mock


def fly(
    mission: Mission,
    backend: object,
    snapshot: sim2real.Snapshot,
    hook: Callable[[MissionStep], None] | None = None,
    max_ticks: int = 4000,
) -> MissionStep:
    """Run the mission to its end, calling hook after every step."""
    mission.start(snapshot)
    for _ in range(max_ticks):
        out = mission.step(snapshot)
        if hook is not None:
            hook(out)
        if out.done:
            return out
        snapshot = backend.fly(out.setpoint)
    raise AssertionError("The mission did not end")


def phases_of(mission: Mission, unit: int) -> list[Phase]:
    """The phases a drone went through, in order."""
    return [e.phase for e in mission.events if e.unit == unit]


def when(mission: Mission, phase: Phase) -> list[int]:
    """Ticks at which some drone entered `phase`."""
    return [e.tick for e in mission.events if e.phase == phase]


def test_a_nominal_mission_takes_off_fights_retires_and_lands():
    """Every drone goes pad, takeoff, hold, game, exit zone, landing; dead ones while others fight."""
    mission, mock = mission_on_mock()
    out = fly(mission, mock, mock.snapshot())
    assert out.aborted is None and all(p == Phase.LANDED for p in out.phases)
    for unit in range(4):
        assert phases_of(mission, unit) == [
            Phase.TAKEOFF,
            Phase.HOLD,
            Phase.ACTIVE,
            Phase.RETIRING,
            Phase.LANDING,
            Phase.LANDED,
        ]
    game_over = next(e.tick for e in mission.events if e.reason.startswith("game over"))
    assert min(when(mission, Phase.RETIRING)) < game_over  # A dead drone left during the fight
    zones = mission.zones[mission.drones.zone]
    gaps = np.linalg.norm(zones[:, None] - zones[None], axis=-1)[np.triu_indices(4, 1)]
    assert (gaps >= mission.config.zone_clearance).all()
    np.testing.assert_allclose(mock.pos[:, :2], zones, atol=mission.config.zone_reached + 1e-6)


def test_the_exit_zones_line_the_walls():
    """The default zones lie `zone_margin` inside the arena's walls, on its edge band."""
    mission, _ = mission_on_mock()
    low, high = mission.geofence
    inner = np.minimum(mission.zones - low[:2], high[:2] - mission.zones).min(axis=1)
    np.testing.assert_allclose(inner, mission.config.zone_margin, atol=1e-6)


def test_a_dead_drone_retires_away_from_the_others():
    """The chosen zone has more clearance from the drones in the air than the nearest one."""
    mission, mock = mission_on_mock()
    mission.start(mock.snapshot())
    d = mission.drones
    # Drone 0 near the +x wall, the other drones around the nearest zone to it
    pos = np.array([[1.7, 0.0, 1.5], [1.9, 0.6, 1.5], [1.9, -0.6, 1.5], [1.2, 0.0, 1.5]])
    d.phase[:] = Phase.ACTIVE
    zone = mission._choose_zone(0, pos)
    nearest = int(np.argmin(np.linalg.norm(mission.zones - pos[0, :2], axis=-1)))

    def clearance(z: int) -> float:
        return float(np.linalg.norm(mission.zones[z] - pos[1:, :2], axis=-1).min())

    assert clearance(zone) > clearance(nearest)
    d.zone[0] = zone  # Taken: the next drone gets a zone at least zone_clearance away
    other = mission._choose_zone(1, pos)
    assert np.linalg.norm(mission.zones[other] - mission.zones[zone]) >= 0.7


def test_retiring_drones_stay_obstacles_for_the_game():
    """While a dead drone is in the air, the game's collision avoidance keeps clear of it."""
    mission, mock = mission_on_mock()
    seen = []
    step = mission.agent.step

    def recording(snapshot: sim2real.Snapshot, avoid: np.ndarray | None = None) -> object:
        seen.append((np.array(mission.drones.phase), np.array(avoid)))
        return step(snapshot, avoid=avoid)

    mission.agent.step = recording
    fly(mission, mock, mock.snapshot())
    retiring = [(p, a) for p, a in seen if (p == Phase.RETIRING).any()]
    assert retiring, "no drone retired during the fight"
    for phase, avoid in retiring:
        np.testing.assert_array_equal(avoid, np.isin(phase, AIRBORNE))


def inject_after(phase: Phase, unit: int, fault: Callable[[], None], delay: int = 30) -> Callable:
    """A hook that injects a fault `delay` ticks after `unit` entered `phase`."""
    state = {"tick": None, "done": False}

    def hook(out: MissionStep):
        if state["tick"] is None and out.phases[unit] == phase:
            state["tick"] = 0
        elif state["tick"] is not None and not state["done"]:
            state["tick"] += 1
            if state["tick"] >= delay:
                fault()
                state["done"] = True

    return hook


def test_an_invalid_measurement_aborts_and_lands_the_drone_in_place():
    """A stale drone lands where last seen, the others retire, the fight stops."""
    mission, mock = mission_on_mock()

    def stale():
        mock.stale[2] = True

    out = fly(mission, mock, mock.snapshot(), inject_after(Phase.ACTIVE, 2, stale))
    assert out.aborted.startswith("invalid measurement") and "2" in out.aborted
    assert Phase.FAULT_LANDING in phases_of(mission, 2)
    assert all(p in ON_GROUND for p in out.phases)
    for unit in (0, 1, 3):
        assert Phase.RETIRING in phases_of(mission, unit)


def test_leaving_the_geofence_aborts():
    """A drone pushed out of the arena stops the fight; everyone lands."""
    mission, mock = mission_on_mock()

    def push_out():
        mock.push(0, [9.0, 0.0, 0.0])
        mock.stuck[0] = True  # It stays out there: an ideal drone would fly back at once

    def unstick(out: MissionStep):
        if out.aborted is not None:
            mock.stuck[0] = False

    inject = inject_after(Phase.ACTIVE, 0, push_out)
    out = fly(mission, mock, mock.snapshot(), lambda o: (inject(o), unstick(o)))
    assert "left the geofence" in out.aborted
    assert all(p in ON_GROUND for p in out.phases)


@pytest.mark.parametrize("abort", [False, True])
def test_a_crash_into_the_floor(abort: bool):
    """A drone on the floor mid-fight has crashed: motors off; the fight goes on unless asked."""
    mission, mock = mission_on_mock(LifecycleConfig(abort_on_crash=abort))

    def drop():
        mock.pos[1, 2] = 0.01
        mock.stuck[1] = True

    out = fly(mission, mock, mock.snapshot(), inject_after(Phase.ACTIVE, 1, drop))
    assert phases_of(mission, 1)[-1] == Phase.CRASHED
    assert (out.aborted is not None) == abort
    assert all(p in ON_GROUND for p in out.phases)


def test_a_drone_that_cannot_reach_its_zone_lands_in_place():
    """After `retire_timeout` a retiring drone lands where it is."""
    mission, mock = mission_on_mock(LifecycleConfig(retire_timeout=1.0))

    def stick():
        mock.stuck[:] = False
        retiring = [i for i, p in enumerate(mission.drones.phase) if p == Phase.RETIRING]
        mock.stuck[retiring] = True

    def hook(out: MissionStep):
        if (np.array(out.phases) == Phase.RETIRING).any() and not mock.stuck.any():
            stick()
        if (np.array(out.phases) == Phase.LANDING).any():
            mock.stuck[:] = False

    fly(mission, mock, mock.snapshot(), hook)
    assert any("not reached in time" in e.reason for e in mission.events)


def test_a_takeoff_that_does_not_finish_aborts():
    """A drone that never leaves its pad stops the mission at the takeoff timeout."""
    mission, mock = mission_on_mock(LifecycleConfig(takeoff_timeout=6.0))
    mock.stuck[3] = True
    out = fly(mission, mock, mock.snapshot())
    assert "hand-over did not happen" in out.aborted
    assert Phase.ACTIVE not in [e.phase for e in mission.events]
    assert all(p in ON_GROUND for p in out.phases)


def test_the_operator_can_abort():
    """`abort` stops the fight: every drone retires and lands."""
    mission, mock = mission_on_mock()
    out = fly(
        mission,
        mock,
        mock.snapshot(),
        inject_after(Phase.ACTIVE, 0, lambda: mission.abort("operator")),
    )
    assert out.aborted == "operator"
    for unit in range(4):
        assert phases_of(mission, unit)[-3:] == [Phase.RETIRING, Phase.LANDING, Phase.LANDED]


def test_a_mission_on_crazyflow_lab_drones():
    """The lab drones (cf2x_L250, LED ring, option C) take off from pads, fight, retire and land.

    No two drones in the air come closer than their two collision radii, and every drone ends on
    the floor.
    """
    from crazyflow_experiments.combat.env import CombatEnv

    physics = {"drone_model": "cf2x_L250", "led_ring": True, "controller_mass": "nominal"}
    env = CombatEnv("lab_2vs2", **GAME, setpoint_anchor="reference", **physics)
    backend = sim2real.CrazyflowBackend(env, jax.random.key(0))
    agent = sim2real.make("lab_2vs2", policy="smax", seed=1, **GAME, setpoint_anchor="reference")
    mission = Mission(agent)
    _, snapshot = backend.reset(jax.random.key(1), on_pads=True)
    gaps = []

    def hook(out: MissionStep):
        pos = backend._snapshot().pos
        air = np.isin(np.array(out.phases), AIRBORNE) & (pos[:, 2] > 0.2)
        if air.sum() > 1:
            p = pos[air]
            g = np.linalg.norm(p[:, None] - p[None], axis=-1)
            gaps.append(g[np.triu_indices(len(p), 1)].min())

    out = fly(mission, backend, snapshot, hook)
    assert out.aborted is None
    assert all(p in ON_GROUND for p in out.phases)
    assert min(gaps) > 2 * float(env.map.radius.max())
    assert (backend._snapshot().pos[:, 2] < 0.05).all()


def test_retiring_to_a_corner_zone_decelerates_without_bouncing():
    """A drone retiring into a corner exit zone approaches monotonically without vertical bounce."""
    mission, mock = mission_on_mock()
    mission.start(mock.snapshot())
    d = mission.drones
    corner = int(np.argmax(mission.zones.sum(axis=1)))  # (+2.1, +1.6)
    mock.pos[:] = np.array(
        [[1.2, 0.9, 1.5], [-2.0, -1.5, 0.0], [-1.0, -1.5, 0.0], [0.0, -1.5, 0.0]]
    )
    d.phase[:] = [Phase.RETIRING, Phase.LANDED, Phase.LANDED, Phase.LANDED]
    d.zone[0] = corner
    d.target[0] = np.array([*mission.zones[corner], 1.5])
    d.ref[0] = mock.pos[0].copy()
    d.last_pos[:] = mock.pos.copy()
    d.since[0] = mission.tick

    dists, z_vals = [], []
    for _ in range(300):
        out = mission.step(mock.snapshot())
        dists.append(float(np.linalg.norm(mock.pos[0, :2] - mission.zones[corner])))
        z_vals.append(float(mock.pos[0, 2]))
        if out.phases[0] == Phase.LANDING:
            break
        mock.fly(out.setpoint)
    assert out.phases[0] == Phase.LANDING
    assert len(dists) < 150, f"corner approach took {len(dists) / 30:.1f}s"
    assert max(np.diff(dists)) < 0.02, "drone bounced away from corner exit zone"
    assert max(z_vals) - min(z_vals) < 0.15, "drone oscillated vertically in corner"
