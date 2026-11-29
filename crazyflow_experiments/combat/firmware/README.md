# Combat LED firmware: effect 19 of the LED ring deck

Three files of the [Crazyflie firmware](https://github.com/bitcraze/crazyflie-firmware), modified
for the drone combat experiment, at their place in the firmware tree:

| File | Change |
|---|---|
| `src/deck/drivers/src/ledring12.c` | `combatEffect` added as effect 19 of `effectsFct[]`, and to the documentation of `ring.effect` |
| `src/modules/src/combat.c` | New: the `combat` parameter group the effect reads |
| `src/modules/src/Kbuild` | `obj-y += combat.o` |

`combat_led.diff` is the same change as a diff against the base of the files, `6a4d2d00`, for
review and for carrying it to another firmware version (`git apply combat_led.diff`).

These files are derived from the Crazyflie firmware and stay under its licence, the **GNU General
Public License v3**, unlike the rest of this repository.

## Behaviour

Select it with `ring.effect = 19`. The ring then shows the unit the drone plays:

- **Team colour:** blue for an ally (`combat.team = 0`), red for an enemy (`1`), dark when dead.
- **Hit points:** `ceil(12 · combat.hp)` of the 12 LEDs are lit, `combat.hp` being the share of hit
  points left in [0, 1]. 12 o'clock is the LED at the drone's heading. Lost hit points darken the
  LEDs clockwise from 1 o'clock, so the heading LED is the last one lit: at 2/3, 1 to 4 o'clock are
  dark and 5 round to 12 o'clock lit.
- **Attacks:** every change of `combat.attackCount` turns the headlight on for `combat.flashMs`
  (150 ms). The effect owns the headlight while it runs.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `combat.team` | uint8 | 0 | 0 ally (blue), 1 enemy (red) |
| `combat.hp` | float | 1.0 | Share of hit points left, 0 dark |
| `combat.attackCount` | uint16 | 0 | Bump to flash the headlight once |
| `combat.flashMs` | uint16 | 150 | Headlight on-time per attack, ms |
| `combat.ledHeading` | uint8, persistent | 0 | Index of the LED at the drone's heading |
| `combat.ledClockwise` | int8, persistent | 1 | +1 if increasing index runs clockwise viewed from above, −1 otherwise |
| `combat.brightness` | uint8 | 64 | Level of the team colour, 0–255 |

The deck hangs under the drone facing down, so seen from above its index order may run either way,
and which LED sits at the heading depends on the mounting. Set `ledHeading` and `ledClockwise` once
per drone after the bench check; they are persistent, so they survive a reboot.

The LEDs only display what the off-board game decided. Nothing here feeds back into flight or into
the game.

## Base and compatibility (checked 2026-11-29)

- **The sources here are for the lab's firmware:** `llanesc/crazyflie-firmware` (the CrazySim
  fork) at `6a4d2d00` (2024-04-30, "remove blas and lapack dependency"), the tree the cflib
  environment of the lab uses. `combat_led.diff` is the change against that commit and applies to it
  cleanly. The fork is not part of upstream's history.
- **For a later move to upstream bitcraze:** `combat_led_upstream_d794c5ca.diff` is the same change
  against upstream `master` at `d794c5ca` (2026-11-16), where `ledring12.c` is unchanged since
  `4843108` (2025-12-04). It applies cleanly to the releases `2025.12`, `2026.04` and `2026.08`, not to
  `2025.09` and older, whose `ledring12.c` predates the generic LED controller integration
  (`fad167e1`, 2025-10-14).
- The two changes are the same 142 lines. Both bases have what the effect relies on: the
  `effectsFct[]` table with `neffect` derived from its size (so the new effect is index 19, after
  the 19 existing effects), the 50 ms ring timer that applies `headlightEnable`, and the
  `PARAM_GROUP_START` / `PARAM_ADD` macros with `PARAM_UINT8`, `PARAM_INT8`, `PARAM_UINT16`,
  `PARAM_FLOAT` and `PARAM_PERSISTENT`.

What was verified here, without an ARM toolchain: `combat.c` passes a host compiler's syntax check
against the headers of both bases, and `combatEffect` compiled on the host with stubbed parameters
shows the patterns above (12, 8, 6, 9 and 1 LEDs for 1, 2/3, 1/2, 33/45 and 1/12, both
orientations, the 150 ms flash per attack). The firmware build and the bench test of milestone F
(team colours, LED counts, orientation against body +x, the flash) are still to do on a drone.

## Applying it

```bash
cd ~/pjw/CrazySim/crazyflie-firmware            # The fork at 6a4d2d00, or a fresh clone of it
git apply /path/to/crazyflow_experiments/combat/firmware/combat_led.diff
make cf2_defconfig && make -j                    # With the LED ring deck driver enabled
cfloader flash build/cf2.bin stm32-fw -w <radio uri>
```

On an upstream bitcraze checkout (2025.12 or newer) apply `combat_led_upstream_d794c5ca.diff`
instead.
