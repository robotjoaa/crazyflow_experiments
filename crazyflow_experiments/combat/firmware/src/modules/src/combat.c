/**
 * ,---------,       ____  _ __
 * |  ,-^-,  |      / __ )(_) /_______________ _____  ___
 * | (  O  ) |     / __  / / __/ ___/ ___/ __ `/_  / / _ \
 * | / ,--´  |    / /_/ / / /_/ /__/ /  / /_/ / / /_/  __/
 *    +------`   /_____/_/\__/\___/_/   \__,_/ /___/\___/
 *
 * Crazyflie control firmware
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, in version 3.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 *
 * combat.c: State of a unit in the Crazyflow drone combat experiment, for the LED ring.
 *
 * The off-board game owns the combat state and writes it here as parameters: the team, the share
 * of hit points left and a counter of the unit's attacks. Effect 19 of the LED ring deck
 * (ledring12.c, combatEffect) shows them. Nothing here feeds back into flight; the LEDs only
 * display what the game decided.
 */

#include <stdint.h>

#include "param.h"

static uint8_t team = 0;            // 0 ally (blue), 1 enemy (red)
static float hp = 1.0f;             // Share of hit points left in [0, 1]; 0 is dead, ring dark
static uint16_t attackCount = 0;    // Any change flashes the headlight: one attack
static uint16_t flashMs = 150;      // Headlight on-time per attack, ms
static uint8_t ledHeading = 0;      // Index of the LED at the drone's heading, 12 o'clock
static int8_t ledClockwise = 1;     // +1 if increasing index runs clockwise viewed from above
static uint8_t brightness = 0x40;   // Level of the team colour, 0..255

uint8_t combatTeam(void) { return team; }
float combatHp(void) { return hp; }
uint16_t combatAttackCount(void) { return attackCount; }
uint16_t combatFlashMs(void) { return flashMs; }
uint8_t combatLedHeading(void) { return ledHeading; }
int8_t combatLedClockwise(void) { return ledClockwise; }
uint8_t combatBrightness(void) { return brightness; }

/**
 * State of a unit in the Crazyflow drone combat experiment, shown by effect 19 of the LED ring
 * deck (`ring.effect = 19`).
 */
PARAM_GROUP_START(combat)

/**
 * @brief Team of the unit: 0 ally (blue), 1 enemy (red)
 */
PARAM_ADD(PARAM_UINT8, team, &team)

/**
 * @brief Share of hit points left in [0, 1]: ceil(12 * hp) LEDs lit, 0 dark (dead)
 */
PARAM_ADD(PARAM_FLOAT, hp, &hp)

/**
 * @brief Attack counter: any change flashes the headlight for `flashMs`
 */
PARAM_ADD(PARAM_UINT16, attackCount, &attackCount)

/**
 * @brief Headlight on-time per attack in ms (default: 150)
 */
PARAM_ADD(PARAM_UINT16, flashMs, &flashMs)

/**
 * @brief Index of the LED at the drone's heading, 12 o'clock (default: 0)
 */
PARAM_ADD(PARAM_UINT8 | PARAM_PERSISTENT, ledHeading, &ledHeading)

/**
 * @brief +1 if increasing LED index runs clockwise viewed from above, -1 otherwise (default: 1)
 */
PARAM_ADD(PARAM_INT8 | PARAM_PERSISTENT, ledClockwise, &ledClockwise)

/**
 * @brief Level of the team colour, 0..255 (default: 64)
 */
PARAM_ADD(PARAM_UINT8, brightness, &brightness)

PARAM_GROUP_STOP(combat)
