#!/usr/bin/env bash
set -euo pipefail

# Pixi sources activation scripts, so any exit aborts activation. That is exactly what we want on
# failure, since pixi then reports "failed to activate environment" and refuses to run the command.
# The success path must therefore fall through to the end instead of exiting. For the same reason
# this script uses `git -C` rather than `cd`, which would move the caller's working directory.

if [ -z "${PIXI_PROJECT_ROOT:-}" ]; then
  echo "[Setup Flightning] ERROR: not running inside a Pixi environment." >&2
  exit 1
fi

if [ ! -f "${PIXI_PROJECT_ROOT}/pixi.lock" ]; then
  echo "[Setup Flightning] ERROR: pixi environment is not properly set up." >&2
  exit 1
fi

FLIGHTNING_DIR="${PIXI_PROJECT_ROOT}/submodules/rpg_flightning"
PATCH_FILE="${PIXI_PROJECT_ROOT}/tools/flightning_grad_jvp.patch"

# Submodules carry a .git file pointing at the gitdir rather than a .git directory
if [ ! -e "${FLIGHTNING_DIR}/.git" ]; then
  echo "[Setup Flightning] ERROR: submodules/rpg_flightning is not checked out." >&2
  echo "[Setup Flightning] Run 'git submodule update --init submodules/rpg_flightning' first." >&2
  exit 1
fi

# Upstream returns the primal PRNG key as a tangent from the custom JVP rule of the quadrotor step,
# which makes every gradient through the dynamics fail. See the patch file for the details.
if git -C "${FLIGHTNING_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
  echo "[Setup Flightning] Gradient JVP patch already applied."
elif git -C "${FLIGHTNING_DIR}" apply --check "${PATCH_FILE}" 2>/dev/null; then
  echo "[Setup Flightning] Applying gradient JVP patch..."
  git -C "${FLIGHTNING_DIR}" apply "${PATCH_FILE}"
else
  echo "[Setup Flightning] ERROR: tools/flightning_grad_jvp.patch does not apply." >&2
  echo "[Setup Flightning] The submodule likely moved off the pinned commit. Refresh the patch." >&2
  exit 1
fi

echo "[Setup Flightning] Flightning is ready!"
