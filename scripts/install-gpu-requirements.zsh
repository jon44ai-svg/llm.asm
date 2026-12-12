#!/usr/bin/env zsh
# Installs apt packages for the Vulkan GPU probe (plan.md Phase 1).
# Tracks what this run newly installs in scripts/.gpu-apt-installed.txt
# so scripts/uninstall-gpu-requirements.zsh can remove exactly that.
# Re-runnable: already-installed packages are not re-tracked.
set -euo pipefail

SCRIPT_PATH=${0:A}
REPO_ROOT=${SCRIPT_PATH:h:h}
cd "${REPO_ROOT}"

APT_PACKAGES=(
  libvulkan-dev
  vulkan-tools
  mesa-vulkan-drivers
  glslang-tools
)

STATE_FILE="${REPO_ROOT}/scripts/.gpu-apt-installed.txt"

print "About to install apt packages: ${APT_PACKAGES[*]}"
print "Newly installed packages will be recorded in ${STATE_FILE}."

# Snapshot the installed set before installing, so only the delta is tracked.
# mesa-vulkan-drivers is already installed on this WSL2 host (2026-11-27),
# so it will not appear in the delta and will not be removed on uninstall.
BEFORE=$(mktemp)
AFTER=$(mktemp)
trap 'rm -f "${BEFORE}" "${AFTER}"' EXIT
dpkg-query -W -f '${Package}\n' 2>/dev/null | LC_ALL=C sort -u > "${BEFORE}"

sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -- "${APT_PACKAGES[@]}"

dpkg-query -W -f '${Package}\n' 2>/dev/null | LC_ALL=C sort -u > "${AFTER}"
NEWLY=$(comm -13 "${BEFORE}" "${AFTER}")

if [[ -n "${NEWLY}" ]]; then
  print "Newly installed by this run:"
  print "${NEWLY}"
  print "${NEWLY}" >> "${STATE_FILE}"
  LC_ALL=C sort -u -o "${STATE_FILE}" "${STATE_FILE}"
else
  print "No new apt packages were installed (all already present)."
fi

print "Installed. Verify with:"
print "  vulkaninfo --summary"
print "  glslangValidator --version"
