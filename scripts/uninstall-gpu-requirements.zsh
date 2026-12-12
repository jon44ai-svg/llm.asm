#!/usr/bin/env zsh
# Undo scripts/install-gpu-requirements.zsh.
# Removes only the packages recorded in scripts/.gpu-apt-installed.txt
# (the delta that installer actually added). Packages that were already
# installed before it ran (e.g. mesa-vulkan-drivers) are left in place.
set -euo pipefail

SCRIPT_PATH=${0:A}
REPO_ROOT=${SCRIPT_PATH:h:h}
cd "${REPO_ROOT}"

STATE_FILE="${REPO_ROOT}/scripts/.gpu-apt-installed.txt"

if [[ ! -f "${STATE_FILE}" ]]; then
  print "No tracked GPU apt packages found at ${STATE_FILE}."
  print "Nothing to remove."
  exit 0
fi

# Only remove packages still installed.
TO_REMOVE=()
while IFS= read -r pkg; do
  # Skip blank lines / comments.
  [[ -z "${pkg}" ]] && continue
  [[ "${pkg}" == \#* ]] && continue
  status=$(dpkg-query -W -f '${Status}' "${pkg}" 2>/dev/null || true)
  if [[ "${status}" == "install ok installed" ]]; then
    TO_REMOVE+=("${pkg}")
  fi
done < "${STATE_FILE}"

if (( ${#TO_REMOVE} )); then
  print "Removing tracked GPU apt packages: ${TO_REMOVE[*]}"
  sudo DEBIAN_FRONTEND=noninteractive apt-get remove -y --autoremove -- "${TO_REMOVE[@]}"
else
  print "None of the tracked GPU apt packages are currently installed."
fi

rm -f "${STATE_FILE}"
print "Removed ${STATE_FILE}."
