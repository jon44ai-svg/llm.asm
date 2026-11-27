#!/usr/bin/env zsh
# Undo scripts/install-requirements.zsh.
# dpkg-query before that installer had run (2026-11-27) showed these already
# installed, so this script does not remove them:
#   binutils, curl, python3, ca-certificates
# uv in ~/.local/bin is left in place; it may have been installed earlier.
set -euo pipefail

SCRIPT_PATH=${0:A}
REPO_ROOT=${SCRIPT_PATH:h:h}
cd "${REPO_ROOT}"

# Absent before the installer. apt-get --autoremove drops deps it pulled in.
APT_PACKAGES=(
  nasm
  qemu-system-x86
  grub-pc-bin
  grub-efi-amd64-bin
  grub-common
  mtools
  xorriso
)

TO_REMOVE=()
for pkg in "${APT_PACKAGES[@]}"; do
  status=$(dpkg-query -W -f '${Status}' "${pkg}" 2>/dev/null || true)
  if [[ "${status}" == "install ok installed" ]]; then
    TO_REMOVE+=("${pkg}")
  fi
done

if (( ${#TO_REMOVE} )); then
  print "Removing apt packages: ${TO_REMOVE[*]}"
  sudo DEBIAN_FRONTEND=noninteractive apt-get remove -y --autoremove -- "${TO_REMOVE[@]}"
else
  print "None of the installer-added apt packages are installed."
fi

if [[ -d "${REPO_ROOT}/.venv" ]]; then
  print "Removing ${REPO_ROOT}/.venv"
  rm -rf "${REPO_ROOT}/.venv"
fi
