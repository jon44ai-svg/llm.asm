#!/usr/bin/env zsh
# Re-runnable Ubuntu/Debian (WSL2) installer for llm.asm build and test tools.
# Does not build, boot QEMU, clone, or download models or datasets.
# torch is resolved from the PyTorch CPU index so the CUDA wheel is not used.
set -euo pipefail

SCRIPT_PATH=${0:A}
REPO_ROOT=${SCRIPT_PATH:h:h}
cd "${REPO_ROOT}"

APT_PACKAGES=(
  nasm
  binutils
  qemu-system-x86
  curl
  python3
  ca-certificates
  grub-pc-bin
  grub-efi-amd64-bin
  grub-common
  mtools
  xorriso
)

# numpy: export_weights.py, test_math.py, verify_ref.py, verify_train_ref.py
# torch: verify_train_ref.py; verify_ref.py --compare-pt
# transformers: verify_ref.py --compare-pt
# huggingface_hub: Phase 1 README `hf download` (not imported by the scripts)
# pillow: verify_os.py capture_vga_screenshot (PIL), including the default run
PY_PACKAGES=(
  numpy
  torch
  transformers
  huggingface_hub
  pillow
)

CPU_TORCH_INDEX="https://download.pytorch.org/whl/cpu"

print "About to install apt packages: ${APT_PACKAGES[*]}"
print "About to install Python packages into ${REPO_ROOT}/.venv with uv: ${PY_PACKAGES[*]}"
print "torch is installed from the PyTorch CPU index (${CPU_TORCH_INDEX})."

sudo apt-get update && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -- "${APT_PACKAGES[@]}"

UV_BIN_DIR="${HOME}/.local/bin"
if [[ -x "${UV_BIN_DIR}/uv" ]]; then
  export PATH="${UV_BIN_DIR}:${PATH}"
  rehash
fi

if ! command -v uv >/dev/null 2>&1; then
  print "uv is not on PATH. Installing it for the current user with the Astral installer."
  export UV_INSTALL_DIR="${UV_BIN_DIR}"
  mkdir -p "${UV_INSTALL_DIR}"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${UV_INSTALL_DIR}:${PATH}"
  rehash
fi

if ! command -v uv >/dev/null 2>&1; then
  print -u2 "uv is still not on PATH. Expected ${UV_BIN_DIR}/uv."
  exit 1
fi

VENV_PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${VENV_PYTHON}" ]]; then
  print "Creating ${REPO_ROOT}/.venv with uv."
  uv venv "${REPO_ROOT}/.venv" --python python3
else
  print "Reusing existing ${REPO_ROOT}/.venv."
fi

# first-index: torch is taken from the CPU index; other packages fall through to PyPI.
uv pip install \
  --python "${VENV_PYTHON}" \
  --index-url "${CPU_TORCH_INDEX}" \
  --extra-index-url "https://pypi.org/simple" \
  --index-strategy first-index \
  "${PY_PACKAGES[@]}"

print "Installed. Run a script with:"
print "  uv run --python .venv/bin/python scripts/test_math.py"
print "or:"
print "  source .venv/bin/activate"
print "Hugging Face CLI (this script does not download a model): ${REPO_ROOT}/.venv/bin/hf"
