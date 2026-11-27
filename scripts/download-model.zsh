#!/usr/bin/env zsh
# Download the three files scripts/export_weights.py reads.
# Xet resumes files already present under the destination. Does not install packages.
# Usage: scripts/download-model.zsh [repo_id] [dest_dir]
set -euo pipefail

SCRIPT_PATH=${0:A}
REPO_ROOT=${SCRIPT_PATH:h:h}
cd "${REPO_ROOT}"

REPO_ID="${1:-Qwen/Qwen3-0.6B}"
DEST_DIR="${2:-models/qwen3-0.6b-bf16}"

# Xet is the fast path. Do not set HF_HUB_ENABLE_HF_TRANSFER; it conflicts with Xet.
export HF_XET_HIGH_PERFORMANCE=1

if [[ -x "${HOME}/.local/bin/uv" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

FILES=(config.json model.safetensors tokenizer.json)
HF_BIN="${REPO_ROOT}/.venv/bin/hf"
VENV_PYTHON="${REPO_ROOT}/.venv/bin/python"

if [[ -x "${HF_BIN}" ]]; then
  exec "${HF_BIN}" download "${REPO_ID}" "${FILES[@]}" --local-dir "${DEST_DIR}"
elif [[ -x "${VENV_PYTHON}" ]] && command -v uv >/dev/null 2>&1; then
  # Console script is huggingface_hub.cli.hf:main. The cli package has no __main__.
  # --no-project keeps uv from syncing or installing into this repo.
  exec uv run --no-project --python "${VENV_PYTHON}" -m huggingface_hub.cli.hf download "${REPO_ID}" "${FILES[@]}" --local-dir "${DEST_DIR}"
elif command -v hf >/dev/null 2>&1; then
  exec hf download "${REPO_ID}" "${FILES[@]}" --local-dir "${DEST_DIR}"
else
  print -u2 "hf is missing. Run scripts/install-requirements.zsh"
  exit 1
fi
