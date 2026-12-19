#!/usr/bin/env python3
"""Fail-closed shell policy for llm.asm."""

from __future__ import annotations

import re
import sys

from hooklib import AGENT_HOST_PREFIX, PS_MARKERS, allow, deny, env_flag, read_stdin

WEIGHT_SUFFIXES = (
    ".safetensors",
    ".gguf",
    ".bin",
    ".pt",
    ".ckpt",
    ".onnx",
    ".npz",
)
METADATA_NAMES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "readme.md",
    "README.md",
}
HELPER_OK = (
    "scripts/windows-probe.sh",
    "scripts/host-telemetry.sh",
    ".cursor/hooks/",
)


def lowered(command: str) -> str:
    return command.lower()


def uses_helper(command: str) -> bool:
    return any(marker in command for marker in HELPER_OK)


def raw_windows_shell(command: str) -> bool:
    text = lowered(command)
    if uses_helper(command):
        return False
    return any(marker in text for marker in PS_MARKERS)


def recursive_windows_walk(command: str) -> bool:
    text = lowered(command)
    if "get-childitem" not in text and "gci " not in text:
        return False
    if "-recurse" not in text and " -r " not in text:
        return False
    needles = (
        "program files",
        "c:\\users",
        "c:/users",
        "$env:userprofile",
        "$home",
    )
    return any(needle in text for needle in needles)


def agent_host_read(command: str) -> bool:
    return AGENT_HOST_PREFIX in command


def host_terminal_dump(command: str) -> bool:
    return bool(
        re.search(
            r"/home/jon/\.grok/agent-host-daemon/.*/terminals/\*\.txt",
            command,
        )
    )


def weight_download(command: str) -> bool:
    text = lowered(command)
    if "hf download" not in text and "huggingface-cli download" not in text:
        return False
    if env_flag("LLM_ASM_USER_DOWNLOAD_WEIGHTS"):
        return False
    tokens = re.findall(r"[^\s]+", command)
    files = [tok.strip("'\"") for tok in tokens if not tok.startswith("-")]
    # Drop the hf/huggingface-cli download words and repo id.
    names = []
    seen_download = False
    skip_next_repo = False
    for tok in files:
        low = tok.lower()
        if low in {"hf", "huggingface-cli"}:
            continue
        if low == "download":
            seen_download = True
            skip_next_repo = True
            continue
        if not seen_download:
            continue
        if skip_next_repo:
            skip_next_repo = False
            continue
        names.append(tok)
    if not names:
        return True
    for name in names:
        base = name.rsplit("/", 1)[-1]
        if base in METADATA_NAMES or base.lower() in {n.lower() for n in METADATA_NAMES}:
            continue
        if any(base.lower().endswith(suf) for suf in WEIGHT_SUFFIXES):
            return True
        # Unknown file: treat as quota/weight unless it looks like metadata.
        if "." in base and not base.lower().endswith((".json", ".md", ".txt", ".jinja")):
            return True
    return False


def main() -> int:
    payload = read_stdin()
    command = str(payload.get("command") or "")
    if raw_windows_shell(command):
        deny(
            "Raw Windows PowerShell is denied.",
            "Use scripts/windows-probe.sh for C: free space, known Test-Path checks, vulkaninfo.exe --summary, or nasm version. Ask for windows-probe if the helper is unavailable.",
        )
        return 0
    if recursive_windows_walk(command):
        deny(
            "Recursive Windows profile or Program Files walks are denied.",
            "Use scripts/windows-probe.sh exact-path checks. Do not search C:\\Program Files or the Windows user profile.",
        )
        return 0
    if agent_host_read(command) or host_terminal_dump(command):
        deny(
            "Agent-host transcripts and host-wide terminal dumps are denied inside the sandbox.",
            "Copy needed transcripts into the workspace first. Read only this session's terminal metadata.",
        )
        return 0
    if weight_download(command):
        deny(
            "Weight or GGUF download requires a user download-weights grant.",
            "Only the user may grant download-weights by setting LLM_ASM_USER_DOWNLOAD_WEIGHTS=1 after a real C: size check. Metadata filenames may be fetched when the task asks for research.",
        )
        return 0
    allow()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.stderr.write(f"before-shell hook error: {exc}\n")
        raise SystemExit(2)
