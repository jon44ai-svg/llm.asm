"""Shared helpers for llm.asm sandbox hooks."""

from __future__ import annotations

import json
import os
import sys
from typing import Any


COORDINATOR = "/home/jon/code/withcursor/llm.asm"
WORKTREE_PREFIX = "/home/jon/.grok/worktrees/llm.asm/"
AGENT_HOST_PREFIX = "/home/jon/.grok/agent-host-daemon/"
PS_MARKERS = (
    "powershell.exe",
    "powershell ",
    "pwsh.exe",
    "pwsh ",
)


def read_stdin() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("hook input must be a JSON object")
    return data


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")


def allow() -> None:
    emit({"permission": "allow"})


def deny(user_message: str, agent_message: str) -> None:
    emit(
        {
            "permission": "deny",
            "user_message": user_message,
            "agent_message": agent_message,
        }
    )


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip() in {"1", "true", "yes", "on"}


def workspace_root(payload: dict[str, Any]) -> str:
    roots = payload.get("workspace_roots") or []
    if isinstance(roots, list) and roots:
        return str(roots[0]).rstrip("/")
    cwd = payload.get("cwd")
    return str(cwd).rstrip("/") if cwd else ""
