#!/usr/bin/env python3
"""Deny Shell required_permissions that disable the sandbox."""

from __future__ import annotations

import sys

from hooklib import allow, deny, env_flag, read_stdin


def permissions_of(tool_input: object) -> list[str]:
    if not isinstance(tool_input, dict):
        return []
    raw = tool_input.get("required_permissions") or tool_input.get("requiredPermissions") or []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(item) for item in raw]
    return []


def main() -> int:
    payload = read_stdin()
    tool_name = str(payload.get("tool_name") or "")
    if tool_name and tool_name != "Shell":
        allow()
        return 0
    perms = permissions_of(payload.get("tool_input"))
    if "all" in perms and not env_flag("LLM_ASM_EMERGENCY_ALL"):
        deny(
            "Sandbox policy denies required_permissions=['all'].",
            "Do not recover with all. Record the sandbox miss and ask for the matching named capability: workspace, network-hf, host-telemetry, windows-probe, device-gpu, or download-weights. Emergency all requires the user to set LLM_ASM_EMERGENCY_ALL=1.",
        )
        return 0
    allow()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # failClosed hooks must not fail open
        sys.stderr.write(f"pre-tool-use hook error: {exc}\n")
        raise SystemExit(2)
