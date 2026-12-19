#!/usr/bin/env python3
"""Deny Task launches that inherit a coordinator or missing workspace pin."""

from __future__ import annotations

import re
import sys

from hooklib import COORDINATOR, WORKTREE_PREFIX, deny, read_stdin, workspace_root

WORKSPACE_RE = re.compile(
    r"(?:assigned workspace|workspace)\s*[:=]\s*(\S+)",
    re.IGNORECASE,
)


def assigned_workspace(task: str) -> str:
    match = WORKSPACE_RE.search(task)
    if not match:
        return ""
    return match.group(1).strip("`'\"")


def main() -> int:
    from hooklib import allow

    payload = read_stdin()
    root = workspace_root(payload)
    task = str(payload.get("task") or "")
    assigned = assigned_workspace(task)

    if root.startswith(WORKTREE_PREFIX):
        allow()
        return 0

    if root in {"", "none", "main"} or root == COORDINATOR:
        if assigned.startswith(WORKTREE_PREFIX) or (
            assigned and assigned != COORDINATOR and assigned.startswith("/")
        ):
            allow()
            return 0
        deny(
            "Task subagents need an explicit assigned workspace.",
            "Do not launch Task subagents that inherit the coordinator workspace. Open a session whose workspace is the assigned worktree or private research tree. Put 'Assigned workspace: /absolute/path' in the task if a Task launch is unavoidable.",
        )
        return 0

    allow()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.stderr.write(f"subagent-start hook error: {exc}\n")
        raise SystemExit(2)
