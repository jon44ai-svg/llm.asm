#!/usr/bin/env python3
"""Keep agent-host transcripts out of sandboxed file reads."""

from __future__ import annotations

import sys

from hooklib import AGENT_HOST_PREFIX, allow, deny, read_stdin


def main() -> int:
    payload = read_stdin()
    path = str(payload.get("file_path") or "")
    if path.startswith(AGENT_HOST_PREFIX):
        deny(
            "Agent-host files are outside the sandbox audit path.",
            "Copy needed transcripts into the workspace tmp/ tree first. Do not read /home/jon/.grok/agent-host-daemon from a worker.",
        )
        return 0
    allow()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.stderr.write(f"before-read-file hook error: {exc}\n")
        raise SystemExit(2)
