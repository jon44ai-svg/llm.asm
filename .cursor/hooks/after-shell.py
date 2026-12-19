#!/usr/bin/env python3
"""Append a local command ledger. This is a record, not a product control."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

from hooklib import read_stdin, workspace_root


def main() -> int:
    payload = read_stdin()
    root = workspace_root(payload) or os.getcwd()
    ledger_dir = os.path.join(root, "tmp")
    os.makedirs(ledger_dir, exist_ok=True)
    ledger = os.path.join(ledger_dir, "command-ledger.jsonl")
    row = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "conversation_id": payload.get("conversation_id"),
        "workspace": root,
        "command": payload.get("command"),
        "sandbox": payload.get("sandbox"),
        "duration_ms": payload.get("duration"),
        "requested_permissions": payload.get("required_permissions"),
        "granted_capabilities": None,
        "exit_code": payload.get("exit_code"),
        "files_written": None,
        "hook_event_name": payload.get("hook_event_name"),
    }
    with open(ledger, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.stderr.write(f"after-shell hook error: {exc}\n")
        raise SystemExit(0)
