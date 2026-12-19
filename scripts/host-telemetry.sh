#!/bin/sh
# host-telemetry.sh — sandboxed host facts for llm.asm agents.
# Does not request extra permissions. Records errno instead of escalating.
#
# Usage: scripts/host-telemetry.sh
# Optional env:
#   LLM_ASM_SESSION_TERMINALS  directory of this session's terminal metadata

set -u

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
WIN="$ROOT/scripts/windows-probe.sh"

say() { printf '%s\n' "$*"; }

probe_path() {
    label=$1
    path=$2
    if [ -e "$path" ]; then
        say "$label=present path=$path"
        ls -ld "$path" 2>&1 | sed "s/^/$label_ls=/"
    else
        err=$(ls -ld "$path" 2>&1 || true)
        say "$label=absent_or_hidden path=$path detail=$err"
    fi
}

say "host_telemetry=begin"
say "workspace=$(pwd)"
say "sandbox=${CURSOR_SANDBOX:-unset}"
say "nproc=$(nproc 2>/dev/null || echo UNAVAILABLE)"

if [ -r /proc/meminfo ]; then
    say "meminfo_source=/proc/meminfo"
    awk '/MemTotal:|MemAvailable:|MemFree:|SwapTotal:|SwapFree:/ { printf "meminfo_%s=%s %s\n", $1, $2, $3 }' /proc/meminfo
else
    err=$(cat /proc/meminfo 2>&1 || true)
    say "meminfo=UNAVAILABLE detail=$err"
fi

if free_out=$(free -m 2>&1); then
    say "free_m<<EOF"
    printf '%s\n' "$free_out"
    say "EOF"
else
    say "free=UNAVAILABLE detail=$free_out"
fi

if [ -r /proc/loadavg ]; then
    say "loadavg=$(cat /proc/loadavg)"
elif up_out=$(uptime 2>&1); then
    say "uptime=$up_out"
else
    say "load=UNAVAILABLE detail=$up_out"
fi

say "df_wsl<<EOF"
df -h / /mnt/c 2>&1 || true
say "EOF"
say "disk_budget_note=WSL df / is not the model-download budget; use c_free"

if [ -x "$WIN" ]; then
    say "c_free<<EOF"
    "$WIN" c-free || true
    say "EOF"
else
    say "c_free=UNAVAILABLE reason=missing_windows_probe"
fi

probe_path dri /dev/dri
probe_path dxg /dev/dxg

term_dir=${LLM_ASM_SESSION_TERMINALS:-}
if [ -n "$term_dir" ] && [ -d "$term_dir" ]; then
    say "session_terminals=$term_dir"
    # Only this session directory; never glob the whole agent-host tree.
    find "$term_dir" -maxdepth 1 -type f -name '*.txt' 2>/dev/null | while read -r f; do
        say "terminal_file=$f"
        sed -n '1,8p' "$f" 2>/dev/null || true
    done
else
    say "session_terminals=UNAVAILABLE reason=not_copied_into_workspace_or_env_unset"
fi

say "host_telemetry=end"
