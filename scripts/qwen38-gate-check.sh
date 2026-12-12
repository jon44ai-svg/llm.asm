#!/bin/sh
# qwen38-gate-check.sh — prerequisite / hardware gate for Qwen3.8 / Qwen4.
#
# Implements docs/cpu-inference/future-qwen38-qwen4.md §4 (verbatim spirit):
#   1. Does a runnable *main* GGUF exist yet? (mmproj-* and mtp-* excluded)
#   2. Real free RAM (WSL `free -g` lies less than df; still reported raw)
#   3. Real C: free space via Windows PowerShell interop (WSL df lies)
# then prints a GO/NO-GO verdict against the §3 gates:
#   >=10 GiB RAM  Qwen3.8-27B @ UD-IQ1_S (smallest published quant, 6.19 GB)
#   >=24 GiB RAM  Qwen3.8-27B @ UD-Q4_K_M (16.56 GB, "the quant you would want")
#   >=32 GiB RAM  Qwen4-35B-A3B @ Q4 (~20 GB est., no GGUF published to measure)
#   plus: a main GGUF must exist for the target model.
# §4 gate line: "only proceed if a main GGUF exists AND free RAM is at least
# the gate in §3 plus ~2 GiB headroom" — reported as a separate headroom leg;
# the §3 verdict itself is banked on the §3 minimum (documented in the
# dated gate report). NO model downloads: HF tree-API GETs only.
#
# Exit status: 0 = GO for at least the smallest gated target
#              1 = NO-GO (gate(s) failed on known facts)
#              2 = UNKNOWN (a leg that decides the verdict could not be
#                  measured, e.g. network down — RAM/disk legs still print)
# Never crashes on a missing powershell.exe / failed curl: that leg prints
# UNAVAILABLE / UNKNOWN and the script continues.
#
# Usage: scripts/qwen38-gate-check.sh [--help]

set -u

PS_EXE="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
HF_API="https://huggingface.co/api/models"

# §3 gates (GiB of usable RAM). §4 headroom is +2 GiB on top of these.
GATE_SMALLEST=10
GATE_27B_Q4KM=24
GATE_QWEN4_Q4=32
HEADROOM=2

case "${1:-}" in
    -h|--help)
        sed -n '2,/^set -u/p' "$0" | sed 's/^# \{0,1\}//; /^set -u/d' | head -n 40
        exit 0 ;;
esac

say()  { printf '%s\n' "$*"; }
hdr()  { printf '\n== %s ==\n' "$*"; }

now_iso=$(date -u '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null || echo 'unknown-time')
say "qwen38-gate-check — Qwen3.8 / Qwen4 prerequisite gate (future-qwen38-qwen4.md §3/§4)"
say "checked_at: $now_iso"
say "worktree: $(pwd 2>/dev/null || echo unknown)"

# ---------------------------------------------------------------------------
# Leg 1: main-GGUF existence via the HF tree API.
# Prints every main GGUF (size + path) or NONE. Excluded, per §1/§4:
#   mmproj-*  (vision projector, not a runnable text model)
#   mtp-*     (multi-token-prediction head only, not a main model)
# The 27B repo is listed as a control: its main quants exist today (§1),
# so the same filter demonstrably finds files when they are present.
# ---------------------------------------------------------------------------
hf_list() {
    # $1 = repo id. Sets: hf_found (yes|no|unknown), hf_body (temp file path)
    hf_repo=$1
    hf_found=no
    hf_body=$(mktemp 2>/dev/null) || hf_body="/tmp/qwen38-gate-$$.json"
    hf_url="$HF_API/$hf_repo/tree/main"
    if ! command -v curl >/dev/null 2>&1; then
        say "  $hf_repo: UNKNOWN (curl not found)"
        hf_found=unknown; rm -f "$hf_body"; return
    fi
    if ! curl -fsSL --max-time 30 -o "$hf_body" "$hf_url" 2>/dev/null; then
        say "  $hf_repo: UNKNOWN (tree API unreachable: $hf_url)"
        hf_found=unknown; rm -f "$hf_body"; return
    fi
    if ! command -v python3 >/dev/null 2>&1; then
        say "  $hf_repo: UNKNOWN (python3 not found; raw tree at $hf_url)"
        hf_found=unknown; rm -f "$hf_body"; return
    fi
    say "  $hf_repo"
    say "    tree: $hf_url"
    if python3 - "$hf_body" <<'PYEOF'
import json, sys
try:
    entries = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print(f"    UNKNOWN (unparseable tree JSON: {exc})")
    sys.exit(3)
ggufs = [e for e in entries if str(e.get("path", "")).lower().endswith(".gguf")]
main = [e for e in ggufs
        if "mmproj" not in e["path"].lower()
        and "mtp-" not in e["path"].lower()]
for e in sorted(main, key=lambda x: x.get("size", 0)):
    print(f"    {e.get('size', 0)/1e9:.2f}GB {e['path']}")
if not main:
    for e in sorted(ggufs, key=lambda x: x.get("size", 0)):
        print(f"    (excluded) {e.get('size', 0)/1e9:.2f}GB {e['path']}")
    print("    NONE")
sys.exit(0 if main else 1)
PYEOF
    then
        hf_found=yes
    else
        rc=$?
        if [ "$rc" -eq 3 ]; then hf_found=unknown; else hf_found=no; fi
    fi
    rm -f "$hf_body"
}

hdr "1. Main GGUF existence (HF tree API, mmproj-*/mtp-* excluded — §1/§4)"
qwen4_main=unknown; flash_main=unknown; q38_27b_main=unknown
hf_list "unsloth/Qwen4-35B-A3B-GGUF";       qwen4_main=$hf_found
hf_list "unsloth/Qwen3.8-Flash-Next-GGUF"; flash_main=$hf_found
hf_list "unsloth/Qwen3.8-27B-GGUF";        q38_27b_main=$hf_found
say "  control check: Qwen3.8-27B main quants found on the same filter:"
say "    $q38_27b_main (yes = filter works; the two repos above genuinely lack a main GGUF)"

# ---------------------------------------------------------------------------
# Leg 2: free RAM (WSL `free -g`).
# ---------------------------------------------------------------------------
hdr "2. RAM (free -g — WSL view)"
ram_total_gib=""; ram_avail_gib=""
if command -v free >/dev/null 2>&1; then
    free -g || true
    # Columns ($1='Mem:'): $2 total, $3 used, $4 free, $5 shared,
    # $6 buff/cache, $7 available. §3/§4 gate on AVAILABLE RAM, not cache.
    ram_total_gib=$(free -g 2>/dev/null | awk 'NR==2{print $2}')
    ram_avail_gib=$(free -g 2>/dev/null | awk 'NR==2{print $7}')
    free -m 2>/dev/null | sed -n '2p' | sed 's/^/  /' || true
else
    say "  UNAVAILABLE (free not found)"
fi
case "$ram_avail_gib" in
    ''|*[!0-9]*) ram_avail_gib="" ;;
esac
case "$ram_total_gib" in
    ''|*[!0-9]*) ram_total_gib="" ;;
esac
if [ -n "$ram_total_gib" ]; then
    say "  RAM total=${ram_total_gib} GiB available=${ram_avail_gib:-?} GiB (free -g)"
fi

# ---------------------------------------------------------------------------
# Leg 3: real C: free space via PowerShell interop. Guarded: absent or
# unreachable powershell.exe prints UNAVAILABLE and never crashes the run.
# ---------------------------------------------------------------------------
hdr "3. Disk — real C: free space (Windows volume; WSL df lies — §4)"
c_free_gib=""
if [ -x "$PS_EXE" ]; then
    ps_out=$(timeout 30 "$PS_EXE" -NoProfile -Command \
        '"C: free = {0:N1} GB" -f ((Get-PSDrive C).Free/1GB)' 2>/dev/null) && ps_rc=0 || ps_rc=$?
    if [ "$ps_rc" -eq 0 ] && [ -n "$ps_out" ]; then
        say "  $ps_out"
        c_free_gib=$(printf '%s' "$ps_out" | sed -n 's/.*free = \([0-9.]*\) GB.*/\1/p')
    else
        say "  UNAVAILABLE (powershell.exe present but Get-PSDrive failed)"
    fi
else
    say "  UNAVAILABLE ($PS_EXE absent — not a WSL/Windows host?)"
fi
# WSL view as a secondary (knowingly unreliable per §4) cross-check.
if command -v df >/dev/null 2>&1; then
    say "  WSL df view (cross-check only, §4: WSL df lies):"
    df -h / /mnt/c 2>/dev/null | sed 's/^/    /' || true
fi

# ---------------------------------------------------------------------------
# Verdict vs §3 gates (+ §4 "main GGUF exists" and "+2 GiB headroom" legs).
# ---------------------------------------------------------------------------
hdr "4. Verdict vs §3 gates (RAM >= gate GiB; main GGUF must exist)"
verdict_for() {
    # $1 label, $2 gate GiB, $3 main-exists (yes|no|unknown)
    if [ "$3" = "unknown" ]; then
        printf '  %-44s gate >=%s GiB  main-GGUF=UNKNOWN -> UNKNOWN\n' "$1" "$2"
        return
    fi
    if [ "$3" = "no" ]; then
        printf '  %-44s gate >=%s GiB  main-GGUF=NONE    -> NO-GO (no main GGUF, §7.1 not met)\n' "$1" "$2"
        return
    fi
    if [ -z "$ram_avail_gib" ]; then
        printf '  %-44s gate >=%s GiB  main-GGUF=yes RAM=UNKNOWN -> UNKNOWN\n' "$1" "$2"
        return
    fi
    if [ "$ram_avail_gib" -ge "$2" ]; then
        printf '  %-44s gate >=%s GiB  main-GGUF=yes avail=%s GiB -> GO\n' "$1" "$2" "$ram_avail_gib"
    else
        printf '  %-44s gate >=%s GiB  main-GGUF=yes avail=%s GiB -> NO-GO (RAM)\n' "$1" "$2" "$ram_avail_gib"
    fi
}
if [ "$q38_27b_main" = "unknown" ]; then
    say "  Qwen3.8-27B @ UD-IQ1_S (6.19GB)          gate >=${GATE_SMALLEST} GiB  main-GGUF=UNKNOWN -> UNKNOWN"
else
    verdict_for "Qwen3.8-27B @ UD-IQ1_S (6.19GB)" "$GATE_SMALLEST" "$q38_27b_main"
fi
if [ "$q38_27b_main" = "unknown" ]; then
    say "  Qwen3.8-27B @ UD-Q4_K_M (16.56GB)         gate >=${GATE_27B_Q4KM} GiB  main-GGUF=UNKNOWN -> UNKNOWN"
else
    verdict_for "Qwen3.8-27B @ UD-Q4_K_M (16.56GB)" "$GATE_27B_Q4KM" "$q38_27b_main"
fi
verdict_for "Qwen4-35B-A3B @ Q4 (~20GB est.)" "$GATE_QWEN4_Q4" "$qwen4_main"
say "  Qwen3.8-Flash-Next (gate unknown, §3)     main-GGUF=$flash_main (no §3 RAM gate exists to pass)"
if [ -n "$ram_avail_gib" ]; then
    say "  §4 headroom leg: proceed only at gate+${HEADROOM} GiB (avail=${ram_avail_gib} GiB):"
    say "    smallest-quant-with-headroom >= $((GATE_SMALLEST + HEADROOM)) GiB, 27B-Q4_K_M >= $((GATE_27B_Q4KM + HEADROOM)) GiB, Qwen4-Q4 >= $((GATE_QWEN4_Q4 + HEADROOM)) GiB"
fi
if [ -n "$c_free_gib" ]; then
    say "  C: free = ${c_free_gib} GB (disk gates §3: >=7GB smallest, >=17GB 27B-Q4_K_M, >=21GB Qwen4-Q4)"
else
    say "  C: free = UNKNOWN (disk leg unavailable; §3 disk gates cannot be checked)"
fi

# Any GO at all?
any_go=no; any_unknown=no
for v in "$q38_27b_main" "$qwen4_main"; do
    [ "$v" = "unknown" ] && any_unknown=yes
done
if [ "$q38_27b_main" = "yes" ] && [ -n "$ram_avail_gib" ] && [ "$ram_avail_gib" -ge "$GATE_SMALLEST" ]; then
    any_go=yes
fi
if [ "$qwen4_main" = "yes" ] && [ -n "$ram_avail_gib" ] && [ "$ram_avail_gib" -ge "$GATE_QWEN4_Q4" ]; then
    any_go=yes
fi

hdr "5. Overall"
if [ "$any_go" = "yes" ]; then
    say "VERDICT: GO — at least one gated target clears its §3 RAM gate with a main GGUF present."
    say "  (§4 also asks for gate+${HEADROOM} GiB headroom and §3 disk space before downloading.)"
    exit 0
fi
if [ "$any_unknown" = "yes" ] || [ -z "$ram_avail_gib" ]; then
    # Honest UNKNOWN only when the unknown leg could change the answer.
    # If every target already fails on a *known* leg (no main GGUF / RAM
    # known below every gate), the verdict is NO-GO, not UNKNOWN.
    known_fail=yes
    if [ -z "$ram_avail_gib" ]; then known_fail=no; fi
    if [ "$qwen4_main" = "unknown" ]; then known_fail=no; fi
    if [ "$q38_27b_main" = "unknown" ]; then known_fail=no; fi
    if [ "$known_fail" = "no" ]; then
        say "VERDICT: UNKNOWN — network/RAM leg unavailable; RAM and disk legs above are the measured facts."
        say "  Re-run when the HF tree API is reachable; do not treat UNKNOWN as permission to download."
        exit 2
    fi
fi
say "VERDICT: NO-GO — no gated target clears its §3 gate on this host today."
say "  (§3: >=${GATE_SMALLEST} GiB smallest quant / >=${GATE_27B_Q4KM} GiB 27B-Q4_K_M / >=${GATE_QWEN4_Q4} GiB Qwen4-Q4, plus a main GGUF must exist.)"
exit 1
