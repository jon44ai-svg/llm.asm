#!/usr/bin/env bash
# Run the bare-metal kernel in QEMU. The cmdline is read from a file so make
# never interpolates it into this shell. Double quote and apostrophe stay legal.
# Usage: scripts/os-run.sh <elf> <model> <smp> <ram> <cmdline-file>
set -euo pipefail

ELF="${1:?usage: os-run.sh <elf> <model> <smp> <ram> <cmdline-file>}"
MODEL="${2:?missing model}"
SMP="${3:?missing smp}"
RAM="${4:?missing ram}"
CMDLINE_FILE="${5:?missing cmdline file}"

if [[ ! -f "$CMDLINE_FILE" ]]; then
    echo "error: cmdline file not found: $CMDLINE_FILE" >&2
    exit 1
fi
CMDLINE="$(cat -- "$CMDLINE_FILE")"

reject_cmdline() {
    local s="$1" c
    local -a bad=( $'\n' $'\r' '`' '$' '\' ';' '#' '&' '|' '<' '>' '{' '}' '(' ')' )
    for c in "${bad[@]}"; do
        if [[ "$s" == *"$c"* ]]; then
            echo "error: cmdline contains a character that is special to the shell or to GRUB" >&2
            return 1
        fi
    done
}
reject_cmdline "$CMDLINE"

exec qemu-system-x86_64 -enable-kvm -cpu host -m "$RAM" -smp "$SMP" \
    -kernel "$ELF" -initrd "$MODEL" -append "$CMDLINE" -nographic
