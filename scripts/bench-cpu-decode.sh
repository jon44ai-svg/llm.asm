#!/bin/sh
# Repeatable CPU decode benchmark for build/asm-llm.
#
# Usage: scripts/bench-cpu-decode.sh [-m model] [-p prompt] [-n tokens] [-r reps] [threads...]
# Defaults: models/qwen3-0.6b-q8_0.asmbin, the README cache prompt, 64 tokens, 3 reps,
# thread counts 1 2 3 4 6 8.
#
# Prints one TSV row per (threads, rep) plus a median per thread count. Medians are
# reported because this host runs as a hypervisor guest and single runs vary a lot.
set -eu

MODEL=models/qwen3-0.6b-q8_0.asmbin
PROMPT="Explain how a CPU cache works in 3 concise sentences."
NTOK=64
REPS=3
THREADS="1 2 3 4 6 8"

while getopts m:p:n:r:h opt; do
    case "$opt" in
        m) MODEL=$OPTARG ;;
        p) PROMPT=$OPTARG ;;
        n) NTOK=$OPTARG ;;
        r) REPS=$OPTARG ;;
        h) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] && THREADS=$*

BIN=build/asm-llm
[ -x "$BIN" ] || { echo "missing $BIN: run 'make inference' first" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing model: $MODEL" >&2; exit 1; }

printf 'threads\trep\tdecode_tok_s\tprefill_tok_s\tdecode_ms\n'
for t in $THREADS; do
    for r in $(seq 1 "$REPS"); do
        out=$("$BIN" -m "$MODEL" -p "$PROMPT" -n "$NTOK" -t "$t" 2>&1 | grep -E '^\[asm-llm\] (prefill|decode)')
        dec=$(printf '%s\n' "$out" | sed -n 's/.*decode : .* tok in .* ms (\([0-9.]*\) tok\/s.*/\1/p')
        pre=$(printf '%s\n' "$out" | sed -n 's/.*prefill: .* ms (\([0-9.]*\) tok\/s.*/\1/p')
        dms=$(printf '%s\n' "$out" | sed -n 's/.*decode : .* tok in \([0-9.]*\) ms.*/\1/p')
        [ -n "$dec" ] || { echo "failed to parse run t=$t r=$r" >&2; exit 1; }
        printf '%s\t%s\t%s\t%s\t%s\n' "$t" "$r" "$dec" "$pre" "$dms"
    done
done | tee /dev/stderr | awk -F'\t' '
    NR == 1 { next }
    { v[$1] = v[$1] " " $3; n[$1] = $1 }
    END {
        printf "\nthreads\tmedian_tok_s\tmin\tmax\n"
        for (t in v) {
            c = split(v[t], a, " ")
            for (i = 1; i <= c; i++) for (j = i + 1; j <= c; j++) if (a[j] + 0 < a[i] + 0) { x = a[i]; a[i] = a[j]; a[j] = x }
            med = (c % 2) ? a[(c + 1) / 2] : (a[c / 2] + a[c / 2 + 1]) / 2
            printf "%s\t%.2f\t%s\t%s\n", t, med, a[1], a[c]
        }
    }' | sort -n
