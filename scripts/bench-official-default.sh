#!/bin/sh
# Default official benchmark profile (user budget: 120 s/model).
#
# Usage: scripts/bench-official-default.sh <model.gguf> [more.gguf...]
#   THREADS_LIST=2,4,8 (default)  REPS=3 (default)  BUDGET_S=120 (default)
#   PPL_CHUNKS=2 (default, 1 chunk ~= 8s at 0.6B)  OUT=<tsv path> (default stdout)
#
# Per model, serially on an idle host:
#   1. llama-bench throughput at 3 thread counts x 3 reps (pp512/tg128)
#      -> llama.cpp's own -r flag does the 3 reps in-process.
#   2. llama-perplexity on a bounded wikitext-2 valid slice (official quality proxy)
#   3. scripts/eval-small-models.sh 10-question smoke battery (NOT a ranking metric)
# Every component is wrapped in `timeout`; a timeout is recorded as TIMEOUT,
# never silently dropped. Host state (uptime/free) is printed first.
set -eu

BIN_DIR=${BIN_DIR:-$PWD/build/llama.cpp-bin/llama-b12816-bin-ubuntu-x64}
THREADS_LIST=${THREADS_LIST:-2,4,8}
REPS=${REPS:-3}
BUDGET_S=${BUDGET_S:-120}
PPL_CHUNKS=${PPL_CHUNKS:-2}
PPL_CTX=${PPL_CTX:-512}
PPL_SLICE_BYTES=${PPL_SLICE_BYTES:-32768}
OUT=${OUT:-}

[ -x "$BIN_DIR/llama-bench" ] || { echo "missing $BIN_DIR/llama-bench" >&2; exit 1; }
[ $# -ge 1 ] || { echo "usage: $0 <model.gguf> [more...]" >&2; exit 1; }

tsv() { # append one row
    if [ -n "$OUT" ]; then printf '%s\n' "$1" >> "$OUT"; else printf '%s\n' "$1"; fi
}

{
echo "=== host state (record with every result) ==="
uptime
free -m | sed -n '1,2p'
echo "threads=$THREADS_LIST reps=$REPS budget_s_per_model=$BUDGET_S ppl_chunks=$PPL_CHUNKS ppl_ctx=$PPL_CTX"
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} >&2

if [ -n "$OUT" ]; then
    printf 'model\tcomponent\tthreads_or_arg\tmetric\tvalue\tunit\tnote\n' > "$OUT"
fi

for MODEL in "$@"; do
    name=$(basename "$MODEL")
    [ -f "$MODEL" ] || { echo "missing model: $MODEL" >&2; continue; }
    t0=$(date +%s)
    echo "--- $name (budget ${BUDGET_S}s) ---" >&2
    # warm page cache for this model only
    cat "$MODEL" > /dev/null

    # 1. Throughput: llama-bench, one thread count per invocation, reps in-process.
    for T in $(printf '%s' "$THREADS_LIST" | tr ',' ' '); do
        raw=$(mktemp)
        if LD_LIBRARY_PATH="$BIN_DIR" timeout 45 "$BIN_DIR/llama-bench" \
            -m "$MODEL" -p 512 -n 128 -t "$T" -r "$REPS" -o md 2>/dev/null > "$raw"; then
            grep -E '^\| [a-z]' "$raw" | while IFS='|' read -r _model _size _params _backend _thr _test _tps _x; do
                test_name=$(printf '%s' "$_test" | tr -d ' ')
                val=$(printf '%s' "$_tps" | awk '{print $1}')
                sd=$(printf '%s' "$_tps" | awk '{print $3}')
                tsv "$name	llama-bench	$T	${test_name}_tok_s	$val	tok/s	sd=$sd reps=$REPS"
            done
        else
            tsv "$name	llama-bench	$T	throughput	TIMEOUT	-	45s timeout at ${T} threads"
        fi
        rm -f "$raw"
    done

    # 2. Perplexity (official proxy): bounded slice + chunk cap. 1 chunk ~8s at 0.6B.
    slice=$(mktemp)
    head -c "$PPL_SLICE_BYTES" data/ppl/wikitext-2-raw/wiki.valid.raw > "$slice" 2>/dev/null || true
    if [ -s "$slice" ]; then
        ppl_out=$(LD_LIBRARY_PATH="$BIN_DIR" timeout 40 "$BIN_DIR/llama-perplexity" \
            -m "$MODEL" -f "$slice" -c "$PPL_CTX" -t 4 --chunks "$PPL_CHUNKS" 2>&1 \
            | grep -E 'Final estimate' || true)
        if [ -n "$ppl_out" ]; then
            ppl=$(printf '%s' "$ppl_out" | sed -n 's/.*PPL = \([0-9.]*\).*/\1/p')
            tsv "$name	llama-perplexity	4	ppl	${ppl:-?}	ppl	wikitext2-valid slice chunks=$PPL_CHUNKS ctx=$PPL_CTX"
        else
            tsv "$name	llama-perplexity	4	ppl	TIMEOUT	-	40s timeout or no estimate"
        fi
    else
        tsv "$name	llama-perplexity	4	ppl	SKIP	-	corpus slice unavailable"
    fi
    rm -f "$slice"

    # 3. Smoke battery (correctness/format gate only; 10 questions, greedy).
    qa_out=$(mktemp)
    if timeout 60 scripts/eval-small-models.sh "$BIN_DIR" "$MODEL" > "$qa_out" 2>/dev/null; then
        pass=$(grep -c 'PASS' "$qa_out" || true)
        tsv "$name	eval-small-models	4	pass	$pass	count	10-question smoke battery (not a ranking metric)"
    else
        tsv "$name	eval-small-models	4	pass	TIMEOUT	-	60s timeout"
    fi
    rm -f "$qa_out"

    t1=$(date +%s)
    echo "--- $name done in $((t1-t0))s (budget ${BUDGET_S}s) ---" >&2
done

echo "=== DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >&2
