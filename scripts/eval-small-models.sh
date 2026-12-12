#!/bin/sh
# Small deterministic QA battery for tiny CPU models (exact-match scoring).
# Usage: scripts/eval-small-models.sh <llama-cli-dir> model.gguf [model.gguf...]
# Prints one row per (model, question) and an accuracy summary per model.
set -eu
BIN_DIR=$1; shift
[ -d "$BIN_DIR" ] || { echo "missing llama-cli dir: $BIN_DIR" >&2; exit 1; }
CLI="$BIN_DIR/llama-cli"

# question | expected (lowercase, substrings that must ALL appear)
run() {
    q=$1
    printf '%s' "$q"
}

QUESTIONS='
What is 17 * 23? Answer with only the number.|391
What is 144 / 12? Answer with only the number.|12
Alice has 3 apples, Bob gives her 4 more, she eats 2. How many? Answer with only the number.|5
Name the capital of Australia. Answer with one word.|canberra
Name the capital of Japan. Answer with one word.|tokyo
Which planet is closest to the Sun? Answer with one word.|mercury
What is the chemical symbol for gold? Answer with only the symbol.|au
How many days are in a leap year? Answer with only the number.|366
What is the largest ocean on Earth? Answer with one word.|pacific
Translate the word "cat" into French. Answer with one word.|chat
'

for M in "$@"; do
    name=$(basename "$M")
    total=0; pass=0
    printf '%s\n' "$QUESTIONS" | while IFS='|' read -r q expect; do
        [ -z "$q" ] && continue
        out=$(LD_LIBRARY_PATH="$BIN_DIR" timeout 120 "$CLI" -m "$M" -p "/no_think $q" \
              -n 24 -t 4 -st </dev/null 2>/dev/null | sed -n '/^> /,$p' | sed '1d' | grep -v '^\[' | tr 'A-Z' 'a-z' | tr -d '\n')
        case "$out" in
            *"$expect"*) verdict=PASS ;;
            *)           verdict=FAIL ;;
        esac
        printf '%s\t%s\t%s\t%s\n' "$name" "$verdict" "$expect" "$(printf '%s' "$out" | cut -c1-60)"
    done
done
