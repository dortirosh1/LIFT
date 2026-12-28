#!/usr/bin/env bash
# Download the pre-tokenized training data and the validation sets used in the paper.
#
#   export LIFT_DATA=/path/to/data
#   bash scripts/download_data.sh 135m        # 26 files, 83.0B tokens, ~332 GB
#   bash scripts/download_data.sh 350m_1b     # 121 files, 402.7B tokens, ~1.6 TB (350M and 1B runs)
#   bash scripts/download_data.sh smoke       # one small file, for configs/smoke.yaml
#
# The training files are AI2's dolma2-tokenized OLMo 2 stage-1 corpus, published at olmo-data.org.
# They are raw uint32 token arrays, so no tokenization is needed. The validation sets (C4 and
# WikiText-103) are always downloaded and checked against their md5.
#
# Files land at $LIFT_DATA/<path in the manifest>, which is where configs/base/*.yaml look for
# them. Downloads resume, run in parallel (PARALLEL, default 8), and every file's size is checked
# against the manifest. Re-running the script only fetches what is missing or incomplete.
set -euo pipefail

SET="${1:?usage: download_data.sh <135m|350m_1b|smoke>}"
: "${LIFT_DATA:?set LIFT_DATA to the directory that will hold the data}"
PARALLEL="${PARALLEL:-8}"
BASE_URL="http://olmo-data.org"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$HERE/data/manifests/$SET.tsv"
[ -f "$MANIFEST" ] || { echo "unknown set '$SET' (no $MANIFEST)" >&2; exit 2; }

fetch() {  # <relative path> <expected bytes> <url>
    local rel="$1" bytes="$2" url="$3" dst="$LIFT_DATA/$1"
    if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$bytes" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    curl -sSfL --retry 10 --retry-delay 5 -C - -o "$dst" "$url"
    local got
    got="$(stat -c %s "$dst")"
    if [ "$got" != "$bytes" ]; then
        echo "size mismatch for $rel: expected $bytes, got $got" >&2
        return 1
    fi
    echo "ok  $rel"
}
export -f fetch
export LIFT_DATA

# Validation sets: small, fetched first, md5-checked.
tail -n +2 "$HERE/data/manifests/eval.tsv" | while IFS=$'\t' read -r rel bytes md5 url; do
    fetch "$rel" "$bytes" "$url"
    echo "$md5  $LIFT_DATA/$rel" | md5sum -c --quiet -
done

# Training files.
tail -n +2 "$MANIFEST" | while IFS=$'\t' read -r rel bytes; do
    printf '%s\t%s\t%s\n' "$rel" "$bytes" "$BASE_URL/$rel"
done | xargs -P "$PARALLEL" -d '\n' -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r r b u <<< "{}"; fetch "$r" "$b" "$u"'

echo "done: $(tail -n +2 "$MANIFEST" | wc -l) training files under $LIFT_DATA"
