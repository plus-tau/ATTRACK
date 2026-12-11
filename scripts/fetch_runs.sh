#!/bin/bash
# Download the per-episode runs (release runs-v1), check their checksums, unpack into results/runs/.
#   bash scripts/fetch_runs.sh [qwen gemma mistral]      (default: all three, 300 MB compressed)
# Needs curl, zstd and shasum (or sha256sum).
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${RUNS_URL:-https://github.com/plus-tau/ATTRACK/releases/download/runs-v1}
MODELS=${*:-qwen gemma mistral}
mkdir -p results/runs .cache/runs
cd .cache/runs
curl -fsSL -o SHA256SUMS "$URL/SHA256SUMS"
for m in $MODELS; do
    f=runs-$m.tar.zst
    [ -f "$f" ] || curl -fL -o "$f" "$URL/$f"
    grep " $f\$" SHA256SUMS | { command -v sha256sum >/dev/null && sha256sum -c - || shasum -a 256 -c -; }
    zstd -dc "$f" | tar xf - -C ../../results/runs
done
echo "unpacked into results/runs/: $MODELS"
