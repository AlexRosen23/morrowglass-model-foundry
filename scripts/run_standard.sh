#!/usr/bin/env bash
# Reproduce the 8 core standard-profile experiments in reports/ (about 45 min on an M5 Pro, MPS).
# Not included, run them one by one with `morrowglass run <name> --profile standard`:
#   digitsum-scratchpad break-mask-long scratch-seeds digitsum-scratchpad-seeds
# Idempotent: finished arms and existing baselines are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
MG="uv run --frozen morrowglass"
$MG sanity
[ -f reports/baselines-shakespeare.json ] || $MG baselines --dataset shakespeare
for exp in scratch tokenization capacity optimization digitsum break-lr break-mask break-overfit; do
  echo "=== $exp $(date '+%H:%M:%S')"
  $MG run "$exp" --profile standard
done
echo "=== done $(date '+%H:%M:%S')"
