#!/usr/bin/env bash
set -euo pipefail

report=$(mktemp)
trap 'rm -f "$report"' EXIT
pytest -q -rs | tee "$report"
if grep -q '^SKIPPED' "$report"; then
  echo "error: a skipped test counts as a failure here" >&2
  exit 1
fi
