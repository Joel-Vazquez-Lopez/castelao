#!/usr/bin/env bash
# Fails (exit 1) if the Retranca canary string appears in the given files or directories.
# Use on every training corpus before training Castelao.
set -euo pipefail
CANARY_ID="bae1350d-84df-4a10-8025-c7f2f1c8db07"
if [ "$#" -eq 0 ]; then echo "usage: $0 <file-or-dir> [...]" >&2; exit 2; fi
if grep -rIlF --exclude=check_canary.sh --exclude-dir=.git "$CANARY_ID" "$@"; then
  echo "ERROR: Retranca canary found in the files above. Remove them before training." >&2
  exit 1
fi
echo "OK: no Retranca canary found."
