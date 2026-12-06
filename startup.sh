#!/usr/bin/env bash
# Linux / macOS entrypoint (DGX Spark is the reference box). Starts the lab on 127.0.0.1.
# Usage:
#   ./startup.sh
#   START_UI=1 ./startup.sh          # also Vite on :5173
#   BUILD_PUBLIC=1 ./startup.sh      # also fetch HF task fixtures
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${ROOT}/scripts/lab-start" "$@"
