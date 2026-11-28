#!/usr/bin/env bash
set -euo pipefail
exec python experiments/run_factorial_eval.py "$@"
