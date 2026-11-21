#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  printf 'Hay chay bash setup_linux.sh truoc.\n'
  exit 1
fi
.venv/bin/python run.py demo
