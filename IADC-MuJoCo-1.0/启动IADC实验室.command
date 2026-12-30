#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python -B start.py "$@"
fi
exec python3 -B start.py "$@"
