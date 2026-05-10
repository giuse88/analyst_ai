#!/usr/bin/env bash
# Interactive launcher: sources ~/.bashrc to pick up ANTHROPIC_API_KEY,
# then runs investigate.py from this script's directory.
set -euo pipefail

# shellcheck disable=SC1090
[ -f "$HOME/.bashrc" ] && source "$HOME/.bashrc"

cd "$(dirname "$(readlink -f "$0")")"

PYTHON="${PYTHON:-/home/giuseppe/pyenv/research/bin/python3}"
exec "$PYTHON" investigate.py "$@"
