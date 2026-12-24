#!/usr/bin/env sh
# Local AI Forge needs Python 3.11 or newer, and nothing else. Arguments are passed on: ./start.sh demo
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for python in python3 python3.14 python3.13 python3.12 python3.11 python; do
  if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
    PYTHONPATH="$here/src" exec "$python" -m local_ai_forge "$@"
  fi
done
echo "Python 3.11 or newer was not found on this computer." >&2
exit 9
