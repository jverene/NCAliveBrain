#!/bin/sh
export NC_TASKPOLICY_WRAPPER_HIT=1
if [ -n "${NC_TASKPOLICY_WRAPPER_MARKER:-}" ]; then
    echo "$$" >> "$NC_TASKPOLICY_WRAPPER_MARKER"
fi
DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec taskpolicy -a "$DIR/.venv/bin/python" "$@"
