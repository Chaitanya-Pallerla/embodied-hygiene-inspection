#!/bin/bash
# Stop mapping cleanly so RTAB-Map writes new_map.db and the bag is closed
REPO_ROOT="${SWAB_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"; export REPO_ROOT
H="$(cd "$(dirname "$0")" && pwd)"; RUN=$(readlink -f "$H/runs/latest")
kill -INT $(cat "$RUN/mapping.pid"); echo "saving..."; for i in $(seq 90); do kill -0 $(cat "$RUN/mapping.pid") 2>/dev/null || break; sleep 1; done
ls -la "$RUN"
