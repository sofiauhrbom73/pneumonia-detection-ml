#!/usr/bin/env bash

set -euo pipefail

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PYTHON="python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
    PYTHON=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python"
fi

"$PYTHON" -m pytest tests -m "unit" -v
"$PYTHON" -m pytest tests -m "integration" -v
"$PYTHON" -m pytest tests -m "api" -v
"$PYTHON" -m pytest tests -m "client" -v
