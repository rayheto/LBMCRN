#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required for the isolated runner; install uv or run device.py from a Python environment with host/requirements.txt" >&2
    exit 1
fi

# --no-project keeps the host tool independent of the repository's Python
# environment. uv uses its normal cache unless the caller overrides it.
exec uv run --no-project --with-requirements "$script_dir/requirements.txt" \
    --python "${UV_PYTHON:-3.12}" python "$script_dir/device.py" "$@"