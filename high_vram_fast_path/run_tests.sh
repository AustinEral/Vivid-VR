#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${VIVID_PYTHON:-python}"

export PYTHONPATH="${repo_root}/src"

cd "${repo_root}"
exec "${python}" -m unittest discover -s high_vram_fast_path/tests
