#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

echo "==> ruff"
ruff check sparc tests

echo "==> unittest"
python -m unittest discover -s tests -q

if python -c "import build" >/dev/null 2>&1; then
  echo "==> package build"
  build_dir="$(mktemp -d)"
  trap 'rm -rf "$build_dir"' EXIT
  python -m build --outdir "$build_dir" >/dev/null
  echo "Built distributions in a temporary directory."
else
  echo "==> package build skipped (install '.[dev]' to enable python -m build)" >&2
fi

echo "All available checks passed."
