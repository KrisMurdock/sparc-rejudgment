#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

for arg in "$@"; do
  if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
    cat <<'EOF'
Usage: CONFIRM_BILLABLE=1 scripts/run_conll_study.sh --env-file .env [options]

Prepare the frozen GLUE diagnostic dataset if needed, run the billable study,
and recompute offline metrics. Without CONFIRM_BILLABLE=1 this script exits
before making any model calls.

Options:
  --env-file FILE     Environment file (default: .env)
  --data-dir DIR      Frozen dataset directory
  --raw-file FILE     Raw GLUE diagnostic TSV used for preparation
  --results-dir DIR   Run output root
  --cache-dir DIR     Cache root
  --run-name NAME     New run directory name
  -h, --help          Show this help
EOF
    exit 0
  fi
done

if [[ "${CONFIRM_BILLABLE:-0}" != "1" ]]; then
  cat >&2 <<'EOF'
Refusing to start billable model calls.

Review experiments/protocols/prospective-study.md and set an explicit budget in
your environment file. Then rerun with:

  CONFIRM_BILLABLE=1 scripts/run_conll_study.sh --env-file .env
EOF
  exit 2
fi

env_file="${SPARC_ENV_FILE:-.env}"
data_dir="${SPARC_DATA_DIR:-experiments/data/conll-diagnostic}"
raw_file="${SPARC_RAW_FILE:-experiments/data/raw/diagnostic-full.tsv}"
results_dir="${SPARC_RESULTS_DIR:-experiments/results}"
cache_dir="${SPARC_CACHE_DIR:-.cache/conll-diagnostic}"
run_name="${SPARC_RUN_NAME:-conll-diagnostic-repro}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-file) env_file="$2"; shift 2 ;;
    --data-dir) data_dir="$2"; shift 2 ;;
    --raw-file) raw_file="$2"; shift 2 ;;
    --results-dir) results_dir="$2"; shift 2 ;;
    --cache-dir) cache_dir="$2"; shift 2 ;;
    --run-name) run_name="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: CONFIRM_BILLABLE=1 scripts/run_conll_study.sh --env-file .env [--run-name NAME]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$results_dir/logs"

if [[ ! -f "$data_dir/manifest.json" ]]; then
  echo "==> Freezing the GLUE diagnostic dataset"
  python -m sparc --log-dir "$results_dir/logs" prepare-conll \
    --data-dir "$data_dir" \
    --raw-file "$raw_file"
fi

echo "==> Running the billable GLUE diagnostic study"
run_status=0
python -m sparc --env-file "$env_file" --log-dir "$results_dir/logs" run-conll \
  --data-dir "$data_dir" \
  --results-dir "$results_dir" \
  --cache-dir "$cache_dir" \
  --run-name "$run_name" || run_status=$?

if [[ -f "$results_dir/$run_name/metadata.json" ]]; then
  echo "==> Recomputing offline metrics"
  python -m sparc --log-dir "$results_dir/logs" analyze-conll \
    --data-dir "$data_dir" \
    --run-dir "$results_dir/$run_name"
fi

if [[ "$run_status" -ne 0 ]]; then
  echo "run-conll exited with status $run_status; inspect metadata.json for terminal failures." >&2
fi
exit "$run_status"
