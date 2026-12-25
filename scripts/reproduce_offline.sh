#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

usage() {
  cat <<'EOF'
Usage: scripts/reproduce_offline.sh --data-dir DIR --run-dir DIR \
  --repeated-data-dir DIR --repeated-run-dir DIR [options]

Recompute the paper's frozen analyses without model calls. Inputs are local
frozen datasets and request ledgers; they are never modified by this script.

Required:
  --data-dir DIR            Frozen GLUE diagnostic data (manifest.json, pilot.jsonl)
  --run-dir DIR             Frozen GLUE run (metadata.json, requests.jsonl)
  --repeated-data-dir DIR   Frozen ANLI/TREC repeated-pipeline data (pilot.jsonl)
  --repeated-run-dir DIR    Frozen ANLI/TREC repeated-pipeline run (requests.jsonl)

Optional:
  --output-dir DIR          Output directory (default: experiments/results/reproduced)
  --probe-plan-dir DIR      Frozen temperature-probe plan (manifest.json, plan.jsonl)
  --probe-run-dir DIR       Frozen temperature-probe run (metadata.json, requests.jsonl)
  --plots                   Regenerate paper figures (requires the 'analysis' extras)
  -h, --help                Show this help
EOF
}

data_dir=""
run_dir=""
repeated_data_dir=""
repeated_run_dir=""
output_dir="experiments/results/reproduced"
probe_plan_dir=""
probe_run_dir=""
plots=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) data_dir="$2"; shift 2 ;;
    --run-dir) run_dir="$2"; shift 2 ;;
    --repeated-data-dir) repeated_data_dir="$2"; shift 2 ;;
    --repeated-run-dir) repeated_run_dir="$2"; shift 2 ;;
    --output-dir) output_dir="$2"; shift 2 ;;
    --probe-plan-dir) probe_plan_dir="$2"; shift 2 ;;
    --probe-run-dir) probe_run_dir="$2"; shift 2 ;;
    --plots) plots=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for value in "$data_dir" "$run_dir" "$repeated_data_dir" "$repeated_run_dir"; do
  if [[ -z "$value" ]]; then
    echo "Missing required argument." >&2
    usage >&2
    exit 2
  fi
done

if [[ -n "$probe_plan_dir" && -z "$probe_run_dir" ]] || [[ -z "$probe_plan_dir" && -n "$probe_run_dir" ]]; then
  echo "--probe-plan-dir and --probe-run-dir must be supplied together." >&2
  exit 2
fi

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required input file: $1" >&2
    exit 2
  fi
}

require_file "$data_dir/manifest.json"
require_file "$data_dir/pilot.jsonl"
require_file "$run_dir/metadata.json"
require_file "$run_dir/requests.jsonl"
require_file "$repeated_data_dir/pilot.jsonl"
require_file "$repeated_run_dir/requests.jsonl"
if [[ -n "$probe_plan_dir" ]]; then
  require_file "$probe_plan_dir/manifest.json"
  require_file "$probe_plan_dir/plan.jsonl"
  require_file "$probe_run_dir/metadata.json"
  require_file "$probe_run_dir/requests.jsonl"
fi

mkdir -p "$output_dir/conll-run" "$output_dir/logs"
cp -f "$run_dir/metadata.json" "$run_dir/requests.jsonl" "$output_dir/conll-run/"

echo "==> Recomputing frozen GLUE metrics"
python -m sparc --log-dir "$output_dir/logs" analyze-conll \
  --data-dir "$data_dir" \
  --run-dir "$output_dir/conll-run"

echo "==> Auditing run integrity"
python -m sparc.conll_study.audit_run \
  --data-dir "$data_dir" \
  --run-dir "$run_dir" \
  --output "$output_dir/audit.json"

echo "==> Computing paired directional outcomes"
python -m sparc.conll_study.paired_directions \
  --data-dir "$data_dir" \
  --run-dir "$run_dir" \
  --output "$output_dir/paired-directions.json"

echo "==> Computing offline enrichment"
python -m sparc.conll_study.offline_enrichment \
  --data-dir "$data_dir" \
  --run-dir "$run_dir" \
  --output "$output_dir/offline-enrichment.json"

echo "==> Computing domain/tag balance"
python -m sparc.conll_study.tag_balance \
  --data-dir "$data_dir" \
  --run-dir "$run_dir" \
  --output "$output_dir/tag-balance.json"

echo "==> Computing extended GLUE and ANLI/TREC analysis"
python -m sparc.conll_study.extended_analysis \
  --data-dir "$data_dir" \
  --run-dir "$run_dir" \
  --repeated-data-dir "$repeated_data_dir" \
  --repeated-run-dir "$repeated_run_dir" \
  --output "$output_dir/extended-analysis.json"

if [[ -n "$probe_plan_dir" ]]; then
  echo "==> Re-analyzing the temperature probe"
  mkdir -p "$output_dir/temperature-probe"
  cp -f "$probe_run_dir/metadata.json" "$probe_run_dir/requests.jsonl" "$output_dir/temperature-probe/"
  python -m sparc.conll_study.temperature_probe analyze \
    --data-dir "$data_dir" \
    --run-dir "$run_dir" \
    --probe-dir "$probe_plan_dir" \
    --output-dir "$output_dir/temperature-probe" >/dev/null
fi

if [[ "$plots" -eq 1 ]]; then
  echo "==> Regenerating figures"
  if ! python -c "import matplotlib" >/dev/null 2>&1; then
    echo "matplotlib is required for --plots; install with: pip install -e '.[analysis]'" >&2
    exit 2
  fi
  mkdir -p "$output_dir/figures"
  plot_args=(
    "$output_dir/extended-analysis.json"
    "$output_dir/figures/reliability.pdf"
    --metrics "$output_dir/conll-run/metrics.json"
  )
  if [[ -n "$probe_plan_dir" ]]; then
    plot_args+=(--probe "$output_dir/temperature-probe/analysis.json")
  else
    echo "Skipping robustness.pdf: supply --probe-plan-dir and --probe-run-dir." >&2
  fi
  python -m sparc.conll_study.plot_extended "${plot_args[@]}"
  if python -c "import cairosvg" >/dev/null 2>&1; then
    python -c "import cairosvg; cairosvg.svg2pdf(url='figures/protocol.svg', write_to='$output_dir/figures/protocol.pdf')"
  else
    echo "Skipping protocol.pdf: install cairosvg via pip install -e '.[analysis]'." >&2
  fi
fi

echo "Offline reproduction complete: $output_dir"
