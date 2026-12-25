#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
paper_dir="$repo_root/paper"
cd "$paper_dir"

if ! command -v pdflatex >/dev/null 2>&1 || ! command -v bibtex >/dev/null 2>&1; then
  echo "pdflatex and bibtex are required to build the paper." >&2
  exit 2
fi

export TEXINPUTS="template//:${TEXINPUTS:-}"
export BSTINPUTS="template//:${BSTINPUTS:-}"

run_step() {
  local label="$1"
  shift
  if ! "$@" >/dev/null; then
    echo "Paper build failed during: $label" >&2
    if [[ -f submission.log ]]; then
      tail -40 submission.log >&2
    fi
    if [[ -f submission.blg ]]; then
      tail -20 submission.blg >&2
    fi
    exit 1
  fi
}

run_step "pdflatex (pass 1)" \
  pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
run_step "bibtex" bibtex submission
run_step "pdflatex (pass 2)" \
  pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex
run_step "pdflatex (pass 3)" \
  pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape submission.tex

if rg -q "undefined references|undefined citations|Reference .* undefined|Citation .* undefined" submission.log; then
  echo "Undefined references or citations detected in paper/submission.log" >&2
  tail -40 submission.log >&2
  exit 1
fi

rm -f submission.aux submission.bbl submission.blg submission.log submission.out \
      submission.fls submission.fdb_latexmk submission.synctex.gz

echo "Built $paper_dir/submission.pdf"
