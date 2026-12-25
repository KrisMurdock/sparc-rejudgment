# Reproduction guide

This repository separates three levels of verification:

1. **Offline checks** — unit/integration tests, linting, and package builds.
   No network access and no model calls.
2. **Offline reanalysis** — recompute the paper's statistics and figures from
   frozen local datasets and request ledgers. No model calls.
3. **New model runs** — call the configured decision gateway. These are
   billable and require explicit opt-in.

The raw datasets and request ledgers are not committed to this repository. See
[data.md](data.md) for provenance, public sources, and privacy constraints.

## 1. Environment

Python 3.11 or newer is required. The core implementation uses only the
standard library.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Optional dependency groups:

| Extra | Purpose |
| --- | --- |
| `dev` | `ruff`, `build`, and local checks |
| `analysis` | Matplotlib and CairoSVG for regenerating figures |
| `openweight` | OpenAI-compatible client for the open-weight replication code |

Run the offline checks:

```bash
./scripts/check.sh
```

The script runs `ruff check sparc tests`, the full `unittest` suite, and a
wheel/sdist build in a temporary directory. The test suite locally mocks the
gateway and makes no paid calls.

## 2. Build the manuscript

With TeX Live, BibTeX, and `pdflatex` available:

```bash
./scripts/build_paper.sh
```

The script compiles `paper/submission.tex` with the unmodified official ACL
style files in `paper/template/`, checks for undefined references/citations,
and leaves the tracked `paper/submission.pdf` in place. LaTeX intermediates are
removed after a successful build. See [paper/README.md](../paper/README.md) for
the manual command sequence and formatting notes.

## 3. Recompute the frozen analyses offline

The main entry point is `scripts/reproduce_offline.sh`. It reads frozen inputs,
copies the run metadata and ledger into a fresh output directory, and verifies
the dataset manifest and request-ledger SHA-256 before scoring. It never
modifies the input directories.

```bash
./scripts/reproduce_offline.sh \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --repeated-data-dir experiments/data/repeated-pipeline \
  --repeated-run-dir experiments/results/repeated-pipeline-v1 \
  --probe-plan-dir experiments/data/conll-temperature-probe-v1 \
  --probe-run-dir experiments/results/conll-temperature-probe-v1 \
  --output-dir experiments/results/reproduced \
  --plots
```

Required inputs:

| Argument | Expected files |
| --- | --- |
| `--data-dir` | `manifest.json`, `pilot.jsonl` for the 549-pair GLUE diagnostic selection |
| `--run-dir` | `metadata.json`, `requests.jsonl` for `conll-diagnostic-v2` |
| `--repeated-data-dir` | `pilot.jsonl` for the ANLI/TREC repeated study |
| `--repeated-run-dir` | `requests.jsonl` for `repeated-pipeline-v1` |

Optional inputs:

| Argument | Expected files |
| --- | --- |
| `--probe-plan-dir` | `manifest.json`, `plan.jsonl` for the temperature probe |
| `--probe-run-dir` | `metadata.json`, `requests.jsonl` for the temperature probe |
| `--plots` | Regenerate reliability, main-results, robustness, and protocol PDFs |

### Artifact-to-command mapping

| Output | Command | Main JSON fields |
| --- | --- | --- |
| Rebuilt GLUE metrics/report | `sparc analyze-conll` on the copied run directory | `primary`, `reviewers` |
| Run-integrity audit | `python -m sparc.conll_study.audit_run` | cell counts, failures, request hashes, argmax mismatches |
| Directional outcomes | `python -m sparc.conll_study.paired_directions` | joint correctness, predicted symmetry by gold pattern |
| Alternative pools and fixed peers | `python -m sparc.conll_study.offline_enrichment` | `feedback_minus_peer_pool`, calibration terms |
| Domain/gold-pattern matched tag check | `python -m sparc.conll_study.tag_balance` | matched tag differences |
| Extended GLUE + ANLI/TREC analysis | `python -m sparc.conll_study.extended_analysis` | `glue`, `anli_trec` |
| Temperature probe | `python -m sparc.conll_study.temperature_probe analyze` | per-temperature shifts, Brier deltas, intervals |
| Paper figures | `python -m sparc.conll_study.plot_extended` | `reliability.pdf`, `main-results.pdf`, `robustness.pdf` |
| Protocol diagram | CairoSVG on `figures/protocol.svg` | `protocol.pdf` |

### Reference values from the frozen run

When the supplied inputs are the frozen `conll-diagnostic-v2` and
`repeated-pipeline-v1` artifacts, the primary values should match:

- GLUE primary contrast (Luna probability feedback minus same-peer probability
  average): `+0.082627` Brier on `548` complete pairs, 95% pair-bootstrap
  interval `[+0.051955, +0.112705]`, with all-planned missingness bounds
  `[+0.078834, +0.086120]`.
- GLUE audit: `13,176` records across twelve cells, `0` cache hits, `0`
  choice–argmax mismatches, and `15` terminal failures.
- Temperature probe: `192/192` planned calls; `T = 0.5` Brier delta `−0.0099`
  (95% interval `[−0.0434, +0.0218]`), `T = 2.0` delta `+0.0198`
  (`[−0.0187, +0.0599]`), each with `48` complete pairs and `96` valid
  directions.
- ANLI/TREC repeated study: see `anli_trec` in `extended-analysis.json` and the
  frozen manuscript tables.

Small differences in machine-readable timestamps or unordered JSON key order
are expected; outcome statistics, intervals, coverage, and ledger hashes must
match.

### Individual offline commands

If you prefer to run each step directly (paths are examples):

```bash
python -m sparc analyze-conll \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2

python -m sparc.conll_study.audit_run \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --output experiments/results/audit.json

python -m sparc.conll_study.paired_directions \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --output experiments/results/paired-directions.json

python -m sparc.conll_study.extended_analysis \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --repeated-data-dir experiments/data/repeated-pipeline \
  --repeated-run-dir experiments/results/repeated-pipeline-v1 \
  --output experiments/results/extended-analysis.json
```

`analyze-conll` writes `metrics.json` and `report.md` into the `--run-dir` it is
given. `scripts/reproduce_offline.sh` copies the run metadata and ledger first,
so the frozen input directory remains unchanged.

## 4. Prepare the public GLUE diagnostic dataset

`prepare-conll` downloads the official GLUE Diagnostic TSV, verifies its
SHA-256, removes the exact duplicate pair and the two conflicting-label copies,
and freezes the 549-pair / 1,098-direction selection. It makes no model calls.

```bash
python -m sparc prepare-conll \
  --data-dir experiments/data/conll-diagnostic \
  --raw-file experiments/data/raw/diagnostic-full.tsv
```

The command refuses to overwrite an existing output directory. The expected
selected JSONL SHA-256 is
`9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd`.

## 5. Run the billable GLUE diagnostic study

This step makes paid API calls to the configured decision gateway. Do not run
it without explicit authorization and a conservative budget.

```bash
cp .env.example .env
# Edit .env: set SPARC_BASE_URL and SPARC_API_KEY.
CONFIRM_BILLABLE=1 ./scripts/run_conll_study.sh --env-file .env \
  --run-name conll-diagnostic-v2
```

The script prepares the frozen dataset if missing, calls `run-conll`, and then
recomputes offline metrics with `analyze-conll`. The runner enforces the frozen
protocol ceilings:

| Limit | Ceiling |
| --- | ---: |
| Network attempts | 15,000 |
| Requests per second | 2 |
| Workers | 2 |
| Timeout per request | 30 s |
| Attempts per request | 2 |
| Conservative input-cost reservation | CNY 20 |

The 13,176 scheduled records cover 3 reviewer roles × 4 conditions × 1,098
directions, including the first judgment used as the peer pool input. The
peer average itself adds zero calls. A run name and cache namespace must be new;
the runner refuses to silently reuse previous cache entries as independent
calls. A partial/interrupted run is preserved with an explicit reason and must
not be merged with a later run as if it were one sample.

## 6. Temperature probe (exploratory follow-up)

The 48-pair numeric intervention has three offline/online stages:

```bash
# Build the frozen plan from the completed GLUE run (no calls).
python -m sparc.conll_study.temperature_probe prepare \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --probe-dir experiments/data/conll-temperature-probe-v1

# Run the billable probe (requires an explicit budget and env file).
python -m sparc.conll_study.temperature_probe run \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --probe-dir experiments/data/conll-temperature-probe-v1 \
  --output-dir experiments/results/conll-temperature-probe-v1 \
  --env-file .env

# Offline analysis.
python -m sparc.conll_study.temperature_probe analyze \
  --data-dir experiments/data/conll-diagnostic \
  --run-dir experiments/results/conll-diagnostic-v2 \
  --probe-dir experiments/data/conll-temperature-probe-v1 \
  --output-dir experiments/results/conll-temperature-probe-v1
```

See [perturbation-protocol.md](../experiments/protocols/perturbation-protocol.md)
and [temperature-probe-results.md](../experiments/reports/temperature-probe-results.md).

## 7. ANLI/TREC repeated pipeline

The ANLI/TREC study uses 120 source texts per task and two complete pipeline
replicates. Preparation reads local raw dataset archives; run execution is
billable; analysis and strict replay are offline.

```bash
python -m sparc prepare-repeated \
  --data-dir experiments/data/repeated-pipeline \
  --anli-archive <path/to/anli_v1.0.zip> \
  --verifier-labels <path/to/anli_verifiers.jsonl> \
  --trec-file <path/to/trec_clean.label> \
  --exclude-data <path/to/previous-pilot-data>

SPARC_MAX_RPS=1 SPARC_WORKERS=2 SPARC_TIMEOUT=30 \
SPARC_MAX_ATTEMPTS=2 SPARC_MAX_CALLS=6000 SPARC_MAX_COST_CNY=6 \
  python -m sparc --env-file .env run-repeated \
  --data-dir experiments/data/repeated-pipeline \
  --run-name repeated-pipeline-v1

python -m sparc analyze-repeated \
  --data-dir experiments/data/repeated-pipeline \
  --run-dir experiments/results/repeated-pipeline-v1

python -m sparc replay-repeated \
  --data-dir experiments/data/repeated-pipeline \
  --run-dir experiments/results/repeated-pipeline-v1 \
  --output-dir experiments/results/repeated-pipeline-replay-v1
```

See [repeated-pipeline-proposal.md](../experiments/protocols/repeated-pipeline-proposal.md)
and [repeated-pipeline-v1.md](../experiments/reports/repeated-pipeline-v1.md).

## 8. Outstanding studies

The repository also contains code and frozen plans for follow-ups that are not
part of the current manuscript's completed results:

- **Open-weight fixed-peer replication** — see
  [openweight-fixedpeer-protocol.md](../experiments/protocols/openweight-fixedpeer-protocol.md)
  and `sparc/conll_study/openweight_fixed_peer.py`. No fixed-weight revision
  mapping has been verified, so no replication claim is made.
- **Blind human gold-label adjudication** — see
  [blind-review-protocol.md](../experiments/protocols/blind-review-protocol.md)
  and `sparc/conll_study/blind_review.py` / `analyze_blind_review.py`. The
  packet is built offline and human annotations remain pending.

## 9. Environment variables

Copy [.env.example](../.env.example) to `.env` and fill in only the values you
need. The implementation validates configuration at startup and refuses
insecure URLs or out-of-range limits.

| Variable | Meaning |
| --- | --- |
| `SPARC_BASE_URL` | HTTPS decision-gateway base URL |
| `SPARC_API_KEY` | Gateway credential (never logged or committed) |
| `SPARC_TIMEOUT` | Per-request timeout in seconds |
| `SPARC_MAX_ATTEMPTS` | Attempts per request |
| `SPARC_MAX_RPS` | Global request-rate ceiling |
| `SPARC_WORKERS` | Worker concurrency |
| `SPARC_MAX_CALLS` | Maximum network attempts for the run |
| `SPARC_MAX_COST_CNY` | Conservative input-cost reservation ceiling |
| `SPARC_USD_CNY` | USD/CNY conversion used for budget accounting |
| `LOG_MAX_BYTES`, `LOG_MAX_DAYS`, `LOG_MAX_BACKUPS` | Log rotation limits |
| `LOG_FORMAT`, `LOG_COLOR` | Text/JSON logging and stdout color mode |

Credentials, full request ledgers containing benchmark text, and raw gateway
metadata must never be committed. Logs redact configured secrets, bearer
tokens, and common key prefixes.

## 10. Historical archive notes

The files under `experiments/protocols/` and `experiments/reports/` are
retained from the internal development workspace. In this standalone
repository:

- module `paper_exp` is renamed to `sparc`;
- environment prefix `PAPER_EXP_` is renamed to `SPARC_`;
- the original `data/` and `results/` roots correspond to
  `experiments/data/` and `experiments/results/`;
- historical commit hashes, source hashes, and private worktree labels refer to
  the original development repository and are not resolvable here.

The protocol definitions, prompts, scoring code, frozen sample selection, and
reported scientific values are unchanged.
