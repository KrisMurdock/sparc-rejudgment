# Architecture and code map

SPARC is implemented as a small, standard-library-only Python package with
explicit run ledgers, budget guards, and offline analysis. This document maps
the module layout to the paper's protocol and artifacts.

## Design invariants

- **No hidden production dependency.** The package calls the configured
  decision gateway directly; there is no database, chat fallback, container, or
  production-project import.
- **Explicit budgets and limits.** Every run validates URL scheme, timeout,
  retry count, requests per second, worker count, attempt ceiling, and
  conservative input-cost reservation before issuing calls.
- **Matched evidence.** Feedback conditions use the peers' *first-pass*
  responses. Probability and label-only feedback share the same prompt and
  peer order; only the numeric probability fields differ.
- **Paired units.** Uncertainty is clustered by the independent unit: source
  text for ANLI/TREC and unordered bidirectional text pair for GLUE.
- **Reproducible ledgers.** Every request and response is hashed and written to
  a JSONL ledger. Offline analysis verifies the dataset manifest and ledger
  hash before scoring.
- **No secret leakage.** Logs redact configured secrets, `Bearer` values, and
  key-like prefixes. The logger writes a consistent line format to stdout and a
  rotating file without ANSI colors.
- **Offline by default.** Unit tests and analysis commands make no model calls.
  Billable entry points require explicit confirmation.

## Module map

| Module | Responsibility |
| --- | --- |
| `sparc/config.py` | Environment loading, configuration dataclass, URL/limit validation, configured model aliases and input prices |
| `sparc/client.py` | Decision-gateway HTTP client, request decoding/validation, rate limiting, retries, budget accounting, cancellation, response decoding |
| `sparc/logger.py` | Unified logger with RFC3339 timestamps, source location, text/JSON formatting, rotation, and redaction |
| `sparc/prompts.py` | Deterministic request construction for first judgment, feedback, reflection, and reference-shuffling conditions |
| `sparc/runner.py` | Generic experiment runner: cache namespaces, request ledger, provenance, failure accounting, cost summaries |
| `sparc/study.py` | Study definitions and method sets for the pilot/confirmation studies |
| `sparc/metrics.py` | Brier/accuracy/calibration metrics, cluster bootstrap, source randomization, markdown reports |
| `sparc/datasets.py` | Download and deterministic preparation of public datasets (ANLI, TREC, HaluEval) |
| `sparc/cross_task.py` | ANLI/TREC source selection and exclusion checks |
| `sparc/repeated.py` | Two-replicate ANLI/TREC pipeline runner, cache namespaces, strict offline replay |
| `sparc/repeated_metrics.py` | Source-clustered paired effects and bootstrap intervals for ANLI/TREC |
| `sparc/reflection.py` | Historical reflection-state study conditions and analysis |
| `sparc/confidence.py` | Historical confidence-intervention helpers |
| `sparc/diagnostics.py` | Historical confidence and peer-stratum diagnostics |
| `sparc/conll.py` | GLUE diagnostic role-rotated runner: first pass, independent repeat, label feedback, probability feedback |
| `sparc/conll_data.py` | GLUE Diagnostic download/hash check, duplicate/conflict removal, 549-pair freeze, tag extraction |
| `sparc/conll_metrics.py` | Frozen primary contrast, secondary contrasts, pair-cluster bootstrap, calibration/ECE, tag and direction summaries |
| `sparc/openweight_client.py` | OpenAI-compatible client wrapper for the open-weight replication plan |
| `sparc/openweight_runner.py` | Budgeted open-weight execution, response/revision checks, and ledger handling |

## Offline study modules (`sparc/conll_study/`)

| Module | Responsibility |
| --- | --- |
| `audit_run.py` | Verifies cell coverage, request hashes, cache namespaces, paired request differences, and choice–argmax consistency |
| `paired_directions.py` | Pair-level joint correctness, predicted symmetry, and gold-pattern breakdowns |
| `offline_enrichment.py` | Alternative no-call pools (geometric, entropy-weighted, hard-label, temperature-scaled), fixed-peer baselines, calibration/resolution terms |
| `tag_balance.py` | Domain/gold-pattern matched comparisons for overlapping GLUE tag families |
| `extended_analysis.py` | Extended GLUE summaries plus ANLI/TREC repeated-study summaries |
| `temperature_probe.py` | Prepare/run/analyze the 48-pair `T = 0.5` / `T = 2.0` peer-probability intervention |
| `plot_extended.py` | Regenerates `reliability.pdf`, `main-results.pdf`, and `robustness.pdf` from frozen JSON |
| `blind_review.py` | Builds the outcome-blind, domain-balanced human adjudication packet |
| `analyze_blind_review.py` | Scores completed human adjudication packets (agreement, kappa, revised-label contrasts) |
| `openweight_fixed_peer.py` | Prepares, preflights, runs, and analyzes the fixed-peer open-weight replication plan |
| `openweight_analysis.py` | Shared open-weight analysis helpers |
| `analyze_existing.py` | Recomputes analyses for the repeated pipeline from archived files |

## Protocol flow

### GLUE diagnostic study

1. `prepare-conll` downloads the official GLUE Diagnostic TSV, verifies its
   SHA-256, removes duplicates/conflicts, and writes 549 unordered pairs
   (1,098 directions) with domain and tag metadata.
2. Each of three reviewer roles runs four conditions:
   - first judgment (also the peer evidence for the other two roles);
   - independent no-peer repeat with identical first-pass request bytes and a
     separate cache namespace;
   - label-only feedback using the other two roles' first-pass labels;
   - probability feedback using the same labels plus full probability vectors.
3. `conll_metrics.py` computes the pre-specified Luna
   probability-feedback-minus-peer-average contrast on complete pairs, with a
   20,000-draw pair-cluster bootstrap interval. The peer average is computed
   offline from the same two first-pass distributions and adds no call.
4. `audit_run.py` verifies the frozen ledger, request hashes, and cell coverage.
5. `extended_analysis.py`, `offline_enrichment.py`, `tag_balance.py`, and
   `paired_directions.py` produce descriptive/exploratory diagnostics.
6. `temperature_probe.py` runs a separate 48-pair numeric intervention in which
   only the peers' probability vectors are temperature-scaled.

### ANLI/TREC repeated pipeline

1. `prepare-repeated` selects 120 unique ANLI R3/test sources and 120 unique
   TREC sources, balanced by gold class and disjoint from previous samples.
2. `run-repeated` runs two complete pipeline replicates with three model roles
   and two feedback conditions (label-only and probability feedback), sharing
   one budget. The peer average uses the same first-pass peer responses.
3. `repeated_metrics.py` averages within source and across gold strata and
   reports the 97.5% source-clustered bootstrap interval.
4. `replay-repeated` reconstructs recorded successes/failures strictly from the
   ledger and cache evidence without a network client.

## Request and scoring contract

- Requests use `POST /decisions` with `model`, `state`, and `questions`; the
  native decisions endpoint is never replaced by a chat fallback.
- Each question returns a choice, per-label probabilities, and confidence.
  Probability vectors are validated as finite non-negative values, normalized
  by recorded mass, and checked against the returned choice.
- The primary score is multiclass Brier:
  `sum_k (p_k - 1[y = k])^2`. Lower is better. Positive differences in the
  paper mean the reviewer's feedback output is worse than the comparator.
- Paired contrasts average the two directions within a GLUE pair (and within a
  source for ANLI/TREC) before bootstrapping. Missing values are not silently
  replaced; accuracy uses planned denominators and Brier reports both complete
  coverage and worst-case missingness bounds.
- The exact matched-pair identity is
  `B(F) - B(P) = [B(R) - B(P)] + [B(F) - B(R)]`, where `F` is probability
  feedback, `R` is the independent no-peer repeat, and `P` is the same peers'
  arithmetic probability pool. It is an accounting identity, not a causal
  decomposition.

## Provenance and observability

- Each run records its git commit, source hash, dataset manifest, prompt and
  request hashes, ledger hash, response model aliases, call counts, cache hits,
  failures, latency, and reported input cost.
- Logs follow `[RFC3339Nano] [LEVEL] [file:line] message {json}` on stdout and
  in `logs/sparc.log`, with size/day/backup rotation and `.gz` archives.
- Response model strings are gateway aliases. They do not establish fixed
  underlying weights or model revisions.
