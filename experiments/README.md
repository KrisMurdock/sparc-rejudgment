# Experiments

This directory archives the protocol definitions and research records for the
SPARC paper. Raw datasets and run ledgers are kept locally under `data/` and
`results/` and are gitignored.

## Key protocols

- [Prospective GLUE diagnostic study](protocols/prospective-study.md) — frozen
  design for the 549-pair, role-rotated confirmatory study.
- [Perturbation / temperature probe](protocols/perturbation-protocol.md) —
  48-pair exploratory numeric intervention.
- [ANLI/TREC repeated pipeline](protocols/repeated-pipeline-proposal.md) —
  two-replicate development study and source-clustered analysis.
- [Blind gold-label review](protocols/blind-review-protocol.md) — outcome-blind
  human adjudication packet (pending).
- [Open-weight fixed-peer replication](protocols/openweight-fixedpeer-protocol.md)
  — frozen plan for a future fixed-weight replication.
- Historical pilot, confirmation, reflection, and overconfidence protocols are
  retained for provenance.

## Key reports

- [Execution log](reports/execution-log.md) — interrupted first attempt,
  gateway spending-cap diagnosis, and the complete `conll-diagnostic-v2` run.
- [Extended analysis](reports/extended-analysis.md) — GLUE and ANLI/TREC
  summaries, calibration terms, and additional call-cost accounting.
- [Temperature probe results](reports/temperature-probe-results.md) — `T = 0.5`
  and `T = 2.0` output shifts and Brier intervals.
- [Offline enrichment](reports/offline-enrichment.md) — alternative no-call
  pools, fixed peers, and calibration decomposition.
- [Tag balance](reports/tag-balance.md) — domain/gold-pattern matched tag
  comparisons.
- [Qualitative audit](reports/qualitative-audit.md) and
  [blind review guide](reports/blind-grounding-review-guide.md) — case-level
  review materials.
- [Repeated pipeline v1](reports/repeated-pipeline-v1.md) — ANLI/TREC results.

## Archive provenance and path mapping

Protocols and reports are archived from the internal development workspace. In
this standalone repository:

| Archive reference | Current repository |
| --- | --- |
| module `paper_exp` | `sparc` |
| environment prefix `PAPER_EXP_` | `SPARC_` |
| `data/` | `experiments/data/` |
| `results/` | `experiments/results/` |
| `manuscript/` | `paper/` |

Historical commit hashes, source hashes, and private worktree labels refer to
the original development repository and are not resolvable here. The protocol
definitions, prompts, scoring rules, and reported scientific values are
unchanged.

## Running experiments

Use [docs/reproduction.md](../docs/reproduction.md) for current commands.
Offline analyses are safe to run without credentials. Billable model runs
require an explicit budget and confirmation; see
[scripts/run_conll_study.sh](../scripts/run_conll_study.sh).

Do not commit files under `data/` or `results/`. Request ledgers contain
benchmark text and gateway metadata; review the privacy checklist in
[docs/data.md](../docs/data.md) before sharing any derived artifact.
