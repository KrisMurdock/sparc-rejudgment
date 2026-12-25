# SPARC: Same-Peer Averaging and Repeat Controls

Official code, manuscript, and reproduction scripts for
**When Rejudgment Trails Probability Averaging: Controlled Peer Feedback in
Natural Language Inference** (arXiv preprint; working paper).

[Paper PDF](paper/submission.pdf) ·
[LaTeX source](paper/submission.tex) ·
[Protocols](experiments/protocols/) ·
[Archival reports](experiments/reports/) ·
[Reproduction guide](docs/reproduction.md) ·
[Architecture notes](docs/architecture.md)

> **Status.** This is a working preprint prepared for arXiv, not a claim of
> submission or acceptance. The PDF in `paper/` uses non-anonymous preprint
> mode with author contact information. The raw request ledger is not
> redistributed; see [Data and artifacts](#data-and-artifacts).

## What is SPARC?

A model that rejudges after reading two peers' predictions may appear useful
when it is compared only with its own first answer. The peers' predictions can
also be combined without another model call, and an additional identical call
without peers measures ordinary resampling variation. SPARC makes both
controls explicit:

**S**ame-**P**eer **A**veraging and **R**epeat **C**ontrols.

Given a reviewer's post-feedback judgment (F), the protocol compares it on the
same paired units against:

- **P — Peer averaging.** The arithmetic mean of the *same* peers' normalized
  probability vectors, computed offline with **zero** additional reviewer
  calls.
- **R — Repeat control.** An independent no-peer repeat of the reviewer's
  first-pass request with identical request bytes.
- **L — Label-only feedback** (GLUE extension). The same prompt and peer order
  as F, but without the numeric probability vectors.

Because the output is a full categorical distribution, SPARC scores the whole
probability vector with multiclass Brier, averages within the independent unit
(source text for ANLI/TREC, bidirectional text pair for GLUE), and reports
cluster-bootstrap intervals. The paper's main claim is methodological and
behavioral: peer-conditioned rejudgment should be evaluated against both a
no-call probability average and, where available, an independent no-peer
resampling control.

## Headline results

Positive Brier differences mean that probability feedback is **worse** than the
comparator. All estimates below are copied from the frozen manuscript.

| Study / reviewer | Complete units | F − P (Brier) | Cluster interval | F − R |
| --- | ---: | ---: | --- | ---: |
| ANLI / Luna | 120 sources | +0.290 | [0.188, 0.397] (97.5%, source) | n/a |
| TREC / Luna | 120 sources | +0.031 | [−0.002, 0.070] (97.5%, source) | n/a |
| GLUE / Luna | 548 pairs | +0.0826 | [0.0520, 0.1127] (95%, pair) | −0.0005 |
| GLUE / Decision-1.1 | 548 pairs | −0.0409 | [−0.0597, −0.0229] (95%, pair) | −0.0107 |
| GLUE / Aliyun | 548 pairs | +0.0571 | [0.0284, 0.0884] (95%, pair) | −0.0028 |

F is probability feedback, P is the same peers' arithmetic probability pool,
and R is the independent no-peer repeat. For Decision-1.1, the no-peer repeat
already beats its different peer pool by 0.0302 Brier, so most of the apparent
feedback advantage is present without peer feedback. For Luna, the exact
matched-pair identity is

```text
B(F) - B(P) = [B(R) - B(P)] + [B(F) - B(R)]
```

which separates the no-peer repeat gap from the incremental feedback gap on
matched pairs. It is an accounting identity, not a causal decomposition.

The frozen GLUE diagnostic study uses 549 unique unordered pairs (1,098
directions) and rotates three reviewer roles. The full run scheduled 13,176
records, made 13,183 network attempts, recorded 15 terminal failures, and had
zero cache hits. A 48-pair exploratory numeric probe varies the peers' reported
temperatures (`T = 0.5` and `T = 2.0`) and finds output shifts without a clear
Brier gain. See the [paper](paper/submission.pdf) and
[archival reports](experiments/reports/) for all tables, intervals, and
limitations.

## Repository layout

| Path | Contents |
| --- | --- |
| `paper/` | Manuscript source, bibliography, PDF, working paper, and the unmodified official ACL LaTeX template |
| `figures/` | Vector PDFs used by the manuscript and the editable protocol SVG |
| `sparc/` | Python 3.11+ implementation of the decision gateway client, protocol runners, metrics, audits, and study analyses |
| `tests/` | Offline unit and local-mock integration tests; no network or model calls |
| `experiments/protocols/` | Frozen study designs, pre-registrations, and blinding/open-weight plans |
| `experiments/reports/` | Archival results, execution logs, failure notes, and limitations |
| `experiments/data/` | Local dataset directory (gitignored; see [docs/data.md](docs/data.md)) |
| `experiments/results/` | Local run ledgers and intermediate artifacts (gitignored) |
| `scripts/` | Package checks, manuscript build, offline reanalysis, and guarded billable run entry points |
| `docs/` | Reproduction guide, architecture and code map, and data provenance |

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/KrisMurdock/sparc-rejudgment.git
cd sparc-rejudgment
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
./scripts/check.sh
```

The test suite is offline and makes no paid model calls. To regenerate figures
and the protocol PDF, install the optional analysis dependencies:

```bash
python -m pip install -e ".[analysis]"
```

## Reproducing the paper

### Build the manuscript

With TeX Live and BibTeX installed:

```bash
./scripts/build_paper.sh
```

The script compiles `paper/submission.tex` with the unmodified local ACL style
files in `paper/template/`, checks for undefined references and citations, and
leaves the tracked `paper/submission.pdf` in place.

### Recompute the frozen analyses offline

The raw datasets and request ledgers are not committed. Supply local frozen
paths. The script never modifies the input ledgers; it copies the run metadata
and ledger into a fresh output directory before recomputing metrics.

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

This regenerates the audit, paired-direction, enrichment, tag-balance,
extended-analysis, and temperature-probe JSONs, plus the reliability,
main-results, robustness, and protocol PDFs. See
[docs/reproduction.md](docs/reproduction.md) for the full command-to-table
mapping and individual commands.

### Run the billable model study

The full GLUE diagnostic study makes paid API calls to the configured decision
gateway. It is **not** run by tests or by the default check script. Review
[the prospective protocol](experiments/protocols/prospective-study.md), set a
conservative budget in `.env` (copied from [.env.example](.env.example)), and
explicitly confirm the run:

```bash
cp .env.example .env
# Edit .env: set SPARC_BASE_URL and SPARC_API_KEY, and keep SPARC_MAX_CALLS,
# SPARC_MAX_COST_CNY, SPARC_MAX_RPS, SPARC_WORKERS and SPARC_TIMEOUT bounded.
CONFIRM_BILLABLE=1 ./scripts/run_conll_study.sh --env-file .env
```

The runner enforces the frozen protocol ceilings (15,000 attempts, CNY 20
conservative input reservation, 2 requests/s, 2 workers, 30 s timeout, 2
attempts per request) and refuses to start without `CONFIRM_BILLABLE=1`.
Execution metadata records the commit, source hash, request-ledger hash, call
count, cache hits, failures, and response aliases. Returned model strings are
gateway aliases, not verified weight revisions.

## Data and artifacts

The studies use public datasets (ANLI, TREC, GLUE Diagnostic, and HaluEval).
Preparation commands and source hashes are recorded in
[docs/data.md](docs/data.md) and the frozen protocols. `experiments/data/` and
`experiments/results/` are intentionally gitignored.

The raw request ledger is not redistributed because it contains benchmark text
and gateway metadata that require review before publication. The committed
manuscript and figures are the archival outputs. To audit the exact reported
numbers, supply a local copy of the frozen ledger to
`scripts/reproduce_offline.sh`; the loader verifies the dataset manifest and
request-ledger SHA-256 before scoring.

## Method naming

The paper names its controlled protocol **SPARC** (Same-Peer Averaging and
Repeat Controls). The implementation package is also named `sparc`. The
archival reports were written during the internal study and retain historical
development details, worktree labels, and commit hashes that are not resolvable
in this standalone repository; the scientific protocol, prompts, scoring, and
frozen numbers are unchanged.

## Citation

If you use SPARC or this artifact, please cite the manuscript and repository
(see [CITATION.cff](CITATION.cff)):

```bibtex
@misc{murdock2026sparc,
  title  = {When Rejudgment Trails Probability Averaging: Controlled Peer Feedback in Natural Language Inference},
  author = {KrisMurdock},
  year   = {2026},
  note   = {Working paper; SPARC protocol},
  url    = {https://github.com/KrisMurdock/sparc-rejudgment}
}
```

## License

- Implementation code and scripts: [MIT License](LICENSE).
- Manuscript, figures, and documentation: [CC BY 4.0](LICENSE-CC-BY-4.0.txt).
- The official ACL style files in `paper/template/` are included unmodified
  from [acl-org/acl-style-files](https://github.com/acl-org/acl-style-files)
  and remain subject to their upstream terms.

## Limitations

The study is a bounded behavioral and methodological result, not a general law
of multi-agent debate. Gateway aliases do not identify fixed underlying model
weights; GLUE labels are inherited; the three reviewer roles change peer sets
with the reviewer; and the exploratory analyses, alternative pools, calibration
bins, and temperature probe were chosen after primary outcomes. Human gold
adjudication, a fixed-peer multi-reviewer comparison, a contemporaneous
unperturbed temperature control, a feedback-prompt comparison, and an
open-weight replication remain outstanding. See the manuscript and
[experiments/reports/](experiments/reports/) for details.
