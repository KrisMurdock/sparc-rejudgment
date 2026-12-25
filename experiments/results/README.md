# Local run ledgers and analysis outputs

This directory is gitignored except for this README. Run ledgers, metrics,
logs, and intermediate analyses stay local because request ledgers contain
benchmark text and gateway metadata.

Typical local layout for the frozen paper workflow:

- `conll-diagnostic-v2/` — frozen GLUE diagnostic run (`metadata.json`,
  `requests.jsonl`, `metrics.json`, `audit.json`, `paired-directions.json`,
  `report.md`);
- `repeated-pipeline-v1/` — ANLI/TREC two-replicate run;
- `conll-temperature-probe-v1/` — temperature-probe run and analysis;
- `reproduced/` — default output directory of
  `scripts/reproduce_offline.sh`.

The reproduction script copies input metadata and ledgers into a fresh output
directory before recomputing metrics, so frozen inputs are never modified.
Before sharing any file from this directory, follow the privacy checklist in
[docs/data.md](../../docs/data.md).
