# Local datasets

This directory is gitignored except for this README. Populate it with public
dataset copies using the preparation commands:

```bash
python -m sparc prepare-conll \
  --data-dir experiments/data/conll-diagnostic \
  --raw-file experiments/data/raw/diagnostic-full.tsv
```

Expected subdirectories for the full paper workflow:

- `conll-diagnostic/` — frozen 549-pair GLUE Diagnostic selection
  (`manifest.json`, `pilot.jsonl`);
- `raw/` — downloaded raw files such as `diagnostic-full.tsv`;
- `repeated-pipeline/` — frozen 120-source ANLI/TREC selection;
- `conll-temperature-probe-v1/` — frozen 48-pair temperature-probe plan.

See [docs/data.md](../../docs/data.md) for public sources, expected hashes, and
privacy rules. Never commit raw benchmark text, credentials, or private
metadata.
