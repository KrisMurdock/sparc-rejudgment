# Data and artifact provenance

The paper uses public datasets. Raw benchmark text, request ledgers, and
gateway metadata are stored locally under `experiments/data/` and
`experiments/results/` and are gitignored.

## Public sources

| Dataset | Source | Frozen handling |
| --- | --- | --- |
| GLUE Diagnostic | <https://dl.fbaipublicfiles.com/glue/data/diagnostic-full.tsv> | SHA-256 `f3e30cb6e5b8f229c0883f3da66d7378c6f037a5c89be9ca7d33929ab3333115`; 552 consecutive reverse-direction pairs are reduced to 549 unique unordered pairs (1,098 directions) by removing one exact duplicate and two conflicting-label copies. Selected JSONL SHA-256 `9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd`. |
| ANLI | <https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip> | ANLI R3/test sources; balanced over three gold relations; exact URLs and archive hashes are recorded in each run manifest. |
| TREC coarse | <https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label> (mirror: <https://raw.githubusercontent.com/thtrieu/qclass_dl/master/data/train>) | Coarse question classification sources, balanced over six categories. |
| HaluEval (historical studies) | <https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json> | Used only by the earlier pilot/confirmation/reflection studies; not part of the final GLUE diagnostic selection. |

The implementation verifies source and selected-sample hashes before freezing
data. It refuses to overwrite an existing frozen directory and refuses to
silently substitute a failed request with a later response.

## What is not redistributed

- **Raw request ledgers** (`experiments/results/*/requests.jsonl`) contain full benchmark
  examples and gateway metadata. They are necessary to audit the frozen
  numbers but are not published here.
- **Dataset copies** under `experiments/data/` may be subject to upstream
  dataset terms and are not committed.
- **Filters, logs, caches, and temporary outputs** remain local.

The committed manuscript and vector figures are the archival outputs. To
verify or extend the analysis, supply a local frozen ledger to
`scripts/reproduce_offline.sh`; the loader checks the manifest and ledger
SHA-256 before scoring.

## Preparing the GLUE diagnostic selection

```bash
python -m sparc prepare-conll \
  --data-dir experiments/data/conll-diagnostic \
  --raw-file experiments/data/raw/diagnostic-full.tsv
```

Expected frozen selection:

- 549 unordered pairs / 1,098 directions;
- five domains and four overlapping coarse tag families;
- selected JSONL SHA-256
  `9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd`;
- one exact duplicate removed and one conflicting-label text pair (two rows)
  excluded entirely.

## Preparing ANLI/TREC sources

`prepare-repeated` requires local raw files and explicit exclusion directories
from earlier development samples:

```bash
python -m sparc prepare-repeated \
  --data-dir experiments/data/repeated-pipeline \
  --anli-archive <path/to/anli_v1.0.zip> \
  --verifier-labels <path/to/anli_verifiers.jsonl> \
  --trec-file <path/to/trec_clean.label> \
  --exclude-data <path/to/previous-pilot-data>
```

The resulting manifest records all raw file hashes and the selected subset
hash. The balanced selection is 120 unique ANLI sources and 120 unique TREC
sources; each source is evaluated with two complete pipeline replicates.

## Privacy and release checklist

Before sharing a new ledger or derived artifact:

1. Confirm the benchmark terms permit redistribution.
2. Remove gateway URLs, credentials, headers, and operational metadata.
3. Check that no private or proprietary text is embedded in prompts or
   responses.
4. Verify that any published aggregate file can be reproduced from public or
   approved inputs.
5. Never commit `.env`, API keys, or raw authorization headers.
