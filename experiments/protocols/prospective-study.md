# CoNLL linguistic diagnostic study: frozen design before new model calls

**Status, 2 December 2026:** design only. The GLUE file has been downloaded and structurally inspected; no GLUE example has been sent to a model. This is a local prospective protocol, not an external registration. Any necessary deviation must be dated and disclosed before examining new outcomes.

## Research question and evidence boundary

Does an additional decision model preserve information in two peer probability vectors better than their direct average on linguistically controlled NLI examples? Does the answer change when the reviewer sees peer labels alone, or when it is called a second time with no peers? This is a behavioral study of model outputs. It cannot reveal internal reasoning or establish social conformity from agreement alone.

The completed ANLI/TREC runs motivated this question. They are development evidence, not part of this study's confirmatory sample. We will not change prompts, models, exclusions, primary score, or sample size after viewing GLUE model outcomes.

## Data freeze

- Source: the GLUE authors' [full Diagnostic TSV](https://dl.fbaipublicfiles.com/glue/data/diagnostic-full.tsv), described on the [official diagnostic page](https://gluebenchmark.com/diagnostics/). Raw SHA256: `f3e30cb6e5b8f229c0883f3da66d7378c6f037a5c89be9ca7d33929ab3333115` (265,530 bytes).
- The file has 1,104 directed examples in 552 consecutive reverse-direction pairs. Each pair shares domain and four linguistic-tag fields. Labels are entailment, neutral, or contradiction. Treat the unordered pair, including both directions, as the uncertainty unit.
- Exactly two unordered text pairs appear twice. Pair index 268 repeats pair 267 with identical labels and is retained once. Pair indices 532 and 533 assign different gold labels to the same texts and are excluded in full before calls. Indices are zero-based among consecutive pair blocks. Thus the planned analysis set contains **549 unique unordered pairs, 1,098 directed examples**. Selected JSONL SHA256: `9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd`. No manual choice based on model behavior is permitted.
- Preserve all five domains and all four coarse tag fields; tags may overlap. Do not balance, reweight, train, tune prompts, or call this a representative language distribution. Publish category counts and interpret tagged slices as descriptive diagnostics only.
- Make source text and gold available only in the gitignored local data directory. Requests contain premise, hypothesis, and option definitions, never gold, tag, domain, row number, or pair ID. Save raw and selected-data SHA256 in the manifest.

## Conditions and roles

Each of the three existing gateway models acts once as a reviewer, with the other two as peers. For each directed example and model, collect four conditions:

1. `baseline`: independent first choice and full class probabilities.
2. `independent_repeat`: a genuinely new call with **identical baseline request bytes** and a separate cache namespace; no peer outputs. This controls for an extra call and observed service variation.
3. `label_feedback`: the same original example and two anonymized peer choices, with no numeric probabilities.
4. `probability_feedback`: the same original example and peer choices plus their full probability vectors.

The latter two conditions use identical instructions, expert identity order, and baseline peer outputs. Their request bodies may differ only by the peer probability fields. The independent repeat uses a separate cache namespace from the first baseline; all feedback requests have distinct request hashes and cannot reuse a baseline response. The response's choice and complete probability vector are required. No chain-of-thought or self-reported explanation is requested. Record service model field, response hash, request hash, timestamp, usage, and failure reason; gateway aliases do not prove underlying model identity or version.

Total planned records: `1,098 × 3 × 4 = 13,176`. The peer average is computed offline from the two first-pass peer vectors for each reviewer and adds no call. All comparisons use the same first-pass peers. Calls for feedback conditions are interleaved across examples, roles, and conditions after the baseline phase to reduce time-order confounding; no outcome-based scheduling.

## Frozen comparisons

**Single primary contrast:** for the Luna reviewer, multiclass Brier(`probability_feedback`) minus Brier(equal-weight peer probability average), two-sided. Average the two directed-example differences within each unordered text pair, then average over complete pairs. Report the point estimate and a 95% paired cluster-bootstrap percentile interval with 20,000 fixed-seed draws. Positive means feedback is worse. This extends the ANLI finding to an independent, linguistically tagged diagnostic dataset; it does not estimate a natural population mean.

**Pre-specified secondary contrasts:** for Luna, probability feedback versus its independent repeat, and probability versus label-only feedback. Repeat all three comparisons descriptively for the other two reviewer roles. Report accuracy, Brier, high-confidence error frequency at chosen-class probability ≥0.9, correction/harm transitions, wrong-choice confidence increase, and extra call/time cost. Use paired unordered-pair clustering; identify all secondary intervals as exploratory, without treating any favorable result as a replacement primary. Normalize valid output vectors for scoring, preserve raw values, and report zero-gold-probability/NLL clipping sensitivity.

**Linguistic diagnostics:** within each of the four author-provided coarse tag families and each fine tag with at least 20 unordered pairs, report sample size, observed Brier difference, accuracy difference, and high-confidence errors. Tags overlap, so the slices are neither disjoint nor independent tests. Also show gold-label confusion tables and the two directions' paired outcomes. Do not infer a linguistic mechanism merely because a slice differs; inspect examples and consider label ambiguity. Any new annotation rubric must be fixed before annotators see model outcomes.

## Missingness, audit, and stopping

No favorable-result stopping or sample replacement. All 1,098 selected examples are scheduled once per method and role. A failed request stays in the accuracy denominator as incorrect; Brier requires valid paired outputs and reports complete-pair coverage. Since multiclass Brier lies in [0, 2], missing paired differences lie in [−2, +2]; report worst-case all-planned bounds. A missing entire tag family makes its analysis undefined, not silently omitted. Do not repurpose independent-repeat responses to replace failures in another condition.

Freeze data, prompts, code, tests, hash manifest, and a call ceiling before starting. Proposed local limit: at most 15,000 network attempts, 2 requests/s, 2 workers, 30 s timeout, 2 attempts per request, CNY 20 UTF-8 input reservation. These are stop ceilings, not a billing guarantee. Based on the previous 2,880-call run, full execution is expected to take hours. An interruption leaves a partial run; there is no automatic online resume, no outcome-based replacement, and no merging of separately started runs as if they were one sample. Preserve raw responses locally with restricted permissions, verify a no-network offline reanalysis, and never commit credentials or full benchmark examples.

The implementation commands are `python -m sparc prepare-conll`, `python -m sparc --env-file ../../.env run-conll --run-name conll-diagnostic-v1`, and `python -m sparc analyze-conll --run-dir results/conll-diagnostic-v1`. Preparation and analysis are offline apart from a missing raw-data download during preparation; `run-conll` makes the billable model calls. The output and cache names must be new; a resumed experiment may not silently reuse prior cache entries as independent calls.

## Criteria for a CoNLL full-paper claim

The existing ANLI finding and this GLUE result must be reported regardless of direction. A positive primary contrast on GLUE would support a bounded cross-dataset claim that direct peer averaging outperforms this reviewer under this protocol. A zero or opposite contrast is also publishable evidence about scope, but requires revising the central claim. The label-only and independent-repeat conditions can narrow behavioral explanations; they do not identify hidden internal causes. A CoNLL submission additionally needs careful analysis of tagged examples, related-work positioning, reproducibility materials, and limitations about public-data exposure and opaque model revisions. No acceptance claim follows from passing an experiment gate.
