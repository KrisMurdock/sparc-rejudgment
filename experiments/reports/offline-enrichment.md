# Exploratory offline comparisons on the completed GLUE run

This analysis uses the frozen `conll-diagnostic-v2` ledger (SHA256 `e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f`) and the same 549 selected text pairs. It makes no model calls and does not revise the [pre-specified primary comparison](../protocols/prospective-study.md). All comparisons and strata below were chosen after seeing the GLUE results. Positive Brier differences mean probability feedback is worse than the comparison. The bootstrap intervals here use 2,000 pair-level draws for exploratory description; the paper's original primary interval still uses its frozen 20,000-draw calculation.

Reproduce with `python -m sparc.conll_study.offline_enrichment --data-dir <frozen-data-dir> --run-dir <conll-diagnostic-v2-run-dir> --output <local-json-path>`. The loader verifies the dataset manifest and ledger hash. Each overall comparison retains both directions from a source pair and uses only pairs complete for both methods; all rows below have 548 pairs and 1,096 directed examples. A fixed single peer means that peer's first-pass distribution, chosen by endpoint identity without gold-label selection. The three-way average combines all three first-pass distributions and requires no later feedback call.

| Reviewer receiving feedback | Versus fixed Aliyun | Versus fixed Decision-1.1 | Versus fixed Luna | Versus three-way first-pass average | Versus own first pass | Versus independent repeat |
|---|---:|---:|---:|---:|---:|---:|
| Aliyun | n/a | +0.069 | -0.026 | +0.064 | -0.004 | -0.003 |
| Decision-1.1 | -0.084 | n/a | -0.106 | -0.016 | -0.011 | -0.011 |
| Luna | +0.021 | +0.094 | n/a | +0.089 | -0.001 | -0.000 |

For Luna, the pair-bootstrap interval is [-0.016, +0.059] against fixed Aliyun, [+0.065, +0.122] against fixed Decision-1.1, and [+0.065, +0.112] against the three-way average. Thus its gap from the two-peer average (+0.083 in the frozen primary analysis) is not simply a gap from each individual peer: the comparison with Aliyun alone is unclear on these data. Decision-1.1 improves on the three-way average by 0.016 Brier in this exploratory comparison (interval [-0.029, -0.003]). These are observations about the three gateway endpoints under this protocol, not an identified model-ability law or a tuned deployment policy.

## Same-pair gap decomposition

For each reviewer, the following three differences use exactly the same 548 complete unordered pairs (1,096 directions): feedback minus peer average = (independent repeat minus peer average) + (feedback minus independent repeat). The identity holds for pair-mean Brier and accuracy differences; it is an arithmetic description, **not** a causal mediation analysis. The repeat is a fresh no-peer call. All intervals below are exploratory 95% pair-bootstrap intervals with 2,000 draws; the frozen primary interval retains its original 20,000 draws.

| Reviewer | Feedback - peer average | Repeat - peer average | Feedback - repeat |
|---|---:|---:|---:|
| Aliyun | +0.0571 | +0.0600 | -0.0028 |
| Decision-1.1 | -0.0409 | -0.0302 | -0.0107 |
| Luna | +0.0826 | +0.0831 | -0.0005 |

For Luna, the feedback-minus-repeat interval is [-0.0205, +0.0205] and the repeat-minus-peer-average interval is [+0.0508, +0.1173]. For Decision-1.1, the corresponding intervals are [-0.0187, -0.0031] and [-0.0520, -0.0081]. The large role reversal against peer averaging therefore mainly tracks different no-peer reviewer-versus-peer gaps in this sample. Decision-1.1 also has a smaller observed feedback gain over its own repeat; Luna does not have a clear one. Since the peer set changes with the reviewer in this three-model rotation, these contrasts cannot isolate an effect of reviewer identity at fixed peer evidence.

## Peer-conditioned descriptions

The following strata use the two first-pass peer choices. They can differ between the two directions of one text pair. Within a stratum, each source pair contributes the mean of its eligible direction or directions, and resampling would still use source pairs rather than directions. Pair counts therefore overlap between rows and must not be added to recover the 548 complete primary pairs. These are outcome-informed, post-hoc slices without inferential intervals or multiplicity claims.

| Reviewer | First-pass peers | Eligible directions | Source pairs | Feedback minus peer-average Brier | Feedback minus independent-repeat Brier |
|---|---|---:|---:|---:|---:|
| Luna | agree | 935 | 522 | +0.072 | -0.009 |
| Luna | disagree | 161 | 135 | +0.189 | +0.049 |
| Decision-1.1 | agree | 840 | 497 | -0.039 | -0.010 |
| Decision-1.1 | disagree | 256 | 205 | -0.036 | -0.018 |

For Luna, the descriptive peer-average gap is larger when the peers disagree, and the sign against an independent repeat also changes across those strata. Peer disagreement is not randomized, so this does not show that disagreement caused the gap. Correctness-based slicing is even more dependent on gold labels: Luna's feedback-minus-average Brier is -0.059 / +0.215 / +0.102 when zero / one / both peers choose the gold label, respectively; Decision-1.1's corresponding values are -0.293 / -0.037 / +0.011. These slices cannot serve as a test-time routing rule because peer correctness is unknown at inference time. They motivate a separately designed intervention; the blind label-review sample is instead selected without using these outcomes.

No original GLUE label was changed here. A [domain-balanced, outcome-blind packet](../protocols/blind-review-protocol.md) is prepared for two independent human annotators; its results are pending and must be reported separately from the frozen primary estimate.
