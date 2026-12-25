# Post-hoc composition check for GLUE linguistic tags

This no-network analysis uses the frozen `conll-diagnostic-v2` ledger (SHA256 `e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f`) and 548 complete source pairs. It does not revise the prospective primary contrast or treat overlapping GLUE tags as randomized treatments. Reproduce with `python -m sparc.conll_study.tag_balance --data-dir <frozen-data-dir> --run-dir <conll-diagnostic-v2-run-dir>`.

For each source pair, the outcome is Luna probability-feedback Brier minus the average of its two first-pass peers, averaged across both directions. Each pair is assigned its source domain and the unordered combination of its two gold relations. Within each domain-by-gold-pattern stratum that has at least five tagged and five untagged complete pairs, subtract the untagged mean outcome from the tagged mean. Average these stratum differences with weights equal to the total number of complete pairs in each included stratum. Report the number of pairs excluded for lack of shared support. This is a descriptive standardization, not a treatment effect or a multiplicity-adjusted test; it also does not adjust for overlapping tags or gold-label ambiguity.

| Coarse tag | Tagged / untagged pairs | Raw tagged / untagged mean Brier gap | Shared strata | Pairs in shared strata / excluded | Standardized tagged minus untagged |
|---|---:|---:|---:|---:|---:|
| Knowledge | 142 / 406 | +0.218 / +0.035 | 12 | 358 / 190 | +0.129 |
| Lexical Semantics | 183 / 365 | +0.040 / +0.104 | 15 | 440 / 108 | -0.081 |
| Logic | 180 / 368 | +0.109 / +0.070 | 16 | 479 / 69 | +0.009 |
| Predicate-Argument Structure | 211 / 337 | +0.036 / +0.112 | 19 | 528 / 20 | -0.037 |

The raw Logic difference largely disappears under this standardization. The Knowledge difference remains positive in the supported strata, but 190 pairs lack the required within-stratum comparison, and the gold labels and tags have not been independently adjudicated. These numbers motivate linguistic inspection; they are not evidence that a Knowledge phenomenon causes the reviewer gap. The [outcome-blind label review](../protocols/blind-review-protocol.md) remains pending.
