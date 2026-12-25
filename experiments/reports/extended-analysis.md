# Exploratory offline analysis of the frozen CoNLL ledgers

This analysis reads the complete GLUE Diagnostic `conll-diagnostic-v2` ledger (SHA-256
`e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f`)
and the completed ANLI/TREC `repeated-pipeline-v1` ledger. It makes no model calls. All
comparisons below were specified after inspecting the primary outcomes. The frozen
primary estimate and interval in the working paper remain unchanged. The script emits
full JSON, including all three reviewer roles and every calibration bin:

```bash
python -m sparc.conll_study.extended_analysis \
  --data-dir data/conll-diagnostic --run-dir results/conll-diagnostic-v2 \
  --repeated-data-dir data/repeated-pipeline \
  --repeated-run-dir results/repeated-pipeline-v1 \
  --output results/conll-extended-analysis.json
```

## Probability movement and choices

Each distribution is normalized before comparison. L1 ranges from 0 to 2; Jensen--Shannon
divergence uses natural logarithms. Directed KL is from the reference distribution to the
new distribution, with `1e-6` added to every class probability and subsequent
renormalization. These distances describe output movement, not whether an unseen model
attended to or reasoned about the peer fields. Valid counts below require both reviewer
outputs and both first-pass peers, so all rows use the 1096-direction common-peer subset.

| Reviewer | Repeat vs first: flips / L1 | Probability feedback vs first: flips / L1 | Probability feedback vs repeat: flips / L1 |
|---|---:|---:|---:|
| Aliyun | 8 / 0.020 | 67 / 0.111 | 67 / 0.110 |
| Decision-1.1 | 0 / 0.000 | 40 / 0.084 | 40 / 0.084 |
| Luna | 35 / 0.078 | 124 / 0.243 | 119 / 0.236 |

For Luna, the feedback-versus-first mean JS is 0.0301 nats and smoothed directed KL
is 0.261 nats; the repeat-versus-first values are 0.0052 and 0.0264. Among 935
directions where the peers' modal choices agree, 64 Luna feedback choices move from
outside that consensus into it and 27 move out. There are 65 flips *to* neutral and
53 *from* neutral. Thus feedback changes outputs, but it is not simply copying the
peer majority; and no randomized peer perturbation has established that the probability
fields, rather than labels or prompt context, caused the movement. The label-only
condition itself has 121 flips and mean L1 0.236 versus first judgment.

Luna's mean L1 movement under probability feedback is 0.184 when the two-peer average
has maximum probability at least 0.8 (745 directions), versus 0.374 below 0.6 (148).
By peer--peer L1 disagreement, it is 0.212 below 0.5 (854 directions) and 0.346 at
least 1.0 (72). These are selected observational strata with unequal sample sizes.

## Alternative pools and calibration

All peer pools use the **same two first-pass vectors** and no extra inference. The
LogOP is a normalized geometric mean with `1e-6` floor; entropy weighting uses
`1 - H(p)/log(3)` plus `1e-6` as each peer's weight. Vote pools the two hard argmax
labels as vote frequencies. Fixed temperatures 0.7 and 1.3 are applied independently
to each peer vector before arithmetic pooling; they were not fitted on GLUE labels.
These are sensitivity analyses, not pre-registered alternatives or optimized methods.

| Luna comparison, 1096 valid directions / 548 complete pairs | Mean Brier | Feedback minus pool, pair mean |
|---|---:|---:|
| Probability feedback | 0.3869 | -- |
| Equal-weight linear pool (frozen baseline) | 0.3043 | +0.0826 |
| LogOP | 0.3125 | +0.0744 |
| Entropy-weighted linear pool | 0.3198 | +0.0672 |
| Hard-label vote frequencies | 0.3645 | +0.0224 |
| Peer temperature 0.7, then linear pool | 0.3167 | +0.0703 |
| Peer temperature 1.3, then linear pool | 0.2974 | +0.0896 |

The exploratory ranking favors the softer fixed-temperature pool on this selected
dataset, but selecting 1.3 after viewing the results would leak test-set information
into a future method. The same-pair sign of Luna's gap is positive for every listed
pool; no multiplicity-adjusted inferential claims are made for these additions.

For any one-hot gold vector $y$ and two normalized peer vectors $p_1,p_2$,
the exact squared-error identity is
$B((p_1+p_2)/2,y)=[B(p_1,y)+B(p_2,y)]/2-\|p_1-p_2\|_2^2/4$.
On the directions where both peers are valid, the empirical diversity gains
over their mean individual Brier are 0.0250 for Luna's peer pair (1096
directions), 0.0537 for Decision-1.1's peer pair (1096), and 0.0353 for
Aliyun's peer pair (1098). This identity explains a built-in advantage of
arithmetic pooling over the **mean** individual peer score whenever peers
disagree; it does not guarantee that pooling beats the best single peer or
any reviewer, and it is not an identified cause of feedback behavior.

The 10-bin top-label ECE is 0.1321 for Luna probability feedback versus 0.0612 for
the linear peer pool. Multiclass Brier is decomposed class by class with 10 equal-width
one-vs-rest probability bins. Because probabilities vary within a bin, the exact identity
is **Brier = binned reliability - binned resolution + uncertainty + within-bin residual**.
It would be incorrect to omit the residual and claim an exact three-term Murphy
decomposition. On the shared 1096 directions, the terms are:

| Output | Reliability | Resolution | Uncertainty | Residual | Brier | Mean max probability | Zero gold mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| Luna probability feedback | 0.0646 | 0.3241 | 0.6495 | -0.0030 | 0.3869 | 0.875 | 29 |
| Equal-weight peer pool | 0.0157 | 0.3578 | 0.6495 | -0.0030 | 0.3043 | 0.848 | 0 |

The larger binned reliability term and smaller resolution both contribute to the
observed Brier gap; this is a description of these outcomes, not a causal attribution.
The peer pool reduces the 29 exact zero-gold-mass outputs to zero and is less sharp
on average. Exact zeros may originate in the elicitation interface or gateway, so the
result cannot identify a model-internal probability collapse. Full per-class reliability
curves for every reviewer and condition are in the generated JSON.

## Bidirectional coherence and task boundary

There are 549 planned source pairs. For Luna, the linear peer pool has both directions
correct in 379/548 complete pairs; probability feedback has 336/548, the independent
repeat 338/549, and label-only feedback 321/547. Gold-symmetric E/E, C/C and N/N pairs
should be distinguished from gold-asymmetric E/N pairs: predicted symmetry alone is
neither correctness nor a general coherence metric. The full JSON reports both/one/zero
correct and predicted symmetry separately for all four gold patterns and all conditions.

| Luna gold pattern | Planned | Peer pool jointly correct | Probability feedback jointly correct | Peer pool predicted symmetric | Feedback predicted symmetric |
|---|---:|---:|---:|---:|---:|
| E/E | 148 | 123/148 | 98/148 | 127/148 | 113/148 |
| C/C | 128 | 97/128 | 64/128 | 106/128 | 87/128 |
| N/N | 111 | 43/111 | 70/111 | 75/111 | 84/111 |
| E/N | 162 | 116/161 | 104/161 | 32/161 | 44/161 |

On the 548 pairs with both baseline and probability feedback, Luna moves from two
correct directions to one on 30 pairs and to zero on 2, while one becomes two on 29
pairs and zero becomes two on 1. The E/N pattern deserves independent gold review:
incorrectness relative to inherited GLUE labels is not proof of an inference error.

ANLI and TREC each have 120 independent source texts, two pipeline replicates, and
240 valid peer pairs. Peers disagree in modal choice on 26.3% of ANLI replicates
versus 2.5% of TREC replicates; their mean probability-vector L1 is 0.405 versus
0.100. Peer-pool accuracy is 70.8% versus 94.2%; reviewer first-pass accuracy is
57.9% versus 92.1%. These figures make lower peer complementarity and a higher
ceiling on TREC plausible boundaries, but task identity, class count, and selection
also differ, so they do not establish a causal explanation for the smaller TREC gap.

## Additional call cost

The peer pools use already-collected baseline outputs and add **zero** reviewer calls.
Each GLUE reviewer condition schedules 1098 calls. These are per-success observed
wall-clock request latencies, not serial end-to-end pipeline time. The cost estimates
cover **input tokens only** at repository-configured rates, with currencies kept
separate; output token counts and complete provider billing are unavailable.

| Reviewer | Condition | Successful / scheduled | Mean / P95 seconds | Input tokens | Estimated input cost |
|---|---|---:|---:|---:|---:|
| Luna | First judgment | 1098/1098 | 1.95 / 4.83 | 261,036 | USD 0.0261 |
| Luna | Independent repeat | 1098/1098 | 2.30 / 5.45 | 261,036 | USD 0.0261 |
| Luna | Label feedback | 1095/1098 | 2.24 / 5.29 | 331,122 | USD 0.0331 |
| Luna | Probability feedback | 1096/1098 | 2.47 / 5.88 | 435,113 | USD 0.0435 |
| Decision-1.1 | First judgment | 1098/1098 | 1.87 / 4.37 | 185,214 | USD 0.0078 |
| Decision-1.1 | Independent repeat | 1098/1098 | 2.01 / 4.89 | 185,214 | USD 0.0078 |
| Decision-1.1 | Label feedback | 1096/1098 | 2.01 / 5.29 | 281,340 | USD 0.0118 |
| Decision-1.1 | Probability feedback | 1096/1098 | 2.12 / 5.55 | 426,771 | USD 0.0179 |
| Aliyun | First judgment | 1096/1098 | 1.15 / 2.72 | 217,942 | CNY 0.0654 |
| Aliyun | Independent repeat | 1096/1098 | 1.19 / 2.80 | 217,942 | CNY 0.0654 |
| Aliyun | Label feedback | 1097/1098 | 1.16 / 2.72 | 278,942 | CNY 0.0837 |
| Aliyun | Probability feedback | 1097/1098 | 1.12 / 2.69 | 390,319 | CNY 0.1171 |

Latency reflects a gateway and network at one time; the comparison is operational,
not an intrinsic speed benchmark of the underlying weights.
