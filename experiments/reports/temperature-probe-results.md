# Fixed-peer GLUE probability-temperature probe

This is the exploratory follow-up specified in
[the pre-call protocol](../protocols/perturbation-protocol.md). It does not modify the
549-pair frozen primary analysis. One reviewer (Luna) saw the same original
GLUE example, two peers, peer labels/order and feedback prompt as before;
only the two peer probability vectors changed. The sample was selected by
hash within four inherited gold-pattern strata, 12 pairs per pattern.

The prepared plan SHA-256 was
`be73fe75803f263df792e0d78e0fb1e40f659f330bd8c06e095bb45e88196559`.
The source ledger SHA-256 was
`e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f`.
The new local ledger SHA-256 is
`eba74a4182f9a846039ab1b95617aa7cef9a91223af2b4bde41e956fec59369e`.
All 192 planned calls succeeded (96 per temperature, 48 complete pairs);
one request succeeded on its second attempt after HTTP 500, for 193 total
network attempts. There were no replacements or cache replays. The run used
the frozen request-plan implementation at commit `4dfd4c7`, one worker,
2 requests/s ceiling, 30-second timeout, two attempts per request,
220-attempt ceiling and CNY 1 conservative input reservation. Actual
reservation was CNY 0.183. The gateway reported 76,573 input tokens across
both conditions, approximately USD 0.00766 at the configured input-only rate;
output charges are excluded. Mean successful request latency was 3.17 s,
P95 8.54 s.

| Numeric peer treatment | Peer mean max $p$ | Reviewer mean max $p$ | Choices differing from historical $T=1$ | Mean reviewer L1 vs historical $T=1$ | Pair-mean Brier minus historical $T=1$ (exploratory 95% pair interval) |
|---|---:|---:|---:|---:|---:|
| Sharpen, $T=0.5$ | 0.940 | 0.869 | 6/96 | 0.135 | -0.0099 [-0.0434, +0.0218] |
| Soften, $T=2.0$ | 0.742 | 0.865 | 6/96 | 0.126 | +0.0198 [-0.0187, +0.0599] |

The two **same-run** treatments differ by mean reviewer L1 0.138 and four
choices among 96 directions. Their sharp-minus-soft pair-mean Brier
difference is -0.0298, with exploratory 95% pair-bootstrap interval
[-0.0672, +0.0094]. The reviewer's mean maximum probability differs by
only +0.0043 despite the +0.1977 change in the two peers' mean maximum
probability. On these same 96 directions, the older no-peer first-versus-
repeat comparison has mean L1 0.080 and four choice flips. That control uses
a **different prompt and collection time** and cannot be subtracted as a
precise noise estimate for the treatment calls.

The two interventions yielded distinguishable observed outputs, so a literal
claim that all numeric peer probabilities are ignored is unsupported. The
large input confidence change, small reviewer sharpness change, and Brier
intervals crossing zero suggest weak translation of numerical confidence
under this prompt and service state. They do not prove a systematic causal
effect beyond stochastic call variation: no contemporaneous repeated
$T=0.5$, $T=1$, or $T=2$ calls were collected, and the historical control
was produced earlier. A future randomized, replicated intervention with
fixed model revisions would be needed for that claim. The same 48 selected
pairs and inherited gold labels also limit generalization.

The local `data/conll-temperature-probe-v1/` and
`results/conll-temperature-probe-v1/` directories contain the private plan,
ledger, metadata and machine-readable analysis, all gitignored. They can be
verified offline with:

```bash
python -m sparc.conll_study.temperature_probe analyze \
  --data-dir data/conll-diagnostic --run-dir results/conll-diagnostic-v2 \
  --probe-dir data/conll-temperature-probe-v1 \
  --output-dir results/conll-temperature-probe-v1
```
