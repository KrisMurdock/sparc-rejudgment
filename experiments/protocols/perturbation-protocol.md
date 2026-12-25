# GLUE probability-temperature intervention: frozen exploratory protocol

**Frozen before new calls, 3 December 2026.** This is a post-hoc follow-up to
the completed GLUE study, not a second confirmatory sample. All original
feedback outcomes and aggregate analyses had already been seen when this
protocol was written. It must be reported regardless of direction, with no
new primary or multiplicity-adjusted claim.

The existing `conll-diagnostic-v2` ledger is the sole source of GLUE samples,
first-pass peer vectors, and the unperturbed probability-feedback control.
The intervention holds fixed the Luna reviewer, both peers, the original
sample, peer identities/order, peer modal labels, feedback instructions, and
answer criteria. It changes **only** each peer's numeric probabilities by
applying a power temperature to the normalized vector: for class $k$,
$q_k(T)=p_k^{1/T}/\sum_j p_j^{1/T}$, with $T=0.5$ (sharpen) or $T=2.0$
(soften). Zero entries remain zero. Both temperatures preserve the peer
argmax and are fixed without fitting GLUE labels. The original, unperturbed
request is the $T=1$ control. No reviewer draft is added. These interventions
test response to numeric confidence under one prompt; they do not test
response to incorrect labels or identify an internal causal mechanism.

Select exactly 12 source pairs in each of four inherited gold-pattern strata:
E/E, C/C, N/N, and E/N. Within a stratum, order complete eligible pairs by
SHA-256 of the UTF-8 string `20261203:<group_id>` and take the first 12.
Eligibility requires both directions' original probability-feedback responses
and both peers' first-pass responses to be valid; it does not depend on
accuracy, Brier, probabilities, tags, or qualitative cases. This yields 48
pairs, 96 directions and **192 planned new calls**. The preparation command
stores selected IDs, request hashes, source-ledger hash, and a plan hash in
gitignored local files before any new calls. It validates that each new
request differs from the original feedback request only in the two probability
objects. An attempt is rejected if the output directory already exists.
The prepared 192-request plan has SHA-256
`be73fe75803f263df792e0d78e0fb1e40f659f330bd8c06e095bb45e88196559`;
all 192 requests have numeric fields different from their original controls.

Run the two temperatures interleaved in seeded order. Limits are one worker,
at most 2 requests/s, 30 s timeout, two attempts per request, **220 total
network attempts**, and CNY 1 conservative input reservation. Abort on
authentication failure, cost/call exhaustion, or three consecutive terminal
HTTP 429 failures. Preserve every success and failure in an append-only local
ledger; do not replace failed items or merge a restarted run. The run is
private and gitignored because request bodies contain benchmark text.

On source pairs complete in both $T=1$ and a treatment, report mean
paired Brier difference, a 95% pair-bootstrap interval from 2,000 draws,
choice flips, vector L1, and the directional change in reviewer mass on the
gold class. Report coverage and missingness separately. A nonzero difference
shows an output effect of changing the numeric fields under this gateway;
a near-zero contrast does not prove those fields were ignored, because the
chosen transformations may be insufficient or outputs may be discrete.
No success criterion based on a favorable sign determines whether a result
is included.
