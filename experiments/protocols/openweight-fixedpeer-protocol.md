# Fixed-peer logprob replication: frozen plans and gateway preflight

This is a prospective follow-up to the completed GLUE Diagnostic study. It
does not change the 549-pair primary result or the blinded human-label audit.
At protocol freeze, no model completion had been requested. The gateway's
read-only model listing on 3 December 2026 exposed `qwen3.5-27b` and
`qwen3.5-122b-a10b`, but gives only an alias and `owned_by=openai` for each.
The [27B](https://huggingface.co/Qwen/Qwen3.5-27B) and
[122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) upstream weight
repositories are public. An alias-to-weight revision mapping has **not**
been verified. Until it is, results must be described as gateway-served
open-weight-family candidates, not a fixed-weight reproduction.

## Frozen sample and peers

- Input: the selected 549-pair GLUE JSONL with SHA-256
  `9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd`
  and the completed request ledger with SHA-256
  `e0bf3c27a5df6854efb77541119091e33c61b60148987a1465dda5e92f212d9f`.
- Eligible pairs have both directions and valid first responses from all
  three original endpoints. Sort eligible `group_id`s within each of C/C,
  E/E, E/N, N/N by `SHA256("20261204:" + group_id)` and take the first 30.
  The ordered 120-ID list, in that pattern order, has canonical compact-JSON
  SHA-256 `0763f4bd8ff02c9aa6065ce8487e615739c6de521ee5134a6b89d0691fb04772`.
  No outcome from a new reviewer enters selection.
- The offline `prepare` implementation produces exactly 2,880 request rows;
  their canonical JSONL SHA-256 is
  `0bea4d1eeb93f6485ee63c8d8746764735b05913d94294a72a29d1813d6cce42`.
  Reproduce the private, non-overwriting plan from the data-bearing main
  checkout after merge with:

  ```bash
  python -m sparc.conll_study.openweight_fixed_peer prepare \
    --data-dir data/conll-diagnostic \
    --run-dir results/conll-diagnostic-v2 \
    --output-dir data/conll-openweight-fixedpeer-plan-v1
  ```

  Before merge, run the command from this worktree with `--data-dir
  ../../data/conll-diagnostic` and `--run-dir
  ../../results/conll-diagnostic-v2`; the worktree does not contain ignored
  source data. The output directory contains benchmark text and stays
  gitignored.
- Peer set AD is the frozen first responses of Aliyun and Decision-1.1;
  peer set AL is Aliyun and Luna. Each new reviewer sees exactly the same
  peer vectors for a given set and direction. Their labels, normalized
  probabilities, anonymous order, and source hashes are recorded. The sets
  are named by membership. On the frozen 240 directions, the historical
  equal-weight AD and AL pools score 0.4127 and 0.4260 Brier, respectively.
  This 0.0133 difference is modest; the experiment can compare reviewers
  under identical evidence, but cannot by itself establish a broad
  strong-versus-weak peer threshold.

## Core conditions and estimands

For each new reviewer and direction, collect an independent first judgment
and an identical-request no-peer repeat under distinct local cache namespaces;
the gateway must confirm that identical requests are not replayed from its
own cache, since namespace metadata is not part of Chat Completions.
For each peer set collect label-only and probability feedback. All feedback
uses those same frozen first peer responses; the reviewer draft is omitted
in the core conditions to match the original GLUE design. Randomize call
order within bounded blocks and record timestamps. The primary within-role
contrast is pair-mean multiclass Brier(probability feedback) minus
Brier(equal-weight peer pool), separately for AD and AL. Also report the
matched feedback-minus-repeat and label-minus-probability contrasts, 20,000
fixed-seed paired pair-bootstrap draws, paired coverage, and all-planned
worst-case Brier bounds. Across-reviewer differences under a fixed peer set
are descriptive until the service revision is established.

With two reviewers, 240 directions and two peer sets, the core plan is
`240 * 2 * (2 no-peer + 2 feedback * 2 sets) = 2,880` completions. No
retries or replacements are permitted in the frozen batch; a failed call is
recorded as missing. Additional reviewers, explicit-fusion/self-draft prompts,
and interleaved `T=0.5,1.0,2.0` feedback with a same-condition repeat are
separate secondary plans. They must be frozen and budgeted before any calls;
historical `T=1` is not a contemporaneous control.

## Probability and service contract

Use OpenAI-compatible `/chat/completions` with `temperature=0`,
`max_tokens=1`, `logprobs=true`, and `top_logprobs=20`. The request asks for
one of `A` (entailment), `B` (neutral), or `C` (contradiction) as the entire
answer. For a successful response, require one choice, one content token,
an A/B/C generated token, all three distinct A/B/C entries in its first
`top_logprobs`, finite logprobs, and no non-content reasoning token. Normalize
only those three returned logprobs with log-sum-exp. Missing option tokens,
whitespace variants, malformed probabilities, refusals, or extra output are
contract failures; do **not** impute an epsilon floor or infer a vector from
free text. Record response `model` and `system_fingerprint` when available,
but neither alone proves an upstream weight revision. See the
[official OpenAI Chat Completions schema](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
for the `logprobs` and `top_logprobs` response fields; the tested gateway
behavior is recorded below.

Before a batch, a separately approved, bounded preflight must confirm both
candidate IDs accept the request, return all A/B/C top-token logprobs on
representative NLI texts, and disclose a stable provider mapping to exact
upstream weight revisions or record that this requirement failed. It must
also verify the gateway's tokenizer behavior and whether a one-token limit
is applied to visible content or hidden reasoning. Freeze response model,
fingerprint, SDK version, prompt, selection, plan SHA-256, currency-specific
input/output prices, and a hard call/cost ceiling after preflight. The local
SDK is `openai==2.41.1`; no training or test gold is sent in a request.

## Release gate

The 2,880-call batch is **not authorized by this protocol**. It remains
blocked until the user approves a concrete currency-denominated budget and
the preflight satisfies the probability contract. Never log credentials,
headers, raw private response bodies, or human audit keys. Publish only
aggregate results and an artifact checked for benchmark text and gateway
metadata. The unfilled annotation packet remains sealed and independent of
this model experiment.

## Preflight outcome, 3 December 2026

The private plan was regenerated at `data/conll-openweight-fixedpeer-plan-v1/`
with the frozen 2,880-row hash. The bounded preflight used two synthetic NLI
sentences outside GLUE, one no-peer and one probability-feedback request per
candidate. It made four Chat Completions attempts at 1 RPS and no retries.
Both `qwen3.5-27b` requests returned HTTP 400; both `qwen3.5-122b-a10b`
requests returned HTTP 403. No option logprobs, token usage, or response model
metadata were returned. One further 27B diagnostic request confirmed that
the 400 error text mentions `logprobs` and `top_logprobs`, but the gateway
provided no standard error code or parameter. Read-only `models.retrieve`
returned HTTP 401 for both aliases. The private, text-free status report is
`results/conll-openweight-preflight-v1/preflight-summary.json`. This failed
preflight blocks `run`; no GLUE request or 2,880-call batch was sent. Exact
weight revisions and currency-specific prices remain unverified.

## Execution interface after service repair

The `preflight` command makes exactly four synthetic Chat Completions calls,
stores a private append-only journal, and exits nonzero unless all four
responses meet the token-probability contract:

```bash
python -m sparc.conll_study.openweight_fixed_peer preflight \
  --plan-dir data/conll-openweight-fixedpeer-plan-v1 \
  --output-dir results/conll-openweight-preflight-v2 \
  --env-file .env --max-rps 1
```

## Frozen v2 candidate plan, 3 December 2026

The v1 candidates above remain in the record but cannot be used for a batch.
The read-only gateway list exposed alternative aliases. Bounded synthetic
probes, with no GLUE text or gold labels, found two candidate IDs that pass
the one-token A/B/C logprob contract when thinking is explicitly disabled:
`yealink/qwen3.8-27b` (response model `qwen3.8-27b`, fingerprint
`vllm-0.28.0-8c619ffc`) and `yealink/deepseek-v4-flash` (response model
`deepseek-v4-flash`, fingerprint `vllm-0.31.0-dp4-ep-a59bbbf9`). Each passed
both the baseline and probability-feedback synthetic conditions. The
request includes `extra_body={"chat_template_kwargs":{"enable_thinking":false}}`
for both IDs; this is part of the frozen request hash. The
[Qwen model card](https://huggingface.co/Qwen/Qwen3.8-27B) and
[DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
publish weights, but the gateway has not confirmed the exact served weight
revisions or prices. A matching response model name and vLLM fingerprint do
not prove checkpoint identity.

Other synthetic probes failed or were unsuitable: `qwen3.5-35b-a3b` returned
403; `yealink/Qwen3-Coder` returned 500; `yealink/qwen3.8-27b`,
`tencent/deepseek-v4.1-flash-1017`, and `yealink/deepseek-v4-flash` used
hidden reasoning by default; and `volcengine/deepseek-v3.2` returned complete
probabilities under response model `volcengine/deepseek-v4-flash-ga-260731`,
so its alias did not identify the requested family. Private text-free probe
reports are under `results/conll-openweight-discovery-v1/` through `-v5/`.

The new plan keeps exactly the same 120 pair IDs, historical peers, six
conditions per reviewer and direction, and 2,880 total requests. Its two
reviewers, in plan order, are `yealink/qwen3.8-27b` and
`yealink/deepseek-v4-flash`. The canonical plan JSONL SHA-256 is
`4ca6d1b82694d7a1d93ce031e0e3a7cf95089de4d31d24b577f919b211356454`.
It was generated without model calls using:

```bash
python -m sparc.conll_study.openweight_fixed_peer prepare \
  --data-dir data/conll-diagnostic \
  --run-dir results/conll-diagnostic-v2 \
  --output-dir data/conll-openweight-fixedpeer-plan-v2 \
  --candidate-model yealink/qwen3.8-27b \
  --candidate-model yealink/deepseek-v4-flash \
  --disable-thinking-model yealink/qwen3.8-27b \
  --disable-thinking-model yealink/deepseek-v4-flash
```

`run` accepts only a plan hash committed in the code's frozen-plan registry.
Probing a new candidate or preparing a draft plan does not authorize a batch.
The v2 plan requires its own four-call formal preflight, currency-specific
prices, and user approval of explicit call and cost ceilings. Exact served
revisions require provider confirmation. If unavailable, the run must use
the explicit unverified-provenance mode described below; it cannot support
a fixed-weight reproduction claim. No GLUE requests have been sent under v2.

For a v2 formal preflight, use the same `preflight` command above with
`--plan-dir data/conll-openweight-fixedpeer-plan-v2` and a fresh output
directory. A response model whose final ID component differs from the
requested model fails the identity check, even when its option logprobs are
otherwise valid. This check is necessary but does not establish a fixed
checkpoint revision.

## V2 formal preflight outcome, 3 December 2026

The frozen v2 plan passed a fresh formal preflight: 4/4 synthetic calls
returned complete option logprobs, one visible output token, no reported
reasoning token, and response-model IDs matching their requested model names.
Both baseline and probability-feedback checks passed for each candidate.
The private report is
`results/conll-openweight-preflight-v2/preflight-summary.json`; its plan hash
matches `4ca6d1b82694d7a1d93ce031e0e3a7cf95089de4d31d24b577f919b211356454`.
The read-only model list supplies only each alias and `owned_by=openai`; it
contains no weight revision or price field. Exact served revisions and
currency-specific prices remain unverified. The passing probability contract
does not authorize the 2,880-call batch. Without checkpoint provenance, the
paper may describe gateway-served open-weight-family behavior only.

The prospective `run` command requires a passing preflight journal, an
explicit approval string equal to the frozen plan SHA-256, and the gateway's
input/output prices. The private provenance JSON maps each candidate ID to
one of two exact forms. A verified entry contains `verification: "verified"`,
`upstream_repo`, a 40- or 64-character hexadecimal `revision`, and a
nonempty `provider_confirmation` from the actual serving provider. Never
copy the current upstream repository commit without confirmation that the
gateway serves it. An unverified entry contains only
`verification: "unverified"`; it requires the additional
`--allow-unverified-revisions` flag. In that mode the run records the alias,
response-model ID and stable preflight fingerprint, leaves `weight_revisions`
null, and labels analysis `gateway_alias_fingerprint_only`. It cannot be
reported as a fixed-weight open-model reproduction. A changed response-model
ID or fingerprint stops the batch immediately and remains a stop on restart.

The private price JSON maps each candidate ID to `currency` (`CNY` or `USD`),
`input_per_million`, and `output_per_million`. Provenance and price files are
not committed. The caller must supply `--prices-file`,
`--revision-mapping-file`, `--max-calls`, `--max-cost-cny`,
`--approved-plan-sha256`, `--preflight-dir`, `--plan-dir`, `--output-dir`, and
`--env-file`; default rate is at most 2 RPS. Explicit unverified provenance
does not waive the price, call, cost, plan-hash, or user-approval gates.
The runner sends requests sequentially without retries. Each started call is
fsynced before network transmission, then its sanitized result is fsynced.
On restart, an unclosed start becomes `unknown` and is never automatically
resent. The local cost breaker reserves conservatively before each call and
reconciles reported usage; it cannot guarantee the provider's final invoice
without a gateway-side spending limit. A single transient HTTP 5xx, timeout,
429, or item-level probability-contract failure is recorded as missing and
does not cause a retry or replacement. HTTP 400/401/403/404/422, model
identity/fingerprint changes, or five consecutive failures stop the batch;
the journal preserves the stop across restarts.

Once a batch exists, `analyze` reads only the frozen dataset, historical
ledger, private plan, and execution journal. It reports pair-clustered
20,000-draw intervals on complete pairs and worst-case bounds across all
planned pairs; partial runs are explicitly marked exploratory:

```bash
python -m sparc.conll_study.openweight_fixed_peer analyze \
  --data-dir data/conll-diagnostic \
  --run-dir results/conll-diagnostic-v2 \
  --plan-dir data/conll-openweight-fixedpeer-plan-v2 \
  --execution-dir results/conll-openweight-fixedpeer-v2 \
  --output results/conll-openweight-fixedpeer-v2/analysis.json
```
