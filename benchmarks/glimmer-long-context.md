# Glimmer 1.5 long-context optimization log

See the [first image results](#final-shared-image-b70f57068e) for the
complete length sweep, capacity limits and near-million-token run,
the [decode follow-up](#2027-01-01-window-and-output-head-tuning),
the [initial TTFT results](#2027-01-02-prefill-and-time-to-first-token)
and the [latest partial-prefill measurements](#2027-01-02-partial-prefill-and-verification).

Base: llmhost `848c930`, vLLM `250aca6789` (shared RDNA4 image). The
optimizations now ship on llmhost `main` and the vLLM fork's `rdna4-serving`.
Keep Syvorai W8A16, BF16 vision, Meta DFlash2 and the Inkling
profile intact. A speedup needs both a measured serving benefit and a
correctness check. Record unsuccessful trials too.

## 2026-12-31: baseline protocol

Two R9700s, 230 W each, TP2, 2,048-token prefill chunks, BF16 KV and 15
draft tokens. Run on an otherwise idle host:

```sh
python3 benchmarks/glimmer_context.py --tokens 128 2 8 64 128 256 512
```

Sizes are Ki tokens of seeded filler plus a small chat wrapper. Each cold
request uses a fresh salt, with three verification codes at 10%, 50% and
90% depth. On the same prefix, time one and then four concurrent streams
with different suffixes. Check actual cache hits and scheduler concurrency.
Decode throughput counts only tokens received while **all** streams are
generating. `verified` and `accepted` are per draft round across the entire
request group, including ramp-up and drain. Report per-stream rates too.
Gaps are between nonempty streamed
chunks, not individual tokens (one speculative step can emit several tokens).
GPU joules/token is an estimate from both cards' sampled board power during
the overlap, excluding host power and prefill.

`--independent` instead warms four distinct documents with separate salts.
Add `--verify` to ask four cached readers for specific records and their
own tags. `--mixed` adds 8K cold input to the fourth request once the first
three have started streaming (use `--tokens 384` so they overlap).
Four independent 256K prompts require 1,048,576 tokens. Four 512K prompts
require 2,097,152, more than the base image's 1,222,233-token shared KV
pool. A four-stream shared-prefix result is not four resident 512K histories.

The initial hypothesis: with one KV head per rank, the stock 8-query
split-KV cutoff puts all 16 verification rows on the unsplit path. Measure
global and 2,048-token window attention separately before changing that rule.

### Stock results

The cache hit length matched the requested filler size exactly. C4 reached
four running requests at every length, with no preemptions. All 18 codes
were recovered. TTFT includes the client receiving the prompt token IDs.
Rates below are aggregate tokens/s during overlap, and gaps are median
milliseconds between streamed chunks. Single runs; the short 128-token
decodes are sensitive to draft acceptance, so compare gaps as well as rates.

| Ki | Cold TTFT (s) | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) | C1 / C4 GPU J/token |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.94 | 77.4 | 258.7 | 42 / 54 | 5.9 / 1.8 |
| 8 | 3.02 | 65.0 | 273.7 | 45 / 58 | 7.0 / 1.7 |
| 64 | 26.62 | 39.3 | 121.6 | 74 / 93 | 11.4 / 3.8 |
| 128 | 60.93 | 22.9 | 83.9 | 109 / 130 | 18.6 / 5.5 |
| 256 | 149.64 | 14.6 | 54.7 | 174 / 203 | 27.4 / 8.4 |
| 512 | 408.40 | 9.3 | 30.7 | 304 / 348 | 40.4 / 14.9 |

At 512K the time between chunks grew about sevenfold vs 2K, despite the
same number of weights and the same 15-token draft width. That makes global
attention the first target, not another round of W8A16 tile tuning.

Short control: four chat/code prompts (384 outputs each) gave 91.9 / 218.9
tok/s at C1/C4, 40.25 / 67.81 ms per round including request overhead.
WikiText-2 / MBPP / GSM8K solution perplexities: 7.331974 / 2.290569 /
2.906411 (32/16/16 windows of 1,024 tokens; 65,472 scored positions).
The separate 40-question GSM8K sample scored 40/40.

`python3 benchmarks/glimmer_context.py --tokens 384 --mixed --independent 8`
gave 146.8 tok/s with four independent cached streams. Injecting 8K of fresh
text into the fourth stream stretched the longest inter-chunk pause from
65 ms to 799 ms. A scheduler change should reduce that pause without starving
the arriving request; average throughput alone misses this effect.

`--tokens 128 --independent 256` used 87.6% of the pool and sustained
52.0 tok/s aggregate (210 ms median gap, 8.84 GPU J/token). All four hit
262,144 cached tokens, ran together and retrieved their own codes during
priming. The 256K shared-prefix case used only 22.7% of the pool.

## Kernel screening

Measured the existing Triton unified attention launcher on one R9700 per
concurrency, with 16 BF16 query heads, one KV head, head size 128, paged
KV, and graph replay. Cross-checked shortlisted launches on the same GPU
at 2/8/64/128/256/512 Ki, including separate and shared physical pages.
Compared the attention output with a causal FP32 softmax and matmul.

- **Advance:** split only global 16-row verification into 64 segments, using
  64 query/head rows per program (four query positions), 64 KV positions,
  four warps and one stage. At 512K one global layer went from 22.15 to
  0.98 ms at C1, and from 23.10 to 4.18 ms at C4 shared. The mean absolute
  error vs FP32 fell from 0.000234 to 0.000195 at C1. Synthetic per-layer
  times are not whole-model speedups.
- **Reject:** splitting all 39 sliding layers. The 2K window already bounds
  the work. At C1 the stock window took 119 us; the best tested split took
  139 us. Keep the non-causal assistant and sliding windows off the new path.
- **Advance separately:** global 2K prefill tiles with 128 query/head rows,
  32 KV positions, eight warps and two stages. At 64K/256K/512K measured
  15.34/61.06/123.89 ms vs 19.93/63.75/127.86 ms stock. The outputs matched
  exactly. Wider KV tiles changed some BF16 outputs without improving speed.

### Draft sweep: stock K=7

Seven proposals fit the existing 8-query limit. All six retrieval cases
passed. Useful for long histories but **not a general replacement**: on the
short chat/code control C1 fell from 91.9 to 73.6 tok/s (C4 218.9 to 230.4).
At 512K, K=7 reduced C1 GPU energy from 40.4 to 12.6 J/token and C4 from
14.9 to 5.3 J/token. Compare with retaining all 15 proposals and splitting
only global verification.

| Ki | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) |
|---:|---:|---:|---:|
| 2 | 74.7 | 287.9 | 41 / 44 |
| 8 | 65.0 | 268.7 | 42 / 45 |
| 64 | 54.8 | 178.9 | 49 / 56 |
| 128 | 47.4 | 161.9 | 52 / 68 |
| 256 | 44.2 | 134.0 | 58 / 83 |
| 512 | 36.3 | 87.4 | 72 / 120 |

### K=15, global split-KV, 64-wide KV tiles

This proved the bottleneck: the 512K median gap fell from 304 to 55 ms at
C1 and 348 to 109 ms at C4. The 2K window, non-causal assistant, weights
and sampling were untouched. The new scratch buffers still left a 1M
context. All retrieval checks and 40/40 math answers passed, and the
65,472 prefill scores matched exactly. **Do not ship this version as-is**:
the reduction order changed all four short control continuations. C1
accepted 2.18 instead of 2.72 drafts/round and fell to 80.0 tok/s despite
a faster step. Try retaining the 2D KV tile width and a single active
segment for short sequences, using the device length inside the graph.

| Ki | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) |
|---:|---:|---:|---:|
| 2 | 77.9 | 254.4 | 42 / 55 |
| 8 | 71.9 | 240.8 | 42 / 56 |
| 64 | 65.6 | 182.5 | 43 / 61 |
| 128 | 60.8 | 160.4 | 45 / 68 |
| 256 | 55.8 | 134.3 | 48 / 81 |
| 512 | 50.2 | 100.2 | 55 / 109 |

### Win 1: guarded global split-KV (`850cc43f8e` in vLLM)

Use 32-key tiles and a minimum of 32 tiles per segment, with up to 64
segments. The producer and reduction kernels compute the same split from
each live sequence length on device. This avoids a host sync, and keeps
one active segment through 1,024 positions even in a captured graph.

| Ki | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) | C1 / C4 GPU J/token |
|---:|---:|---:|---:|---:|
| 2 | 77.9 | 250.9 | 42 / 55 | 5.9 / 1.8 |
| 8 | 70.5 | 274.9 | 42 / 55 | 6.5 / 1.7 |
| 64 | 65.5 | 184.8 | 43 / 61 | 7.0 / 2.5 |
| 256 | 55.7 | 141.3 | 48 / 81 | 8.3 / 3.2 |
| 512 | 60.8 | 107.5 | 56 / 110 | 7.5 / 4.3 |

Short control back to 92.6 / 218.7 tok/s with the original eight output
hashes. 2K C4 was slightly slower on this sample. At 512K C1 acceptance
rose from 1.87 to 2.26, so the gap improvement is a better guide to raw
speed than the 128-token rate. No preemptions. Cache: 1,206,513 tokens.

All retrieval checks and 40 math answers passed. All 65,472 scored prefill
positions were identical. Those scores do not exercise speculative decode:
the separate 16-row attention comparison to FP32 reduced mean absolute
error at every global length tested, including synthetic four-independent
512K KV tensors for a single layer. Maximum absolute error was below 0.009.
Long generations can differ because segment reductions change rounding;
the 512K C1 token hash changed, but matched the corresponding C4 stream.

### Win 2: wider full prefill tiles (`26f07b4f3c` in vLLM)

Change only the global BF16 single-sequence 2,048-token prefill launch,
from four to eight query positions per tile. All three codes were retrieved
at each size. The exact two-half-chunks regression and 124 other targeted
attention tests passed. Cold TTFT moved from 149.6 to 146.6 seconds at
256K and 408.8 to 397.0 seconds at 512K relative to split-only. That's a
modest 2-3% improvement, not a solution to the cost of cold prefill.

| Ki | Cold TTFT (s) | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) |
|---:|---:|---:|---:|---:|
| 2 | 1.23 | 78.3 | 250.4 | 42 / 54 |
| 8 | 3.07 | 70.9 | 282.8 | 42 / 55 |
| 64 | 26.94 | 65.7 | 185.6 | 43 / 61 |
| 128 | 60.45 | 58.2 | 161.8 | 45 / 68 |
| 256 | 146.59 | 55.7 | 140.7 | 48 / 81 |
| 512 | 396.97 | 60.9 | 107.9 | 55 / 110 |

At 512K C1 accepted 2.26 vs 1.87 drafts per round at baseline. The C4
numbers are shared-prefix aggregate; at 512K the four individual rates
were 30.2, 21.8, 24.7 and 24.9 tok/s over each stream's own lifetime.
The steady-state energy estimates were 7.53 / 4.26 GPU J/token (C1/C4).
These trials used the pinned image with only the changed Python sources
mounted for iteration. The final image is built from the fork, not mounts.

### Capacity screen: reject selective FP8 KV

The existing flags `--kv-cache-dtype fp8_per_token_head` and
`--kv-cache-dtype-skip-layers sliding_window` with draft `kv_cache_dtype`
`bfloat16` did **not** double usable capacity. On this pinned planner the
hybrid groups used (256, 256, 256, 64, 64) token blocks and the final pool
held only 304,317 tokens (304,256 model limit). No 512K trial was possible.
WikiText PPL rose to 7.3435, 726/65,472 top-1 predictions changed, and the
64K screen gave 32 / 83 tok/s. The build was running concurrently, so the
speed is indicative only; loss of context alone disqualifies this option.
Do not infer usable capacity by dividing raw cache bytes by FP8 bit width.

### Rebuilt image, four independent histories

Rebuilt the pinned wheel from the published branch. No development mounts.
`--verify --independent --tokens 128 256` went from 52.0 to **133.4 tok/s**
aggregate while all four histories were generating, with median gap
210 to 82 ms and 8.84 to 3.44 GPU J/token. Each stream hit 262,144 cached
tokens and delivered 28.9-35.1 tok/s over its own lifetime. The pool peaked
at 88.8%; no preemptions. Cold TTFT for the four serial primes was
146.5-146.6 s vs 149.5-149.8 s. All 12 cold codes and all four tagged
cached follow-ups were correct. That last check asks explicitly for a
literal tag prefix: the original ambiguous request returned the correct
codes without the tags.

### Scheduling screen: three readers plus one 8K prefill

On the rebuilt image, four independent 8K histories, 384 outputs each.
The fourth reader starts after the others are streaming. The maximum gap
includes the injection; overlap throughput starts only once all four emit.
`--long-prefill-token-threshold` caps one request when others compete, not
when it is alone.

| Cap | Longest pause (ms) | Incoming TTFT (s) | Mixed overlap tok/s |
|---|---:|---:|---:|
| None | 798 | 3.49 | 162 |
| 512 | 270 | 4.51 | 148 |
| 1,024 | 467 | 3.97 | 154 |

All four cached tag checks passed in each case. The 512 cap is best for
worst-case pauses but adds a full second to incoming TTFT. Try the 1,024
compromise with adaptive verification before choosing a default.

### Win 3: adaptive verification for concurrent readers

`enable_adaptive_verification` uses vLLM's online estimator to budget how
many of the 15 DFlash2 proposals to check. The target still verifies the
chosen proposals; no lossy acceptance rule. Same BF16 cache, 1,202,583
pooled tokens, full 1M request limit. Both long-context cold retrievals,
all eight tagged cached responses, and 40/40 math questions passed.

| Ki | C1 tok/s | C4 tok/s | C1 / C4 gap (ms) | C1 / C4 GPU J/token |
|---:|---:|---:|---:|---:|
| 8 | 62.6 | 314.6 | 42 / 47 | 7.3 / 1.5 |
| 64 | 60.6 | 215.0 | 43 / 51 | 7.6 / 2.1 |
| 256 | 53.4 | 173.5 | 48 / 66 | 8.7 / 2.6 |
| 512 | 52.1 | 145.8 | 55 / 79 | 8.8 / 3.1 |

Compared with fixed-width verification, adaptive improved C4 at every
screened length. C1 step times were similar but accepted fewer proposals
and sometimes changed the generated continuation. At 512K C1 throughput
fell from 60.9 to 52.1 tok/s vs fixed split, still well above stock 9.3.
The short chat/code control gave 92.8 / 231.7 tok/s vs fixed 93.0 / 220.0.
Keep adaptive verification for the C4 improvement. The final configuration
below also restores full-width verification for one reader. Neither
setting applies to Inkling.

### Win 4: smaller pauses during competing prefills

```sh
python3 benchmarks/glimmer_context.py --tokens 384 --mixed --verify 256 512
```

Same adaptive image and shared prefix for three ongoing readers and an
arriving fourth reader with 8K new input. Each row is one run. Compare
these rates with one another, not with the 128-output screen above:
acceptance fell as the essay continued. The table uses `max_gap_ms` over
the entire run. For both capped trials it equaled `prefill_pause_ms`, the
longest gap on an existing stream overlapping the fourth request's prefill.
TTFT is measured from that request's submission, including tokenization.

| Ki | Per-request cap | Longest pause (ms) | Incoming TTFT (s) | Mixed overlap tok/s |
|---:|---:|---:|---:|---:|
| 256 | None | 1,643 | 7.46 | 125.4 |
| 256 | 1,024 | 937 | 8.23 | 124.1 |
| 256 | 512 | 533 | 9.25 | 119.8 |
| 512 | None | 2,495 | 11.48 | 98.0 |
| 512 | 1,024 | 1,416 | 12.64 | 99.1 |
| 512 | 512 | 813 | 14.28 | 98.3 |

Choose `--long-prefill-token-threshold 1024` for Glimmer: **43% shorter
worst pauses** at both lengths for about 10% more incoming TTFT. A 512
cap cut the longest pauses by 67-68% but added 24% to TTFT. Leave
the total batch budget at 2,048. When only one
request is eligible, the scheduler ignores the threshold: 256K and 512K
cold TTFT stayed within 0.3 s of the uncapped times. No preemptions;
all cold retrievals and 24/24 tagged follow-ups passed.

With the 1,024 cap and four independent 8K histories, the longest mixed
pause was 465 ms with 3.94 s incoming TTFT. Reasoning, streamed tools and
4096px image cache isolation passed; all 65,472 scored positions matched
the original W8A16 prefill top-1 and observed-token logprobs exactly.

### W8A16 layout screen: leave the weights alone

On one R9700, replay the five TP2 projection shapes with and without 128
bytes of row padding, using identical INT8 values, scales and BF16 inputs.
All outputs were exact. Summed kernel medians fell from 11.53 to 11.44 ms
at 2,048 rows but rose from 432 to 434 us at 32 rows. At 1,056 rows (a
representative mixed batch), reusing the 2K tiles took 6.09 vs 6.15 ms
stock, or 6.07 ms with padding. These small kernel-only differences do
not justify more weight memory or new overrides.

### Verification follow-up: keep adaptive, reject a fixed 15/7 schedule

Setting `num_speculative_tokens_per_batch_size` to `[[1,1,15],[2,4,7]]`
instead of adaptive verification restored the single-reader control
hashes. It also selected a different verification graph at C4: seven
scheduled proposals run the existing eight-row attention path, unlike
a variable-length group captured with a 16-row upper bound. All four
cold and 16 tagged cached retrievals passed. With 128 outputs:

| Ki | C1 tok/s | C4 tok/s | C4 gap (ms) |
|---:|---:|---:|---:|
| 8 | 70.5 | 305.0 | 47 |
| 64 | 65.5 | 182.5 | 57 |
| 256 | 55.8 | 123.3 | 82 |
| 512 | 61.0 | 85.3 | 119 |

With 384 outputs, compare adaptive against verifying all 15 on the
**same image with the 1,024 cap**, before injecting any new input.
Actual adaptive averages were 11.9 / 7.2 drafts verified per round
at 256K (C1 / C4) and 7.9 / 7.1 at 512K.

| Ki | Verification | C1 tok/s | C4 tok/s | C1 / C4 GPU J/token |
|---:|---|---:|---:|---:|
| 256 | Fixed 15 | 45.9 | 106.9 | 10.0 / 4.3 |
| 256 | Adaptive | 45.2 | 132.0 | 10.2 / 3.5 |
| 512 | Fixed 15 | 40.9 | 77.5 | 11.2 / 5.9 |
| 512 | Adaptive | 40.1 | 104.2 | 11.5 / 4.4 |

Adaptive gave up about 2% at C1 in these longer generations for a
23-35% C4 gain. The C1 gap in the shorter screen was sensitive to how
many drafts the target accepted in the first 128 tokens.

### Win 5: full verification for a lone reader (`b70f57068e` in vLLM)

After running both greedy and sampled math through the online estimator,
the same short chat/code C1 control varied from 79.6 to 91.3 tok/s across
three runs. The steps were still fast (39-40 ms), but the target accepted
only 2.14-2.62 drafts/round instead of 2.72. Fixed width at all batch sizes
would lose the C4 improvement.

Set `adaptive_verification_min_batch_size` to `2` in Glimmer only. Below
that count the manager takes the full scheduled budget within the existing
sampler limit. The default is `1` (no change), and both paths use the same
target sampler and TP synchronization. After the same math workloads, the
new C1 rates were 89.5, 92.0 and 92.0 tok/s; C4 gave 234.1, 236.6 and
236.7. All three C1 runs accepted 2.716 drafts/round. All four C1 and C4
output hashes matched the original fixed-width short control in each run.

Matched **384-token** runs against the original `250aca6789` image,
with the new manager mounted for qualification on `26f07b4f3c`. C4 is
aggregate shared-prefix throughput during simultaneous generation.

| Ki | Readers | Original -> tuned tok/s | Median gap (ms) | GPU J/token |
|---:|---:|---:|---:|---:|
| 256 | 1 | 12.4 -> 45.5 | 175 -> 49 | 32.0 -> 10.1 |
| 256 | 4 | 42.3 -> 131.4 | 203 -> 66 | 10.8 -> 3.5 |
| 512 | 1 | 7.1 -> 40.3 | 304 -> 56 | 53.1 -> 11.4 |
| 512 | 4 | 24.1 -> 107.3 | 348 -> 79 | 19.1 -> 4.3 |

At 512K each stream delivered 24.7-28.8 tok/s. The target verified 15.0
proposals per round at C1 and averaged 7.35 at C4. Cold TTFT was 146.6
and 397.0 s. Injecting 8K into three active readers produced 936/1,422 ms
pauses with 8.19/12.66 s incoming TTFT at 256K/512K. All cold codes and
tagged follow-ups passed. No preemptions.

All 65,472 scored prompt positions still matched. The original and tuned
profiles scored 40/40 on greedy GSM8K and 39/40 on the same subset with
temperature 1, top-p 0.95, top-k 64, seed 42 and four clients (same miss).
This is a sampled smoke check, not evidence of identical distributions.
All 46 adaptive verification tests passed. The fork's full `ty` hook
also reports an existing `AttentionMetadata.num_prefill_tokens` error in
`vllm/models/inkling2/amd/attention.py:391`, reproduced on the clean parent.
The changed files pass `ty`; no Inkling code or tolerances were changed.

## Final shared image: b70f57068e

Rebuilt from the published SHA, with no development mounts. Run
`just up glimmer` and the baseline command with `--verify`; for the last
column also use `--independent` through 256 Ki. The shared and independent
runs below reused the first primed document. These are the shorter **128
output** runs, in tok/s, to compare with the initial stock table.

| Ki | Cold TTFT (s) | C1 | C4 shared | C4 independent |
|---:|---:|---:|---:|---:|
| 2 | 0.86 | 77.7 | 284.9 | 334.8 |
| 8 | 3.17 | 70.3 | 319.2 | 257.1 |
| 64 | 27.17 | 65.4 | 217.6 | 237.1 |
| 128 | 60.57 | 58.0 | 193.2 | 228.3 |
| 256 | 146.68 | 55.3 | 174.3 | 158.7 |
| 512 | 397.17 | 60.1 | 138.5 | Does not fit |

At 256K, four independent histories occupied 89.1% of the pool vs 23.1%
shared. All four hit exactly 262,144 tokens and delivered 34.2-41.6 tok/s
each. The median gap fell from 210 to 67 ms and board energy from 8.84 to
2.89 J/token vs the original independent run. Different documents and
output lengths affect acceptance: the faster 2K independent rate is not
evidence that reading separate copies of KV is cheaper than sharing it.

At 512K shared, cached TTFT was 1.19 s for one reader and 1.66-2.70 s
for four. The four readers saw a median gap of 81 ms (p95 81 ms) during
overlap but a worst gap of 799 ms including the arrival of other requests.

**512K admission check:** prime two distinct histories, then wait until
both 768-token continuations are streaming before submitting two more
freshly salted 512K prompts. The server reported two running, two waiting
and 86.3% KV usage. Cancel the two queued clients after five consecutive
samples; both original readers finished without preemption. This measures
admission, not the time to complete four cold requests.

**Near the model limit:** `python3 benchmarks/glimmer_context.py --verify
--tokens 384 1022` leaves room for the chat template and output. The
1,046,732-token prompt took 1,205 s to first token cold (868 tok/s) and
returned all three codes. With 1,046,528 cached tokens, C1 delivered
34.6 tok/s (2.47 s TTFT) and four readers sharing that prefix delivered
77.0 tok/s aggregate (3.02-4.80 s TTFT). Across the final sweep, 23/23
cold documents and 48/48 tagged follow-ups passed with no preemptions.

Both `just up inkling` and `just up glimmer` ran image `549f69302d7b`.
Inkling kept 786,432 context, 7.4388 live WikiText PPL and 21.2/30.2/37.4
ms per round at C1/C2/C4. All 36 cached DSpark copies reproduced. Glimmer
kept 1,048,576 context, 7.3320 PPL and exact logprobs on the same 65,472
prefill tokens. All 33 W8A16 shapes matched stock exactly. The short
chat/code control gave 92.0/236.5 tok/s. The rebuilt server scored 40/40
both greedy and sampled; don't interpret a one-answer difference from the
previous sample as an accuracy improvement. Both profiles passed reasoning,
streamed tools, 4096px image cache separation and retrieval.

## 2027-01-01: window and output-head tuning

Baseline: `d5bf0e2` with vLLM `1c3126f163`. Same R9700 pair at 230 W
each. Use 384 outputs for the shared-prefix comparison, not the earlier 128:

```sh
python3 benchmarks/glimmer_context.py --verify --tokens 384 8 64 256 512
```

### Kernel screens

- **2K sliding windows:** keep the existing unsplit, 32-key softmax tiles,
  but use three pipeline stages for causal 16-row verification. On a
  captured four-slot graph, a 64K reader with three empty slots took
  74 vs 118 us per layer. Four readers with 11/6/9/6 queries took 94 vs
  119 us at 256K. All 84 synthetic attention comparisons matched the prior
  BF16 output exactly, including ragged and padded batches, non-aligned
  page boundaries and NaNs outside the visible window.
- **Shared W8A16 head:** replayed the target and assistant projections on
  each GPU. For 15 and 16 rows the 101,024 by 6,656 shard took about
  1.21 vs 1.35 ms with 16x32x128 tiles and two warps. At 30/32 rows,
  32x128x64 tiles and four warps took about 1.24 vs 1.37 ms. These
  are isolated timings, not savings per layer: the head is shared.
- **Rejected:** splitting just the union of the 16 queries' sliding windows
  instead of the whole history. It beat the earlier split screen, but
  changed rounding. Even with lower mean error against FP32 and faster
  steps, 512K C1 fell from 40.3 to 39.5 tok/s as fewer drafts were
  accepted. Keep the window reduction order unchanged.
- **Rejected:** eight RCCL channels. RCCL ignored the configured minimum
  of 112 on this pair and used two. Eight improved isolated 2,048-row
  all-reduce from 1.41 to 1.31 ms, but the available KV pool shrank from
  1,202,583 to 1,182,933 tokens. No communication settings changed.
- **Rejected:** further full-chunk MLP tiling, unrolling, alternative
  INT8 conversions and workgroup scheduling. No convincing repeatable
  gain over the current launches. Rotating buffers larger than Infinity
  Cache also removed apparent gains for the smaller decoder projections.

### Matched serving comparison

The selected changes are `5e9e34f695` (window pipeline) and `3683ce7c88`
(shared head). For the first A/B, mount only those two Python files on the
baseline image. No other flags, weights, caches or power limits changed.
The rates are tokens/s during overlap, C4 shares the prompt, and the gaps
are median milliseconds between streamed chunks.

| Ki | C1 before / after | C4 before / after | C1 gap before / after | C4 gap before / after |
|---:|---:|---:|---:|---:|
| 8 | 52.32 / 53.97 | 192.38 / 204.84 | 41.83 / 40.54 | 47.20 / 46.10 |
| 64 | 49.72 / 51.49 | 174.06 / 173.16 | 43.33 / 41.84 | 50.69 / 49.47 |
| 256 | 45.48 / 46.94 | 131.76 / 134.25 | 48.67 / 47.12 | 65.61 / 64.55 |
| 512 | 40.34 / 41.54 | 106.22 / 108.69 | 56.26 / 54.71 | 78.90 / 77.72 |

All four C1 token hashes matched. At C4, batching and adaptive verification
can change acceptance; at 64K it fell from 1.22 to 1.14 accepted drafts
per round on this pair despite faster steps. The mean of the eight
overlap power estimates was 458.7 vs 458.8 W across both boards. At 512K
energy per output token fell from 11.38 to 11.05 J at C1 and 4.32 to
4.22 J at C4. Cold 512K TTFT was unchanged (397.0 vs 396.9 s).

### Rebuilt shared image: 3683ce7c88

Rebuilt from the published fork with no source mounts. The table uses the
original image vs the deployed image. To check the 64K C4 dip, repeat
the cached four-reader phase five times per image on the same primed
document. Report those medians; other entries are single runs.

| Ki | C1 tok/s before / after | C4 tok/s before / after | C1 GPU J/token before / after | C4 GPU J/token before / after |
|---:|---:|---:|---:|---:|
| 8 | 52.32 / 53.92 | 192.38 / 197.52 | 8.78 / 8.51 | 2.38 / 2.32 |
| 64 | 49.72 / 51.46 | 168.38 / 173.25 | 9.23 / 8.92 | 2.72 / 2.65 |
| 256 | 45.48 / 46.92 | 131.76 / 132.30 | 10.10 / 9.79 | 3.48 / 3.47 |
| 512 | 40.34 / 41.55 | 106.22 / 107.80 | 11.38 / 11.05 | 4.32 / 4.26 |

Median C4 gaps fell from 50.83 to 49.54 ms at 64K, 65.61 to 64.23 ms
at 256K and 78.90 to 77.69 ms at 512K. Treat the 0.4% change in 256K
C4 throughput as flat. Active board draw remained about 459 W combined;
the improvement is energy per token, not lower instantaneous power.
Cold 512K TTFT was 396.9 s. With 8K of new input on the fourth stream,
the longest existing-reader pauses at 256K/512K were 936/1,420 ms.

The BF16 pool still held 1,202,583 tokens with a 1,048,576 request limit.
Four independent 256K readers hit 262,144 tokens each, used 89.1% of
the pool and delivered 165.5 tok/s aggregate in the separate **128-output**
capacity check. Seven cold retrievals and 20 tagged cached follow-ups
passed without preemption. All four C1 generation hashes matched the
old image. Top-1 and observed-token logprobs matched the W8A16 reference
on 65,472 scored positions. The live 40-question math screen passed greedy
and sampled.

Short chat/code: 92.7/238.4 to 93.5/240.5 tok/s (C1/C4). For a separate
`tests/serving.py` speed comparison across UTC midnight, set Glimmer's
`chat_template_kwargs.current_date` to `2027-01-01` alongside low effort:
the default date changed C2 acceptance from 1.26 to 1.11. Matching dates
gave 102.4 vs 101.1 tok/s at C2. Inkling was unchanged at 7.4388 live
WikiText PPL and 21.2/37.4 ms per round at C1/C4; all 36 DSpark copies
reproduced. Both profiles passed 4096px image isolation and streamed tools.

## 2027-01-02: prefill and time to first token

Baseline: llmhost `4834f3b`, vLLM `3683ce7c88`. New shared wheel:
`a9f6e9151e`. Same TP2, Syvorai W8A16 checkpoint, BF16 KV, DFlash2,
2,048-token budget, 1,024-token competing prefill cap and power limits.

### Where the time went

Cold 512K took about 397 s, of which less than a second was rendering.
For a **cached** 512K chat with 22 new tokens, the old server spent
about 580 ms rendering the request and another 323 ms on engine prefill.
The GPU cache had already hit every complete page. Finer KV boundaries
wouldn't fix either bottleneck.

- `e0dd780b68`: deferred text chat tokenization now uses vLLM's existing
  prefix-token cache. Keep the HF path for offsets, truncation, added
  special tokens, sanitized control tokens and multimodal inputs.
- `a9f6e9151e`: a long document and an edited question in **one** user
  message may share no useful chat-template boundary. For Glimmer's
  exact byte-level pre-tokenizer, index the next single space between
  ASCII letters every 16,384 characters. The space starts the next
  pre-token. Only do this with identity normalization, deterministic BPE
  and no added token containing a space. In a 512K CPU renderer replay
  this reduced the single-message median from 468 to 17 ms after the
  first change. The real tokenizer matched whole encodes on 1,500
  four-thread suffix mutations, including Unicode and added tokens.
- `0a2aa87e2f`: use split-KV for short causal global prefills on the
  Glimmer `gfx1201` shape. At 16K+ context allow up to 128 query rows
  per request and 256 total, reducing 64 segments to 32 or 16 to fit
  the existing scratch. Leave sliding windows and the non-causal draft
  path alone. At 512K with 22 new rows, sampled attention MAE vs FP32
  fell from 0.0002503 to 0.0002110. This changes rounding. Extending
  the split through 256 rows per request changed draft acceptance on
  longer suffixes; that broader version did not ship.
- `f48e26dd91`: for 1K-2K global prefill chunks read fully visible KV
  tiles without constructing a causal mask. Use the original loop for
  partial and diagonal tiles. Keeping the original FP32 score addition
  mattered: an initially faster expression changed BF16 values. The
  final version matched all 25 comparisons at 2K-512K, including ragged
  batches and NaNs in unused page tails. At 512K a **single global
  layer** took 123.7 -> 112.0 ms for 2K queries and 67.2 -> 57.7 ms
  for 1K. Neither is the whole-model speedup.

### Live shared image

```sh
python3 benchmarks/glimmer_context.py --tokens 384 --verify --short-turns 8 64 256 512
```

The original `cold` and `shared` phases include prompt ID echo and time
the first generated token ID. The cached essay prompts have roughly 210
uncached tokens, **outside** the new short-prefill band. The following
are matched single runs, before -> after, in seconds. C4 is the mean
of four simultaneously submitted requests sharing a primed document.

| Ki | Cold C1 | Cached C1 | Cached C4 | Decode C1 / C4 (tok/s) |
|---:|---:|---:|---:|---:|
| 8 | 3.14 -> 3.11 | 0.156 -> 0.155 | 0.382 -> 0.377 | 53.9 / 197.5 -> 54.0 / 204.1 |
| 64 | 27.19 -> 26.95 | 0.220 -> 0.198 | 0.498 -> 0.472 | 51.5 / 174.1 -> 51.5 / 173.0 |
| 256 | 146.75 -> 143.02 | 0.595 -> 0.348 | 1.271 -> 0.856 | 46.9 / 132.3 -> 47.0 / 134.1 |
| 512 | 396.90 -> 381.61 | 1.184 -> 0.579 | 2.379 -> 1.325 | 41.6 / 107.8 -> 41.6 / 109.6 |

`--short-turns` measures the first nonempty reasoning or content chunk
without requesting prompt IDs. It pads the document to leave a small
uncached tail and checks the retrieved codes and caller tags. The
original A/B used synthetic suffixes of the same lengths, two C1 samples
and one group of four. Times here are means in **milliseconds**:

| Ki | Multi-turn C1 (22 new) | Multi-turn C4 (46 each) | One message C1 (11 new) | One message C4 (35 each) |
|---:|---:|---:|---:|---:|
| 8 | 101 -> 98 | 201 -> 200 | 93 -> 89 | 209 -> 208 |
| 64 | 179 -> 105 | 393 -> 269 | 180 -> 97 | 347 -> 230 |
| 256 | 619 -> 148 | 952 -> 437 | 568 -> 148 | 918 -> 372 |
| 512 | 1,073 -> 240 | 1,814 -> 678 | 1,076 -> 232 | 1,774 -> 655 |

At 64K the first multi-turn C4 group took 508 ms, **slower** than the
old image. The table uses the warmed repeat for that cell. The tagged
retrieval version averaged 269 ms too. Expect first-use stalls for new
shapes. At 512K, average C1 multi-turn render and engine prefill fell
to 8 and 61 ms respectively. Request transfer, queueing and streaming
still count toward the 240 ms the client sees.

Decode is effectively unchanged: all four C1 output hashes matched,
and mean combined board power during overlap was 458.8 -> 458.7 W.
With 8K of new input on the fourth stream, the largest pause on the
other three fell from 936 to 914 ms at 256K and 1,420 to 1,377 ms at
512K. Four **independent** 256K histories still occupied 89.1% of
the 1,202,583-token pool. At 128 outputs they delivered 165.5 -> 163.2
tok/s with a 65.3 -> 65.1 ms median gap. No preemptions. The request
limit remains 1,048,576; four independent 512K histories still do not fit.

All seven cold retrievals and 20 tagged cached requests passed. Replaying
the original cold retrieval at C1 and C4 on each shared prefix gave the
same final answer 20/20 times; 19/20 generated token sequences matched
exactly. One 256K concurrent reader differed before the final answer.
Top-1 and observed logprobs matched on all 65,472 WikiText, code and math
positions. Inkling on the same image kept 7.4388 live WikiText perplexity
and reproduced all 36 cached DSpark copies. Both profiles passed streamed
tools and image cache isolation.

### Cache and caller isolation

The standard 40-question GSM8K sample passed 40/40 greedy and 40/40
sampled. A separate greedy comparison put shared arithmetic instructions
before each question in one user message. C1 and C4, each cold and warm,
gave 160/160 correct answers. Unique salts forced zero KV hits in the
cold groups; the warm groups hit 256 tokens. The returned prompt IDs,
generated IDs and generated-token logprobs matched the cold C1 reference
in all three other groups. Salts isolate KV, not CPU tokenization.

**Existing multi-turn limitation:** sending those instructions as an
earlier user message, then assistant `OK.`, then the math question gave
only 26/40 visible answers in *each* condition. The other 14 finished
with empty final content. Rerunning the same 40 cold prompts on the
previous `3683ce7c88` wheel reproduced the exact prompt IDs, generated
IDs, logprobs and final content, including the 14 empties. This is not a
new cache regression, and the prefill changes do not fix it.

At 2K, 8K, 16K and 64K, 96/96 retrieval answers contained the right
caller tag and three codes in the requested order. Cases included two
hits alongside two misses, two separately salted pairs, and replays.
All 16 concurrent groups reached four running requests. Prompt IDs
matched across states, not necessarily generated IDs or formatting.
The new `--short-turns` probe also returned the requested codes and tags
at 8K, 64K and 256K in both message formats.

## 2027-01-02: partial prefill and verification

Control: llmhost `0ecacc7` / vLLM `a9f6e9151e`. Deployed: `786f86f6a2`.
No changes to weights, decoder precision, KV representation, the DFlash2
acceptance rule, scheduler settings or power limits.

The old 512K engine prefill jumped from 172 to 357 ms between **128 and
129 uncached tokens**. Simply moving the split cutoff would have changed
the order of floating-point reductions. Instead:

- `31bfc87793` extends the unmasked loop to smaller global attention
  launches. It clips fully visible tiles to each split, unrolls four
  iterations for 64-row blocks, and still accumulates one 32-key tile
  at a time. The 129-row case stays unsplit. All 266 old/new attention
  comparisons matched exactly, including split partials, ragged and
  padded batches, shared and separate KV pages, and histories up to
  1,022 Ki tokens.
- `13a1987319` narrows tiles on five W8A16 projections when a partial
  prefill would otherwise waste much of its last tile. At 129 rows,
  for example, the kernel computes 160 rows instead of 256. It uses
  the same weights and per-channel scales.
- `06cb2e39bc` and `786f86f6a2` avoid decoding an entire long prompt
  to decide whether a tool channel is already open. Glimmer only checks
  the text after the last `<|start|>assistant`. When the last two IDs
  decode to exactly that opener with a byte-level decoder, the current
  turn is empty. All other cases keep the original check.

**Why limit the parser shortcut to 128K+?** At 64K faster parsing made
four requests more likely to enter one prefill together. That finished
the group earlier but sometimes delayed the first answers. In 14 warmed
groups with 531 new tokens each, mean client TTFT went from 1,055 to
1,083 ms. Retaining the old prompt check at 64K gave 1,040 ms, with
the last reader at 1,205 vs 1,247 ms on the control. Across 211, 403,
511, 531 and 800 new tokens, the 511 case was effectively flat
(1,004 vs 1,015 ms), not a uniform speedup.

**Not shipped:** doubling the attention score tile was slower. An
experimental sliding-window loop changed some BF16 values. Packing the
output gate with QKV gained about 1% on short decode, too little to
justify a separate tensor-parallel quantized loading path.

### Shared image qualification

Inkling and Glimmer both ran image `90d045c8ede8`, built from the
published SHA without source mounts. All 4,828 W8A16 comparisons against
default launch settings were exact, including the five projections at
every partial-prefill size from 65 through 1,023. Both models passed
streamed tool calls and 4,096-pixel image-cache isolation.

Inkling kept its 786,432-token context and 7.4388 live WikiText perplexity.
The 36 DSpark same-step cache hits reproduced across four runs. At 8K
and 64K, the old and new images matched on generated IDs, logprobs and
answers for the same cold and cached C1 requests. Cold vs cached can
still differ. On both images, three of four readers hit when the document
first branched; all four hit on both replays. All 24 tagged C4 answers
per image were correct. Live C1/C2/C4 rounds took 21.1/30.1/37.3 ms
vs 21.2/29.8/37.4 ms before.

### Glimmer serving results

Use `python3 benchmarks/glimmer_context.py --tokens 384 --verify
--short-turns 64 256 512` for the main workloads. Also time fixed-length
synthetic follow-ups as in the preceding round, without prompt-ID echo.
The table shows **client milliseconds to first reasoning or content**,
old -> new, using the median of three C1 samples or the mean of two
four-reader group averages. Counts are new tokens per request, not the
total across readers. The matching GPU cache pages stayed the same.

| Ki | C1, 22 | C1, 129 | C1, 211 | C4, 46 | C4, 211 |
|---:|---:|---:|---:|---:|---:|
| 64 | 97 -> 97 | 204 -> 180 | 216 -> 210 | 272 -> 254 | 561 -> 512 |
| 256 | 150 -> 114 | 327 -> 268 | 343 -> 302 | 397 -> 322 | 987 -> 865 |
| 512 | 233 -> 148 | 530 -> 394 | 547 -> 426 | 580 -> 442 | 1,443 -> 1,180 |

At 512K, 22 new rows took 60 -> 58 ms of engine prefill but time to
HTTP headers fell from 79 to 12 ms. For 129 new rows engine prefill
fell from 357 to 298 ms; 128 rows still took only 170 ms. The cliff is
smaller, not gone. At 64K, C4 with 531 new tokens was noisy: two
deployed groups averaged 1,084 vs 1,029 ms. Repeating 14 groups on
the built image gave 1,016 vs 1,055 ms. The adjacent 511-token case
gave 1,026 vs 1,004 ms (group standard deviations 68 and 73 ms).
Don't count these as reliable speedups.

For decode, the control is one shared run per size and the new numbers
are medians of three. C4 counts only simultaneous generation. Combined
active board power remained about 459 W. Energy excludes the host.

| Ki | C1 tok/s | C4 tok/s | C1 GPU J/token | C4 GPU J/token |
|---:|---:|---:|---:|---:|
| 64 | 51.75 -> 51.75 | 174.75 -> 174.31 | 8.87 -> 8.87 | 2.63 -> 2.63 |
| 256 | 44.86 -> 47.52 | 131.08 -> 140.28 | 9.88 -> 9.66 | 3.50 -> 3.27 |
| 512 | 41.57 -> 42.65 | 107.50 -> 111.65 | 11.05 -> 10.76 | 4.27 -> 4.11 |

The 256K C1 control had an unusually slow interval and averaged 443 W.
Use the previous 46.97 tok/s and 9.76 J/token as a more conservative
comparison. Median C1 gaps fell from 47.12 to 46.40 ms at 256K and
54.65 to 52.94 ms at 512K. C4 gaps fell from 64.08 to 60.03 ms and
77.73 to 74.33 ms. With an incoming 8K prefill, the longest pauses
were effectively unchanged at 913 and 1,375 ms. Cold TTFT was also
roughly unchanged: 26.2 -> 26.7, 142.6 -> 142.9 and 381.8 -> 381.5 s.

All 45 tagged long follow-ups matched the control's prompt IDs and
final answers. C1 also matched generated IDs and logprobs in all nine
cases. With concurrent adaptive verification, four of 36 token streams
and 20 logprob traces differed; identical answers do **not** imply
batch-invariant generation. All 15 replays of the original cold retrieval
at C1 and C4 returned the same final answer; 14 matched every token.

The 1,202,583-token pool and 1,048,576-token request limit are unchanged.
`--independent --verify --tokens 128 256` hit 262,144 tokens on **each**
of four simultaneous readers, used 89.1% of the pool, and delivered
168.6 tok/s at 2.72 GPU J/token vs 163.2 at 2.81 before. All four
documents and tags passed. In a separate stress run with many branches
and suffix sweeps before priming the last three documents, the oldest
inactive prefix missed, so there was no four-way decode overlap. No
running request was preempted. Capacity for four active histories does
not guarantee retention of every idle prefix.

### Accuracy checks on the published wheel

- Top-1 IDs and observed-token logprobs matched at all 65,472 standard
  positions and 64,547 additional positions across 30 prompt lengths
  including 128-row tile transitions and 2K chunk boundaries.
- On two document sizes, four callers requested different records and
  tags. All 56 answers matched the control, covering C1/C4 cold, low
  (2,048 tokens) and high hits, plus C4 with two high hits, one low
  hit and one miss. One initial mixed group peaked at three; starting
  the two longer prefills first verified four simultaneously running.
  The text-only short-turn probe passed at 8/64/128/256/512 Ki.
- Greedy GSM8K passed 40/40. The shared-instruction matrix passed
  160/160 with identical generated IDs and logprobs across the four
  caller/cache combinations. The prior 14 empty multi-turn responses
  also reproduced unchanged, including the token and score traces.
- **Sampling is not batch invariant.** On the same 40 questions, seed
  42, temperature 1, top-p 0.95 and top-k 64, C1 produced identical
  token sequences on both images (39/40). Five C4 runs per image gave
  40/39/40/39/40 on the old image and 39/40/40/39/39 on the new one:
  198/200 vs 197/200. The same sightseeing question accounted for every
  miss. These are repeated runs of the same inputs, not independent
  samples. This does not establish either a systematic accuracy loss
  or a guarantee of equal sampled answers.
