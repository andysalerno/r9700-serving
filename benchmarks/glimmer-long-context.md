# Glimmer 1.5 long-context optimization log

Base: llmhost `848c930`, vLLM `250aca6789` (shared RDNA4 image). Work on
`models/glimmer-long-context` and the corresponding `glimmer-long-context`
fork branch. Keep Syvorai W8A16, BF16 vision, Meta DFlash2 and the Inkling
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
generating. Report per-stream rates too. Gaps are between nonempty streamed
chunks, not individual tokens (one speculative step can emit several tokens).
GPU joules/token is an estimate from both cards' sampled board power during
the overlap, excluding host power and prefill.

`--independent` instead warms four distinct documents with separate salts.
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
