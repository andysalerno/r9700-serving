# TODO

## Inkling 2 Mini (vLLM)

Correctness checks not yet done on the current build. Greedy output with
DSpark, prefix-cache hits (chat follow-ups and prompts sharing only their
start) and the hit-vs-no-cache quality have been verified.

- [ ] **Sampling with DSpark at temperature > 0.** Check statistically that
  DSpark's probabilistic accept/reject keeps the target model's output
  distribution (for example, compare token frequencies over many samples with
  and without speculative decoding). Needs a restart without DSpark.
- [ ] **Outputs under concurrency.** At 2-4 concurrent requests, compare
  outputs (with prefix-cache hits and DSpark) against the same requests run
  alone; expect identical greedy text or only batch-shape rounding differences.
  Partly done (2026-12-03, without prefix hits): greedy outputs at 2-4
  requests are coherent and repeat exactly across trials, and diverge from
  the single-request text after 56-919 characters (batch-shape rounding).
  Three requests run in the 4-request CUDA graph with one padding row and
  match the first three rows at four requests exactly, so the padding row has
  no effect. With prefix hits (2026-12-06, offline with deterministic
  batching): copies of one prompt that hit blocks filled in the same step
  were not reproducible (logprobs off by up to 2.2); fixed in 8117a0250
  (36/36 reproducible). Without hits, prefix caching on and off match
  bit-exactly. Over HTTP, request arrival timing changes the batching, so
  batched outputs vary run to run as expected.
- [ ] **Images with prefix-cache hits.** Check that a cached prefix containing
  an image gives the same output as recomputing it, and that a different image
  at the same position doesn't hit the cache.
- [x] **Perplexity on the current build.** 7.4348 (top-1 agreement 0.9760
  with the Hugging Face bf16 reference, 7.4366) on vLLM 98ba87d78 (v0.35.0
  base), level with the earlier builds (7.4331-7.4381).
- [ ] **`tool_choice="required"` and named tool choices are not enforced.**
  Upstream's Inkling parser sets `supports_required_and_named = False` and has
  a TODO to constrain them (`vllm/parser/inkling.py`), so they behave like
  `"auto"`: with only `get_weather` defined, `"required"` produced a call to a
  nonexistent `get_time` for "Hi there!", and no call at all (all reasoning,
  600-token limit) for "Hello". Same on NVIDIA; no upstream issue or PR as of
  2026-12-02. Fix: a structural tag forcing a tool-call block with one of the
  request's tool names (as `adjust_request` already does for JSON formats).

Performance:

- [x] **Decode alternates between two speeds.** Fixed with
  `GPU_MAX_HW_QUEUES=1` (see README). With HIP's default of several hardware
  queues per process, a GPU fell at random into a mode where small kernels and
  waits across queues (the MoE routing side stream) took ~4x longer, making
  decode ~1.6x slower for seconds to hours. Ruled out: clocks and power
  profiles (incl. `profile_peak`), ASPM, PCIe link speed, temperature, VRAM
  eviction, CPU/SMT placement, async scheduling.
- [ ] **Prefill kernels.** Prefill runs at ~3,500-4,100 tok/s from 2K to 262K
  tokens, ~15% of the two GPUs' bf16 peak (a realistic ceiling is ~40-50%).
  Profile a 2,048-token prefill chunk to find which kernels (expert GEMMs,
  attention, dense projections) take the time.
- [ ] **Long-context decode attention.** Re-measure the cost of reading the
  context per decode step: earlier numbers (38.6 ms at 2K vs 54.0 ms at 262K)
  were taken in the slow mode. If the context is read well below the 640 GB/s
  peak, a better decode attention kernel helps long chats.
