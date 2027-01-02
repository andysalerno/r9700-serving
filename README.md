# vLLM on Radeon AI PRO R9700

Build and run vLLM from source for AMD Radeon AI PRO R9700 GPUs on ROCm 10. The
default configuration targets two R9700s (`gfx1201`) and serves
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) through
vLLM's OpenAI-compatible API, with Hugging Face Chat UI as a frontend. Switch to
[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) on the same GPUs with `just up glimmer`.

## Requirements

- Podman with `podman compose` (`docker compose` may work, but is untested)
- [`just`](https://just.systems/) with argument pattern support (tested with 1.59)
- Python 3.10+ for the host-side checks
- One or more R9700 GPUs; the included configuration assumes two
- A ROCm 10-compatible host AMDGPU driver; see AMD's
  [ROCm compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)

## Build and run

The `justfile` provides the complete workflow:

```sh
# Optionally build localhost/vllm-fullbuild:$VLLM_IMAGE_TAG ahead of time.
just build

# Start one model and Chat UI, or switch models. Wait for readiness.
just up             # Inkling (same as just up inkling)
just up glimmer     # Muse Glimmer 1.5 30B

# Follow service logs.
just logs

# Stop and remove the containers.
just down
```

The vLLM OpenAI-compatible API is available at
`http://localhost:8000/v1`, and Chat UI is available at
`http://localhost:8001`.

Both profiles run from `main` using one vLLM service, the same image and
both cards. Switching replaces the backend, so finish in-flight requests
first. Use `inkling-2-mini` or `muse-glimmer-1.5` as the
API model ID. `just logs` and `just down` work for either profile.

`just up` always builds with the current pins (reusing unchanged build layers)
instead of reusing an old `latest` image. The custom vLLM image is tagged with
`VLLM_IMAGE_TAG` and is never pulled from a registry.

Chat UI starts only after vLLM's healthcheck passes because it fetches the model
list during startup. `just up` waits for vLLM to finish loading and warming up
before starting Chat UI, then waits for both services to be running, with a
30-minute readiness timeout. Image building happens before that timeout;
a cold build or startup can take several minutes.

Run `just --list` to see all available recipes.

## Configuration

Build versions and source revisions are pinned in `env/env.fullbuild`. The
build uses `Dockerfile.fullbuild` to install the pinned PyTorch/ROCm stack and
compile Flash Attention, AITER, and vLLM for `gfx1201`.

The dependency pins were reviewed on 2026-12-29. The vLLM fork was
rebased on 2027-01-01 without changing the ROCm stack:

| Component | Pin |
|---|---|
| ROCm | `10.2.0-full` (still the latest ROCm 10 image), pinned by digest `sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86` |
| PyTorch / torchvision / torchaudio | `2.14.0` / `0.29.2` / `2.11.1`, all `+rocm10.2.0`, from [AMD's stable wheel index](https://stable.repo.amd.com/rocm/whl-next/) (still its newest builds that vLLM accepts) |
| Triton | AMD's `3.9.0+git0a6e13e6.rocm10.2.0`, explicitly pinned to the build required by PyTorch |
| AITER | [`v0.1.34`](https://github.com/ROCm/aiter/commit/012376cd088b9acbcd64067e024da73434197340), the latest release; it needs FlyDSL 0.6.0 |
| Flash Attention | [`002acd59d115`](https://github.com/ROCm/flash-attention/commit/002acd59d1157adabcbee674b6fb7a08fe0cb449), the tip of ROCm's `tridao` branch using the Triton AMD backend, not the CK-only release tags |
| vLLM | [`786f86f6a2de`](https://github.com/andysalerno/vllm/commit/786f86f6a2defbf83c2507a3d5422a92d3d914fe) on `andysalerno/vllm` branch `rdna4-serving`: vLLM main of 2027-01-01 ([`deac4a4f50e7`](https://github.com/vllm-project/vllm/commit/deac4a4f50e71fe4e80bd55021f483d49e33aa2a)) plus the fork's [Inkling 2 Mini](#inkling-2-mini) and [Glimmer](#r9700-tuning) changes, packaged as `0.37.0.dev0+g786f86f6a2de.rocm102.gfx1201` |
| Chat UI | Latest `ghcr.io/huggingface/chat-ui-db` image, pinned by digest `sha256:ba12d799940790af9934ffa6b2ecf0ed50bcc63afb8c31da8fe642a1594b7662` |

### Updating the fullbuild pins

The versions in `env/env.fullbuild` form two different kinds of constraints:

- **Move together:** The ROCm base image, AMD PyTorch, torchvision, torchaudio,
  and Triton wheels form one native stack. Use the matching versions published
  in [AMD's ROCm wheel index](https://stable.repo.amd.com/rocm/whl-next/),
  including the `gfx1201` device wheel, rather than bumping any wheel alone.
  vLLM main declares PyTorch 2.14 in
  [`CMakeLists.txt`](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/CMakeLists.txt)
  and requires exactly `torch == 2.14.0` in
  [`pyproject.toml`](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/pyproject.toml),
  so keep PyTorch on 2.14.0 even though AMD also publishes 2.15 wheels.
  CMake warns rather than failing on a ROCm PyTorch version mismatch; the
  declared version is nevertheless the right starting point for this build.
  AMD publishes torch 2.14.0 for ROCm 10.2, so the stack moves to the newer
  ROCm 10.2 image and wheels. torchvision `0.29.2` and torchaudio `2.11.1` are
  AMD's newest ROCm 10.2 builds; both are Python-version-independent wheels
  that accept this PyTorch (`torch>=2.14.0` and `torch>=2.11`).
  Upstream's [ROCm base Dockerfile](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/docker/Dockerfile.rocm_base)
  uses PyTorch 2.14 on ROCm 10.1. Do not mix individual pins from that path
  with this ROCm 10.2 wheel stack. PyTorch's wheel metadata requires its exact Triton
  build: torch 2.14.0 on ROCm 10.2 requires Triton 3.9 (`0a6e13e6`), whereas
  upstream's ROCm base images still use the 3.8 commit (`669b31ac`).
- **Review and rebuild independently:** AITER and Flash Attention are built
  from source against that installed PyTorch/Triton stack. Their upstream
  revisions need not match vLLM's ROCm Dockerfile pins exactly, but newer
  revisions are *not* guaranteed compatible: check their build requirements
  and GPU support, then rebuild the image and test inference before adopting
  them. AITER tracks its `release/*` branches rather than `main`; the current
  pin is the published `v0.1.34` release, ahead of the `0.1.33` wheel used by
  vLLM `main`'s ROCm base Dockerfile.
  vLLM's [ROCm runtime requirements](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/requirements/rocm.txt)
  are copied from the selected vLLM source and installed at build time;
  preserve their own exact pins and paired-package constraints rather than
  overriding them independently.
- **Release and unrelated UI:** Keep `VLLM_REF` and `VLLM_VERSION` aligned
  with the same release (or, for a development commit, the version its tree
  declares). Chat UI is a separate service and can be updated
  independently after checking its image and configuration.

Pip constraints retain the pinned PyTorch/Triton stack throughout the build and
runtime installation, including nested AITER installers.
`AITER_USE_SYSTEM_TRITON=1` prevents those installers from replacing AMD Triton.
Flash Attention's Triton backend runs AITER's kernels. The build sets
`FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` and installs the pinned AITER wheel
first, so Flash Attention neither builds nor installs its bundled
`third_party/aiter`; the image contains only the `AITER_REF` build.
The native Rust frontend (`vllm-rs`) uses vLLM's pinned toolchain and
`tools/build_rust.sh`.
Upstream [vllm-project/vllm#60911](https://github.com/vllm-project/vllm/pull/60911)
removed the early `libtorch_cpu.so` load that caused duplicate LLVM option
registration on ROCm. The runtime no longer needs to preload PyTorch via
`sitecustomize.py`.

ROCm 10.1 also changed two runtime details, and ROCm 10.2 retains both.
`/opt/rocm/share/amd_smi` is no longer a pip project, so the runtime imports
that relocatable `amdsmi` tree in place through a `.pth` file; PyPI's older
`amdsmi` does not match ROCm 10.1+'s `libamd_smi.so.27`. The pip SDK's
`hipcc` now forces `--rocm-path` to its own tree, which lacks device
libraries, so AITER's runtime JIT failed. The runtime
puts the base image's complete `/opt/rocm` toolchain first on `PATH`; it uses
the same clang and HIP versions, and a build-time HIP compile checks it.

`VLLM_REPO` and `VLLM_REF` select the source; `VLLM_VERSION` sets the package
version and `VLLM_IMAGE_TAG` the local image tag. Maintain both models on
the fork's [`rdna4-serving`](https://github.com/andysalerno/vllm/tree/rdna4-serving)
branch. Push the fork commit before pinning its SHA on this repository's
`main`, update the image tag, and run both profiles' regression checks
against the resulting image. Use `archive/` tags for rollback points. The historical
configurations under `archive/` are not updated.

Runtime settings are in `compose.yaml`, including the default model, vLLM command-line
arguments, GPU count, ports, and mounted caches. The default model is
`thinkingmachines/Inkling-2-Mini`; see [Inkling 2 Mini](#inkling-2-mini).

The runtime environment is split between:

- `env/2xr9700.vllm.common` for the two-GPU ROCm configuration
- `env/aiter-unified-attention.env` for AITER unified attention (used by
  models served through vLLM's attention backends; Inkling 2 brings its own
  kernels and does not use it)

Edit these files and `compose.yaml` to match your hardware and model before
building or starting the services.

To remove the generated host-side vLLM, Triton, TorchInductor, AITER, COMGR,
and TVM FFI caches, run:

```sh
just clear-vllm-caches
```

The Hugging Face model cache is intentionally preserved. This recipe clears
Inkling's caches only. Glimmer's compilation caches live separately under
`~/.cache/llmhost-glimmer/`.

## Muse Glimmer 1.5 30B

`compose.glimmer.yaml` overrides only the serving arguments and compilation
cache mounts. The shared vLLM wheel already includes the fork's
[W8A16 launch settings](https://github.com/andysalerno/vllm/blob/786f86f6a2defbf83c2507a3d5422a92d3d914fe/vllm/model_executor/kernels/linear/mixed_precision/rdna_w8a16.py).
Allow about 39 GB
of disk for [Syvorai's W8A16 checkpoint](https://huggingface.co/syvorai/Muse-Glimmer-1.5-30B-W8A16/tree/d373267b378cb39deb8f488cea2d5ce89c69e0d1)
and [Meta's BF16 DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c).
For a slow connection, prefetch both before starting the service:

```sh
hf download syvorai/Muse-Glimmer-1.5-30B-W8A16 --revision d373267b378cb39deb8f488cea2d5ce89c69e0d1 \
  --include 'w8a16-*.safetensors' --include '*.json' --include 'chat_template.jinja'
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c
just up glimmer
```

The profile accepts text and one image per prompt (up to 4,096 image tokens),
not video. The target encodes the image; the drafter does not receive external
image embeddings. The `muse_glimmer` parsers expose `reasoning` and streamed
`tool_calls`. The checkpoint defaults to `xhigh` reasoning; use
`"reasoning_effort":"low"` for interactive requests. Meta's sampling defaults
are temperature 1, top-p 0.95 and top-k 64.

### Precision, performance and context

- vLLM loads Syvorai's packed INT8 text projections and output head directly
  from safetensors. Activations, embeddings, vision, norms and KV cache stay
  BF16. There is no online FP8 quantization, weight editing or BF16 head
  substitution. The original [Meta BF16 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)
  is not required. The model pair used 18.9 GiB per GPU before KV allocation.
- `--hf-overrides` adds `re:.*vision_encoder.*` to the checkpoint's
  quantization exclusions. vLLM uses that name for Meta's `vision_tower`;
  without the exclusion it expects packed weights for BF16 vision layers.
  When updating the target revision, copy its full `quantization_config`
  and append just this exclusion. An `ignore`-only override loses the
  `ParallelLMHead` quantization metadata.
- Both decoders use Triton attention. The target has 13 global layers and
  39 layers with a 2,048-token sliding window. At TP=2, global BF16 KV costs
  6.5 GiB per card for 1,048,576 tokens. `--max-model-len auto` fits the cache
  after warmup; check `/v1/models` for the actual limit. The 2,048-token
  prefill chunks left 1,202,583 KV tokens on this host with adaptive verification.
  That pool is shared: four distinct 256K histories fit, but with four
  distinct 512K histories two had to wait. Four readers can share the
  same cached million-token prefix. W8A16 retrieved all three codes from
  a 1,046,732-token prompt (20 min cold, 2.47 s to first token for one
  cached reader).
  When requests compete, `--long-prefill-token-threshold 1024` caps each
  prefill per step. This shortens interruptions to other streams at the
  cost of a longer wait for the new request's first token.
- WikiText-2 perplexity was **7.3320** versus **7.3235** with Transformers
  BF16 on the same 32 windows. Across 65,472 WikiText, code and math tokens,
  W8A16 reduced mean absolute logprob error relative to BF16 from 0.0630
  to 0.0293 compared with online FP8. This measures numerical fidelity,
  not a 53% improvement in task accuracy.

### R9700 tuning

The stock Triton W8A16 settings were tuned for vocabulary projections on
`gfx1151`. Glimmer instead spends most of its time on narrower projections.
The fork changes tile sizes, warps and pipeline depth for measured `gfx1201`
TP2 shapes only. It keeps the existing kernel, scales, precision, HIP
small-batch path and explicit tuning overrides. The shared output head sees
15 draft and up to 16 verification rows per request. Unlisted shapes use stock
settings. New shapes can incur one-time JIT compilation.

Warm results from the initial W8A16 tuning, before the long-context
changes, on two 230 W R9700s with 15 probabilistic DFlash2 proposals:

| Workload | Stock, 1K chunks | Tuned, 2K chunks |
|---|---:|---:|
| Decode, 1 request | 82.6 tok/s | 92.3 tok/s |
| Decode, 4 requests (aggregate) | 194.9 tok/s | 218.3 tok/s |
| Prefill, 8K | 2,542 tok/s | 2,705 tok/s |
| Prefill, 64K | 2,273 tok/s | 2,414 tok/s |

Decode used the same four greedy chat/code prompts, 384 tokens each, low
effort. Prefill used fresh prefixes and one output token. DFlash acceptance
varies by prompt, so `just smoke glimmer` gives different rates. Stock and
tuned runs matched top-1 tokens and observed-token logprobs at all 65,472
WikiText, code and math positions, and at 21,498 positions across chunk
boundaries. AITER unified attention on the target did not improve decode;
the non-causal drafter stayed on Triton throughout.

The fork's 16-row Glimmer verification also splits global attention
across up to 64 KV segments on `gfx1201`, with the active count chosen on
the GPU. The 2K sliding windows stay unsplit but use a three-stage
pipeline to load KV during verification. The shared vocabulary projection
uses smaller K tiles for both the target and assistant. Global 1K-2K
prefill chunks share each KV tile across eight query positions and skip
causal masking only on complete tiles visible to every query. Short
follow-ups (9-128 new rows per request, up to 256 total at 16K+ context)
reuse the verification scratch space to split global attention. This keeps
BF16 KV and the 15-token drafter. The fork's
`adaptive_verification_min_batch_size: 2` keeps full verification for one
reader and lets vLLM trim the number checked for concurrent readers.
At 512K the initial long-context tuning improved the 128-output benchmark
from 9.3 to 60.1 tok/s for one reader and 30.7 to 138.5 across four
sharing the prefix. On the longer 384-output benchmark the window and
head changes raised those rates from 40.3 to 41.6 and 106.2 to 107.8.
Changes in batch shape and reduction order can change a generated token.

On long text chats, the frontend also reuses token IDs from the common
prefix instead of tokenizing the entire conversation again. This CPU
cache is separate from GPU KV caching. It can reuse part of a single
long message for Glimmer's exact tokenizer, not just whole turns.
The first eight eligible prompts also get a full encode to check the IDs.
At 128K tokens and above, Glimmer's reasoning parser can recognize a
fresh assistant turn from the final two IDs instead of decoding the
prompt again to check for tool calls. Continuations still use the full
parser. Smaller global attention blocks pipeline four visible KV tiles
at a time without changing the softmax order. Partial W8A16 prefills use
narrower tiles to avoid computing padding when the last block would be
half empty.
See the [optimization log](benchmarks/glimmer-long-context.md) for longer
generations, energy use, accuracy checks and rejected variants.

After updating vLLM or Triton, run `just check-glimmer-tiles` with the
service stopped. It builds the shared image and compares the exact-shape
overrides and all five projections at 65-1,023 rows against the original
Triton launch, requiring exact BF16 outputs.

## Regression checks

Run on an otherwise idle host. The live checks default to Inkling; pass
`glimmer` for the Glimmer service.

```sh
just check glimmer              # speculative steps, HIP queues and both PCIe links
just quality glimmer            # WikiText-2 prompt logprobs vs BF16 reference
just smoke glimmer              # reasoning, streamed tool, images, 1/2/4-request decode
just retrieval glimmer 131072   # three codes at 10%, 50%, 90% of a fresh prompt

just up inkling
just check
just quality
just smoke
just retrieval inkling 64000
just down
just regress-inkling            # requires the built image and both GPUs free
```

`just regress-inkling` tests target-only perplexity and runs the DSpark
same-step prefix test with deterministic batching. Twelve prompts each have
four simultaneous copies. Each of the 36 copies taking a 384-token cache hit
must reproduce its tokens and logprobs across four runs. The live quality
check also scores the running server **with** its drafter enabled. Both use
the first 32 non-overlapping 1,024-token windows of the pinned raw WikiText-2
test split, without adding special tokens. The speed limits are for this host,
not portable performance expectations.

## Inkling 2 Mini

vLLM v0.36.0 includes Inkling 2 Mini's RDNA4 support
([vllm-project/vllm#70848](https://github.com/vllm-project/vllm/pull/70848),
built on this fork's port and on the MI300/MI355 port
[#67685](https://github.com/vllm-project/vllm/pull/67685)). The image builds vLLM from
[`andysalerno/vllm` branch `rdna4-serving`](https://github.com/andysalerno/vllm/tree/rdna4-serving).
Its Inkling changes on top of vLLM main of 2027-01-01 are:

- The tail-only short-conv state cache with prefix hits and shared-prefix
  junction caching (see the settings list below).
  Upstream keeps it as a plain sliding window, which reserves about a quarter
  of the KV pool for in-flight chunks.
- Attention projections through vLLM's ROCm GEMM dispatch
  ([#72267](https://github.com/vllm-project/vllm/pull/72267), open): 3.8%
  shorter decode steps at one request.
- The NVFP4 expert GEMV for up to 4 rows. Upstream caps it at 2 rows, which
  makes a single request's decode step 12% longer here (DSpark puts 4 rows
  per step through the experts).
- Image profiling up to the model card's 4096 px per side; upstream sizes the
  encoder cache for 2048 px and rejects larger images.

The changes are Python and Triton only. It serves Thinking Machines'
checkpoint as published (NVFP4 and MXFP8 experts); the expert GEMMs decode
those weights exactly and keep the activations in bf16.

The service runs tensor parallelism over both GPUs with a 786,432-token
context and DSpark speculative decoding with three draft tokens.

| Measurement (2x R9700, TP=2) | Result |
|---|---|
| Wikitext-2 perplexity (32x1024 windows) | 7.4367 (top-1 agreement 0.9761 with a Hugging Face bf16 reference, which gives 7.4366) |
| Needle retrieval | passes at 553,873 tokens (30% and 80% depth) and 738,495 tokens (50%) |
| Prefill | ~4,600 tok/s at 8K, ~3,850 tok/s at 64K, ~3,000 tok/s at 128K (64K and below measured with both GPUs at PCIe 5.0 x8; ~7% lower when GPU1's link trains at 4.0) |
| Decode, chat, 1 / 2 / 4 requests | ~95 / 155 / 230 tok/s (aggregate) |
| Decode without DSpark, 1 / 2 / 4 requests | ~64 / 111 / 172 tok/s (measured before `GPU_MAX_HW_QUEUES=1`) |
| 261,386-token prompt, 1 request | prefill 2,151 tok/s (122 s to first token), decode 78 tok/s |
| 523,432-token prompt, 1 request | prefill 1,461 tok/s (358 s to first token), decode 52 tok/s |
| 779,755-token prompt, 1 request | prefill 1,110 tok/s (702 s to first token), decode 46 tok/s |

The long-context rows use real source code as the prompt with a request to
explain it; decode includes DSpark (about 2.2 tokens accepted per step).

On 2026-12-29, with both cards capped at 230 W, the new and previous builds
both took about 21 / 30 / 38 ms per decode step at 1 / 2 / 4 requests.
All 36 same-step prefix hits reproduced their greedy tokens and logprobs
across four runs. A cached prefix need not give bit-identical output to a
fresh prefill. With a 60,224-token shared prefix, cached and uncached
outputs diverged at the tenth generated token on both builds, with identical
logprobs across builds at that position.

Settings that matter on these GPUs:

- `GPU_MAX_HW_QUEUES=1` puts each worker's HIP streams on one hardware
  queue. With HIP's default of several queues, decode fell at random into a
  mode ~1.6x slower (each small kernel and each wait on the MoE routing side
  stream took longer), for seconds to hours: after startup, after idle, after
  a long prefill. Clocks, power profiles, ASPM, temperatures and CPU placement
  were the same in both modes. With one queue no run went slow, and decode is
  4-7% faster than the old fast mode (22.1 vs 23.5 ms per step); prefill is unchanged.
- `HSA_TOOLS_DISABLE_REGISTER=1` stops an idle CPU burn. With ROCm 10's
  rocprofiler registration on, one HIP runtime thread per worker polls an HSA
  signal (`InterruptSignal::WaitRelaxed`) at 100% of a core from startup on,
  even with no requests: two cores in all
  ([ROCm/rocm-systems#12431](https://github.com/ROCm/rocm-systems/issues/12431),
  open). With registration off, the idle service uses ~4% of one core; decode
  and prefill are unchanged. `rocprofv3` records nothing while it is set.
- `NCCL_CUMEM_ENABLE=1` and `NCCL_GRAPH_REGISTER=0` replace
  `NCCL_P2P_DISABLE=1`. Legacy HIP IPC handles fail between the two R9700s,
  which is why P2P was disabled; RCCL's cuMem path gives PCIe peer-to-peer
  instead, and graph buffer registration must be off for CUDA graph capture.
- `--max-num-batched-tokens 2048` with DSpark leaves an 850K-token KV cache
  (786,432-token context). 1024 frees more for the KV cache but prefills 7-10%
  slower at 8-32K tokens.
- The short-conv state (six wide cache groups) backs only each prefill
  chunk's tail, since the convolutions read just the positions before a step;
  as a plain sliding window it reserved a quarter of the KV pool for in-flight
  chunks. Prefix-cache hits cover a chat's earlier turns (the end of the
  previous prompt). Conversations that share only the start of a prompt (a long
  system prompt or document) reuse it from the third one on: like plain
  sliding window, vLLM keeps this state only at prompt ends and shared-prefix
  junctions, and the scheduler ends a prefill chunk at a junction so its
  state is backed (a 54K-token shared system prompt: 20 s to first token for
  the first two conversations, ~4 s after). A request whose prefix hit lands
  on blocks another request fills in the same step waits one step, since one
  launch writes and reads the conv state (vllm-project/vllm#70473); before,
  identical prompts in one batch read it mid-write and diverged.
- Three DSpark draft tokens beat the checkpoint's seven (~50 tok/s for one
  request): later block positions are rarely accepted, and each verified token
  reads more experts.
- `TORCHINDUCTOR_CACHE_DIR` puts the compiled Triton kernels in the mounted
  `~/.cache/torchinductor` (vLLM points Triton at the inductor cache, which
  is otherwise under `/tmp` in the container and lost on restart). The first
  requests of a new image compile a bounded set of kernels (up to a few
  seconds each); later restarts reuse them.
- `cpuset: "0-5,12-17"` keeps vLLM on the Ryzen 9 9900X3D's V-cache CCD of
  this host. Unpinned, decode at four requests drops to ~160 tok/s; adjust or
  remove it on other CPUs.

To check that a running service is configured for full speed, run
`just check`. It confirms `GPU_MAX_HW_QUEUES=1` in the container and times a
short greedy chat request: one request should take ~21 ms per decode step at
full clocks (slow mode is ~37 ms). The GPUs' power settings don't affect this:
the driver defaults work, and so does the COMPUTE power profile
(`pp_power_profile_mode` 5). If decode is slow with the variable set, check the
clocks under load with `grep '\*' /sys/class/drm/card{0,1}/device/pp_dpm_sclk`
(~3.3 GHz expected); a leftover `profile_peak` performance level caps them at
~2.3 GHz until it is set back to `auto` or the host reboots.

#### PCIe link speed

`just check` also samples both GPUs' PCIe links while it decodes and flags any
below 32 GT/s. Both GPU slots train at PCIe 5.0 x8 at every boot (the kernel
log's "available PCIe bandwidth" lines). The GPU's power management then
switches the link between its levels at run time (`pp_dpm_pcie`: 2.5, 16 and
32 GT/s), and once GPU1 stayed at the 16 GT/s level for days, even under full
load, costing ~7% of prefill; decode was not measurably affected. On RDNA4
(`smu_v14_0_2`) writes to `pp_dpm_pcie` are accepted and ignored, so the link
level cannot be pinned from sysfs. Clearing the PCIe DPM bit (0x4) of
`amdgpu.ppfeaturemask` makes the driver set every link level to the slot's
maximum, so no 16 GT/s level remains:

```bash
sudo sed -i 's/amdgpu.ras_enable=0/amdgpu.ras_enable=0 amdgpu.ppfeaturemask=0xfff7bffb/' /etc/default/grub
sudo grub2-mkconfig -o /boot/grub2/grub.cfg   # then reboot
cat /proc/cmdline | grep -o 'amdgpu.ppfeaturemask=[^ ]*'   # 0xfff7bffb
cat /sys/class/drm/card{0,1}/device/pp_dpm_pcie   # every level 32.0GT/s
```

This host has run with it since 2026-12-04. Idle draw with the model loaded is
unchanged (13 W and 12 W per card), and decode, prefill and `just check` match
the figures above. A GPU that is runtime-suspended reads "Device or resource
busy" from these files until something uses it (e.g. `just up`). To undo,
remove the parameter from `/etc/default/grub`, rerun `grub2-mkconfig`, and
reboot.

Images are encoded at native resolution, as Thinking Machines' processor
does: one context token per 40x40-pixel cell, so a 4096x4096 image takes
10,609 tokens. The model card asks for each dimension between 40 and 4096
pixels; images up to that many tokens are accepted, larger ones are rejected.


## Archived approach

The older multi-profile, patched-image approach remains in [`archive/`](archive/)
for reference.

## Benchmark

The latest results are the [2026-09-24 Qwen3.8-27B-FP8 benchmark](benchmarks/09_24_fullbuild_aiter_vllm30.md),
including the repository revision and running vLLM 0.30.0 service configuration.
The [2026-09-11 vLLM 0.29.0 results](benchmarks/09_11_fullbuild_aiter_vllm29.md)
are preserved for comparison.

The historical [2026-07-22 Qwen3.6-27B-FP8 results](benchmarks/07_22_fullbuild_aiter.md)
are preserved below:

(note that this is a single request speed, no concurrent requests)

| model                |            test |              t/s |       peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:---------------------|----------------:|-----------------:|---------------:|------------------:|------------------:|------------------:|
| Qwen/Qwen3.6-27B-FP8 |          pp2048 | 2385.71 ± 330.07 |                |   880.24 ± 112.31 |   874.79 ± 112.31 |   880.24 ± 112.31 |
| Qwen/Qwen3.6-27B-FP8 |            tg32 |   105.10 ± 29.82 | 108.55 ± 30.82 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 |  pp2048 @ d1024 |   2935.75 ± 9.05 |                |    1052.21 ± 3.22 |    1046.76 ± 3.22 |    1054.72 ± 3.10 |
| Qwen/Qwen3.6-27B-FP8 |    tg32 @ d1024 |     76.51 ± 4.68 |   79.00 ± 4.84 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 |  pp2048 @ d2048 | 2692.73 ± 214.37 |                |  1536.21 ± 119.54 |  1530.76 ± 119.54 |  1536.21 ± 119.54 |
| Qwen/Qwen3.6-27B-FP8 |    tg32 @ d2048 |   109.08 ± 31.38 | 112.68 ± 32.43 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 |  pp2048 @ d4096 |  2844.92 ± 85.41 |                |   2167.18 ± 65.82 |   2161.73 ± 65.82 |   2167.18 ± 65.82 |
| Qwen/Qwen3.6-27B-FP8 |    tg32 @ d4096 |   127.89 ± 68.65 | 132.13 ± 70.98 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 |  pp2048 @ d8192 |  2775.16 ± 96.64 |                |  3700.08 ± 125.89 |  3694.63 ± 125.89 |  3700.08 ± 125.89 |
| Qwen/Qwen3.6-27B-FP8 |    tg32 @ d8192 |   156.02 ± 66.06 | 161.26 ± 68.33 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 | pp2048 @ d16384 |  2864.09 ± 28.21 |                |   6442.09 ± 63.74 |   6436.64 ± 63.74 |   6442.09 ± 63.74 |
| Qwen/Qwen3.6-27B-FP8 |   tg32 @ d16384 |    92.89 ± 16.83 |  95.94 ± 17.39 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 | pp2048 @ d32000 |  2667.29 ± 29.15 |                | 12772.24 ± 140.57 | 12766.79 ± 140.57 | 12772.24 ± 140.57 |
| Qwen/Qwen3.6-27B-FP8 |   tg32 @ d32000 |   112.20 ± 66.73 | 115.93 ± 69.02 |                   |                   |                   |
| Qwen/Qwen3.6-27B-FP8 | pp2048 @ d64000 |   2307.39 ± 3.96 |                |  28630.69 ± 48.97 |  28625.24 ± 48.97 |  28630.69 ± 48.97 |
| Qwen/Qwen3.6-27B-FP8 |   tg32 @ d64000 |   117.57 ± 23.28 | 121.43 ± 24.07 |                   |                   |                   |