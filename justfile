set positional-arguments

_default:
    @just --list

# Remove host cache directories mounted into vLLM containers.
clear-vllm-caches:
    #!/usr/bin/env bash
    set -euo pipefail

    cache_dirs=(
        # "$HOME/.cache/huggingface"
        "$HOME/.cache/vllm"
        "$HOME/.cache/triton"
        "$HOME/.cache/torchinductor"
        "$HOME/.cache/aiter"
        "$HOME/.cache/comgr"
        "$HOME/.cache/tvm-ffi"
    )

    printf 'Removing vLLM host cache directories:\n'
    for dir in "${cache_dirs[@]}"; do
        printf '  %s\n' "$dir"
        rm -rf -- "$dir"
    done

build:
    podman compose --env-file env/env.fullbuild build

# Compare tuned W8A16 kernels with stock on a free R9700.
check-glimmer-tiles:
    podman compose --env-file env/env.fullbuild -f compose.yaml -f compose.glimmer.yaml run --build --rm --no-deps -T -v "$PWD/tests:/tests:ro" --entrypoint python vllm /tests/glimmer_tiles.py

# Switch models on the same endpoint. Chat UI restarts when vLLM is replaced.
[arg("model", pattern="inkling|glimmer")]
up model="inkling":
    podman compose --env-file env/env.fullbuild -f compose.yaml {{if model == "glimmer" { "-f compose.glimmer.yaml" } else { "" }}} up --build -d --wait --wait-timeout 1800

logs:
    podman compose --env-file env/env.fullbuild logs -f

down:
    podman compose --env-file env/env.fullbuild down

# Run with both GPUs free. The in-process engine makes batch ordering deterministic.
regress-inkling:
    podman compose --env-file env/env.fullbuild run --rm --no-deps -T -v "$PWD/tests:/tests:ro" --entrypoint python vllm /tests/inkling.py perplexity
    podman compose --env-file env/env.fullbuild run --rm --no-deps -T -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -v "$PWD/tests:/tests:ro" --entrypoint python vllm /tests/inkling.py same-step

# Exercise reasoning, tools, large images and decode at 1/2/4 requests on the idle server.
smoke model="inkling":
    python3 tests/serving.py "$1"

# Check retrieval at three depths in one prompt of approximately this many tokens.
retrieval model="inkling" tokens="64000":
    python3 tests/serving.py "$1" --retrieval "$2"

# Score the live target via prompt logprobs. Use the image for the Parquet reader.
quality model="inkling":
    podman exec -i vllm python - "$1" --quality < tests/serving.py

# Check speculative decode speed and both PCIe links on the running service.
[arg("model", pattern="inkling|glimmer")]
check model="inkling":
    #!/usr/bin/env python3
    import glob, json, os, re, subprocess, sys, threading, time, urllib.request
    model, limit = {"inkling": ("inkling-2-mini", 25), "glimmer": ("muse-glimmer-1.5", 65)}[sys.argv[1]]
    URL = "http://localhost:8000"
    q = subprocess.run(["podman", "exec", "vllm", "printenv", "GPU_MAX_HW_QUEUES"], capture_output=True, text=True, check=True).stdout.strip()
    print(f"GPU_MAX_HW_QUEUES: {q or 'unset'} ({'ok' if q == '1' else 'expected 1'})")
    cards = [os.path.dirname(os.path.dirname(p)) for p in sorted(glob.glob("/sys/class/drm/card[0-9]*/device/vendor"))
             if open(p).read().strip() == "0x1002" and open(os.path.dirname(p) + "/device").read().strip() == "0x7551"]
    def slot_port(card):
        # The CPU root port at the top of the card's PCI path: its link is the physical slot.
        parts = os.path.realpath(card + "/device").split("/")
        return "/".join(parts[:parts.index(next(x for x in parts if x.startswith("pci0000"))) + 2])
    def gts(path):
        return float(open(path + "/current_link_speed").read().split()[0])
    def dpm(card):
        return float(next(l for l in open(card + "/device/pp_dpm_pcie") if "*" in l).split(":")[1].split("GT/s")[0])
    samples = {c: [] for c in cards}
    def steps():
        t = urllib.request.urlopen(URL + "/metrics").read().decode()
        return sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_drafts_total(?:{[^}]*})? ([0-9.e+]+)$", t, re.M))
    body = {"model": model, "max_tokens": 256, "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": "Explain how a CPU cache hierarchy works, including L1/L2/L3, associativity, and coherence protocols."}]}
    for i in range(2):  # the first request may compile kernels or wake the GPUs
        done = threading.Event()
        def sample():
            while not done.wait(0.2):
                for c in cards:
                    samples[c].append((dpm(c), gts(slot_port(c))))
        th = threading.Thread(target=sample)
        s0, t = steps(), time.time()
        if i: th.start()
        try:
            urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180).read()
            rounds = steps() - s0
            if rounds <= 0:
                raise SystemExit("No speculative decode steps recorded")
            ms = (time.time() - t) / rounds * 1000
        finally:
            done.set()
        if i: th.join()
    print(f"decode: {ms:.1f} ms per step ({'ok' if ms < limit else f'slow: expected below {limit}'})")
    ok = q == '1' and ms < limit and len(cards) == 2
    for c in cards:
        name = os.path.basename(c)
        level = open(c + "/device/power_dpm_force_performance_level").read().strip()
        low = min(min(d, g) for d, g in samples[c])
        ok &= low >= 32
        print(f"{name}: {level}; PCIe during decode: {low:g} GT/s at lowest over {len(samples[c])} samples "
              f"({'ok' if low >= 32 else 'below Gen5: expected 32 (see README, PCIe link speed)'})")
    if not ok:
        raise SystemExit("Expected two R9700s with full-speed speculative decode and Gen5 links")
