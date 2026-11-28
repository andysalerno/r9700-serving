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


up:
    podman compose --env-file env/env.fullbuild up --build -d --wait --wait-timeout 1800

logs:
    podman compose --env-file env/env.fullbuild logs -f

down:
    podman compose --env-file env/env.fullbuild down
# Check that the running Inkling 2 Mini service is at full decode speed.
check:
    #!/usr/bin/env python3
    import json, re, subprocess, time, urllib.request
    URL = "http://localhost:8000"
    q = subprocess.run(["podman", "exec", "vllm", "printenv", "GPU_MAX_HW_QUEUES"], capture_output=True, text=True).stdout.strip()
    print(f"GPU_MAX_HW_QUEUES: {q or 'unset'} ({'ok' if q == '1' else 'expected 1'})")
    def steps():
        t = urllib.request.urlopen(URL + "/metrics").read().decode()
        return sum(float(x) for x in re.findall(r"^vllm:spec_decode_num_drafts_total(?:{[^}]*})? ([0-9.e+]+)$", t, re.M))
    body = {"model": "inkling-2-mini", "max_tokens": 256, "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": "Explain how a CPU cache hierarchy works, including L1/L2/L3, associativity, and coherence protocols."}]}
    for i in range(2):  # the first request may compile kernels or wake the GPUs
        s0, t = steps(), time.time()
        urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})).read()
        ms = (time.time() - t) / (steps() - s0) * 1000
    print(f"decode: {ms:.1f} ms per step ({'ok' if ms < 25 else 'slow: expected ~22'})")
    for c in (0, 1):
        print(f"card{c}: {open(f'/sys/class/drm/card{c}/device/power_dpm_force_performance_level').read().strip()}")
