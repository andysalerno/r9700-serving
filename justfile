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
# Check that the running Inkling 2 Mini service is at full decode speed and
# both GPU slots run at PCIe 5.0 (32 GT/s) while it decodes.
check:
    #!/usr/bin/env python3
    import glob, json, os, re, subprocess, threading, time, urllib.request
    URL = "http://localhost:8000"
    q = subprocess.run(["podman", "exec", "vllm", "printenv", "GPU_MAX_HW_QUEUES"], capture_output=True, text=True).stdout.strip()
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
    body = {"model": "inkling-2-mini", "max_tokens": 256, "temperature": 0,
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
        urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})).read()
        ms = (time.time() - t) / (steps() - s0) * 1000
        done.set()
        if i: th.join()
    print(f"decode: {ms:.1f} ms per step ({'ok' if ms < 25 else 'slow: expected ~21'})")
    for c in cards:
        name = os.path.basename(c)
        level = open(c + "/device/power_dpm_force_performance_level").read().strip()
        low = min(min(d, g) for d, g in samples[c])
        print(f"{name}: {level}; PCIe during decode: {low:g} GT/s at lowest over {len(samples[c])} samples "
              f"({'ok' if low >= 32 else 'below Gen5: expected 32 (see README, PCIe link speed)'})")
