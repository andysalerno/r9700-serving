"""Measure Glimmer cold prefill, then cached, simultaneous C1/C4 decode.

Run on an idle server. Each length uses a fresh cache salt. Independent
histories are primed sequentially so the last prompt doesn't mask decode
time on the first three. Monitor the number actually running, not just sent.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "muse-glimmer-1.5"
POWER = sorted(Path("/sys/class/drm").glob("card[01]/device/hwmon/*/power1_average"))


def metrics():
    with urllib.request.urlopen(args.url + "/metrics", timeout=10) as response:
        text = response.read().decode()

    def get(key):
        values = re.findall(rf"^vllm:{key}\{{[^}}]*\}} ([\d.e+-]+)", text, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f"Expected one metric for {key}, got {values}")
        return float(values[0])

    return {
        key: get(key)
        for key in (
            "num_requests_running",
            "num_requests_waiting",
            "num_preemptions_total",
            "kv_cache_usage_perc",
            "spec_decode_num_drafts_total",
            "spec_decode_num_verified_tokens_total",
            "spec_decode_num_accepted_tokens_total",
        )
    }


def document(size, index):
    rng = random.Random(9700 + index)
    words = [
        "the",
        "house",
        "home",
        "time",
        "file",
        "work",
        "read",
        "write",
        "answer",
        "old",
        "night",
        "world",
    ]
    codes, parts = [], []
    for i in range(10):
        if i in (1, 5, 9):
            codes.append(str(rng.randrange(10000000, 99999999)))
            parts.append(f"Record {i} has verification code {codes[-1]}.")
        parts.append(" ".join(rng.choices(words, k=size // 10)))
    return "\n".join(parts), codes


def stream(messages, salt, limit, *, ignore_eos=False, token_ids=False, barrier=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": limit,
        "ignore_eos": ignore_eos,
        "cache_salt": salt,
        "chat_template_kwargs": {
            "reasoning_effort": "low",
            "current_date": "2026-12-31",
        },
        "temperature": 0,
        "seed": 9700,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": token_ids,
    }
    req = urllib.request.Request(
        args.url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    if barrier:
        barrier.wait(timeout=30)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=3600) as response:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                yield start, event
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read()[:500]) from exc


def chat(doc, suffix, salt, limit, prime=False, started=None):
    messages = [{"role": "user", "content": doc + "\n" + suffix}]
    tokens, arrivals, content = [], [], []
    usage = None
    for start, event in stream(
        messages, salt, limit, ignore_eos=not prime, token_ids=True
    ):
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            ids = choice.get("token_ids") or []
            if ids:
                tokens.extend(ids)
                arrivals.append((time.monotonic(), len(tokens)))
                if started and len(arrivals) == 1:
                    started.set()
            content.append(choice["delta"].get("content") or "")
    if not usage or len(tokens) != usage["completion_tokens"] or not arrivals:
        raise RuntimeError("Incomplete token stream")
    if not prime and len(tokens) != limit:
        raise RuntimeError(f"Short generation: {len(tokens)} of {limit}")
    return {
        "start": start,
        "ttft": arrivals[0][0] - start,
        "prompt": usage["prompt_tokens"],
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "hash": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:12],
        "answer": "".join(content),
        "arrivals": arrivals,
    }


def emit(**row):
    print(json.dumps(row), flush=True)


def short_turns(size, history):
    """Time first reasoning/content, without echoing the long prompt's IDs."""
    doc, salt, _, codes = history
    # End near a page boundary for the pinned template. Report actual tails:
    # even short questions can need another partial page of GPU prefill.
    doc += " day" * (size % 10 + 65)
    chat(doc, "Use this document for the next questions.", salt, 1, prime=True)

    def ask(i, count, multi_turn, barrier):
        tag = f"ID{9700 + i}"
        question = f"Give record {(1, 5, 9, 1)[i]}'s code."
        if count == 4:
            question += (
                f" Start your final answer with the exact label {tag}: followed by "
                "the requested eight digit verification code and nothing else."
            )
        if multi_turn:
            messages = [
                {"role": "user", "content": doc},
                {"role": "assistant", "content": "OK."},
                {"role": "user", "content": question},
            ]
        else:
            messages = [{"role": "user", "content": doc + "\n" + question}]
        ttft = usage = None
        content = []
        for start, event in stream(messages, salt, 768, barrier=barrier):
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                delta = choice["delta"]
                if ttft is None and (delta.get("reasoning") or delta.get("content")):
                    ttft = time.monotonic() - start
                content.append(delta.get("content") or "")
        if not usage or ttft is None:
            raise RuntimeError("Incomplete follow-up stream")
        answer = "".join(content)
        if re.findall(r"\d{8}", answer) != [codes[i % 3]] or (
            count == 4 and re.findall(r"ID\d+", answer) != [tag]
        ):
            raise RuntimeError(f"Incorrect follow-up for {tag}: {answer[:240]}")
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        tail = usage["prompt_tokens"] - hit
        if hit < size or not 9 <= tail <= 128:
            raise RuntimeError(f"Expected a short cached follow-up: {hit=}, {tail=}")
        return round(ttft, 4), tail

    with ThreadPoolExecutor(4) as pool:
        for multi_turn in (True, False):
            for count in (1, 4):
                barrier = threading.Barrier(count)
                before = metrics()
                if before["num_requests_running"] or before["num_requests_waiting"]:
                    raise RuntimeError("Server not idle")
                jobs = [
                    pool.submit(ask, i, count, multi_turn, barrier)
                    for i in range(count)
                ]
                peak = 0
                while any(not job.done() for job in jobs):
                    peak = max(peak, metrics()["num_requests_running"])
                    time.sleep(0.05)
                rows = [job.result() for job in jobs]
                emit(
                    size=size,
                    phase="multi_turn" if multi_turn else "single_message",
                    c=count,
                    peak=peak,
                    ttft=[t for t, _ in rows],
                    uncached=[n for _, n in rows],
                )
                if peak != count or (
                    metrics()["num_preemptions_total"]
                    != before["num_preemptions_total"]
                ):
                    raise RuntimeError(
                        "Follow-ups did not run together without preemption"
                    )


def prime(size, index):
    doc, codes = document(size, index)
    salt = str(time.time_ns())
    r = chat(
        doc,
        "List the verification codes for records 1, 5 and 9 in order.",
        salt,
        768,
        True,
    )
    ok = bool(re.search(".*?".join(codes), r["answer"], re.DOTALL))
    emit(
        size=size,
        phase="cold",
        index=index,
        prompt=r["prompt"],
        ttft=round(r["ttft"], 3),
        pp=round(r["prompt"] / r["ttft"]),
        cached=r["cached"],
        retrieval=ok,
    )
    if r["cached"] or not size <= r["prompt"] < size + 512:
        raise RuntimeError("Unexpected cold prompt length or cache hit")
    return doc, salt, ok, codes


def decode(size, histories, mixed=False):
    count = len(histories)
    before = metrics()
    if before["num_requests_running"] or before["num_requests_waiting"]:
        raise RuntimeError("Server not idle")
    barrier = threading.Barrier(count)

    decoding = [threading.Event() for _ in range(3)]

    def generate(i):
        doc, salt, _, _ = histories[i]
        barrier.wait(timeout=30)
        if mixed and i == 3:
            for event in decoding:
                if not event.wait(timeout=180):
                    raise TimeoutError(
                        "Waiting for the other streams to start decoding"
                    )
            # Keep the fourth request's long prefix but add a cold 8K suffix.
            doc += "\n" + document(8192, 7)[0]
        return chat(
            doc,
            f"Task {i}: Ignore the list above. Write a detailed essay on the history of bridges.",
            salt,
            args.tokens,
            started=decoding[i] if mixed and i < 3 else None,
        )

    samples = []
    start = time.monotonic()
    with ThreadPoolExecutor(count) as pool:
        jobs = [pool.submit(generate, i) for i in range(count)]
        while not all(j.done() for j in jobs):
            watts = sum(int(p.read_text()) for p in POWER) / 1e6
            samples.append((time.monotonic(), watts, metrics()))
            time.sleep(0.20)
        rows = [j.result() for j in jobs]
    after = metrics()
    streams = [r["arrivals"] for r in rows]
    first = max(s[0][0] for s in streams)
    last = min(s[-1][0] for s in streams)
    active = [w for t, w, _ in samples if first <= t <= last]
    gaps = sorted(
        (b[0] - a[0]) * 1000
        for s in streams
        for a, b in itertools.pairwise(s)
        if first <= a[0] < b[0] <= last
    )
    rates = [(s[-1][1] - s[0][1]) / (s[-1][0] - s[0][0]) for s in streams]
    drafts = (
        after["spec_decode_num_drafts_total"] - before["spec_decode_num_drafts_total"]
    )
    verified = (
        after["spec_decode_num_verified_tokens_total"]
        - before["spec_decode_num_verified_tokens_total"]
    )
    accepted = (
        after["spec_decode_num_accepted_tokens_total"]
        - before["spec_decode_num_accepted_tokens_total"]
    )
    overlap = None
    if last > first:
        overlap = sum(
            max(n for t, n in s if t <= last) - max(n for t, n in s if t <= first)
            for s in streams
        ) / (last - first)
    peak = max(s["num_requests_running"] for _, _, s in samples)
    phase = "independent" if count > 1 and args.independent else "shared"
    injection = {}
    if mixed:
        # Count gaps that straddle either boundary of the incoming prefill.
        pauses = [
            (b[0] - a[0]) * 1000
            for s in streams[:3]
            for a, b in itertools.pairwise(s)
            if a[0] < streams[3][0][0] and b[0] > rows[3]["start"]
        ]
        if not pauses or rows[3]["prompt"] - rows[3]["cached"] < 8192:
            raise RuntimeError("Expected 8K of fresh input during ongoing decode")
        injection["prefill_pause_ms"] = round(max(pauses), 2)
    emit(
        size=size,
        phase="mixed" if mixed else phase,
        c=count,
        peak=peak,
        waiting=max(s["num_requests_waiting"] for _, _, s in samples),
        preemptions=after["num_preemptions_total"] - before["num_preemptions_total"],
        kv=round(max(s["kv_cache_usage_perc"] for _, _, s in samples), 3),
        hits=[r["cached"] for r in rows],
        ttft=[round(r["ttft"], 3) for r in rows],
        tps=[round(v, 2) for v in rates],
        overlap_tps=round(overlap, 2) if overlap else None,
        gap_ms_p50_p95=[round(gaps[int(len(gaps) * p)], 2) for p in (0.5, 0.95)]
        if gaps
        else None,
        verified=round(verified / drafts, 2) if drafts else None,
        accepted=round(accepted / drafts, 2) if drafts else None,
        wall_ms_per_round=round(
            (max(s[-1][0] for s in streams) - start) * 1000 * count / drafts, 2
        )
        if drafts
        else None,
        gpu_j_per_token=round(statistics.mean(active) / overlap, 3)
        if overlap and active and len(POWER) == 2
        else None,
        hashes=[r["hash"] for r in rows],
        max_gap_ms=round(
            max(
                (b[0] - a[0]) * 1000 for s in streams for a, b in itertools.pairwise(s)
            ),
            2,
        ),
        **injection,
    )
    if (
        not drafts
        or peak != count
        or not overlap
        or after["num_preemptions_total"] != before["num_preemptions_total"]
        or any(r["cached"] < size - 256 for r in rows)
    ):
        raise RuntimeError("Not a fully concurrent cached decode; inspect last row")


def verify_hits(size, histories):
    """Ask each reader to extract a different record and echo its own tag."""

    def verify(i):
        doc, salt, _, codes = histories[i]
        record = (1, 5, 9, 1)[i]
        tag = f"ID{9700 + i}"
        response = chat(
            doc,
            f"Find the verification code of record {record}. Respond in exactly this "
            f"format: {tag}: <code>. Include the literal prefix {tag}: before the digits.",
            salt,
            768,
            True,
        )
        answer = response["answer"]
        ok = (
            response["cached"] >= size - 256
            and codes[i % 3] in answer
            and tag in answer
            and all(f"ID{9700 + j}" not in answer for j in range(4) if i != j)
        )
        if not ok:
            emit(
                phase="mismatch",
                tag=tag,
                expected=codes[i % 3],
                cached=response["cached"],
                answer=answer[:240],
            )
        return ok

    with ThreadPoolExecutor(4) as pool:
        checks = list(pool.map(verify, range(4)))
    emit(size=size, phase="cached_retrieval", passed=checks)
    return all(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--independent", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check record and tag isolation on four cached follow-ups",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Also overlap three decodes with 8K fresh input on a fourth stream",
    )
    parser.add_argument(
        "--short-turns",
        action="store_true",
        help="Measure text TTFT for short follow-ups on one shared document",
    )
    parser.add_argument(
        "sizes", type=int, nargs="+", help="Context lengths in Ki tokens"
    )
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.tokens < 64:
        parser.error("Use at least 2 Ki tokens and 64 outputs")
    failed = []
    for length in args.sizes:
        size = length * 1024
        history = prime(size, 0)
        decode(size, [history])
        histories = (
            [history] + [prime(size, i) for i in range(1, 4)]
            if args.independent
            else [history] * 4
        )
        decode(size, histories)
        if args.mixed:
            decode(size, histories, mixed=True)
        hits_ok = not args.verify or verify_hits(size, histories)
        if args.short_turns:
            short_turns(size, history)
        if not hits_ok or not all(h[2] for h in histories):
            failed.append(length)
    if failed:
        raise SystemExit(f"Retrieval failed at {failed} Ki tokens")
