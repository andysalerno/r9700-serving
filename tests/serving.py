"""Exercise the OpenAI API of a local, otherwise idle, two-GPU server."""

import argparse
import base64
import json
import math
import random
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor


def request(path, body=None):
    req = urllib.request.Request(
        "http://127.0.0.1:8000" + path,
        json.dumps(body).encode() if body else None,
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as response:
            return response.read().decode()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()[:1000]) from exc


def chat(content, **options):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        **options,
    }
    response = request("/v1/chat/completions", body)
    if body.get("stream"):
        return [
            choice["delta"]
            for line in response.splitlines()
            if line.startswith("data: {")
            for choice in json.loads(line[6:])["choices"]
        ]
    return json.loads(response)


def image(side, rgb):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + bytes(rgb) * side) * side)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    png += chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def smoke():
    message = chat("What is 17 times 23? Respond with the number only.")["choices"][0][
        "message"
    ]
    assert message["reasoning"] and "391" in message["content"], message
    tool = {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    deltas = chat(
        "Use get_weather to look up the current weather in Paris. Call the tool now.",
        stream=True,
        tools=[{"type": "function", "function": tool}],
    )
    parts = [c["function"] for d in deltas for c in d.get("tool_calls") or []]
    assert "".join(p.get("name") or "" for p in parts) == tool["name"], deltas
    params = json.loads("".join(p.get("arguments") or "" for p in parts))
    assert "paris" in params["city"].lower(), params
    print("Reasoning and streamed tool call: OK")

    salt = str(time.time_ns())
    for color, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
        content = [
            {"type": "image_url", "image_url": {"url": image(4096, rgb)}},
            {"type": "text", "text": "Name the solid color. One word only."},
        ]
        # Identical text and position, different image: never reuse the other
        # image's prefix. A repeated image should then hit the cache.
        expected = 10609 if args.profile == "inkling" else 4096
        for repeat in (False, True):
            result = chat(content, cache_salt=salt)
            answer = result["choices"][0]["message"]["content"]
            tokens = result["usage"]["prompt_tokens"]
            cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert color in answer.lower() and tokens >= expected, (answer, tokens)
            assert (cached >= expected - 128) == repeat, (color, repeat, cached)
            print(f"4096px image: {answer.strip()} ({cached}/{tokens} cached)")


def counters():
    metrics = request("/metrics")

    def count(name):
        pattern = rf"^vllm:spec_decode_num_{name}_total(?:{{[^}}]*}})? ([0-9.e+]+)"
        return sum(float(x) for x in re.findall(pattern, metrics, re.MULTILINE))

    return count("drafts"), count("accepted_tokens")


def quality():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    text = "\n\n".join(pq.read_table(path)["text"].to_pylist())
    body = {"model": args.model, "prompt": text, "add_special_tokens": False}
    ids = json.loads(request("/tokenize", body))["tokens"]
    scores = []
    for start in range(0, 32 * 1024, 1024):
        window = ids[start : start + 1024]
        body.update(prompt=window, prompt_logprobs=1, max_tokens=1, temperature=0)
        result = json.loads(request("/v1/completions", body))["choices"][0]
        scores.extend(
            row[str(token)]["logprob"]
            for token, row in zip(
                window[1:], result["prompt_logprobs"][1:], strict=True
            )
        )
    assert len(scores) == 32 * 1023
    ppl = math.exp(-sum(scores) / len(scores))
    reference, tolerance = {
        "inkling": (7.4366, 0.025),
        "glimmer": (7.3235, 0.07),
    }[args.profile]
    print(f"Wikitext-2: PPL {ppl:.4f}, BF16 reference {reference:.4f}")
    assert abs(ppl - reference) < tolerance


def decode():
    def generate(i, n):
        return chat(
            f"[{i}] Write a detailed essay on the history of bridges.",
            max_tokens=n,
            ignore_eos=True,
        )["usage"]["completion_tokens"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        limits = {
            "inkling": [(1, 25, 60), (2, 35, 90), (4, 44, 140)],
            "glimmer": [(1, 65, 34), (2, 75, 60), (4, 90, 100)],
        }
        for concurrency, limit, minimum_rate in limits[args.profile]:
            list(pool.map(generate, range(concurrency), [64] * concurrency))
            before, accepted = counters()
            start = time.monotonic()
            tokens = sum(pool.map(generate, range(concurrency), [768] * concurrency))
            elapsed = time.monotonic() - start
            after, total = counters()
            drafts = after - before
            assert drafts > 0 and total > accepted, "Speculation not active"
            ms = 1000 * elapsed * concurrency / drafts
            print(
                f"c={concurrency}: {tokens / elapsed:.1f} tok/s aggregate, "
                f"{ms:.1f} ms per draft round per request, "
                f"{(total - accepted) / drafts:.2f} accepted/draft"
            )
            assert ms < limit and tokens / elapsed >= minimum_rate, (
                f"Slow {args.profile} decode at concurrency {concurrency}"
            )


def retrieval(size):
    rng = random.Random(42)
    words = [
        "time",
        "year",
        "people",
        "way",
        "day",
        "life",
        "world",
        "school",
        "family",
        "work",
        "night",
        "water",
    ]
    chunks = []
    codes = {}
    for i in range(10):
        if i in (1, 5, 9):
            codes[i] = str(rng.randrange(10000000, 99999999))
            chunks.append(f"\nRecord {i} has verification code {codes[i]}.\n")
        chunks.append(" ".join(rng.choices(words, k=size // 10)))
    chunks.append("\nList the verification codes for records 1, 5 and 9 in order.")
    start = time.monotonic()
    result = chat("\n".join(chunks), max_tokens=1024, cache_salt=str(time.time_ns()))
    answer = result["choices"][0]["message"]["content"]
    tokens = result["usage"]["prompt_tokens"]
    print(f"{tokens} prompt tokens in {time.monotonic() - start:.1f}s including decode")
    assert tokens >= size * 0.95 and re.search(
        ".*?".join(codes.values()), answer, re.DOTALL
    ), (
        codes,
        answer,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    profiles = {"inkling": "inkling-2-mini", "glimmer": "muse-glimmer-1.5"}
    parser.add_argument("profile", choices=profiles)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retrieval", type=int, help="Approximate prompt tokens")
    mode.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    args.model = profiles[args.profile]
    model = json.loads(request("/v1/models"))["data"][0]
    assert model["id"] == args.model, model
    if args.quality:
        quality()
    elif args.retrieval is not None:
        if not 1000 <= args.retrieval < model["max_model_len"]:
            parser.error("Choose at least 1000 tokens and leave room for output")
        retrieval(args.retrieval)
    else:
        minimum = 786432 if args.profile == "inkling" else 1048576
        assert model["max_model_len"] >= minimum, model
        smoke()
        decode()
