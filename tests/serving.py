"""Exercise the OpenAI API of a local, otherwise idle, two-GPU server."""

import argparse
import base64
import json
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

    for color, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
        result = chat(
            [
                {"type": "image_url", "image_url": {"url": image(4096, rgb)}},
                {"type": "text", "text": "Name the solid color. One word only."},
            ]
        )
        answer = result["choices"][0]["message"]["content"]
        tokens = result["usage"]["prompt_tokens"]
        assert color in answer.lower() and tokens >= 10609, (answer, tokens)
        print(f"4096px image: {answer.strip()} ({tokens} prompt tokens)")


def counters():
    metrics = request("/metrics")

    def count(name):
        pattern = rf"^vllm:spec_decode_num_{name}_total(?:{{[^}}]*}})? ([0-9.e+]+)"
        return sum(float(x) for x in re.findall(pattern, metrics, re.MULTILINE))

    return count("drafts"), count("accepted_tokens")


def decode():
    def generate(i, n):
        return chat(
            f"[{i}] Write a detailed essay on the history of bridges.",
            max_tokens=n,
            ignore_eos=True,
        )["usage"]["completion_tokens"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for concurrency, limit in [(1, 25), (2, 35), (4, 44)]:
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
            assert ms < limit, f"Slow Inkling decode at concurrency {concurrency}"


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
    result = chat("\n".join(chunks), max_tokens=1024)
    answer = result["choices"][0]["message"]["content"]
    tokens = result["usage"]["prompt_tokens"]
    print(f"{tokens} prompt tokens in {time.monotonic() - start:.1f}s including decode")
    assert tokens >= size * 0.95 and all(code in answer for code in codes.values()), (
        codes,
        answer,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--retrieval", type=int, help="Approximate prompt tokens")
    args = parser.parse_args()
    model = json.loads(request("/v1/models"))["data"][0]
    assert model["id"] == args.model, model
    if args.retrieval:
        retrieval(args.retrieval)
    else:
        assert model["max_model_len"] >= 786432, model
        smoke()
        decode()
