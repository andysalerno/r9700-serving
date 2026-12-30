"""Two-GPU checks run inside the serving image, without an API server."""

import math
import random
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from vllm import LLM, SamplingParams

MODEL = "thinkingmachines/Inkling-2-Mini"


def perplexity():
    path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    llm = LLM(
        MODEL,
        tensor_parallel_size=2,
        max_model_len=4096,
        max_num_seqs=8,
        limit_mm_per_prompt={"image": 0},
    )
    text = "\n\n".join(pq.read_table(path)["text"].to_pylist())
    ids = llm.get_tokenizer()(text, add_special_tokens=False)["input_ids"]
    windows = [ids[i : i + 1024] for i in range(0, 32 * 1024, 1024)]
    results = llm.generate(
        [{"prompt_token_ids": w} for w in windows],
        SamplingParams(max_tokens=1, prompt_logprobs=1, detokenize=False),
        use_tqdm=False,
    )
    scores = [
        row[token]
        for window, result in zip(windows, results, strict=True)
        for token, row in zip(window[1:], result.prompt_logprobs[1:], strict=True)
    ]
    assert len(scores) == 32 * 1023
    ppl = math.exp(-sum(s.logprob for s in scores) / len(scores))
    top1 = sum(s.rank == 1 for s in scores) / len(scores)
    print(f"Wikitext-2: PPL {ppl:.4f}, top-1 rate {top1:.4f}", flush=True)
    # The BF16 reference is 7.4366; historical TP2 results span 7.431-7.439.
    assert abs(ppl - 7.4366) < 0.025 and abs(top1 - 0.5554) < 0.005


def same_step():
    llm = LLM(
        MODEL,
        tensor_parallel_size=2,
        max_model_len=16384,
        max_num_batched_tokens=2048,
        max_num_seqs=4,
        enable_prefix_caching=True,
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 3,
            "draft_sample_method": "probabilistic",
        },
    )
    params = SamplingParams(temperature=0, max_tokens=32, logprobs=1)
    words = [
        "time",
        "year",
        "people",
        "way",
        "day",
        "man",
        "thing",
        "woman",
        "life",
        "child",
        "world",
        "school",
        "state",
        "family",
        "student",
        "group",
        "country",
        "problem",
        "hand",
        "part",
        "place",
        "case",
        "week",
        "company",
        "system",
        "program",
        "question",
        "work",
        "number",
        "night",
    ]
    for trial in range(12):
        rng = random.Random(f"s{trial}")
        prompt = f"[s{trial}] " + " ".join(rng.choice(words) for _ in range(400))
        prompt += "\nSummarize the list above in one sentence:"
        for repeat in range(4):
            llm.reset_prefix_cache()
            batch = llm.generate([prompt] * 4, params, use_tqdm=False)
            hits = [r.num_cached_tokens for r in batch]
            assert hits == [0, 384, 384, 384], (trial, repeat, hits)
            # Compare corresponding rows, not different batch positions. A
            # read racing the short-conv state write also changes logprobs.
            rows = []
            for result in batch:
                out = result.outputs[0]
                assert out.token_ids
                rows.append(
                    [
                        (token, scores[token].logprob)
                        for token, scores in zip(
                            out.token_ids, out.logprobs, strict=True
                        )
                    ]
                )
            if repeat == 0:
                expected = rows
            else:
                assert rows == expected, (trial, repeat)
    print("DSpark: 36/36 cached copies reproducible across four runs", flush=True)


if __name__ == "__main__":
    {"perplexity": perplexity, "same-step": same_step}[sys.argv[1]]()
