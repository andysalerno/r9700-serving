"""Compare every Glimmer launch override with vLLM's original Triton launch."""

import torch
from vllm.model_executor.kernels.linear.mixed_precision import rdna_w8a16
from vllm.platforms.rocm import on_gfx1201


@torch.inference_mode()
def compare(m, n, k):
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scales = torch.rand(n, device="cuda", dtype=torch.bfloat16) * 0.002
    stock = rdna_w8a16.triton_w8a16_gemm(
        x, weights, scales, config=rdna_w8a16._get_config(m)
    )
    tuned = rdna_w8a16.triton_w8a16_gemm(x, weights, scales)
    torch.testing.assert_close(tuned, stock, rtol=0, atol=0)


if __name__ == "__main__":
    assert on_gfx1201(), "Run inside the fullbuild image on an R9700"
    torch.manual_seed(9700)
    for shape in rdna_w8a16._GLIMMER_TILES:
        compare(*shape)
    print(f"{len(rdna_w8a16._GLIMMER_TILES)} tuned shapes matched stock exactly")
