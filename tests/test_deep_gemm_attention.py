import torch
import mate
import pytest
import random
from mate.testing.utils import bench_kineto


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def count_bytes(*tensors):
    total = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            total += count_bytes(*t)
        elif t is not None:
            total += t.numel() * t.element_size()
    return total


def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)), device=x.device, dtype=torch.uint8
    )
    x_fp8[:, : block_size * head_dim] = x_scaled.view(
        num_blocks, block_size * head_dim
    ).view(dtype=torch.uint8)
    x_fp8[:, block_size * head_dim :] = sf.view(num_blocks, block_size).view(
        dtype=torch.uint8
    )
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4), x_scaled, sf


def ref_fp8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
):
    batch_size, next_n, heads, dim = q.size()
    num_block, block_size, _, dim = kv_cache.size()
    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    context_lens = context_lens.tolist()
    for i in range(batch_size):
        context_len = context_lens[i]
        q_offsets = torch.arange(context_len - next_n, context_len, device=q.device)
        weight_slice = (
            weights[i * next_n : (i + 1) * next_n, :].transpose(0, 1).contiguous()
        )
        for block_rk in range(ceil_div(context_len, block_size)):
            block_idx = block_tables[i][block_rk]
            qx, kx = q[i], kv_cache[block_idx]
            k_offsets = torch.arange(
                block_rk * block_size, (block_rk + 1) * block_size, device=q.device
            )
            mask = (k_offsets[None, :] < context_len) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            s = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            logits[
                i * next_n : (i + 1) * next_n,
                block_rk * block_size : (block_rk + 1) * block_size,
            ] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float("-inf"))
    return logits


@pytest.mark.parametrize("batch_size, next_n", [(64, 1), (64, 2), (128, 1)])
@pytest.mark.parametrize("avg_kv", [8192, 32768])
def test_paged_mqa_logits(batch_size, next_n, avg_kv):
    torch.manual_seed(0)
    random.seed(0)
    print("Testing FP8 Paged MQA Logits:")
    max_model_len = 111 * 1000
    for heads, index_dim in [(64, 128)]:
        num_blocks, blocksize = max_model_len * 3, 64

        q = torch.randn(
            (batch_size, next_n, heads, index_dim),
            device="musa",
            dtype=torch.bfloat16,
        )
        kv_cache = torch.randn(
            (num_blocks, blocksize, 1, index_dim),
            device="musa",
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, heads), device="musa", dtype=torch.float32
        )

        context_lens = (
            torch.randint(int(0.7 * avg_kv), int(1.3 * avg_kv), (batch_size,))
            .musa()
            .to(torch.int32)
        )
        context_lens = torch.ones(batch_size).musa().to(torch.int32) * avg_kv
        max_block_len = (
            (context_lens.max().item() + blocksize - 1) // blocksize * blocksize
        )
        block_tables = torch.zeros(
            (batch_size, max_block_len), device="musa", dtype=torch.int32
        )

        counter = 0
        block_idx_pool = list(range(num_blocks))
        random.shuffle(block_idx_pool)
        for i in range(batch_size):
            ctx_len = context_lens[i].item()
            for j in range(ceil_div(ctx_len, blocksize)):
                block_tables[i][j] = block_idx_pool[counter]
                counter += 1

        ref_logits = ref_fp8_paged_mqa_logits(
            q, kv_cache, weights, context_lens, block_tables, max_model_len
        )

        q_fp8 = q.to(torch.float8_e4m3fn)
        kv_cache_fp8, x_scaled, sf = kv_cache_cast_to_fp8(kv_cache)
        schedule_metadata = mate.deep_gemm.get_paged_mqa_logits_metadata(
            context_lens, blocksize
        )
        logits = mate.deep_gemm.fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            True,
        )

        positions = (
            torch.arange(max_model_len, device="musa")
            .unsqueeze(0)
            .expand(batch_size * next_n, -1)
        )
        row_indices = torch.arange(batch_size * next_n, device="musa") // next_n
        next_n_offset = torch.arange(batch_size * next_n, device="musa") % next_n
        ref_neginf_mask = ~(
            positions
            <= (context_lens[row_indices] - next_n + next_n_offset).unsqueeze(1)
        )

        neginf_mask = logits == float("-inf")
        assert torch.equal(neginf_mask, ref_neginf_mask)

        logits = logits.masked_fill(ref_neginf_mask, 0)
        ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
        diff = calc_diff(logits, ref_logits)
        assert diff < 1e-3, f"{diff=}"

        sum_lens = sum(context_lens.to(torch.int64))
        tflops = 2 * sum_lens * next_n * heads * index_dim / 1e12
        input_bytes = (
            count_bytes(q_fp8, weights, context_lens)
            + sum_lens * (index_dim + 4)
            + (sum_lens / blocksize) * 4
        )
        output_bytes = sum_lens * next_n * 4
        t, clean_t = bench_kineto(
            lambda: mate.deep_gemm.fp8_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                context_lens,
                block_tables,
                schedule_metadata,
                max_model_len,
                True,
            ),
            ("PagedMqaLogits", "clean_logits"),
        )
        clean_bytes = (
            batch_size * next_n * max_model_len - neginf_mask.sum().item()
        ) * 4 + count_bytes(context_lens)

        print(
            f" > BSZ={batch_size:3}, NextN={next_n:1}, H={heads:2}, D={index_dim:2}, L={avg_kv:6}: "
            f"{tflops / t:4.0f} TFLOPS, {t * 1e6:3.0f} us, "
            f"{(input_bytes + output_bytes) / t / 1e9:4.0f} GB/s | "
            f"clean: {clean_t * 1e6:3.0f} us, {clean_bytes / clean_t / 1e9:4.0f} GB/s"
        )


if __name__ == "__main__":
    test_paged_mqa_logits()
