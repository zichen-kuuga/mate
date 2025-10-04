import argparse
import enum

import torch

import torch_musa  # noqa: F401
import mate
import mate._C  # noqa: F401

from mate_util import (
    align,
    ceil_div,
    per_token_cast_to_fp8,
    per_block_cast_to_fp8,
    get_mk_alignment_for_contiguous_layout,
)


class GroupGEMMMode(enum.Enum):
    contiguous = 0
    masked = 1

    def __str__(self):
        return self.name

    @staticmethod
    def enum_key(s):
        try:
            return GroupGEMMMode[s]
        except KeyError:
            raise ValueError()


def parse_group_m_values(args):
    m_values = [int(m) for m in args.group_m.split(":")]

    assert len(m_values) > 0, "group_m must be valid!"

    total_m = sum(m_values)

    return m_values, total_m


def run_benchmark_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    m_indices: torch.Tensor,
    warmup_iter=10,
    bench_iter=10,
):
    bench_stream = torch.musa.Stream()

    with torch.musa.stream(bench_stream):
        for _ in range(warmup_iter):
            mate.gemm.group_deepgemm_fp8_nt_groupwise(a, b, scale_a, scale_b, m_indices)

    torch.musa.synchronize()

    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)

    record_data = []
    for _ in range(bench_iter):
        with torch.musa.stream(bench_stream):
            start.record()
            mate.gemm.group_deepgemm_fp8_nt_groupwise(a, b, scale_a, scale_b, m_indices)
            end.record()

        bench_stream.synchronize()
        record_data.append(start.elapsed_time(end))

    m = a.size(0)
    n = b.size(1)
    k = b.size(2)
    tflop = 2 * m * n * k / 1000 / 1000 / 1000 / 1000

    avg_ms = sum(record_data) / len(record_data)

    tflops = tflop / avg_ms * 1000

    print(f"avg_device_time_ms: {avg_ms}")
    print(f"total tflop: {tflop}")
    print(f"tflops: {tflops}")

    pass


def benchmark_contiguous(args):
    print("Running benchmark for contiguous Group GEMM!")

    # prepare and check data
    actual_ms, total_m = parse_group_m_values(args)

    aligned_ms = [
        align(am, get_mk_alignment_for_contiguous_layout()) for am in actual_ms
    ]

    m = sum(aligned_ms)
    n = args.n
    k = args.k
    nr_group = len(aligned_ms)

    a = torch.rand((m, k), device="musa", dtype=torch.bfloat16)
    b = torch.rand((nr_group, n, k), device="musa", dtype=torch.bfloat16)
    m_indices = torch.empty(m, device="musa", dtype=torch.int32)

    start = 0
    for i, (actual_m, aligned_m) in enumerate(zip(actual_ms, aligned_ms)):
        actual_end = start + actual_m
        aligned_end = start + aligned_m
        m_indices[start:actual_end] = i
        m_indices[actual_end:aligned_end] = -1
        start = aligned_end

    a_fp8, scale_a = per_token_cast_to_fp8(a, use_ue8m0=False)
    b_fp8, scale_b = (
        torch.empty_like(b, dtype=torch.float8_e4m3fn),
        torch.empty(
            (nr_group, ceil_div(n, 128), ceil_div(k, 128)),
            device="musa",
            dtype=torch.float,
        ),
    )
    for i in range(nr_group):
        b_fp8[i], scale_b[i] = per_block_cast_to_fp8(b[i], use_ue8m0=False)

    print(
        f"Data Preprared!\n m={m}, n={n}, k={k}, nr_group={nr_group}, warmup_iter={args.warmup_iter}, benchmark_iter={args.benchmark_iter}"
    )

    run_benchmark_contiguous(
        a_fp8, b_fp8, scale_a, scale_b, m_indices, args.warmup_iter, args.benchmark_iter
    )

    pass


def run_benchmark_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    masked_m: torch.Tensor,
    max_m: int,
    warmup_iter=10,
    bench_iter=10,
):
    bench_stream = torch.musa.Stream()

    with torch.musa.stream(bench_stream):
        for _ in range(warmup_iter):
            mate.gemm.batch_deepgemm_fp8_nt_groupwise(
                a, b, scale_a, scale_b, masked_m, max_m
            )

    torch.musa.synchronize()

    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)

    record_data = []
    for _ in range(bench_iter):
        with torch.musa.stream(bench_stream):
            start.record()
            mate.gemm.batch_deepgemm_fp8_nt_groupwise(
                a, b, scale_a, scale_b, masked_m, max_m
            )
            end.record()

        bench_stream.synchronize()
        record_data.append(start.elapsed_time(end))

    valid_m = masked_m.sum().item()
    n = b.size(1)
    k = b.size(2)
    tflop = 2 * valid_m * n * k / 1000 / 1000 / 1000 / 1000

    avg_ms = sum(record_data) / len(record_data)

    tflops = tflop / avg_ms * 1000

    print(f"avg_device_time_ms: {avg_ms}")
    print(f"total tflop: {tflop}")
    print(f"tflops: {tflops}")

    pass


def benchmark_masked(args):
    print("Running benchmark for masked Group GEMM!")

    # TODO add args max_m
    # prepare and check data
    ms, total_m = parse_group_m_values(args)

    max_m = max(ms)
    n = args.n
    k = args.k
    nr_group = len(ms)

    a = torch.rand((nr_group, max_m, k), device="musa", dtype=torch.bfloat16)
    b = torch.rand((nr_group, n, k), device="musa", dtype=torch.bfloat16)

    masked_m = torch.empty(nr_group, device="musa", dtype=torch.int32)
    for i in range(nr_group):
        masked_m[i] = ms[i]

    a_fp8, scale_a = (
        torch.empty_like(a, dtype=torch.float8_e4m3fn),
        torch.empty(
            (nr_group, max_m, ceil_div(k, 128)), device="musa", dtype=torch.float
        ),
    )
    b_fp8, scale_b = (
        torch.empty_like(b, dtype=torch.float8_e4m3fn),
        torch.empty(
            (nr_group, ceil_div(n, 128), ceil_div(k, 128)),
            device="musa",
            dtype=torch.float,
        ),
    )
    for i in range(nr_group):
        a_fp8[i], scale_a[i] = per_token_cast_to_fp8(a[i], use_ue8m0=False)
        b_fp8[i], scale_b[i] = per_block_cast_to_fp8(b[i], use_ue8m0=False)

    print(
        f"Data Preprared!\n max_m={max_m} n={n}, k={k}, nr_group={nr_group}, warmup_iter={args.warmup_iter}, benchmark_iter={args.benchmark_iter}"
    )

    run_benchmark_masked(
        a_fp8,
        b_fp8,
        scale_a,
        scale_b,
        masked_m,
        max_m,
        args.warmup_iter,
        args.benchmark_iter,
    )

    pass


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark script for MATE Group GEMM operations with FP8 scaling"
    )

    parser.add_argument(
        "--group-m",
        type=str,
        default="2048:2048:2048:2048",
        help='Colon-separated list of M values for each group (e.g., "1024:1024:1024")',
    )
    # parser.add_argument('--m', type=int, default=2048, help="")
    parser.add_argument("--n", type=int, default=8192, help="N dimension of the GEMM")
    parser.add_argument("--k", type=int, default=16384, help="K dimension of the GEMM")
    # parser.add_argument('--nr-group', type=int, default=4, help="")

    parser.add_argument(
        "--warmup-iter",
        type=int,
        default=10,
        help="Number of warmup iterations before benchmarking",
    )
    parser.add_argument(
        "--benchmark-iter",
        type=int,
        default=10,
        help="Number of iterations for benchmarking",
    )

    parser.add_argument(
        "--mode",
        type=GroupGEMMMode.enum_key,
        choices=list(GroupGEMMMode),
        default=GroupGEMMMode.contiguous,
        help="Select the mode of group GEMM",
    )

    parser.add_argument(
        "--benchmark-all",
        action="store_true",
        help="Run all benchmarks, ignoring --mode",
    )

    args = parser.parse_args()

    if args.benchmark_all:
        print("Running all benchmarks...")
        benchmark_contiguous(args)
        benchmark_masked(args)
    else:
        if args.mode == GroupGEMMMode.contiguous:
            benchmark_contiguous(args)
        elif args.mode == GroupGEMMMode.masked:
            benchmark_masked(args)


if __name__ == "__main__":
    main()
