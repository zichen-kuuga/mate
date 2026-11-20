#!/usr/bin/env python3
"""MATE k_group (ragged-K) BF16 GEMM + fused-add FP32 benchmark vs per-group GEMM loop.

Reference scripts in mate repo (master):
  * benchmarks/routines/gemm.py  -> routine `ragged_k_moe_gemm_16bit`
    (default --input_dtype bfloat16 --out_dtype float32)
  * tests/test_gemm.py::test_k_grouped_contig_gemm_16bit

Semantics of the k_group op (per expert/group g):
    out[g] (fp32) += A_g^T @ B_g          A_g: (k_g, m) bf16, B_g: (k_g, n) bf16
i.e. one fused kernel does all G groups AND the fused add into a float32 accumulator.

Baselines compared (a Python for-loop calling GEMM once per group):
  loop_gemm_add : torch.matmul(a_g.T, b_g, out=tmp_fp32); out[g].add_(tmp)   (gemm + add)
  loop_gemm_only: torch.matmul(a_g.T, b_g, out=out[g])                       (gemm, fp32 store)

Usage:
  python3 bench_kgroup_bf16_fusedadd_fp32.py                # default config sweep
  python3 bench_kgroup_bf16_fusedadd_fp32.py --m 4096 --n 4096 --groups 4 --k 2048
  python3 bench_kgroup_bf16_fusedadd_fp32.py --shape-json 1188B_FC1_wgrad_shapelist.json
  python3 bench_kgroup_bf16_fusedadd_fp32.py --csv /tmp/kgroup.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import traceback

import torch
import torch_musa  # noqa: F401
import mate
import mate.gemm as mate_gemm
from mate.jit.mubin.gemm.dispatch import get_k_contig_bf16_fp32_block
from mate.jit.mubin.gemm.gemm_api import _get_gemm_mubin_runtime
from mate.jit.mubin.gemm.types import TensorMajor, TensorQuantMode
from mate.mate_runtime import get_physical_num_mps
from mate.testing.utils import bench_gpu_time

DEFAULT_CONFIGS = [
    # name,            ks list,                    m,    n
    ("G4_k2048_4096x4096", [2048] * 4, 4096, 4096),
    ("G8_k2048_4096x4096", [2048] * 8, 4096, 4096),
    ("G4_k2048_7168x7168", [2048] * 4, 7168, 7168),
    ("G8_k1024_7168x2048", [1024] * 8, 7168, 2048),
    ("G16_k1024_4096x4096", [1024] * 16, 4096, 4096),
    ("G32_k512_4096x4096", [512] * 32, 4096, 4096),
    ("G4_ragged_4096x4096", [1024, 2048, 512, 1536], 4096, 4096),
]


def fmt(x: float) -> str:
    return f"{x:.3f}"


def bench_ms(fn, graph: bool = False) -> float:
    times = bench_gpu_time(
        fn,
        l2_flush=True,
        l2_flush_device="musa",
        sleep_after_run=not graph,
        use_musa_graph=graph,
    )
    return float(statistics.median(times))


def load_shape_configs(path):
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    common = document["common"]
    if (
        common.get("input_dtype") != "bfloat16"
        or common.get("output_dtype") != "float32"
    ):
        raise ValueError("shape JSON must describe BF16 inputs and an FP32 output")
    return [
        (case["name"], case["K_list"], common["M"], common["N"])
        for case in document["cases"]
    ]


def get_selected_kernel(a, b, out):
    dispatcher = _get_gemm_mubin_runtime()
    kernel_block_override = None
    if a.dtype == b.dtype == torch.bfloat16 and out.dtype == torch.float32:
        kernel_block_override = get_k_contig_bf16_fp32_block(
            a.shape[1],
            b.shape[1],
            out.shape[0],
            get_physical_num_mps(a.device),
        )
    asm_id = dispatcher.get_k_contig_asm_id(
        type_a=a.dtype,
        type_b=b.dtype,
        type_d=out.dtype,
        quant_tile=128,
        quant_mode_a=TensorQuantMode.NO_QUANT,
        quant_mode_b=TensorQuantMode.NO_QUANT,
        major_scale_a=TensorMajor.MN,
        kernel_block_override=kernel_block_override,
    )
    entry = dispatcher.resolve_kernel_entry(asm_id)
    return asm_id.kernel_block, entry


def run_case(name, ks, m, n, device, csv_writer, verify=False, graph=False):
    groups = len(ks)
    total_k = sum(ks)
    flops = 2.0 * total_k * m * n

    torch.manual_seed(0)
    a = torch.randn(total_k, m, device=device, dtype=torch.bfloat16)
    b = torch.randn(total_k, n, device=device, dtype=torch.bfloat16)
    out = torch.randn(groups, m, n, device=device, dtype=torch.float32)
    group_k_idx = torch.tensor(ks, device=device, dtype=torch.int32)
    tmp = torch.empty(m, n, device=device, dtype=torch.float32)
    block, kernel = get_selected_kernel(a, b, out)
    tile = f"{block.tile_m}x{block.tile_n}x{block.tile_k}"
    print(
        f"{name:22s} selected tile={tile} threads={block.num_thread} "
        f"kernel={kernel.kernel_name} dispatch_hash={kernel.dispatch_hash}"
    )

    segs = []
    cursor = 0
    for g, k in enumerate(ks):
        segs.append((g, cursor, k))
        cursor += k

    def fused():
        mate_gemm.ragged_k_moe_gemm_16bit(
            a,
            b,
            group_k_idx,
            out,
            gemm_mode="per_expert",
            major_a_mode="M",
            major_b_mode="N",
        )

    def loop_gemm_add():
        for g, s, k in segs:
            torch.matmul(a[s : s + k].T, b[s : s + k], out=tmp)
            out[g].add_(tmp)

    def loop_gemm_only():
        for g, s, k in segs:
            torch.matmul(a[s : s + k].T, b[s : s + k], out=out[g])

    # ---- correctness (small configs only) ----------------------------------
    status = "n/a"
    max_rel = float("nan")
    if verify:
        out_ref = out.clone()
        cursor = 0
        for g, k in enumerate(ks):
            out_ref[g] += (
                a[cursor : cursor + k].float().T @ b[cursor : cursor + k].float()
            )
            cursor += k
        fused()
        torch.musa.synchronize()
        d = (out - out_ref).abs()
        max_abs = d.max().item()
        max_rel = max_abs / out_ref.abs().max().item()
        try:
            torch.testing.assert_close(out, out_ref, rtol=5e-2, atol=5e-2)
            status = "PASS"
        except AssertionError:
            status = "FAIL"
        torch.musa.synchronize()

    # ---- timing ------------------------------------------------------------
    fused()
    loop_gemm_add()
    loop_gemm_only()
    torch.musa.synchronize()

    t_fused = bench_ms(fused)
    t_loop_add = bench_ms(loop_gemm_add)
    t_loop_only = bench_ms(loop_gemm_only)
    g_fused = g_loop_add = g_loop_only = float("nan")
    if graph:
        g_fused = bench_ms(fused, graph=True)
        g_loop_add = bench_ms(loop_gemm_add, graph=True)
        g_loop_only = bench_ms(loop_gemm_only, graph=True)

    tflops = lambda ms: flops / (ms * 1e-3) / 1e12  # noqa: E731
    row = dict(
        case=name,
        groups=groups,
        ks=json.dumps(ks),
        total_k=total_k,
        m=m,
        n=n,
        tile=tile,
        num_threads=block.num_thread,
        kernel_name=kernel.kernel_name,
        dispatch_hash=kernel.dispatch_hash,
        flops_gflop=flops / 1e9,
        fused_ms=t_fused,
        fused_tflops=tflops(t_fused),
        loop_gemm_add_ms=t_loop_add,
        loop_gemm_add_tflops=tflops(t_loop_add),
        loop_gemm_only_ms=t_loop_only,
        loop_gemm_only_tflops=tflops(t_loop_only),
        speedup_vs_loop_add=t_loop_add / t_fused,
        speedup_vs_loop_only=t_loop_only / t_fused,
        add_overhead_ms=t_loop_add - t_loop_only,
        graph_fused_ms=g_fused,
        graph_fused_tflops=tflops(g_fused),
        graph_loop_gemm_add_ms=g_loop_add,
        graph_loop_gemm_add_tflops=tflops(g_loop_add),
        graph_loop_gemm_only_ms=g_loop_only,
        graph_speedup_vs_loop_add=g_loop_add / g_fused,
        graph_speedup_vs_loop_only=g_loop_only / g_fused,
        verify=status,
        verify_max_rel=max_rel,
    )
    print(
        f"{name:22s} G={groups:2d} sum_k={total_k:6d} m={m:5d} n={n:5d} | "
        f"k_group(fused add fp32) {fmt(t_fused):>9s} ms {fmt(tflops(t_fused)):>8s} TF | "
        f"loop gemm+add {fmt(t_loop_add):>9s} ms {fmt(tflops(t_loop_add)):>8s} TF | "
        f"loop gemm only {fmt(t_loop_only):>9s} ms {fmt(tflops(t_loop_only)):>8s} TF | "
        f"speedup {row['speedup_vs_loop_add']:.2f}x / {row['speedup_vs_loop_only']:.2f}x | {status}"
    )
    if graph:
        print(
            f"{'':22s} graph replay: k_group {fmt(g_fused):>9s} ms | loop gemm+add {fmt(g_loop_add):>9s} ms "
            f"| loop gemm only {fmt(g_loop_only):>9s} ms | speedup {row['graph_speedup_vs_loop_add']:.2f}x / "
            f"{row['graph_speedup_vs_loop_only']:.2f}x"
        )
    sys.stdout.flush()
    if csv_writer is not None:
        csv_writer.writerow(row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--groups", type=int, default=None)
    ap.add_argument("--k", type=int, default=None, help="K per group (fixed groups)")
    ap.add_argument(
        "--ks", type=str, default=None, help="comma separated per-group K list"
    )
    ap.add_argument(
        "--shape-json",
        type=str,
        default=None,
        help="load M/N and named K_list cases from a shape-list JSON",
    )
    ap.add_argument(
        "--verify", action="store_true", help="verify fused result vs fp32 reference"
    )
    ap.add_argument(
        "--graph",
        action="store_true",
        help="also time with MUSA graph replay (no launch overhead)",
    )
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--device", type=str, default="musa")
    args = ap.parse_args()

    print("=" * 120)
    print(f"torch={torch.__version__} mate={getattr(mate, '__version__', 'n/a')}")
    print(
        f"device_count={torch.musa.device_count()} visible={torch.musa.device_count()}"
    )
    props = torch.musa.get_device_properties(0)
    print(
        f"gpu0={props.name} total_mem={props.total_memory / 2**30:.1f}GiB SMs={props.multi_processor_count}"
    )
    print(f"cudnn/mudnn env MUSA_HOME={__import__('os').environ.get('MUSA_HOME')}")
    print("=" * 120)
    sys.stdout.flush()

    if args.shape_json:
        if any(
            value is not None
            for value in (args.m, args.n, args.groups, args.k, args.ks)
        ):
            ap.error("--shape-json cannot be combined with --m/--n/--groups/--k/--ks")
        try:
            configs = load_shape_configs(args.shape_json)
        except (KeyError, ValueError) as exc:
            ap.error(f"invalid shape JSON: {exc}")
    elif args.m is not None or args.n is not None:
        if args.m is None or args.n is None:
            ap.error("--m and --n must be specified together")
        if args.ks:
            ks = [int(x) for x in args.ks.split(",")]
        else:
            groups = args.groups or 4
            ks = [args.k or 2048] * groups
        configs = [("custom", ks, args.m, args.n)]
    else:
        configs = DEFAULT_CONFIGS

    csv_f = open(args.csv, "w", newline="") if args.csv else None
    writer = None
    if csv_f:
        writer = csv.DictWriter(
            csv_f,
            fieldnames=list(
                dict(
                    case="",
                    groups=0,
                    ks="",
                    total_k=0,
                    m=0,
                    n=0,
                    tile="",
                    num_threads=0,
                    kernel_name="",
                    dispatch_hash="",
                    flops_gflop=0.0,
                    fused_ms=0.0,
                    fused_tflops=0.0,
                    loop_gemm_add_ms=0.0,
                    loop_gemm_add_tflops=0.0,
                    loop_gemm_only_ms=0.0,
                    loop_gemm_only_tflops=0.0,
                    speedup_vs_loop_add=0.0,
                    speedup_vs_loop_only=0.0,
                    add_overhead_ms=0.0,
                    graph_fused_ms=0.0,
                    graph_fused_tflops=0.0,
                    graph_loop_gemm_add_ms=0.0,
                    graph_loop_gemm_add_tflops=0.0,
                    graph_loop_gemm_only_ms=0.0,
                    graph_speedup_vs_loop_add=0.0,
                    graph_speedup_vs_loop_only=0.0,
                    verify="",
                    verify_max_rel=0.0,
                ).keys()
            ),
        )
        writer.writeheader()

    rows = []
    failures = 0
    for name, ks, m, n in configs:
        try:
            # verify only on the smallest config to keep the sweep fast
            rows.append(
                run_case(
                    name,
                    ks,
                    m,
                    n,
                    args.device,
                    writer,
                    verify=args.verify and 2 * sum(ks) * m * n <= 2**34,
                    graph=args.graph,
                )
            )
        except Exception:
            failures += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
            sys.stdout.flush()
    if csv_f:
        csv_f.close()

    print("=" * 120)
    ok = len(rows)
    print(f"done: {ok} cases ok, {failures} failed")
    if rows:
        geo = statistics.geometric_mean([r["speedup_vs_loop_add"] for r in rows])
        geo2 = statistics.geometric_mean([r["speedup_vs_loop_only"] for r in rows])
        print(
            f"geomean speedup vs loop(gemm+add) = {geo:.2f}x ; vs loop(gemm only) = {geo2:.2f}x"
        )
        if args.graph:
            gg = statistics.geometric_mean(
                [r["graph_speedup_vs_loop_add"] for r in rows]
            )
            gg2 = statistics.geometric_mean(
                [r["graph_speedup_vs_loop_only"] for r in rows]
            )
            print(
                f"graph replay geomean speedup vs loop(gemm+add) = {gg:.2f}x ; vs loop(gemm only) = {gg2:.2f}x"
            )
        print(
            f"mean k_group TFLOPS = {statistics.fmean(r['fused_tflops'] for r in rows):.1f} ; "
            f"mean loop(gemm+add) TFLOPS = {statistics.fmean(r['loop_gemm_add_tflops'] for r in rows):.1f}"
        )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
