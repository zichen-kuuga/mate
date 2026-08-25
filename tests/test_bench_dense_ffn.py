import csv
import math

import pytest
import torch

import bench_dense_ffn as bench


def test_all_case_inventory() -> None:
    cases = bench.make_all_cases()

    assert len(cases) == 80
    assert len(set(cases)) == 80
    assert cases[0] == bench.FFNCase(2, 56, 1232, 2464)
    assert cases[-1] == bench.FFNCase(1024, 28, 1536, 3072)


def test_reference_case_gemm_specs() -> None:
    case = bench.FFNCase(234, 56, 1232, 2464)
    gemm1, gemm2 = bench.get_gemm_specs(case)

    assert gemm1.a_shape == (56, 234, 1232)
    assert gemm1.b_shape == (56, 1232, 4928)
    assert gemm1.c_shape == (56, 234, 4928)
    assert gemm2.a_shape == (56, 234, 2464)
    assert gemm2.b_shape == (56, 2464, 1232)
    assert gemm2.c_shape == (56, 234, 1232)


@pytest.mark.parametrize(
    "case",
    [
        bench.FFNCase(2, 56, 1232, 2464),
        bench.FFNCase(234, 28, 1272, 5088),
        bench.FFNCase(1024, 56, 1536, 3072),
    ],
)
def test_flop_and_bf16_byte_formulas(case: bench.FFNCase) -> None:
    gemm1, gemm2 = bench.get_gemm_specs(case)
    b = case.batch_size
    t = case.token_count
    d = case.input_dim
    h = case.hidden_dim

    assert gemm1.flops == 4 * b * t * d * h
    assert gemm2.flops == 2 * b * t * d * h
    assert gemm1.flops + gemm2.flops == bench.compute_flops(b, t, d, h)
    assert gemm1.logical_bytes == 2 * (t * b * d + t * d * (2 * h) + t * b * (2 * h))
    assert gemm2.logical_bytes == 2 * (t * b * h + t * h * d + t * b * d)
    assert bench.compute_logical_bytes(case) == (
        gemm1.logical_bytes + gemm2.logical_bytes
    )


def test_fp8_logical_byte_formulas() -> None:
    case = bench.FFNCase(234, 56, 1232, 2464)
    gemm1, _ = bench.get_gemm_specs(case)
    fp8_inputs_and_bf16_output = (
        math.prod(gemm1.a_shape)
        + math.prod(gemm1.b_shape)
        + 2 * math.prod(gemm1.c_shape)
    )

    assert bench.compute_fp8_logical_bytes(gemm1, "per_tensor") == (
        fp8_inputs_and_bf16_output + 2 * 4
    )
    assert bench.compute_fp8_logical_bytes(gemm1, "per_row_a") == (
        fp8_inputs_and_bf16_output + (case.token_count * case.batch_size + 1) * 4
    )


@pytest.mark.parametrize(
    ("quant_recipe", "expected_scale_shape"),
    [("per_tensor", ()), ("per_row_a", (2, 3, 1))],
)
def test_quantize_fp8_a_scale_layout(
    quant_recipe: str,
    expected_scale_shape: tuple[int, ...],
) -> None:
    a = torch.randn((2, 3, 8), dtype=torch.bfloat16)

    a_fp8, a_scale = bench.quantize_fp8_a(a, quant_recipe)

    assert a_fp8.dtype == torch.float8_e4m3fn
    assert a_scale.dtype == torch.float32
    assert tuple(a_scale.shape) == expected_scale_shape


def test_selected_fp8_recipes() -> None:
    assert bench.selected_fp8_recipes("all") == ("per_tensor", "per_row_a")
    assert bench.selected_fp8_recipes("per_row_a") == ("per_row_a",)
    with pytest.raises(ValueError, match="Unsupported FP8 quantization recipe"):
        bench.selected_fp8_recipes("ptpc")


@pytest.mark.parametrize(
    ("cache_mode", "expected_l2_flush"),
    [("cold", True), ("hot", False)],
)
def test_benchmark_callable_uses_mate_event_helper(
    monkeypatch: pytest.MonkeyPatch,
    cache_mode: str,
    expected_l2_flush: bool,
) -> None:
    output = torch.empty((2, 3), dtype=torch.bfloat16)
    calls: dict[str, object] = {}
    samples = [1.2, 1.0, 1.1, 1.3, 0.9, 1.05]

    def fake_benchmark(fn, **kwargs):
        calls.update(kwargs)
        assert fn() is output
        return samples

    monkeypatch.setattr(bench, "bench_gpu_time_with_musa_event", fake_benchmark)

    measured_output, timing = bench.benchmark_callable(
        lambda: output,
        output,
        warmup_iters=2,
        bench_iters=2,
        repeats=3,
        cache_mode=cache_mode,
        l2_flush_size_mb=256,
    )

    assert measured_output is output
    assert calls == {
        "dry_run_iters": 2,
        "repeat_iters": 6,
        "l2_flush": expected_l2_flush,
        "l2_flush_size_mb": 256,
        "l2_flush_device": "cpu",
    }
    assert timing.median_ms == pytest.approx(1.075)
    assert timing.min_ms == 0.9
    assert timing.max_ms == 1.3
    assert timing.sample_count == 6


def test_write_bf16_csv(tmp_path) -> None:
    case = bench.FFNCase(2, 56, 1232, 2464)
    gemm1, _ = bench.get_gemm_specs(case)
    result = bench.make_result(
        case,
        gemm1,
        bench.TimingStats(
            median_ms=1.0,
            min_ms=0.9,
            max_ms=1.1,
            sample_count=60,
        ),
        input_dtype="bf16",
        quant_recipe="none",
        cache_mode="cold",
        l2_flush_size_mb=512,
    )
    output = tmp_path / "result.csv"

    bench.write_csv(output, [result])

    with output.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1
    assert rows[0]["case_id"] == "B2_T56_D1232_H2464"
    assert rows[0]["stage"] == "gemm1"
    assert rows[0]["input_dtype"] == "bf16"
    assert rows[0]["output_dtype"] == "bf16"
    assert rows[0]["quant_recipe"] == "none"
    assert rows[0]["cache_mode"] == "cold"
    assert rows[0]["l2_flush_size_mb"] == "512"
    assert rows[0]["median_ms"] == "1.000000"
    assert rows[0]["sample_count"] == "60"
    assert rows[0]["speedup_vs_bf16"] == ""


def test_fp8_result_csv_fields() -> None:
    case = bench.FFNCase(2, 56, 1232, 2464)
    gemm1, _ = bench.get_gemm_specs(case)
    result = bench.make_result(
        case,
        gemm1,
        bench.TimingStats(
            median_ms=0.5,
            min_ms=0.4,
            max_ms=0.6,
            sample_count=60,
        ),
        input_dtype="fp8_e4m3fn",
        quant_recipe="per_row_a",
        cache_mode="cold",
        l2_flush_size_mb=512,
        logical_bytes=bench.compute_fp8_logical_bytes(gemm1, "per_row_a"),
        bf16_baseline_ms=1.0,
    )

    row = bench.result_to_row(result)

    assert row["input_dtype"] == "fp8_e4m3fn"
    assert row["output_dtype"] == "bf16"
    assert row["quant_recipe"] == "per_row_a"
    assert row["logical_gbps"] == f"{result.logical_bandwidth_gbps:.6f}"
    assert row["speedup_vs_bf16"] == "2.000000"


def test_parser_cold_defaults() -> None:
    args = bench.build_parser().parse_args([])

    assert args.dtype == "all"
    assert args.cache_mode == "cold"
    assert args.l2_flush_size_mb == 512
    assert args.warmup_iters == 5
    assert args.bench_iters == 20
    assert args.repeats == 3
    assert args.output_csv is None


def test_validate_args_rejects_zero_cold_flush() -> None:
    parser = bench.build_parser()
    args = parser.parse_args(["--cache-mode", "cold", "--l2-flush-size-mb", "0"])

    with pytest.raises(SystemExit):
        bench.validate_args(parser, args)
