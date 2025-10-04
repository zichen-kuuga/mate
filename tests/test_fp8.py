import copy
import random
import time
import torch

import torch_musa  # noqa: F401
import mate
import mate.gemm
import mate._C  # noqa: F401

from mate_util import bench, bench_kineto, calc_diff, count_bytes  # noqa: F401


from generators import (
    KernelType,
    get_ue8m0_usage,
    enumerate_normal,
    enumerate_m_grouped_contiguous,
    enumerate_m_grouped_masked,
    enumerate_k_grouped_contiguous,
    generate_normal,
    generate_m_grouped_contiguous,
    generate_m_grouped_masked,
    generate_k_grouped_contiguous,
)


def test_gemm() -> None:
    print("Testing GEMM:")
    for (
        kernel_type,
        m,
        n,
        k,
        major_a,
        major_b,
        accumulate,
        out_dtype,
    ) in enumerate_normal():
        major_opt = "N" if major_a.is_k_major() else "T"
        major_opt += "T" if major_b.is_k_major() else "N"
        out_opt = "FP32" if out_dtype == torch.float else "BF16"
        acc_opt = f"acc={int(accumulate)}"
        kernel_opt = "1D1D" if kernel_type.is_1d1d() else "1D2D"
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        # disable_ue8m0_cast = not use_ue8m0

        for test_alias in (False, True):
            a, b, c, d, ref_d = generate_normal(
                m, n, k, major_a, major_b, accumulate, out_dtype, use_ue8m0=use_ue8m0
            )
            # func_name = f'fp8_gemm_{major_opt.lower() if test_alias else "nt"}'
            if test_alias:
                a = a if major_a.is_k_major() else (a[0].T, a[1].T)
                b = b if major_b.is_k_major() else (b[0].T, b[1].T)
                assert a[0].is_contiguous() and b[0].is_contiguous()
            # getattr(deep_gemm, func_name)(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast)
            diff = calc_diff(d, ref_d)
            assert diff < 0.001, (
                f"{m=}, {n=}, {k=}, {kernel_opt}, {major_opt=}, {accumulate=}, {out_dtype=}, "
                f"{diff:.5f}, alias={test_alias}"
            )
        a, b, c, d, ref_d = generate_normal(
            m, n, k, major_a, major_b, accumulate, out_dtype, use_ue8m0=use_ue8m0
        )

        # Test launch overhead
        launch_start_t = time.time_ns()
        # deep_gemm.fp8_gemm_nt(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast)
        launch_end_t = time.time_ns()
        torch.musa.synchronize()

        # noinspection PyShadowingNames
        def test_func():
            # deep_gemm.fp8_gemm_nt(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast)
            pass

        t = bench_kineto(test_func, "fp8_gemm", suppress_kineto_output=True)
        print(
            f" > Perf (m={m:5}, n={n:5}, k={k:5}, {kernel_opt}, layout={major_opt}, {out_opt}, {acc_opt}): "
            f"launch {(launch_end_t - launch_start_t) / 1e3:4.0f} us | {t * 1e6:4.0f} us | "
            f"{2 * m * n * k / t / 1e12:4.0f} TFLOPS | "
            f"{(count_bytes(a, b, d) + count_bytes(c) * int(accumulate)) / 1e9 / t:4.0f} GB/s"
        )
    print()


def test_m_grouped_gemm_contiguous() -> None:
    print("Testing m-grouped contiguous GEMM:")

    for (
        kernel_type,
        num_groups,
        expected_m_per_group,
        n,
        k,
        major_a,
        major_b,
    ) in enumerate_m_grouped_contiguous():
        major_opt = "N" if major_a.is_k_major() else "T"
        major_opt += "T" if major_b.is_k_major() else "N"
        kernel_opt = "1D1D" if kernel_type.is_1d1d() else "1D2D"
        # use_ue8m0 = get_ue8m0_usage(kernel_type)
        # disable_ue8m0_cast = not use_ue8m0

        for test_alias in (False, True):
            m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(
                num_groups,
                expected_m_per_group,
                n,
                k,
                major_a,
                major_b,
                use_ue8m0=False,
            )

            if test_alias:
                assert major_a.is_k_major()
                b = b if major_b.is_k_major() else (b[0].mT, b[1].mT)
                assert a[0].is_contiguous() and b[0].is_contiguous()
            d = mate.gemm.group_deepgemm_fp8_nt_groupwise(
                a[0], b[0], a[1], b[1], m_indices, out=d
            )
            d = torch.where((m_indices == -1).unsqueeze(1), torch.zeros_like(d), d)

            diff = calc_diff(d, ref_d)

            assert diff < 0.001, (
                f"{m=}, {n=}, {k=}, {major_opt}, {kernel_opt}, {diff:.5f}, alias={test_alias}"
            )

        # TODO: NO device data display on new DDK?
        continue
        m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(
            num_groups,
            expected_m_per_group,
            n,
            k,
            major_a,
            major_b,
            use_ue8m0=False,
        )

        # noinspection PyShadowingNames
        def test_func():
            mate.group_deepgemm_fp8_nt_groupwise(
                a[0], b[0], a[1], b[1], m_indices, out=d
            )
            pass

        kernel_name = (
            "e4m3e4m3bf16bf16ssgemm_gm3_nt_tce_128_128x128B128_epilogue_group_block_128"
        )
        t = bench_kineto(test_func, kernel_name, suppress_kineto_output=True)
        print(
            f" > Perf ({num_groups=}, m={m:5}, n={n:5}, k={k:5}, {kernel_opt}, layout={major_opt}): "
            f"{t * 1e6:4.0f} us | "
            f"{2 * m * n * k / t / 1e12:4.0f} TFLOPS | "
            f"{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s"
        )
    print()


def test_m_grouped_gemm_masked() -> None:
    print("Testing m-grouped masked GEMM:")

    # TODO: when the actual `m` is greater than `expected_m_per_group`, efficiency may significantly decrease.
    for (
        kernel_type,
        num_groups,
        max_m,
        expected_m_per_group,
        n,
        k,
    ) in enumerate_m_grouped_masked():
        kernel_opt = "1D1D" if kernel_type.is_1d1d() else "1D2D"
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        # disable_ue8m0_cast = not use_ue8m0

        # Test correctness
        for i in range(10):
            a, b, masked_m, d, ref_d = generate_m_grouped_masked(
                num_groups, max_m, expected_m_per_group, n, k, use_ue8m0=use_ue8m0
            )

            mate.gemm.batch_deepgemm_fp8_nt_groupwise(
                a[0], b[0], a[1], b[1], masked_m, max_m, out=d
            )

            for j in range(num_groups):
                diff = calc_diff(
                    d[j, : masked_m[j].item()], ref_d[j, : masked_m[j].item()]
                )
                assert diff < 0.001, (
                    f"{max_m=}, {n=}, {k=}, {j=}, masked_m={masked_m[j]}, {kernel_opt}, {num_groups=}, {diff:.5f}"
                )

        # TODO: NO device data display on new DDK?
        continue
        # Construct full cases
        a, b, masked_m, d, ref_d = generate_m_grouped_masked(
            num_groups, max_m, expected_m_per_group, n, k, use_ue8m0=use_ue8m0
        )

        # noinspection PyShadowingNames
        def test_func():
            mate.batch_deepgemm_fp8_nt_groupwise(
                a[0], b[0], a[1], b[1], masked_m, max_m, out=d
            )
            pass

        # Test performance with fixed shapes
        kernel_name = (
            "e4m3e4m3bf16bf16ssgemm_gm4_nt_tce_128_128x128B128_epilogue_group_block_128"
        )
        valid_m = masked_m.sum().item()
        t = bench_kineto(test_func, kernel_name, suppress_kineto_output=True)
        print(
            f" > Perf ({num_groups=}, expected_m_per_group={expected_m_per_group:4}, n={n:4}, k={k:4}, {kernel_opt}): "
            f"{t * 1e6:4.0f} us | "
            f"{2 * valid_m * n * k / t / 1e12:4.0f} TFLOPS | "
            f"{(count_bytes(a, d) * valid_m / (max_m * num_groups) + count_bytes(b)) / 1e9 / t:4.0f} GB/s"
        )
    print()


def test_k_grouped_gemm_contiguous() -> None:
    print("Testing k-grouped contiguous GEMM:")

    for num_groups, m, n, ks, expected_k_per_group in enumerate_k_grouped_contiguous():
        use_ue8m0 = get_ue8m0_usage(KernelType.Kernel1D1D)

        for test_empty_groups in (False, True):
            new_ks = copy.deepcopy(ks)
            if test_empty_groups:
                new_ks[random.randint(0, num_groups - 1)] = 0
            k, a, b, c, d, ref_d = generate_k_grouped_contiguous(
                num_groups, m, n, new_ks, use_ue8m0=use_ue8m0
            )
            new_ks_tensor = torch.tensor(new_ks, dtype=torch.int, device="musa")
            print(new_ks_tensor)
            # deep_gemm.k_grouped_fp8_gemm_tn_contiguous(a, b, d, new_ks, new_ks_tensor, c=c)
            diff = calc_diff(d, ref_d)
            # assert diff < 0.001, f'{m=}, {n=}, {k=}, {i=}, {diff:.5f}'
            assert diff < 0.001, f"{m=}, {n=}, {k=}, {diff:.5f}"

        # Test performance
        k, a, b, c, d, ref_d = generate_k_grouped_contiguous(
            num_groups, m, n, ks, use_ue8m0=use_ue8m0
        )
        ks_tensor = torch.tensor(ks, dtype=torch.int, device="musa")
        print(ks_tensor)

        # noinspection PyShadowingNames
        def test_func():
            # deep_gemm.k_grouped_fp8_gemm_tn_contiguous(a, b, d, ks, ks_tensor, c=c)
            pass

        t = bench_kineto(test_func, "fp8_gemm", suppress_kineto_output=True)
        print(
            f" > Perf ({num_groups=:2}, m={m:5}, n={n:5}, k={k:5}): "
            f"{t * 1e6:4.0f} us | "
            f"{2 * m * n * k / t / 1e12:4.0f} TFLOPS | "
            f"{count_bytes(a, b, c, d) / 1e9 / t:4.0f} GB/s"
        )
    print()


if __name__ == "__main__":
    # torch.backends.musa.matmul.allow_tf32 = True
    torch.backends.mudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    # test_gemm()
    test_m_grouped_gemm_contiguous()
    test_m_grouped_gemm_masked()
    # test_k_grouped_gemm_contiguous()
