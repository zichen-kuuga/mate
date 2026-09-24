from asm_common import (
    s64_mul,
    Dtype,
    AsmMode,
    MuArch,
    TME,
    swizzle_functor,
    AutoNFence,
    ActivationMode,
    s64_mul,
    format_slice,
    get_lma_io_suffix,
    u64_add,
    fast_divmod,
)
import math

float_dtype_size = 4
lg_float_dtype_size = 2


def code_end(rst, inline_code_end=None):
    if inline_code_end == None:
        rst.append(f"[NwwwD---]     CTRL.BR.ALWAYS _, GLOBAL_CODE_END")
    else:
        inline_code_end(rst)


def wgc_code(rst, prefix):
    label_name = f"GLOBAL_CODE_{prefix}"
    rst.append(f"[Nws-D---]       INT.BYP.TLE p0, cluster_dimx.s32, ConstI1.s32")
    rst.append(f"[NwwwD---]       CTRL.BR.ANYP0T _, {label_name}")
    rst.append(f"[N---D---]       CTRL.WGC_BAR")
    rst.append(f"{label_name}:")


def global_code_end(
    rst,
    persistence_func=None,
    prefix="GLOBAL_END",
    use_wgc_bar=False,
    need_lsu_barrier=True,
    arch: MuArch = MuArch.PH1,
    with_start_label=True,
):
    if with_start_label:
        rst.append(f"GLOBAL_CODE_END:")

    if persistence_func is not None:
        persistence_func(rst, prefix=prefix, before_loop_inst=wgc_code)
    else:
        rst.append(f"[N---D---]     CTRL.NOP")
    if with_start_label:
        rst.append(f"GLOBAL_CODE_END_FINAL:")
        ## NOTE: need sync ??
    if need_lsu_barrier:
        if arch == MuArch.PH1:
            rst.append(f"[Nww-D--s]       LSU.BARRIER.CONTEXT")
        else:
            rst.append(f"[Nww-D--s]       LSU.IDF.PRSTNC.1 output_ptr[0:1], _")
    if arch == MuArch.PH1S:
        rst.append(f"[N---Ds--]     TME.DESC_INV_CONTEXT")
    else:
        rst.append(f"[N---Ds--]     TME.DESC_IV")
    rst.append(f"[N---Dwww]       CTRL.NOP")
    rst.append(f"[NwwsD---]       ASYNC.SYNC")
    if use_wgc_bar:
        wgc_code(rst, prefix)
    rst.append(f"[NwwwD---]       CTRL.END")


def splitk_code_end(rst, asm_mode, update_flag=True):
    if update_flag:
        rst.append(f"[Nww-D---]   CTRL.MUTEX.LOCK.PERMPE 1")
        rst.append(f"[N---D-o-]     LSU.IDF k_part_flag_ptr[0:1], _ <.L2>")
        rst.append(f"[N---D---]   CTRL.MUTEX.RELEASE.PERMPE 1")
        rst.append(f"[N---D---]     ASYNC.SYNC")
        rst.append(f"[Ns-wD---]     INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32")
        rst.append(f"[Nws-D---] P0  FOP.MOV epilog_temp, ConstI1")
        rst.append(
            f"[Nww-D-o-] P0  LSU.ATOM_32.ADD _, epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset <.L2>"
        )
        rst.append(f"[Nww-D--o]     LSU.BARRIER.CONTEXT")
    code_end(rst)


def act_code(rst, act_mode, act_lable, reg_m_block, reg_n_block, act_end="ACT_END"):
    log2e_neg = -math.log(math.e, 2)
    rst.append(f"{act_lable}:")
    min_burst_n = min(4, reg_n_block * 2)
    for mid in range(reg_m_block):
        for nid in range(0, reg_n_block, min_burst_n // 2):
            reg_id = mid * reg_n_block * 2 + nid * 2
            wait_flag = "w" if reg_id == 0 else "-"
            flag = (
                "s"
                if reg_id == reg_m_block * reg_n_block * 2 - min_burst_n
                else wait_flag
            )
            if act_mode == ActivationMode.Relu:
                rst.append(
                    f"[N{flag}--D---]      FOP.CMP_MOVC.MAX_INF.XOR_TST.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF0"
                )
            elif act_mode == ActivationMode.LeakyRelu:
                rst.append(
                    f"[N---D---]       FOP.CMP_MOVC.MIN_NAN.XOR_TST.BST{min_burst_n} act_temp[0:{min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF0"
                )
                rst.append(
                    f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF0"
                )
                rst.append(
                    f"[N{flag}--D---]      FOP.FMA.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], act_param, act_temp[0:{min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )
            elif act_mode == ActivationMode.Sigmoid:
                rst.append(
                    f"[Ns--D---]       FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF{log2e_neg}"
                )
                rst.append(
                    f"[Ns--D---]       AF32.EXP2.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )
                rst.append(
                    f"[Ns--D---]       FOP.ADD.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF1"
                )
                rst.append(
                    f"[Ns--D---]       AF32.RCP.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )
            elif act_mode == ActivationMode.Silu:
                rst.append(
                    f"[Ns--D---]       FOP.MUL.BST{min_burst_n} act_temp[0:{min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], ConstF{log2e_neg}"
                )
                rst.append(
                    f"[Ns--D---]       AF32.EXP2.BST{min_burst_n} act_temp[0:{min_burst_n - 1}], act_temp[0:{min_burst_n - 1}]"
                )
                rst.append(
                    f"[Ns--D---]       FOP.ADD.BST{min_burst_n} act_temp[0:{min_burst_n - 1}], act_temp[0:{min_burst_n - 1}], ConstF1"
                )
                rst.append(
                    f"[Ns--D---]       AF32.RCP.BST{min_burst_n} act_temp[0:{min_burst_n - 1}], act_temp[0:{min_burst_n - 1}]"
                )
                rst.append(
                    f"[Ns--D---]       FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}], act_temp[0:{min_burst_n - 1}]"
                )
                rst.append(f"[N---D---]       CTRL.NOP")
            elif act_mode == ActivationMode.Gelu:
                rst.append(
                    f"[N{flag}--D---]   AF32.GELU.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )

    rst.append(f"[Nww-D---]       CTRL.BR.ALWAYS _, {act_end}")


def clear_n_reg(
    rst,
    reg_m_block,
    reg_n_block,
    nid_offset_list,
    dma_offset_stride,
    sqmma_n_block,
    offline_reorder,
    suffix="",
):
    label = f"CLEAR_N_REG_{suffix}"
    rst.append(f"[Ns--D---]       INT.ADD epilog_temp.s32, tile_n.s32, output_n.s32")
    rst.append(
        f"[Ns--D---]       INT.ADD epilog_temp.s32, nr_n.s32, epilog_temp.neg.s32"
    )
    if offline_reorder > 0:
        rst.append(
            f"[Ns--D---]     INT.BYP.TG p0, epilog_temp.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32"
        )
    else:
        rst.append(
            f"[Ns--D---]     INT.BYP.TG p0, epilog_temp.s32, ConstI{(reg_n_block - 1) * sqmma_n_block + sqmma_n_block // 2}.s32"
        )
    rst.append(f"[Nww-D---]       CTRL.BR.ALLP0T _, {label}")
    rst.append(f"[N---Dw--]       CTRL.NOP")
    for nidx2 in range(reg_n_block * 2):
        offset = nid_offset_list[nidx2 // 2] + dma_offset_stride * (nidx2 % 2)
        rst.append(f"[Ns--D---]     INT.BYP.TG p0, epilog_temp.s32, ConstI{offset}.s32")
        for mid in range(reg_m_block):
            fence = "w" if mid == 0 else "-"
            fence = "s" if mid == reg_m_block - 1 else fence
            reg_idx = mid * reg_n_block * 2 + nidx2
            rst.append(f"[N{fence}--D---] !P0 FOP.MOV rst[{reg_idx}], ConstI0")
    rst.append(f"{label}:")


def clear_m_reg(rst, reg_m_block, reg_n_block, sqmma_m_block, suffix=""):
    label = f"CLEAR_M_REG_{suffix}"
    rst.append(f"[Ns--D---]       INT.ADD epilog_temp.s32, tile_m.s32, output_m.s32")
    rst.append(
        f"[Ns--D---]       INT.ADD epilog_temp.s32, nr_m.s32, epilog_temp.neg.s32"
    )
    rst.append(
        f"[Ns--D---]       INT.BYP.TG p0, epilog_temp.s32, ConstI{(reg_m_block - 1) * sqmma_m_block}.s32"
    )
    rst.append(f"[Nww-D---]       CTRL.BR.ALLP0T _, {label}")
    rst.append(f"[N---Dw--]       CTRL.NOP")
    min_burst_n = min(4, reg_n_block * 2)
    for mid in range(reg_m_block):
        rst.append(
            f"[Ns--D---]     INT.BYP.TG p0, epilog_temp.s32, ConstI{mid * sqmma_m_block}.s32"
        )
        for nid_div2 in range(reg_n_block * 2 // min_burst_n):
            fence = "w" if nid_div2 == 0 else "-"
            fence = "s" if nid_div2 == reg_n_block * 2 // min_burst_n - 1 else fence
            reg_idx = mid * reg_n_block * 2 + nid_div2 * min_burst_n
            rst.append(
                f"[N{fence}--D---] !P0 FOP.MOV.BST{min_burst_n} rst[{reg_idx}:{reg_idx + min_burst_n - 1}], ConstI0"
            )
    rst.append(f"{label}:")


def amax_code(
    rst,
    reg_m_block,
    reg_n_block,
    thread_in_m,
    thread_in_n,
    nid_offset_list,
    dma_offset_stride,
    sqmma_m_block,
    sqmma_n_block,
    offline_reorder,
    lsu_load=False,
    gmm_mode=0,
):
    min_burst_fcmp = min(4, reg_n_block)
    rst.append(f"[Nws-D---]       BIT.LUT.OR.TZ p0, amax_ptr[1], amax_ptr[0]")
    rst.append(f"[Nsw-D---]       INT.BYP.TE.OP p0, amax_mode.s32, ConstI0.s32")
    rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, AMAX_END")
    clear_n_reg(
        rst,
        reg_m_block,
        reg_n_block,
        nid_offset_list,
        dma_offset_stride,
        sqmma_n_block,
        offline_reorder,
        suffix="AMAX",
    )
    clear_m_reg(rst, reg_m_block, reg_n_block, sqmma_m_block, suffix="AMAX")
    rst.append(f"[Nsw-D---]       INT.BYP.TE p0, amax_mode.s32, ConstI2.s32")
    rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, AMAX_VECTOR")
    rst.append(f"[N---Dw--]       CTRL.NOP")
    mid_step = min(4, reg_m_block)
    ## tensor amax, output shape (1), amax_mode == 1
    if True:
        for mid_base in range(0, reg_m_block, 4):
            for mid in range(mid_step):
                wait_fence = "w" if mid == 0 else "-"
                max_dst_id = mid * 4
                max_src_id = (mid + mid_base) * reg_n_block * 2
                if mid_base == 0:
                    if min_burst_fcmp > 1:
                        rst.append(
                            f"[N{wait_fence}--D---]      FOP.CMP_MOVC.MAX_INF.XOR_TST.BST{min_burst_fcmp} load_scale[{max_dst_id}:{max_dst_id + min_burst_fcmp - 1}], rst[{max_src_id}:{max_src_id + min_burst_fcmp - 1}].abs, rst[{max_src_id + min_burst_fcmp}:{max_src_id + min_burst_fcmp * 2 - 1}].abs"
                        )
                    else:
                        rst.append(
                            f"[N{wait_fence}--D---]      FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[{max_dst_id}], rst[{max_src_id}].abs, rst[{max_src_id + min_burst_fcmp}].abs"
                        )

            start_nid = min_burst_fcmp * 2 if mid_base == 0 else 0
            for nid in range(start_nid, reg_n_block * 2, min_burst_fcmp):
                for mid in range(mid_step):
                    reg_id = (mid + mid_base) * reg_n_block * 2 + nid
                    max_dst_id = mid * 4
                    rst.append(
                        f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST{min_burst_fcmp} load_scale[{max_dst_id}:{max_dst_id + min_burst_fcmp - 1}], load_scale[{max_dst_id}:{max_dst_id + min_burst_fcmp - 1}], rst[{reg_id}:{reg_id + min_burst_fcmp - 1}].abs"
                    )

    if min_burst_fcmp == 4:
        if reg_m_block > 1:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[0:3], load_scale[4:7]"
            )
        if reg_m_block > 2:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[8:11], load_scale[8:11], load_scale[12:15]"
            )
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[0:3], load_scale[8:11]"
            )
        rst.append(
            f"[N---D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[1]"
        )
        rst.append(
            f"[N---D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[2], load_scale[2], load_scale[3]"
        )
        rst.append(
            f"[N---D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[2]"
        )
    elif min_burst_fcmp == 2:
        if reg_m_block > 1:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 load_scale[0:1], load_scale[0:1], load_scale[4:5]"
            )
        if reg_m_block > 2:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 load_scale[8:9], load_scale[8:9], load_scale[12:13]"
            )
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 load_scale[0:1], load_scale[0:1], load_scale[8:9]"
            )
        rst.append(
            f"[N---D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[1]"
        )
    else:
        if reg_m_block > 1:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[0], load_scale[0], load_scale[4]"
            )
        if reg_m_block > 2:
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[8], load_scale[8], load_scale[12]"
            )
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[0], load_scale[0], load_scale[8]"
            )

    rst.append(
        f"[N-s-D---]       BIT.LUT.AND.TZ p0, ConstI{thread_in_n - 1}, tid_in_warp"
    )
    rst.append(f"[N---D---]       FOP.SWPX load_scale[2], load_scale[0]")
    rst.append(
        f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[2]"
    )
    rst.append(f"[N---D---]       FOP.SWPY load_scale[2], load_scale[0]")
    rst.append(
        f"[Ns--D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[2]"
    )
    if thread_in_n >= 8:
        assert thread_in_n == 8
        rst.append(f"[Ns--D---]     SHUFFLE.BFLY load_scale[2], load_scale[0], 4, 31")
        rst.append(
            f"[Ns--D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[0], load_scale[0], load_scale[2]"
        )
    rst.append(f"[Nww-Do--]   P0  LSU.ATOM_32.SMAX _, load_scale[0], amax_ptr, _ <.L2>")
    rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, AMAX_END")
    rst.append(f"AMAX_VECTOR:")
    rst.append(f"[Nsw-D---]       INT.ADD epilog_temp.s32, tile_m.s32, output_m.s32")
    if gmm_mode == 0:
        rst.append(
            f"[Ns--D---]     INT.MADD load_scale_offset0.s32, nr_m.s32, epilog_temp.s32, batch_id.s32"
        )
        rst.append(
            f"[Ns--D---]     INT.MUL load_scale_offset0.s32, ConstI{float_dtype_size}.s32, load_scale_offset0.s32"
        )
    else:
        rst.append(
            f"[Ns--D---]   INT.MUL load_scale_offset0.s32, ConstI{float_dtype_size}.s32, epilog_temp.s32"
        )
    rst.append(
        f"[N-s-D---]       INT.ADD epilog_temp.s32, nr_m.s32, epilog_temp.neg.s32"
    )
    rst.append(f"[N---Dw--]       CTRL.NOP")

    for mid_base in range(0, reg_m_block, 4):
        for mid in range(mid_step):
            wait_fence = "w" if mid == 0 else "-"
            max_dst_id = mid * 4
            max_src_id = (mid + mid_base) * reg_n_block * 2
            if min_burst_fcmp > 1:
                rst.append(
                    f"[N{wait_fence}--D---]      FOP.CMP_MOVC.MAX_INF.XOR_TST.BST{min_burst_fcmp} load_scale[{max_dst_id}:{max_dst_id + min_burst_fcmp - 1}], rst[{max_src_id}:{max_src_id + min_burst_fcmp - 1}].abs, rst[{max_src_id + min_burst_fcmp}:{max_src_id + min_burst_fcmp * 2 - 1}].abs"
                )
            else:
                rst.append(
                    f"[N{wait_fence}--D---]      FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[{max_dst_id}], rst[{max_src_id}].abs, rst[{max_src_id + min_burst_fcmp}].abs"
                )
        for nid in range(4, reg_n_block, 2):
            for mid in range(mid_step):
                reg_id = (mid + mid_base) * reg_n_block * 2 + nid * 2
                max_dst_id = mid * 4
                rst.append(
                    f"[N---D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[{max_dst_id}:{max_dst_id + 3}], load_scale[{max_dst_id}:{max_dst_id + 3}], rst[{reg_id}:{reg_id + 3}].abs"
                )
        for i in range(1, min_burst_fcmp):
            for mid in range(mid_step):
                fence = (
                    "s" if mid == mid_step - 1 and (i == min_burst_fcmp - 1) else "-"
                )
                rst.append(
                    f"[N{fence}--D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[{mid * 4}], load_scale[{mid * 4}], load_scale[{mid * 4 + i}]"
                )

        for mid in range(mid_step):
            w_fc = "w" if mid == 0 else "-"
            s_fc = "s" if mid == mid_step - 1 else "-"
            rst.append(
                f"[N{w_fc}{s_fc}-D---]     INT.ADD load_scale[{1 + mid * 4}].s32, ConstI{float_dtype_size * (mid + mid_base) * thread_in_m * 4}.s32, load_scale_offset0.s32"
            )

        for mid in range(mid_step):
            rst.append(
                f"[N---D---]       FOP.SWPX load_scale[{mid * 4 + 2}], load_scale[{mid * 4}]"
            )
        for mid in range(mid_step):
            rst.append(
                f"[N---D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[{mid * 4}], load_scale[{mid * 4}], load_scale[{mid * 4 + 2}]"
            )
        for mid in range(mid_step):
            rst.append(
                f"[N---D---]       FOP.SWPY load_scale[{mid * 4 + 2}], load_scale[{mid * 4}]"
            )
        for mid in range(mid_step):
            fence = "s" if mid == mid_step - 1 else "-"
            rst.append(
                f"[N{fence}--D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[{mid * 4}], load_scale[{mid * 4}], load_scale[{mid * 4 + 2}]"
            )
        if thread_in_n >= 8:
            assert thread_in_n == 8
            for mid in range(mid_step):
                fence = "s" if mid == mid_step - 1 else "-"
                fence = "w" if mid == 0 else fence
                rst.append(
                    f"[N{fence}--D---]       SHUFFLE.BFLY load_scale[{mid * 4 + 2}], load_scale[{mid * 4}], 4, 31"
                )
            for mid in range(mid_step):
                fence = "s" if mid == mid_step - 1 else "-"
                fence = "w" if mid == 0 else fence
                rst.append(
                    f"[N{fence}--D---]       FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 load_scale[{mid * 4}], load_scale[{mid * 4}], load_scale[{mid * 4 + 2}]"
                )
        mask_label = f"AMAX_MASK_ATOM_{mid_base}"
        mask_end_label = f"AMAX_MASK_ATOM_{mid_base}_END"
        rst.append(
            f"[N-s-D---]     INT.BYP.TLE p0, epilog_temp.s32, ConstI{(mid_step - 1 + mid_base) * thread_in_m * 4}.s32"
        )
        rst.append(f"[N-w-D---]     CTRL.BR.ANYP0T _, {mask_label}")
        rst.append(
            f"[N-s-D---]     BIT.LUT.AND.TZ p0, ConstI{thread_in_n - 1}, tid_in_warp"
        )
        rst.append(
            f"[Nww-Ds--] P0  LSU.ATOM_32.SMAX _, load_scale[{0 * 4}], amax_ptr, load_scale[{1 + 0 * 4}] <.L2>"
        )
        for i in range(1, mid_step):
            rst.append(
                f"[N---Ds--]   P0  LSU.ATOM_32.SMAX _, load_scale[{i * 4}], amax_ptr, load_scale[{1 + i * 4}] <.L2>"
            )
        rst.append(f"[Nww-D---]     CTRL.BR.ALWAYS _, {mask_end_label}")
        rst.append(f"{mask_label}:")
        rst.append(
            f"[N-s-D---]     BIT.LUT.AND.TZ p0, ConstI{thread_in_n - 1}, tid_in_warp"
        )
        rst.append(
            f"[N-s-D---]     INT.BYP.TG.AP p0, epilog_temp.s32, ConstI{(0 + mid_base) * thread_in_m * 4}.s32"
        )
        rst.append(
            f"[Nws-D---] P0  LSU.ATOM_32.SMAX _, load_scale[{0 * 4}], amax_ptr, load_scale[{1 + 0 * 4}] <.L2>"
        )
        for i in range(1, mid_step):
            nd_fc = "s" if i < mid_step - 1 else "w"
            d_fc = "s" if i == mid_step - 1 else "-"
            rst.append(
                f"[N-s-D---]       INT.BYP.TG.AP p0, epilog_temp.s32, ConstI{(i + mid_base) * thread_in_m * 4}.s32"
            )
            rst.append(
                f"[N-{nd_fc}-D{d_fc}--]    P0  LSU.ATOM_32.SMAX _, load_scale[{i * 4}], amax_ptr, load_scale[{1 + i * 4}] <.L2>"
            )
        rst.append(f"{mask_end_label}:")
        rst.append(f"[N---Dw--]     CTRL.NOP")

    rst.append(f"AMAX_END:")


def output_offset_calc(
    rst,
    squad_m_block,
    squad_n_block,
    sqmma_m_block,
    sqmma_n_block,
    output_pack_elem,
    input_c_dtype_size,
    is_output_offset_trans,
):
    lg_output_pack_elem = int(math.log2(output_pack_elem))
    lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    rst.append(
        f"[Nsw-D---]       BIT.ROT.LSR  output_m, ConstI{lg_thread_in_n}, tid_in_warp"
    )
    rst.append(
        f"[Nws-D---]       BIT.AND.LSL  output_temp, ConstI{lg_thread_in_m}, ConstI3, warp_idx"
    )
    rst.append(
        f"[Nsw-D---]       INT.ADD  output_temp.s32, output_m.s32, output_temp.s32"
    )
    rst.append(
        f"[Nws-D---]       INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_m_idx.s32"
    )
    rst.append(
        f"[Nws-D---]       BIT.AND.LSL  output_temp, ConstI{lg_output_pack_elem}, ConstI{thread_in_n - 1}, tid_in_warp"
    )
    rst.append(
        f"[Nsw-D---]       INT.MADD output_n.s32, ConstI{squad_n_block}.s32, output_temp.s32, squad_n_idx.s32"
    )
    if is_output_offset_trans:
        rst.append(
            f"[N-s-D---]     INT.MADD output_offset_base.s32, ldc.s32, output_temp.s32, output_m.s32"
        )
    else:
        rst.append(
            f"[Nsw-D---]     INT.MADD output_offset_base.s32, ldc.s32, output_n.s32, output_m.s32"
        )
    rst.append(
        f"[Nsw-D---]       BIT.ROT.LSL output_offset_base, ConstI{lg_input_c_dtype_size}, output_offset_base"
    )


def get_io_dtype(input_c_dtype_size, c_dtype):
    fma_suffix_lo, fma_suffix_hi = "", ""
    cvt_suffix_lo, cvt_suffix_hi = "", ""
    atomic_op = "ATOM_32.ADD_F"
    if input_c_dtype_size == 2:
        if c_dtype == Dtype.half:
            fma_suffix_lo, fma_suffix_hi = ".F16.E0", ".F16.E1"
            atomic_op = "ATOM_16.ADD_HF"
        elif c_dtype == Dtype.bf16:
            fma_suffix_lo, fma_suffix_hi = ".BF16.E0", ".BF16.E1"
            atomic_op = "ATOM_16.ADD_BF"
    elif input_c_dtype_size == 1:
        atomic_op = "None"
        if c_dtype == Dtype.int8:
            cvt_suffix_lo, cvt_suffix_hi = ".SAT.S8", ".e1.s8_sat"
        elif c_dtype == Dtype.fp8_e4m3:
            cvt_suffix_lo, cvt_suffix_hi = ".E4M3", ".e1.e4m3"
        elif c_dtype == Dtype.fp8_e5m2:
            cvt_suffix_lo, cvt_suffix_hi = ".E5M2", ".e1.e5m2"
    elif input_c_dtype_size == 4:
        atomic_op = "None"
        if c_dtype == Dtype.int32:
            cvt_suffix_lo, cvt_suffix_hi = ".S32", ".S32"
    return fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, atomic_op


def load_beta_code(
    rst,
    reg_m_block,
    reg_n_block,
    nr_k_block,
    squad_m_block,
    squad_n_block,
    sqmma_m_block,
    sqmma_n_block,
    output_pack_elem,
    c_dtype: Dtype,
    input_c_dtype_size,
    nid_config_bst,
    nid_config_bst_slice,
    conv_mode,
    mu_arch,
    preload=False,
    mainloop_load=False,
    no_batch_split_epi=False,
    gmm_mode=0,
    nr_m_block=0,
    nr_m_block_unalign=False,
    scale_dual_buffer=False,
):
    lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
    lg_output_pack_elem = int(math.log2(output_pack_elem))
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    label = "BETA_END_PRE" if preload or mainloop_load else "BETA_END"
    if mainloop_load:
        rst.append(f"[N--sD---]     FOP.MOV loop_ldz_cnt, ConstI999")

    rst.append(f"[Nws-D---]       BIT.LUT.OR.TZ p0, input_z[1], input_z[0]")
    rst.append(f"[Nsw-D---]       INT.BYP.TE.OP p0, beta.s32, ConstF0.s32")
    rst.append(f"[NwwwD---]       CTRL.BR.ANYP0T _, {label}")
    if preload:
        rst.append(f"[N---D---]     FOP.MOV output_temp, ldz")
        rst.append(f"[N---D---]     FOP.MOV temp_s[0], input_z[0]")
        rst.append(f"[Ns--D---]     FOP.MOV temp_s[1], input_z[1]")
        rst.append(
            f"[Nsw-D---]     INT.MADD init_load_beta_offset.s32, ldz.s32, output_n.s32, output_m.s32"
        )
        rst.append(
            f"[Nsw-D---]     BIT.ROT.LSL init_load_beta_offset, ConstI{lg_input_c_dtype_size}, init_load_beta_offset"
        )
        rst.append(
            f"[Nws-D---]     INT.MUL output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32"
        )
        rst.append(
            f"[NswwD---]     INT.MADD init_output2x.s64, ldz.s32, tile_n.s32, tile_m.s32"
        )
        if gmm_mode == 0 and not no_batch_split_epi:
            s64_mul(
                rst,
                "init_output1x",
                "batch_stride_z",
                f"batch_id",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            u64_add(
                rst,
                "init_output2x",
                "init_output1x",
                "init_output2x",
                ["[Nsw-D---]", "[Nws-D---]"],
                src1_64bit=True,
                asm_mode=AsmMode.musaasm,
            )
        elif gmm_mode == 2 or gmm_mode == 6:
            s64_mul(
                rst,
                "init_output1x",
                "batch_stride_z",
                f"group_id",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            u64_add(
                rst,
                "init_output2x",
                "init_output1x",
                "init_output2x",
                ["[Nsw-D---]", "[Nws-D---]"],
                src1_64bit=True,
                asm_mode=AsmMode.musaasm,
            )

        s64_mul(
            rst,
            "init_output1x",
            "init_output2x",
            f"ConstI{input_c_dtype_size}",
            ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
            src1_64bit=False,
        )
        rst.append(
            f"[Nsw-Dw--]     INT.ADD init_output1x.s64, init_output1x.s64, temp_s.s64"
        )

        ## TODO:FIX OFFLINE MASK STORE
        for mid in range(reg_m_block):
            wait_fence = "w" if mid == 0 else "-"
            set_fence = "s" if mid == reg_m_block - 1 else "-"
            rst.append(
                f"[N{wait_fence}{set_fence}-D---]      INT.MADD output_offset{mid}.s32, ConstI{mid}.s32, output_offset_base.s32, output_temp.s32"
            )

        for mid in range(reg_m_block):
            reg_idx = mid * reg_n_block * 2
            rst.append(
                f"[Nww-Ds--]       LSU.LD.2D rst[{reg_idx}], init_output1x, output_offset{mid}, {input_c_dtype_size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * input_c_dtype_size}, _, input_z[0]"
            )
        rst.append(f"[N---Dw--]     CTRL.NOP")
    elif mainloop_load:
        rst.append(f"[N---D---]     FOP.MOV output_temp, ldz")
        rst.append(f"[Ns--D---]     FOP.MOV loop_ldz_cnt, ConstI0")
        rst.append(
            f"[Nsw-D---]     INT.MADD init_load_beta_offset.s32, ldz.s32, output_n.s32, output_m.s32"
        )
        rst.append(
            f"[Nsw-D---]     BIT.ROT.LSL init_load_beta_offset, ConstI{lg_input_c_dtype_size}, init_load_beta_offset"
        )
        rst.append(
            f"[N---D---]     INT.MADD temp_s.s64, ldz.s32, tile_n.s32, tile_m.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.MUL output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.ADD output_temp.s32, ConstI{thread_in_n * input_c_dtype_size * reg_n_block * 2}.neg.s32, output_temp.s32"
        )
        rst.append(f"[N---D--w]     CTRL.NOP")
        if gmm_mode == 0 and not no_batch_split_epi:
            s64_mul(
                rst,
                "init_output1x",
                "batch_stride_z",
                f"batch_id",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            u64_add(
                rst,
                "temp_s",
                "init_output1x",
                "temp_s",
                ["[Nsw-D---]", "[Nws-D---]"],
                src1_64bit=True,
                asm_mode=AsmMode.musaasm,
            )
        elif gmm_mode == 2 or gmm_mode == 6:
            s64_mul(
                rst,
                "init_output1x",
                "batch_stride_z",
                f"group_id",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            u64_add(
                rst,
                "temp_s",
                "init_output1x",
                "temp_s",
                ["[Nsw-D---]", "[Nws-D---]"],
                src1_64bit=True,
                asm_mode=AsmMode.musaasm,
            )

        s64_mul(
            rst,
            "init_output1x",
            "temp_s",
            f"ConstI{input_c_dtype_size}",
            ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
            src1_64bit=False,
        )

        rst.append(f"[Nww-D---]     FOP.MOV temp_s[0], input_z[0]")
        rst.append(f"[Ns--D---]     FOP.MOV temp_s[1], input_z[1]")
        rst.append(
            f"[Nsw-D---]     INT.ADD init_output1x.s64, init_output1x.s64, temp_s.s64"
        )
        if mu_arch == MuArch.PH1S:
            reg_per_load = (
                4 if nr_k_block >= 128 else 2
            )  # TODO: perf consideration, tune on ph1s realcard
        else:
            reg_per_load = 4
        nr_load = reg_m_block * reg_n_block * 2 // reg_per_load
        dual_reg_per_load = reg_per_load * 2
        lg_nr_k_block = int(math.log2(nr_k_block))
        fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, atomic_op = (
            get_io_dtype(input_c_dtype_size, c_dtype)
        )
        if input_c_dtype_size == 1:
            fma_suffix_lo = ".F16.E0"
        cvt_suffix = "" if c_dtype == Dtype.int8 else ".DENORM"
        assert reg_per_load // output_pack_elem >= 1
        if not c_dtype.value.is_fp:
            print(f"!! main loop ldz only support fp ctype, but get {c_dtype}")

        def update_offset(rst):
            rst.append(
                f"[Ns--D---]       INT.ADD loop_ldz_cnt.s32, ConstI1.s32, loop_ldz_cnt.s32"
            )
            rst.append(
                f"[Nsw-D---]       INT.ADD init_load_beta_offset.s32, ConstI{thread_in_n * input_c_dtype_size * reg_per_load}.s32, init_load_beta_offset.s32"
            )
            rst.append(
                f"[Ns--D---]       BIT.LUT.AND.TZ P0, ConstI{reg_n_block * 2 // reg_per_load - 1}, loop_ldz_cnt"
            )
            rst.append(
                f"[Ns--D---]   P0  INT.ADD init_load_beta_offset.s32, output_temp.s32, init_load_beta_offset.s32"
            )

        def loadz_in_mainloop(rst, tail_mode=False):
            ## FOP 12B, LSU 16B, CTRL.BR 16B, CTRL.NOP with fence 8B = 52, brsr use dword as base, do not use 0, nop without fence is 4B
            if input_c_dtype_size == 2:
                switch_block_byte = (12 * reg_per_load + 16 + 16 + 8) // 4
            elif input_c_dtype_size == 1:
                switch_block_byte = (
                    12 * reg_per_load + 8 * reg_per_load + 16 + 16 + 8
                ) // 4
            else:
                switch_block_byte = (12 * 1 + 16 + 16 + 8) // 4
            end_label = f"LOADZ_END{'_TAIL' if tail_mode else ''}"
            step_label = f"LOADZ_STEP_END{'_TAIL' if tail_mode else ''}"
            start_label = "LOADZ_TAIL_START"
            if nr_m_block_unalign:
                nr_m_squad = (nr_m_block + 127) // 128
                nr_m1_block = nr_m_block % 128
                nr_load1 = nr_load // 2 if nr_m1_block == 64 else nr_load // 4
                rst.append(
                    f"[Nsw-D---]     INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad - 1}.s32"
                )
                rst.append(
                    f"[Nws-D---]     FOP.MOVC pc_temp, ConstI{nr_load1 + 2}, ConstI{nr_load + 2}, P0"
                )
                rst.append(f"[Nsw-D---]     INT.BYP.TL P0, loop_ldz_cnt, pc_temp")
            else:
                rst.append(
                    f"[Nsw-D---]   INT.BYP.TL P0, loop_ldz_cnt, ConstI{nr_load + 2}"
                )
            rst.append(f"[Nww-D---]       CTRL.BR.ALLP0F _, {end_label}")
            if False:
                rst.append(
                    f"[Ns--D---]     BIT.ROT.LSR temp_s0, ConstI{lg_nr_k_block}, remain_k"
                )
                rst.append(
                    f"[Ns--D---]     INT.BYP.TG P0, temp_s0, ConstI{nr_load + 8}"
                )
                rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, {end_label}")
            if tail_mode:
                rst.append(f"{start_label}:")
            DfenceLabel = "---" if scale_dual_buffer else "w--"
            rst.append(
                f"[Ns--D{DfenceLabel}]     INT.MADD pc_temp.s32, ConstI{switch_block_byte}.s32, ConstI{1}.s32, loop_ldz_cnt.s32"
            )
            rst.append(f"[Nw--D---]       CTRL.BRSR pc_temp")

            rst.append(f"[N---D-w-]       CTRL.NOP")

            mainloop_ldz_cachehint = (
                (
                    ",INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_NONE"
                    if mu_arch == MuArch.PH1
                    else ",INNER_PERSISTENCE=2, OUTER_PERSISTENCE=0"
                )
                if scale_dual_buffer
                else ""
            )
            if input_c_dtype_size <= 2:
                for i in range(reg_per_load):
                    fma_fence = "s" if i == reg_per_load - 1 else "-"
                    rst.append(
                        f"[N{fma_fence}--D---]     FOP.MUL loop_ldz[{i + 0}], loop_ldz[{i + 0}], ConstI0"
                    )
                if input_c_dtype_size == 1:
                    for i in range(reg_per_load):
                        cvt_fence = "w" if i == 0 else "-"
                        cvt_fence = "s" if i == reg_per_load - 1 else cvt_fence
                        rst.append(
                            f"[N{cvt_fence}--D---]       CVT.RTE{cvt_suffix} loop_ldz[{i + 0}].f16, loop_ldz[{i + 0}].f32, 1"
                        )
            else:
                rst.append(f"[Ns--D---]     FOP.MUL loop_ldz[0], loop_ldz[0], ConstI0")
            rst.append(
                f"[Nws-D-s-]       LSU.LD.2D loop_ldz[0], init_output1x, init_load_beta_offset, {input_c_dtype_size * output_pack_elem}, {reg_per_load // output_pack_elem}, {thread_in_n * input_c_dtype_size}, _, input_z[0] {mainloop_ldz_cachehint}"
            )
            rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, {step_label}")

            rst.append(f"[N---D--w]       CTRL.NOP")
            if input_c_dtype_size <= 2:
                for i in range(reg_per_load):
                    fma_fence = "s" if i == reg_per_load - 1 else "-"
                    rst.append(
                        f"[N{fma_fence}--D---]     FOP.MUL loop_ldz[{i + reg_per_load}], loop_ldz[{i + reg_per_load}], ConstI0"
                    )
                if input_c_dtype_size == 1:
                    for i in range(reg_per_load):
                        cvt_fence = "w" if i == 0 else "-"
                        cvt_fence = "s" if i == reg_per_load - 1 else cvt_fence
                        rst.append(
                            f"[N{cvt_fence}--D---]       CVT.RTE{cvt_suffix} loop_ldz[{i + reg_per_load}].f16, loop_ldz[{i + reg_per_load}].f32, 1"
                        )
            else:
                rst.append(
                    f"[Ns--D---]     FOP.MUL loop_ldz[{reg_per_load}], loop_ldz[{reg_per_load}], ConstI0"
                )
            rst.append(
                f"[Nws-D--s]       LSU.LD.2D loop_ldz[{reg_per_load}], init_output1x, init_load_beta_offset, {input_c_dtype_size * output_pack_elem}, {reg_per_load // output_pack_elem}, {thread_in_n * input_c_dtype_size}, _, input_z[0] {mainloop_ldz_cachehint}"
            )
            rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, {step_label}")

            for load_id in range(nr_load):
                reg_id = load_id * reg_per_load
                even_flag = reg_id % dual_reg_per_load // reg_per_load == 0
                wait_fence = "w-" if even_flag else "-w"
                set_fence = "s-" if even_flag else "-s"
                rst.append(f"[N---D-{wait_fence}]       CTRL.NOP")
                if input_c_dtype_size == 2:
                    for i in range(reg_per_load):
                        fma_fence = "s" if i == reg_per_load - 1 else "-"
                        rst.append(
                            f"[N{fma_fence}--D---]       FOP.FMA rst[{reg_id + i}], loop_ldz[{reg_id % dual_reg_per_load + i}]{fma_suffix_lo}, beta, rst[{reg_id + i}]"
                        )
                elif input_c_dtype_size == 1:
                    for i in range(reg_per_load):
                        cvt_fence = "s" if i == reg_per_load - 1 else "-"
                        rst.append(
                            f"[N{cvt_fence}--D---]       CVT.RTE{cvt_suffix} loop_ldz[{reg_id % dual_reg_per_load + i}].f16, loop_ldz[{reg_id % dual_reg_per_load + i}].{c_dtype.mma_suffix.lower()}, 1"
                        )
                    for i in range(reg_per_load):
                        fma_fence = "w" if i == 0 else "-"
                        fma_fence = "s" if i == reg_per_load - 1 else fma_fence
                        rst.append(
                            f"[N{fma_fence}--D---]       FOP.FMA rst[{reg_id + i}], loop_ldz[{reg_id % dual_reg_per_load + i}]{fma_suffix_lo}, beta, rst[{reg_id + i}]"
                        )
                else:
                    assert input_c_dtype_size == 4
                    rst.append(
                        f"[Ns--D---]       FOP.FMA.BST{reg_per_load} rst[{reg_id}:{reg_id + reg_per_load - 1}], loop_ldz[{reg_id % dual_reg_per_load}:{reg_id % dual_reg_per_load + reg_per_load - 1}], beta, rst[{reg_id}:{reg_id + reg_per_load - 1}]"
                    )
                if load_id < nr_load - 2:
                    rst.append(
                        f"[Nws-D-{set_fence}]      LSU.LD.2D loop_ldz[{reg_id % dual_reg_per_load}], init_output1x, init_load_beta_offset, {input_c_dtype_size * output_pack_elem}, {reg_per_load // output_pack_elem}, {thread_in_n * input_c_dtype_size}, _, input_z[0] {mainloop_ldz_cachehint}"
                    )
                    rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, {step_label}")
                else:
                    rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, {step_label}")
                    rst.append(f"[Nw--D---]       CTRL.BR.ALWAYS _, {step_label}")
            rst.append(f"{step_label}:")
            update_offset(rst)
            if tail_mode:
                if nr_m_block_unalign:
                    nr_m_squad = (nr_m_block + 127) // 128
                    nr_m1_block = nr_m_block % 128
                    nr_load1 = nr_load // 2 if nr_m1_block == 64 else nr_load // 4
                    if nr_m_squad == 2:
                        # nr_load1 + (1-squad_m_idx) * (nr_load-nr_load1) + 2
                        rst.append(
                            f"[Nsw-D---]   INT.MADD pc_temp.s32, ConstI{nr_load - nr_load1}, ConstI{nr_load + 2}, squad_m_idx.s32.neg"
                        )
                        rst.append(f"[Nsw-D---]   INT.BYP.TL P0, loop_ldz_cnt, pc_temp")
                    else:
                        rst.append(
                            f"[Nsw-D---]     INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad - 1}.s32"
                        )
                        rst.append(
                            f"[Nws-D---]     FOP.MOVC pc_temp, ConstI{nr_load1 + 2}, ConstI{nr_load + 2}, P0"
                        )
                        rst.append(
                            f"[Nsw-D---]     INT.BYP.TL P0, loop_ldz_cnt, pc_temp"
                        )
                else:
                    rst.append(
                        f"[Nsw-D---]   INT.BYP.TL P0, loop_ldz_cnt, ConstI{nr_load + 2}"
                    )
                rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, {start_label}")
                rst.append(f"[N---D-ww]     CTRL.NOP")
            rst.append(f"{end_label}:")
            if tail_mode:
                rst.append(f"[N---D-ww]     CTRL.NOP")

        rst.append(f"{label}:")
        return loadz_in_mainloop

    else:
        if conv_mode:
            rst.append(f"[N---D---]       FOP.MOV output_temp, oc")
            rst.append(f"[N---D---]       FOP.MOV temp_s[0], input_z[0]")
            rst.append(f"[N---D---]       FOP.MOV temp_s[1], input_z[1]")
            rst.append(f"[Ns--D---]       FOP.MOV load_beta_offset, output_offset_base")
            rst.append(
                f"[Nws-D---]       INT.MUL output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32"
            )
            rst.append(
                f"[NswwD---]       INT.MADD output2_s.s64, oc.s32, tile_n.s32, tile_m.s32"
            )
            s64_mul(
                rst,
                "output1_s",
                "output2_s",
                f"ConstI{input_c_dtype_size}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nws-D---]       INT.ADD output1_s.s64, output1_s.s64, temp_s.s64"
            )
        else:
            rst.append(f"[Nsw-D---]       FOP.MOV output_temp, ldz")
            rst.append(f"[Nws-D---]       FOP.MOV temp_s[0], input_z[0]")
            rst.append(f"[Nsw-D---]       FOP.MOV temp_s[1], input_z[1]")
            rst.append(
                f"[Nsw-D---]       INT.MADD load_beta_offset.s32, ldz.s32, output_n.s32, output_m.s32"
            )
            rst.append(
                f"[Nsw-D---]       BIT.ROT.LSL load_beta_offset, ConstI{lg_input_c_dtype_size}, load_beta_offset"
            )
            rst.append(
                f"[Nws-D---]       INT.MUL output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32"
            )
            rst.append(
                f"[NswwD---]       INT.MADD output2_s.s64, ldz.s32, tile_n.s32, tile_m.s32"
            )
            if gmm_mode == 0:
                s64_mul(
                    rst,
                    "output1_s",
                    "batch_stride_z",
                    f"batch_id",
                    ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                    src1_64bit=False,
                )
                rst.append(
                    f"[Nsw-D---]     INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
                )
            elif gmm_mode == 2 or gmm_mode == 6:
                s64_mul(
                    rst,
                    "output1_s",
                    "batch_stride_z",
                    f"group_id",
                    ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                    src1_64bit=False,
                )
                rst.append(
                    f"[Nsw-D---]     INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
                )

            s64_mul(
                rst,
                "output1_s",
                "output2_s",
                f"ConstI{input_c_dtype_size}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nws-D---]       INT.ADD output1_s.s64, output1_s.s64, temp_s.s64"
            )

        beta_add_size = input_c_dtype_size
        lo_suffix, hi_suffix = "", ""
        if input_c_dtype_size == 2:
            lo_suffix = ".F16.E0" if c_dtype == Dtype.half else ".BF16.E0"
            hi_suffix = ".F16.E1" if c_dtype == Dtype.half else ".BF16.E1"
        elif input_c_dtype_size == 1:
            lo_suffix, hi_suffix = ".F16.E0", ".F16.E1"
            beta_add_size = 2
        for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
            output_idx = nid_offset // nid_config_bst_slice
            rst.append(
                f"[Nws-D---]       INT.ADD output2_s.s64, output1_s.s64, ConstI{output_idx * nid_config_bst_slice * thread_in_n * input_c_dtype_size}.s32"
            )
            for mid in range(reg_m_block):
                reg_idx = mid * reg_n_block * 2
                wait_tce_fence = "w" if mid == 0 else "-"
                rst.append(
                    f"[Nww-D{wait_tce_fence}o-]      LSU.LD.2D load_beta[0], output2_s, load_beta_offset, {input_c_dtype_size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * input_c_dtype_size}, _, input_z[0]"
                )
                if input_c_dtype_size == 1:
                    cvt_suffix = "" if c_dtype == Dtype.int8 else ".DENORM"
                    for nid in range(0, nid_config_bst_slice):
                        set_fence = "s" if nid == nid_config_bst_slice - 1 else "-"
                        set_fence = "w" if nid == 0 else set_fence
                        rst.append(
                            f"[N{set_fence}--D---]       CVT.RTE{cvt_suffix} load_beta[{nid}].f16, load_beta[{nid}].{c_dtype.mma_suffix.lower()}, 1"
                        )
                        beta_add_size = 2

                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Ns--D---]       INT.ADD output2_s.s64, output2_s.s64, output_temp.s32"
                    )
                for nid in range(nid_offset, nid_offset + nid_config_bst_slice):
                    reg_id = mid * reg_n_block * 2 + nid
                    waitset_fence = "w" if nid == 0 else "-"
                    waitset_fence = (
                        "s"
                        if nid == nid_offset + nid_config_bst_slice - 1
                        else waitset_fence
                    )
                    beta_offset_byte = (nid - nid_offset) * beta_add_size
                    if output_pack_elem == 1 and beta_add_size == 2:
                        beta_offset_byte = beta_offset_byte * 2
                    beta_id = beta_offset_byte // 4
                    suffix = hi_suffix if beta_offset_byte % 4 != 0 else lo_suffix
                    rst.append(
                        f"[N{waitset_fence}--D---]     FOP.FMA rst[{reg_id}], load_beta[{beta_id}]{suffix}, beta, rst[{reg_id}]"
                    )
    rst.append(f"{label}:")


def slice_k_epilog(
    rst: list,
    squad_m_block,
    squad_n_block,
    slice_k_factor,
    reg_m_block,
    reg_n_block,
    slicek_smem_base,
    slice_k,
):
    if slice_k:
        float_dtype_size = 4
        sts_stride = 128 * 16  # squad_threads * 4 elem * sizeof(float)
        bst_len = reg_m_block * reg_n_block * 2 // 4
        bst_len_once = min(4, bst_len)
        # squad ge 1 write to smem
        rst.append(
            f"[Nws-D---]   BIT.AND.LSL output_temp, ConstI4, ConstI127, threadIdx_x"
        )
        rst.append(
            f"[N-s-D---]   INT.MADD output_temp.s32, ConstI{squad_m_block * squad_n_block * float_dtype_size}.s32, output_temp.s32, squad_idx_wait_flag.u8.e0"
        )
        rst.append(
            f"[N--sD---]     INT.BYP.TG p0, squad_idx_wait_flag.u8.e0, ConstI0.s32"
        )
        rst.append(
            f"[N-swD---]  P0 INT.ADD output_temp.s32, ConstI{squad_m_block * squad_n_block * float_dtype_size}.neg.s32, output_temp.s32"
        )
        rst.append(f"[N---Dw--]     CTRL.NOP")
        rst.append(f"[N---D---]     ASYNC.SYNC")

        for i in range(0, bst_len, bst_len_once):
            wait_p0_fc = "ww" if i == 0 else "--"
            set_wr_fc = "o" if i == (bst_len - bst_len_once) else "s"
            rst.append(
                f"[N-{wait_p0_fc}D{set_wr_fc}--]   P0 LMA.WR.BST{bst_len_once} rst[{i * 4}], LM[output_temp *1 + {slicek_smem_base + i * sts_stride}].B128, {sts_stride}"
            )
        # squad 0 read from smem
        rst.append(f"[N---D---]   ASYNC.SYNC")
        rst.append(f"[N---D---]   CTRL.BR.ANYP0T _, OUTPUT_END")
        for k in range(slice_k_factor - 1):
            for i in range(0, bst_len, bst_len_once):
                rst.append(
                    f"[N--wDo--]    LMA.RD.BST{bst_len_once} load_slicek[0], LM[output_temp *1 + {slicek_smem_base + sts_stride * i}].B128, {sts_stride}"
                )
                for j in range(bst_len_once):
                    set_fop_fc = "s" if j == bst_len_once - 1 else "-"
                    rst.append(
                        f"[N--{set_fop_fc}D---]    FOP.ADD.BST4 rst[{i * bst_len_once + j * 4}:{i * bst_len_once + j * 4 + 3}], load_slicek[{j * 4}:{j * 4 + 3}], rst[{i * bst_len_once + j * 4}:{i * bst_len_once + j * 4 + 3}]"
                    )
            if k < slice_k_factor - 2:
                rst.append(
                    f"[N--sD---]   INT.ADD output_temp.s32, ConstI{squad_m_block * squad_n_block * float_dtype_size}.s32, output_temp.s32"
                )


def epilog_gemm(
    rst: list,
    tme_store_mutex,
    split_k_wgrps,
    split_k_mgrps,
    splitk_dtype,
    thread_per_block,
    shmem_tme_wb,
    smem_size,
    online_reorder_oc,
    ab_buffer_size,
    tme_shmem_base,
    persistence_mode,
    mu_arch,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    squad_m_block,
    squad_n_block,
    c_dtype: Dtype,
    input_bias_dtype_size,
    input_bias_dtype,
    lg_output_pack_elem,
    need_cvt2float,
    output_pack_elem,
    compute_suffix,
    dma_offset_stride,
    nid_offset_list,
    asm_mode=AsmMode.llvm_mc,
    no_splitk=False,
    no_ascale=False,
    no_bscale=False,
    no_dscale=False,
    conv_mode=False,
    with_act_mode=False,
    with_amax=False,
    offline_reorder=0,
    stable_splitk=False,
    debug_code=None,
    lsu_load=False,
    with_beta=True,
    calc_output_offset=True,
    no_batch_split_epi=False,
    batch_reg_name="batch_id",
    gmm_mode=0,
    bscale_dtype=None,
    slice_k=False,
    slicek_smem_base=None,
    slice_k_factor=2,
    b_quant_mode=0,
    atomic_bst_len=1,
    tme_splitk=True,
    conv_engine_warp_ow=None,
    mx_scale=0,
    use_bscale1=False,
    bscale_group_offset=False,
):
    assert asm_mode == AsmMode.musaasm, "only support musaasm now"
    bscale_dtype = Dtype.float if bscale_dtype is None else bscale_dtype
    bscale_suffix = (
        f".{bscale_dtype.mma_suffix}.E0" if bscale_dtype.mma_suffix is not None else ""
    )
    ## TODO: add dst scale
    input_c_dtype_size = c_dtype.value.dsize
    lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
    nid_config_bst = reg_n_block * 2 // output_pack_elem
    max_nid_config_bst = 16
    nid_config_bst_slice = min(max_nid_config_bst, nid_config_bst)
    lg_squad_n_block = int(math.log2(sqmma_n_block))
    lg_squad_m_block = int(math.log2(sqmma_m_block))
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    min_burst_n = min(4, reg_n_block * 2)
    input_b_scale_name = (
        "input_b_scale1" if b_quant_mode == 5 or use_bscale1 else "input_b_scale"
    )
    if calc_output_offset:
        if conv_mode:
            rst.append(
                f"[Nww-D---]       BIT.ROT.LSR  output_m, ConstI{lg_thread_in_n}, tid_in_warp"
            )
            rst.append(
                f"[N-s-D---]       BIT.AND.LSL  output_temp, ConstI{lg_thread_in_m}, ConstI3, warp_idx"
            )
            if conv_engine_warp_ow:
                rst.append(
                    f"[Nsw-D---]     INT.ADD  output_m.s32, output_m.s32, output_temp.s32"
                )
                rst.append(
                    f"[Nws-D---]     BIT.LUT.AND  output_temp, ConstI{thread_in_n - 1}, tid_in_warp"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_n.s32, ConstI{squad_n_block}.s32, output_temp.s32, squad_n_idx.s32"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_offset_base.s32, ocpg.s32, output_n.s32, s_bidz.s32"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_offset_base.s32, oc.s32, output_offset_base.s32, output_m.s32"
                )
            else:
                rst.append(
                    f"[Nsw-D---]     INT.ADD  output_temp.s32, output_m.s32, output_temp.s32"
                )
                rst.append(
                    f"[Nws-D---]     INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_m_idx.s32"
                )
                rst.append(
                    f"[Nws-D---]     BIT.LUT.AND  output_temp, ConstI{thread_in_n - 1}, tid_in_warp"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_n.s32, ConstI{squad_n_block}.s32, output_temp.s32, squad_n_idx.s32"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_offset_base.s32, ocpg.s32, output_n.s32, s_bidz.s32"
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_offset_base.s32, oc.s32, output_offset_base.s32, output_m.s32"
                )
            rst.append(
                f"[NwswD---]       BIT.ROT.LSL output_offset_base, ConstI{lg_input_c_dtype_size}, output_offset_base"
            )
        else:
            rst.append(
                f"[Nsw-D---]       BIT.ROT.LSR  output_m, ConstI{lg_thread_in_n}, tid_in_warp"
            )
            rst.append(
                f"[Nws-D---]       BIT.AND.LSL  output_temp, ConstI{lg_thread_in_m}, ConstI3, warp_idx"
            )
            rst.append(
                f"[Nsw-D---]       INT.ADD  output_temp.s32, output_m.s32, output_temp.s32"
            )
            rst.append(
                f"[Nws-D---]       INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_m_idx.s32"
            )
            rst.append(
                f"[Nws-D---]       BIT.AND.LSL  output_temp, ConstI{lg_output_pack_elem}, ConstI{thread_in_n - 1}, tid_in_warp"
            )
            rst.append(
                f"[Nsw-D---]       INT.MADD output_n.s32, ConstI{squad_n_block}.s32, output_temp.s32, squad_n_idx.s32"
            )
            rst.append(
                f"[Nsw-D---]       INT.MADD output_offset_base.s32, ldc.s32, output_n.s32, output_m.s32"
            )
            rst.append(
                f"[NwswD---]       BIT.ROT.LSL output_offset_base, ConstI{lg_input_c_dtype_size}, output_offset_base"
            )

    if need_cvt2float:
        rst.append(f"[N---Dw--]     CTRL.NOP")
        for mid in range(reg_m_block):
            reg_idx = mid * reg_n_block * 2
            for nid in range(0, reg_n_block * 2, min_burst_n):
                set_fence = (
                    "s"
                    if nid == reg_n_block * 2 - min_burst_n and mid == reg_m_block - 1
                    else "-"
                )
                set_wait_fence = "w" if nid == 0 and mid == 0 else set_fence
                rst.append(
                    f"[N{set_wait_fence}--D---]      CVT.RTE rst[{reg_idx + nid}].f32, rst[{reg_idx + nid}].{compute_suffix.lower()}, {min_burst_n}"
                )

    if slice_k:
        slice_k_epilog(
            rst,
            squad_m_block,
            squad_n_block,
            slice_k_factor,
            reg_m_block,
            reg_n_block,
            slicek_smem_base,
            slice_k,
        )

    if no_batch_split_epi:
        return
    has_legacy_tensor_scale = not no_bscale and not no_ascale
    has_nvfp4_tensor_scale = mx_scale == 2
    rst.append(f"[Nsw-D---]       INT.BYP.TE p0, alpha.s32, ConstF1.s32")
    if has_legacy_tensor_scale:
        rst.append(f"[Ns--D---]     INT.BYP.TNE.AP p0, scale_a_mode.s32, ConstI1.s32")
        rst.append(f"[Ns--D---]     INT.BYP.TNE.AP p0, scale_b_mode.s32, ConstI1.s32")
    if has_nvfp4_tensor_scale:
        rst.append(
            f"[Ns--D---]     INT.BYP.TNE.AP p0, ConstI{mx_scale}.s32, ConstI2.s32"
        )
    rst.append(f"[N---D-ww]       CTRL.NOP")
    rst.append(f"[NwwwD---]       CTRL.BR.ANYP0T _, ALPHA_END")
    rst.append(f"[N---D---]       FOP.MOV s_epilog_temp, alpha")
    if has_legacy_tensor_scale:
        rst.append(f"[Ns--D---]     INT.BYP.TE p0, scale_a_mode.s32, ConstI1.s32")
        rst.append(f"[Ns--D---]     INT.BYP.TE.OP p0, scale_b_mode.s32, ConstI1.s32")
        rst.append(f"[Nw--D---]     CTRL.BR.ALLP0F _, LABEL_AMAX_ALPHA_END")
        rst.append(
            f"[Nw--D-s-]     LSU.LD.2D load_scale[0], input_a_scale[0:1], _, {float_dtype_size}, 1, 1, _, input_a_scale[0]"
        )
        rst.append(
            f"[N---D--s]     LSU.LD.2D load_scale[1], input_b_scale[0:1], _, {bscale_dtype.size}, 1, 1, _, input_b_scale[0]"
        )
        rst.append(f"[N---D-w-]     CTRL.NOP")
        rst.append(
            f"[Ns--D---]     BIT.LUT.OR.TZ p0, input_a_scale[1], input_a_scale[0]"
        )
        rst.append(f"[Ns--D---]     INT.BYP.TNE.OP p0, scale_a_mode.s32, ConstI1.s32")
        rst.append(
            f"[Ns--D---] !P0 FOP.MUL s_epilog_temp, s_epilog_temp, load_scale[0]"
        )

        rst.append(
            f"[Ns--D---]     BIT.LUT.OR.TZ p0, input_b_scale[1], input_b_scale[0]"
        )
        rst.append(f"[Ns--D--w]     INT.BYP.TNE.OP p0, scale_b_mode.s32, ConstI1.s32")
        rst.append(
            f"[Ns--D---] !P0 FOP.MUL s_epilog_temp, s_epilog_temp, load_scale[1]{bscale_suffix}"
        )
        rst.append(f"LABEL_AMAX_ALPHA_END:")
    if has_nvfp4_tensor_scale:
        rst.append(f"[Ns--D---]     INT.BYP.TE p0, ConstI{mx_scale}.s32, ConstI2.s32")
        rst.append(f"[Nw--D---]     CTRL.BR.ALLP0F _, LABEL_NVFP4_ALPHA_END")
        rst.append(
            f"[Nw--D-s-]     LSU.LD.2D load_scale[0], input_a_scale1[0:1], _, {float_dtype_size}, 1, 1, _, input_a_scale1[0]"
        )
        rst.append(
            f"[N---D--s]     LSU.LD.2D load_scale[1], input_b_scale1[0:1], _, {float_dtype_size}, 1, 1, _, input_b_scale1[0]"
        )
        rst.append(f"[N---D-ww]     CTRL.NOP")
        rst.append(
            f"[Ns--D---]     BIT.LUT.OR.TZ p0, input_a_scale1[1], input_a_scale1[0]"
        )
        rst.append(
            f"[Ns--D---] !P0 FOP.MUL s_epilog_temp, s_epilog_temp, load_scale[0]"
        )
        rst.append(
            f"[Ns--D---]     BIT.LUT.OR.TZ p0, input_b_scale1[1], input_b_scale1[0]"
        )
        rst.append(
            f"[Ns--D---] !P0 FOP.MUL s_epilog_temp, s_epilog_temp, load_scale[1]"
        )
        rst.append(f"LABEL_NVFP4_ALPHA_END:")
    rst.append(f"[N---Dw--]       CTRL.NOP")
    for reg_id in range(0, reg_m_block * reg_n_block * 2, min_burst_n):
        wait_flag = "w" if reg_id == 0 else "-"
        flag = (
            "s" if reg_id == reg_m_block * reg_n_block * 2 - min_burst_n else wait_flag
        )
        rst.append(
            f"[N{flag}--D---]      FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], s_epilog_temp, rst[{reg_id}:{reg_id + min_burst_n - 1}]"
        )
    rst.append(f"ALPHA_END:")
    if offline_reorder > 0:
        print("offline reorder no support more epilog")
        return
    if not no_ascale:
        rst.append(
            f"[Nws-D---]     BIT.LUT.OR.TZ p0, input_a_scale[1], input_a_scale[0]"
        )
        rst.append(f"[Nsw-D---]     INT.BYP.TE.OP p0, scale_a_mode.s32, ConstI1.s32")
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SCALE_A_END")
        rst.append(
            f"[Ns--D---]     INT.ADD load_scale_offset0.s32, tile_m.s32, output_m.s32"
        )
        if gmm_mode == 0:
            rst.append(
                f"[Ns--D---]       INT.MADD load_scale_offset0.s32, nr_m.s32, load_scale_offset0.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Ns--D---]     INT.MUL load_scale_offset0.s32, ConstI{float_dtype_size}.s32, load_scale_offset0.s32"
        )
        rst.append(
            f"[Nw--D-s-]     LSU.LD.2D load_scale[0], input_a_scale[0:1], load_scale_offset0, {float_dtype_size}, {reg_m_block}, {thread_in_m * 4 * float_dtype_size}, _, input_a_scale[0]"
        )
        rst.append(f"[N---Dww-]     CTRL.NOP")
        for mid in range(reg_m_block):
            for nid in range(0, reg_n_block * 2, min_burst_n):
                reg_id = mid * reg_n_block * 2 + nid
                wait_flag = "w" if reg_id == 0 else "-"
                flag = (
                    "s"
                    if mid == reg_m_block - 1 and nid == reg_n_block * 2 - min_burst_n
                    else wait_flag
                )
                rst.append(
                    f"[N{flag}--D---]        FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], load_scale[{mid}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )
        rst.append(f"SCALE_A_END:")
    if not no_bscale:
        rst.append(
            f"[Nws-D---]     BIT.LUT.OR.TZ p0, {input_b_scale_name}[1], {input_b_scale_name}[0]"
        )
        rst.append(f"[Nsw-D---]     INT.BYP.TE.OP p0, scale_b_mode.s32, ConstI1.s32")
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SCALE_B_END")
        rst.append(
            f"[Nsw-D---]     INT.ADD load_scale_offset0.s32, tile_n.s32, output_n.s32"
        )
        if bscale_group_offset:
            rst.append(
                f"[Ns--D---]       INT.MADD load_scale_offset0.s32, nr_n.s32, load_scale_offset0.s32, group_id.s32"
            )
        elif gmm_mode in (0, 5):
            rst.append(
                f"[Ns--D---]       INT.MADD load_scale_offset0.s32, nr_n.s32, load_scale_offset0.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Nws-D---]     INT.MUL load_scale_offset0.s32, ConstI{bscale_dtype.size}.s32, load_scale_offset0.s32"
        )
        for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
            rst.append(
                f"[Nww-D-o-]       LSU.LD.2D load_scale[0], {input_b_scale_name}[0:1], load_scale_offset0, {bscale_dtype.size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * bscale_dtype.size}, _, {input_b_scale_name}[0]"
            )
            rst.append(f"[N---Dw--]       CTRL.NOP")
            if nid_offset + nid_config_bst_slice < nid_config_bst:
                rst.append(
                    f"[N-s-D---]     INT.ADD load_scale_offset0.s32, load_scale_offset0.s32, ConstI{bscale_dtype.size * nid_config_bst_slice * thread_in_n}.s32"
                )
            for mid in range(reg_m_block):
                if bscale_dtype == Dtype.float:
                    for nid in range(
                        nid_offset, nid_config_bst_slice + nid_offset, min_burst_n
                    ):
                        reg_id = mid * reg_n_block * 2 + nid
                        wait_flag = "w" if reg_id == 0 else "-"
                        flag = (
                            "s"
                            if mid == reg_m_block - 1
                            and nid == nid_config_bst_slice + nid_offset - min_burst_n
                            else wait_flag
                        )
                        scale_offset_byte = (nid - nid_offset) * bscale_dtype.size
                        scale_id = scale_offset_byte // min_burst_n
                        rst.append(
                            f"[N{flag}--D---]      FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], load_scale[{scale_id}:{scale_id + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                        )
                else:
                    # TODO: opt by bst4 with mov
                    for nid in range(nid_offset, nid_config_bst_slice + nid_offset):
                        reg_id = mid * reg_n_block * 2 + nid
                        wait_flag = "w" if reg_id == 0 else "-"
                        flag = (
                            "s"
                            if mid == reg_m_block - 1
                            and nid == nid_config_bst_slice + nid_offset - 1
                            else wait_flag
                        )
                        scale_id = nid - nid_offset
                        rst.append(
                            f"[N{flag}--D---]      FOP.MUL rst[{reg_id}], load_scale[{scale_id}]{bscale_suffix}, rst[{reg_id}]"
                        )
        rst.append(f"SCALE_B_END:")
    if not no_splitk and gmm_mode == 0:
        if tme_splitk:
            rst.append(f"[Nws-D---]       INT.BYP.TLE p0, k_part.s32, ConstI1.s32")
            rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, SPLITK_END")
            rst.append(
                f"[Ns--D---]       BIT.AND.LSL splitk_offset, ConstI2, ConstI{thread_in_n - 1}, tid_in_warp"
            )
            rst.append(f"[N---D---]       FOP.MOV s_epilog_temp, ldkpart")
            rst.append(f"[N---D---]       FOP.MOV temp_s[0], k_part_buffer[0]")
            rst.append(f"[N-s-D---]       FOP.MOV temp_s[1], k_part_buffer[1]")
            rst.append(
                f"[Ns--D---]       INT.MADD splitk_offset.s32, ConstI{squad_n_block}.s32, splitk_offset.s32, squad_n_idx.s32"
            )
            rst.append(
                f"[N-w-D---]       INT.MUL s_epilog_temp.s32, ConstI{sqmma_m_block * float_dtype_size}.s32, s_epilog_temp.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.MADD output2_s.s64, ldkpart.s32, tile_n.s32, tile_m.s32"
            )
            s64_mul(
                rst,
                "output1_s",
                "kpart_batch_stride_c",
                f"{batch_reg_name}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nww-D---]       INT.MADD splitk_offset.s32, ldkpart.s32, splitk_offset.s32, output_m.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
            )
            s64_mul(
                rst,
                "output1_s",
                "output2_s",
                f"ConstI{float_dtype_size}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Ns--D--w]       BIT.ROT.LSL splitk_offset, ConstI{lg_float_dtype_size}, splitk_offset"
            )
            rst.append(
                f"[Nws-D---]       INT.ADD output1_s.s64, output1_s.s64, temp_s.s64"
            )
            rst.append(
                f"[Ns--D---]       INT.MADD splitk_flag_offset.s32, fast_xytile_ori.s32, blockidx_xy.s32, {batch_reg_name}.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.MUL splitk_flag_offset.s32, ConstI{float_dtype_size}.s32, splitk_flag_offset.s32"
            )

            rst.append(f"SPLITK_FLAG_READ:")
            rst.append(f"[N-s-D---]       INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32")
            rst.append(
                f"[NwwwD-o-]   P0  LSU.LD.2D.L2 epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset, 4, 1, 1"
            )
            rst.append(
                f"[N-s-D---]   P0  INT.BYP.TNE p0, epilog_temp.s32, split_k_id.s32"
            )
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_FLAG_READ")
            rst.append(f"[N---D---]       ASYNC.SYNC")
            rst.append(
                f"[Ns--D---]       INT.ADD epilog_temp.s32, k_part.s32, ConstI1.neg.s32"
            )
            rst.append(
                f"[Nws-Dw--]       INT.BYP.TE p0, split_k_id.s32, epilog_temp.s32"
            )
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_LAST_LOOP")
            rst.append(f"[N-s-D---]       INT.BYP.TE p0, split_k_id.s32, ConstI0.s32")
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_FIRST_LOOP")

            # mid loop case
            lms_wr_pack_element = 4
            atomic_by_tme(
                rst,
                tme_store_mutex,
                splitk_dtype,
                thread_per_block,
                shmem_tme_wb,
                smem_size,
                reg_m_block,
                reg_n_block,
                sqmma_m_block,
                sqmma_n_block,
                lms_wr_pack_element,
                squad_m_block,
                squad_n_block,
                online_reorder_oc,
                conv_mode=False,
                conv_engine_mode=False,
                ab_buffer_size=ab_buffer_size,
                debug_code=None,
                tme_shmem_base=0,
                offline_reorder=0,
                mu_arch=MuArch.PH1S,
                nid_offset_list=nid_offset_list,
                persistence_mode=False,
                split_k_wgrps=split_k_wgrps,
                split_k_mgrps=split_k_mgrps,
            )
            splitk_code_end(rst, asm_mode)

            nr_n_bst = squad_n_block // thread_in_n // 4
            rst.append(f"SPLITK_FIRST_LOOP:")
            for mid in range(reg_m_block):
                wait_tce_fence = "w" if mid == 0 else "-"
                rst.append(
                    f"[Nw--D{wait_tce_fence}o-]      LSU.ST.2D rst[{mid * reg_n_block * 2}], output1_s, splitk_offset, {float_dtype_size * 4}, {nr_n_bst}, {thread_in_n * 4 * float_dtype_size} <.L2>"
                )
                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Ns--D---]       INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                    )
            splitk_code_end(rst, asm_mode)
            rst.append(f"SPLITK_LAST_LOOP:")
            for mid in range(reg_m_block):
                wait_tce_fence = "w" if mid == 0 else "-"
                for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
                    rst.append(
                        f"[N-s-D---]       INT.ADD output2_s.s64, output1_s.s64, ConstI{nid_offset * dma_offset_stride * float_dtype_size}.s32"
                    )
                    rst.append(
                        f"[Nww-D-o-]       LSU.LD.2D.L2 load_splitk[0], output2_s, splitk_offset, {float_dtype_size * 4}, {nid_config_bst_slice // 4}, {thread_in_n * 4 * float_dtype_size}"
                    )
                    if (
                        mid != reg_m_block - 1
                        and nid_offset == nid_config_bst - nid_config_bst_slice
                    ):
                        rst.append(
                            f"[N-s-D---]     INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                        )

                    for nid in range(nid_offset, nid_offset + nid_config_bst_slice, 4):
                        reg_id = mid * reg_n_block * 2 + nid
                        fop_set_fence = (
                            "s" if nid == nid_offset + nid_config_bst_slice - 4 else "-"
                        )
                        load_split_k_nid = nid - nid_offset
                        rst.append(
                            f"[N{fop_set_fence}--D---]       FOP.ADD.BST4 rst[{reg_id}:{reg_id + 3}], load_splitk[{load_split_k_nid + 0}:{load_split_k_nid + 3}], rst[{reg_id}:{reg_id + 3}]"
                        )
            rst.append(f"SPLITK_END:")
        elif stable_splitk and atomic_bst_len == 4:
            rst.append(f"[Nws-D---]       INT.BYP.TLE p0, k_part.s32, ConstI1.s32")
            rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, SPLITK_END")
            rst.append(
                f"[Ns--D---]       BIT.AND.LSL splitk_offset, ConstI2, ConstI{thread_in_n - 1}, tid_in_warp"
            )
            rst.append(f"[N---D---]       FOP.MOV s_epilog_temp, ldkpart")
            rst.append(f"[N---D---]       FOP.MOV temp_s[0], k_part_buffer[0]")
            rst.append(f"[N-s-D---]       FOP.MOV temp_s[1], k_part_buffer[1]")
            rst.append(
                f"[Ns--D---]       INT.MADD splitk_offset.s32, ConstI{squad_n_block}.s32, splitk_offset.s32, squad_n_idx.s32"
            )
            rst.append(
                f"[N-w-D---]       INT.MUL s_epilog_temp.s32, ConstI{sqmma_m_block * float_dtype_size}.s32, s_epilog_temp.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.MADD output2_s.s64, ldkpart.s32, tile_n.s32, tile_m.s32"
            )
            s64_mul(
                rst,
                "output1_s",
                "kpart_batch_stride_c",
                f"{batch_reg_name}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nww-D---]       INT.MADD splitk_offset.s32, ldkpart.s32, splitk_offset.s32, output_m.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
            )
            s64_mul(
                rst,
                "output1_s",
                "output2_s",
                f"ConstI{float_dtype_size}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Ns--D--w]       BIT.ROT.LSL splitk_offset, ConstI{lg_float_dtype_size}, splitk_offset"
            )
            rst.append(
                f"[Nws-D---]       INT.ADD output1_s.s64, output1_s.s64, temp_s.s64"
            )
            rst.append(
                f"[Ns--D---]       INT.MADD splitk_flag_offset.s32, fast_xytile_ori.s32, blockidx_xy.s32, {batch_reg_name}.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.MUL splitk_flag_offset.s32, ConstI{float_dtype_size}.s32, splitk_flag_offset.s32"
            )

            rst.append(f"SPLITK_FLAG_READ:")
            rst.append(f"[N-s-D---]       INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32")
            rst.append(
                f"[NwwwD-o-]   P0  LSU.LD.2D.L2 epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset, 4, 1, 1"
            )
            rst.append(
                f"[N-s-D---]   P0  INT.BYP.TNE p0, epilog_temp.s32, split_k_id.s32"
            )
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_FLAG_READ")
            rst.append(f"[N---D-o-]       LSU.BARRIER.CONTEXT")
            rst.append(f"[N---D---]       ASYNC.SYNC")
            rst.append(
                f"[Ns--D---]       INT.ADD epilog_temp.s32, k_part.s32, ConstI1.neg.s32"
            )
            rst.append(
                f"[Nws-Dw--]       INT.BYP.TE p0, split_k_id.s32, epilog_temp.s32"
            )
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_LAST_LOOP")
            rst.append(f"[N-s-D---]       INT.BYP.TE p0, split_k_id.s32, ConstI0.s32")
            rst.append(f"[N-w-D---]       CTRL.BR.ANYP0T _, SPLITK_FIRST_LOOP")

            ## mid loop case
            nr_n_bst = squad_n_block // thread_in_n // 4
            for nid in range(nr_n_bst):
                st_fence = "s" if nid == nr_n_bst - 1 else "-"
                rst.append(
                    f"[N{st_fence}--D---]        INT.MADD splitk_offset_nid[{nid}].s32, ConstI{nid * 16}.s32, splitk_offset.s32, ConstI{float_dtype_size}.s32"
                )
            for mid in range(reg_m_block):
                for nid in range(nr_n_bst):
                    lsu_wait_fence = "w" if nid == 0 else "-"
                    rst.append(
                        f"[N{lsu_wait_fence}--Ds--]        LSU.ATOM_32.ADD_F _, rst[{mid * reg_n_block * 2 + nid * 4}], output1_s, splitk_offset_nid[{nid}], BL_X=16"
                    )
                rst.append(f"[N---Dww-]     CTRL.NOP")
                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Ns--D---]       INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                    )
            splitk_code_end(rst, asm_mode)
            rst.append(f"SPLITK_FIRST_LOOP:")
            for mid in range(reg_m_block):
                wait_tce_fence = "w" if mid == 0 else "-"
                rst.append(
                    f"[Nw--D{wait_tce_fence}o-]      LSU.ST.2D rst[{mid * reg_n_block * 2}], output1_s, splitk_offset, {float_dtype_size * 4}, {nr_n_bst}, {thread_in_n * 4 * float_dtype_size} <.L2>"
                )
                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Ns--D---]       INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                    )
            splitk_code_end(rst, asm_mode)
            rst.append(f"SPLITK_LAST_LOOP:")
            for mid in range(reg_m_block):
                wait_tce_fence = "w" if mid == 0 else "-"
                for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
                    rst.append(
                        f"[N-s-D---]       INT.ADD output2_s.s64, output1_s.s64, ConstI{nid_offset * dma_offset_stride * float_dtype_size}.s32"
                    )
                    rst.append(
                        f"[Nww-D-o-]       LSU.LD.2D.L2 load_splitk[0], output2_s, splitk_offset, {float_dtype_size * 4}, {nid_config_bst_slice // 4}, {thread_in_n * 4 * float_dtype_size}"
                    )
                    if (
                        mid != reg_m_block - 1
                        and nid_offset == nid_config_bst - nid_config_bst_slice
                    ):
                        rst.append(
                            f"[N-s-D---]     INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                        )

                    for nid in range(
                        nid_offset, nid_offset + nid_config_bst_slice, min_burst_n
                    ):
                        reg_id = mid * reg_n_block * 2 + nid
                        fop_set_fence = (
                            "s"
                            if nid == nid_offset + nid_config_bst_slice - min_burst_n
                            else "-"
                        )
                        load_split_k_nid = nid - nid_offset
                        rst.append(
                            f"[N{fop_set_fence}--D---]       FOP.ADD.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], load_splitk[{load_split_k_nid + 0}:{load_split_k_nid + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                        )
            rst.append(f"SPLITK_END:")
        else:
            rst.append(f"[Nws-D---]       INT.BYP.TLE p0, k_part.s32, ConstI1.s32")
            rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, SPLITK_END")
            rst.append(
                f"[Nsw-D---]       INT.MADD splitk_offset.s32, ldkpart.s32, output_n.s32, output_m.s32"
            )
            rst.append(
                f"[Nws-D--w]       BIT.ROT.LSL splitk_offset, ConstI{lg_float_dtype_size}, splitk_offset"
            )
            rst.append(f"[NswwD---]       FOP.MOV s_epilog_temp, ldkpart")
            rst.append(f"[Nws-D---]       FOP.MOV temp_s[0], k_part_buffer[0]")
            rst.append(f"[Nsw-D---]       FOP.MOV temp_s[1], k_part_buffer[1]")
            rst.append(
                f"[Nws-D---]       INT.MUL s_epilog_temp.s32, ConstI{sqmma_m_block * float_dtype_size}.s32, s_epilog_temp.s32"
            )
            rst.append(
                f"[Nsw-D---]       INT.MADD output2_s.s64, ldkpart.s32, tile_n.s32, tile_m.s32"
            )
            s64_mul(
                rst,
                "output1_s",
                "kpart_batch_stride_c",
                f"{batch_reg_name}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nsw-D---]       INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
            )
            s64_mul(
                rst,
                "output1_s",
                "output2_s",
                f"ConstI{float_dtype_size}",
                ["[Nws-D---]", "[Nsw-D---]", "[Nsw-D---]"],
                src1_64bit=False,
            )
            rst.append(
                f"[Nws-D---]       INT.ADD output1_s.s64, output1_s.s64, temp_s.s64"
            )
            rst.append(
                f"[Nsw-D---]       INT.ADD output2_s.s64, output1_s.s64, ConstI{dma_offset_stride * float_dtype_size}.s32"
            )
            rst.append(
                f"[Nsw-D---]       INT.MADD splitk_flag_offset.s32, fast_xytile_ori.s32, blockidx_xy.s32, {batch_reg_name}.s32"
            )
            rst.append(
                f"[Nsw-D---]       INT.MUL splitk_flag_offset.s32, ConstI{float_dtype_size}.s32, splitk_flag_offset.s32"
            )
            if stable_splitk:
                rst.append(f"SPLITK_FLAG_READ:")
                rst.append(
                    f"[N-s-D---]     INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32"
                )
                rst.append(
                    f"[NwwwD-o-] P0  LSU.LD.2D.L2 epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset, 4, 1, 1"
                )
                rst.append(
                    f"[N-s-D---] P0  INT.BYP.TNE p0, epilog_temp.s32, split_k_id.s32"
                )
                rst.append(f"[N-w-D---]     CTRL.BR.ANYP0T _, SPLITK_FLAG_READ")
                rst.append(f"[N---D-o-]     LSU.BARRIER.CONTEXT")
                rst.append(f"[N---D---]     ASYNC.SYNC")
                rst.append(
                    f"[Ns--D---]     INT.ADD epilog_temp.s32, k_part.s32, ConstI1.neg.s32"
                )
                rst.append(
                    f"[Nws-Dw--]     INT.BYP.TE p0, split_k_id.s32, epilog_temp.s32"
                )
                rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SPLITK_LAST_LOOP")
                rst.append(f"[Nws-D---]     INT.BYP.TE p0, split_k_id.s32, ConstI0.s32")
                rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SPLITK_FIRST_LOOP")
            else:
                rst.append(f"[N-s-Dw--]   INT.BYP.TE p0, split_k_id.s32, ConstI0.s32")
                rst.append(f"[Nww-D---]   CTRL.BR.ANYP0T _, SPLITK_FIRST_LOOP")

                rst.append(
                    f"[Ns--D---]   INT.ADD epilog_temp.s32, split_k_id.s32, ConstI1.s32"
                )
                rst.append(f"[Nws-D---]   INT.BYP.TE p0, epilog_temp.s32, k_part.s32")
                rst.append(f"[N-w-D---]   CTRL.BR.ANYP0T _, SPLITK_LAST_LOOP")

                rst.append(f"SPLITK_FLAG_READ:")
                rst.append(
                    f"[N-s-D---]     INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32"
                )
                rst.append(
                    f"[NwwwD-o-] P0  LSU.LD.2D.L2 epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset, 4, 1, 1"
                )
                rst.append(
                    f"[N-s-D---] P0  INT.BYP.TE p0, epilog_temp.s32, ConstI0.s32"
                )
                rst.append(f"[N-w-D---]     CTRL.BR.ANYP0T _, SPLITK_FLAG_READ")
                rst.append(f"[N---D---]   ASYNC.SYNC")

            ## mid loop case
            for nid in range(reg_n_block):
                st_fence = "s" if nid == reg_n_block - 1 else "-"
                rst.append(
                    f"[N{st_fence}--D---]        INT.MADD splitk_offset_nid[{nid}].s32, ConstI{nid_offset_list[nid]}.s32, splitk_offset.s32, ConstI{float_dtype_size}.s32"
                )
            for mid in range(reg_m_block):
                for nid in range(reg_n_block):
                    lsu_wait_fence = "w" if nid == 0 else "-"
                    rst.append(
                        f"[N{lsu_wait_fence}--Ds--]        LSU.ATOM_32.ADD_F _, rst[{mid * reg_n_block * 2 + nid * 2 + 0}], output1_s, splitk_offset_nid[{nid}] <.L2>"
                    )
                    rst.append(
                        f"[N---D-s-]       LSU.ATOM_32.ADD_F _, rst[{mid * reg_n_block * 2 + nid * 2 + 1}], output2_s, splitk_offset_nid[{nid}] <.L2>"
                    )
                rst.append(f"[N---Dww-]     CTRL.NOP")
                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Nw--D---]       INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                    )
                    rst.append(
                        f"[Ns--D---]       INT.ADD output2_s.s64, output2_s.s64, s_epilog_temp.s32"
                    )
            splitk_code_end(rst, asm_mode)

            rst.append(f"SPLITK_FIRST_LOOP:")
            for nid in range(reg_n_block):
                st_fence = "s" if nid == reg_n_block - 1 else "-"
                rst.append(
                    f"[N{st_fence}--D---]        INT.MADD splitk_offset_nid[{nid}].s32, ConstI{nid_offset_list[nid]}.s32, splitk_offset.s32, ConstI{float_dtype_size}.s32"
                )
            for mid in range(reg_m_block):
                for nid in range(reg_n_block):
                    lsu_wait_fence = "w" if nid == 0 else "-"
                    rst.append(
                        f"[N{lsu_wait_fence}--Ds--]        LSU.ATOM_32.XCHG _, rst[{mid * reg_n_block * 2 + nid * 2 + 0}], output1_s, splitk_offset_nid[{nid}] <.L2>"
                    )
                    rst.append(
                        f"[N---D-s-]       LSU.ATOM_32.XCHG _, rst[{mid * reg_n_block * 2 + nid * 2 + 1}], output2_s, splitk_offset_nid[{nid}] <.L2>"
                    )
                rst.append(f"[N---Dww-]     CTRL.NOP")
                if mid != reg_m_block - 1:
                    rst.append(
                        f"[Nw--D---]       INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                    )
                    rst.append(
                        f"[Ns--D---]       INT.ADD output2_s.s64, output2_s.s64, s_epilog_temp.s32"
                    )
            splitk_code_end(rst, asm_mode)

            rst.append(f"SPLITK_LAST_LOOP:")
            if not stable_splitk:
                rst.append(
                    f"[N-s-D---]     INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32"
                )
                rst.append(
                    f"[NwwwD-o-] P0  LSU.LD.2D.L2 epilog_temp, k_part_flag_ptr[0:1], splitk_flag_offset, 4, 1, 1"
                )
                rst.append(
                    f"[Ns--D---] P0  INT.ADD epilog_temp.s32, epilog_temp.s32, ConstI1.s32"
                )
                rst.append(
                    f"[Nws-D---] P0  INT.BYP.TNE p0, epilog_temp.s32, k_part.s32"
                )
                rst.append(f"[N-w-D---]   CTRL.BR.ANYP0T _, SPLITK_LAST_LOOP")
                rst.append(f"[N---D---]   ASYNC.SYNC")

            for mid in range(reg_m_block):
                wait_tce_fence = "w" if mid == 0 else "-"
                for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
                    rst.append(
                        f"[N-s-D---]       INT.ADD output2_s.s64, output1_s.s64, ConstI{nid_offset * dma_offset_stride * float_dtype_size}.s32"
                    )
                    rst.append(
                        f"[Nww-D-o-]       LSU.LD.2D.L2 load_splitk[0], output2_s, splitk_offset, {float_dtype_size}, {nid_config_bst_slice}, {thread_in_n * float_dtype_size}"
                    )
                    if (
                        mid != reg_m_block - 1
                        and nid_offset == nid_config_bst - nid_config_bst_slice
                    ):
                        rst.append(
                            f"[N-s-D---]     INT.ADD output1_s.s64, output1_s.s64, s_epilog_temp.s32"
                        )

                    for nid in range(
                        nid_offset, nid_offset + nid_config_bst_slice, min_burst_n
                    ):
                        reg_id = mid * reg_n_block * 2 + nid
                        fop_set_fence = (
                            "s"
                            if nid == nid_offset + nid_config_bst_slice - min_burst_n
                            else "-"
                        )
                        load_split_k_nid = nid - nid_offset
                        rst.append(
                            f"[N{fop_set_fence}--D---]       FOP.ADD.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], load_splitk[{load_split_k_nid + 0}:{load_split_k_nid + min_burst_n - 1}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                        )

            rst.append(f"SPLITK_END:")
    # assert output_pack_elem == 1 or output_pack_elem == 16
    if with_beta:
        load_beta_code(
            rst,
            reg_m_block,
            reg_n_block,
            None,
            squad_m_block,
            squad_n_block,
            sqmma_m_block,
            sqmma_n_block,
            output_pack_elem,
            c_dtype,
            input_c_dtype_size,
            nid_config_bst,
            nid_config_bst_slice,
            conv_mode,
            mu_arch,
            gmm_mode=gmm_mode,
        )

    lo_suffix, hi_suffix = "", ""
    if input_bias_dtype_size == 2:
        lo_suffix = ".F16.E0" if input_bias_dtype == Dtype.half else ".BF16.E0"
        hi_suffix = ".F16.E1" if input_bias_dtype == Dtype.half else ".BF16.E1"
    rst.append(f"[Nws-D---]       BIT.LUT.OR.TZ p0, input_bias[1], input_bias[0]")
    rst.append(f"[Nsw-D---]       INT.BYP.TE.OP p0, gamma.s32, ConstF0.s32")
    rst.append(f"[Nww-D---]       CTRL.BR.ANYP0T _, BIAS_END")
    rst.append(
        f"[Nsw-D---]       INT.ADD load_bias_offset0.s32, tile_n.s32, output_n.s32"
    )
    if conv_mode:
        rst.append(
            f"[Nsw-D---]     INT.MADD load_bias_offset0.s32, ocpg.s32, load_bias_offset0.s32, s_bidz.s32"
        )
    rst.append(
        f"[Nws-D---]       INT.MUL load_bias_offset0.s32, ConstI{input_bias_dtype_size}.s32, load_bias_offset0.s32"
    )
    for nid_offset in range(0, nid_config_bst, nid_config_bst_slice):
        rst.append(
            f"[Nww-D-o-]     LSU.LD.2D load_bias[0], input_bias[0:1], load_bias_offset0, {input_bias_dtype_size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * input_bias_dtype_size}, _, input_bias[0]"
        )
        if nid_offset < nid_config_bst - nid_config_bst_slice:
            rst.append(
                f"[N-s-D---]       INT.ADD load_bias_offset0.s32, load_bias_offset0.s32, ConstI{nid_config_bst_slice * thread_in_n * input_bias_dtype_size}.s32"
            )
        rst.append(f"[N---Dw--]     CTRL.NOP")
        for mid in range(reg_m_block):
            for nid in range(nid_offset, nid_config_bst_slice + nid_offset):
                reg_id = mid * reg_n_block * 2 + nid
                wait_flag = "w" if reg_id == 0 else "-"
                flag = (
                    "s"
                    if mid == reg_m_block - 1
                    and nid == nid_config_bst_slice + nid_offset - 1
                    else wait_flag
                )
                bias_offset_byte = (nid - nid_offset) * input_bias_dtype_size
                if output_pack_elem == 1 and input_bias_dtype_size == 2:
                    bias_offset_byte = bias_offset_byte * 2
                bias_id = bias_offset_byte // 4
                suffix = hi_suffix if bias_offset_byte % 4 != 0 else lo_suffix
                rst.append(
                    f"[N{flag}--D---]      FOP.FMA rst[{reg_id}], load_bias[{bias_id}]{suffix}, gamma, rst[{reg_id}]"
                )
    rst.append(f"BIAS_END:")
    if with_act_mode:
        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.Identity.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, ACT_END")
        rst.append(f"[N---Dw--]     CTRL.NOP")

        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.Relu.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, RELU_START")
        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.LeakyRelu.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, LEAKY_RELU_START")
        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.Sigmoid.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SIGMOID_START")
        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.Silu.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SILU_START")
        rst.append(
            f"[Nsw-D---]     INT.BYP.TE p0, act_mode.s32, ConstI{ActivationMode.Gelu.value}.s32"
        )
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, GELU_START")

        rst.append(f"[Nww-D---]     CTRL.BR.ALWAYS _, ACT_END")
        act_code(rst, ActivationMode.Relu, "RELU_START", reg_m_block, reg_n_block)
        act_code(
            rst, ActivationMode.LeakyRelu, "LEAKY_RELU_START", reg_m_block, reg_n_block
        )
        act_code(rst, ActivationMode.Sigmoid, "SIGMOID_START", reg_m_block, reg_n_block)
        act_code(rst, ActivationMode.Silu, "SILU_START", reg_m_block, reg_n_block)
        act_code(rst, ActivationMode.Gelu, "GELU_START", reg_m_block, reg_n_block)

        rst.append(f"ACT_END:")

    if with_amax:
        amax_code(
            rst,
            reg_m_block,
            reg_n_block,
            thread_in_m,
            thread_in_n,
            nid_offset_list,
            dma_offset_stride,
            sqmma_m_block,
            sqmma_n_block,
            offline_reorder,
            lsu_load=lsu_load,
            gmm_mode=gmm_mode,
        )

    if not no_dscale:
        rst.append(
            f"[Nws-D---]     BIT.LUT.OR.TZ p0, input_d_scale[1], input_d_scale[0]"
        )
        rst.append(f"[Nsw-D---]     INT.BYP.TE.OP p0, scale_d_mode.s32, ConstI0.s32")
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SCALE_D_PTR_END")
        rst.append(f"[Ns--D---]     INT.BYP.TE.OP p0, scale_d_mode.s32, ConstI1.s32")
        rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, SCALE_D_PTR_SCALER")
        rst.append(
            f"[Ns--D---]     INT.ADD load_scale_offset0.s32, tile_m.s32, output_m.s32"
        )
        if gmm_mode == 0:
            rst.append(
                f"[Ns--D---]       INT.MADD load_scale_offset0.s32, nr_m.s32, load_scale_offset0.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Ns--D---]     INT.MUL load_scale_offset0.s32, ConstI{float_dtype_size}.s32, load_scale_offset0.s32"
        )
        rst.append(
            f"[Nww-D-o-]     LSU.LD.2D load_scale[0], input_d_scale[0:1], load_scale_offset0, {float_dtype_size}, {reg_m_block}, {thread_in_m * 4 * float_dtype_size}, _, input_d_scale[0]"
        )
        for i in range(0, reg_m_block, 4):
            fence = "s" if i == max(0, reg_m_block - 4) else "-"
            rst.append(
                f"[N{fence}--D---]     AF32.RCP.BST4 load_scale[{i}], load_scale[{i}]"
            )
        rst.append(f"[N---Dw--]     CTRL.NOP")

        min_burst_n = min(4, reg_n_block * 2)
        for mid in range(reg_m_block):
            for nid in range(0, reg_n_block * 2, min_burst_n):
                reg_id = mid * reg_n_block * 2 + nid
                wait_flag = "w" if reg_id == 0 else "-"
                flag = (
                    "s"
                    if mid == reg_m_block - 1 and nid == reg_n_block * 2 - min_burst_n
                    else wait_flag
                )
                rst.append(
                    f"[N{flag}--D---]        FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], load_scale[{mid}], rst[{reg_id}:{reg_id + min_burst_n - 1}]"
                )
        rst.append(f"[Nww-D---]     CTRL.BR.ALWAYS _, SCALE_D_PTR_END")
        rst.append(f"SCALE_D_PTR_SCALER:")
        rst.append(
            f"[N---D-o-]     LSU.LD.2D load_scale[0], input_d_scale[0:1], _, {float_dtype_size}, 1, 1, _, input_d_scale[0]"
        )
        rst.append(f"[Ns--D---]     AF32.RCP s_epilog_temp, load_scale[0]")
        rst.append(f"[N---Dw--]     CTRL.NOP")
        for reg_id in range(0, reg_m_block * reg_n_block * 2, min_burst_n):
            wait_flag = "w" if reg_id == 0 else "-"
            flag = (
                "s"
                if reg_id == reg_m_block * reg_n_block * 2 - min_burst_n
                else wait_flag
            )
            rst.append(
                f"[N{flag}--D---]      FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], s_epilog_temp, rst[{reg_id}:{reg_id + min_burst_n - 1}]"
            )
        rst.append(f"SCALE_D_PTR_END:")

    rst.append(f"[Ns--D---]     INT.BYP.TE p0, rcp_scale_o, ConstF1")
    rst.append(f"[Nw--D---]         CTRL.BR.ANYP0T _, SCALE_D_SCALAR_END")
    rst.append(f"[N---Dw--]       CTRL.NOP")
    for reg_id in range(0, reg_m_block * reg_n_block * 2, min_burst_n):
        wait_flag = "w" if reg_id == 0 else "-"
        flag = (
            "s" if reg_id == reg_m_block * reg_n_block * 2 - min_burst_n else wait_flag
        )
        rst.append(
            f"[N{flag}--D---]        FOP.MUL.BST{min_burst_n} rst[{reg_id}:{reg_id + min_burst_n - 1}], rcp_scale_o, rst[{reg_id}:{reg_id + min_burst_n - 1}]"
        )
    rst.append(f"SCALE_D_SCALAR_END:")


def store_in_next_mainloop(
    rst,
    output_pack_elem,
    c_dtype: Dtype,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    nid_offset_list,
    dma_offset_stride,
    conv_mode=False,
    arch: MuArch = MuArch.PH1,
    mov_output_to_temp=False,
    store_in_main_loop=False,
    debug_code=None,
    nr_store_reg=8,
    group_gemm_mode=0,
):
    input_c_dtype_size = c_dtype.value.dsize
    nr_elem_reg = 4 // input_c_dtype_size
    thread_in_n = sqmma_n_block // 2
    fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, atomic_op = (
        get_io_dtype(input_c_dtype_size, c_dtype)
    )
    temp_fma_suffix_lo, temp_fma_suffix_hi = fma_suffix_lo, fma_suffix_hi
    max_elem_merge = 4

    nr_m_in_group = "nr_m"
    if group_gemm_mode == 1:
        nr_m_in_group = "group_nr_m_max"

    if mov_output_to_temp:
        rst.append(
            f"[N---D---]     INT.ADD tile_m_remain, tile_m.neg.s32, {nr_m_in_group}.s32"
        )
        rst.append(f"[N---D---]     FOP.MOV temp_store_cnt, ConstI0")
        rst.append(
            f"[NwwwD---]     INT.ADD output_offset0.s32, output_offset0.s32, ConstI{input_c_dtype_size * thread_in_n * nr_store_reg}.neg.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.ADD temp_store_next_line.s32, output_temp.s32, ConstI{input_c_dtype_size * thread_in_n * reg_n_block * 2}.neg.s32"
        )
        rst.append(
            f"[Nsw-D---]     INT.ADD output_offset0.s32, output_offset0.s32, temp_store_next_line.neg.s32"
        )
        rst.append(f"[N---Dw--]     CTRL.NOP")
        for mid in range(reg_m_block):
            for nid in range(0, reg_n_block, 2):
                reg_idx = mid * reg_n_block * 2 + nid * 2
                fence = (
                    "s" if mid == reg_m_block - 1 and nid == reg_n_block - 2 else "-"
                )
                output_pack_reg = format_slice(
                    reg_idx // nr_elem_reg,
                    (reg_idx + max_elem_merge - 1) // nr_elem_reg,
                )
                rst.append(
                    f"[N--{fence}D---]       FOP.ADD.BST4 temp_store[{output_pack_reg}]{temp_fma_suffix_lo}, rst[{reg_idx}:{reg_idx + max_elem_merge - 1}], ConstF0"
                )
    if store_in_main_loop:

        def gen_mainloop_store_code(rst, fix_next_store=False):
            n_store_cnt = reg_n_block * 2 // nr_store_reg
            assert n_store_cnt & (n_store_cnt - 1) == 0
            lg_n_store_cnt = int(math.log2(n_store_cnt))

            common_calc_label = f"LOOP_STORE_UPDATE{'_FIX' if fix_next_store else ''}"
            end_label = f"LOOP_STORE_END_LABEL{'_FIX' if fix_next_store else ''}"
            store_block_byte = (12 * nr_store_reg + 16) // 4
            rst.append(
                f"[Nws-D---]       INT.BYP.TL p0, temp_store_cnt.s32, ConstI{reg_m_block * reg_n_block * 2 // nr_store_reg}.s32"
            )
            if fix_next_store:
                rst.append(f"[N-w-D---]     CTRL.BR.ALLP0F _, {end_label}")
                rst.append("LOOP_STORE_LABEL:")
                if arch == MuArch.PH1S:
                    rst.append(
                        f"[Ns--D---]       INT.MADD pc_temp.s32, ConstI{store_block_byte}.s32, ConstI{1}.s32, temp_store_cnt.s32"
                    )
                else:
                    # register reuse to enable store in next loop and beta/gamma simutaineously
                    rst.append(f"[Ns--D---]       FOP.MOV pc_temp, temp_store_cnt")
                    rst.append(
                        f"[Ns--D---]       INT.MADD pc_temp.s32, ConstI{store_block_byte}.s32, ConstI{1}.s32, pc_temp.s32"
                    )
            else:
                if arch == MuArch.PH1S:
                    rst.append(
                        f"[Ns--D---]       INT.MADD pc_temp.s32, ConstI{store_block_byte}.s32, ConstI{1}.s32, temp_store_cnt.s32"
                    )
                else:
                    rst.append(f"[Ns--D---]       FOP.MOV pc_temp, temp_store_cnt")
                    rst.append(
                        f"[Ns--D---]       INT.MADD pc_temp.s32, ConstI{store_block_byte}.s32, ConstI{1}.s32, pc_temp.s32"
                    )
                rst.append(f"[N-w-D---]     CTRL.BR.ALLP0F _, {end_label}")
            rst.append(
                f"[Ns--D---]       BIT.ROT.LSR output_temp, ConstI{lg_n_store_cnt}, temp_store_cnt"
            )
            rst.append(f"[N---D-w-]       CTRL.NOP")
            rst.append(
                f"[Ns--D---]       INT.MADD output_temp.s32,  ConstI{sqmma_m_block}.s32, output_m, output_temp.s32"
            )
            rst.append(
                f"[N-s-D---]       BIT.LUT.AND.TZ p0, ConstI{(reg_n_block * 2 // nr_store_reg - 1)}, temp_store_cnt"
            )

            rst.append(
                f"[N--sD---]       INT.ADD output_offset0.s32, output_offset0.s32, ConstI{input_c_dtype_size * thread_in_n * nr_store_reg}.s32"
            )
            rst.append(f"[Nw--D---]       CTRL.BRSR pc_temp")
            for mid in range(reg_m_block):
                for nid in range(0, reg_n_block, nr_store_reg // 2):
                    reg_idx = mid * reg_n_block * 2 + nid * 2
                    for i in range(nr_store_reg):
                        suffix = (
                            temp_fma_suffix_lo if i % 2 == 0 else temp_fma_suffix_hi
                        )
                        fence = "s" if i == nr_store_reg - 1 else "-"
                        rst.append(
                            f"[N{fence}--D---]       FOP.MOV lsu_store_buff[{i}]{fma_suffix_lo}, temp_store[{(reg_idx + i) // nr_elem_reg}]{suffix}"
                        )
                    rst.append(
                        f"[N---D---]       CTRL.BR.ALWAYS _, {common_calc_label}"
                    )

            rst.append(f"{common_calc_label}:")

            rst.append(
                f"[N-wsD---]   P0  INT.ADD output_offset0.s32, output_offset0.s32, temp_store_next_line.s32"
            )
            rst.append(
                f"[N-swD---]     INT.BYP.TL p0, output_temp.s32, tile_m_remain.s32"
            )
            rst.append(
                f"[NwwwD-s-]   P0  LSU.ST.2D.L2 lsu_store_buff[0], lsu_store_ptr, output_offset0, {input_c_dtype_size}, {nr_store_reg}, {input_c_dtype_size * thread_in_n}"
            )
            rst.append(
                f"[Ns--D-w-]       INT.ADD temp_store_cnt.s32, temp_store_cnt.s32, ConstI{1}.s32"
            )
            if fix_next_store:
                rst.append(
                    f"[Nws-D---]     INT.BYP.TL p0, temp_store_cnt.s32, ConstI{reg_m_block * reg_n_block * 2 // nr_store_reg}.s32"
                )
                rst.append(f"[Nww-D---]     CTRL.BR.ANYP0T _, LOOP_STORE_LABEL")

            rst.append(f"{end_label}:")

        return gen_mainloop_store_code


def output_perchannel_quant(
    rst: list,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    group_gemm_mode=0,
    nr_m_block_unalign=False,
    no_batch_split_epi=False,
):
    rst.append(";per_channel_quant")

    import numpy as np
    import torch

    rst.append(f"; REDUCE ABS MAX")
    fma_suffix_lo_out = ""
    rst.append(f"[N-s-D---]    INT.ADD  remain_n.s32, nr_n.s32, output_n.neg.s32")
    rst.append(f"[Nsw-D---]    INT.ADD  remain_n.s32, remain_n.s32, tile_n.neg.s32")
    rst.append(f"[Nws-D---]    INT.BYP.TG p0, remain_n.s32, ConstI{0}.s32")
    rst.append(f"[N-w-D---]    CTRL.BR.ALLP0F _, OUTPUT_QUANT_END")
    rst.append("[N---Dw--]        CTRL.NOP")
    for mid in range(reg_m_block):
        reg_idx = mid * reg_n_block * 2
        fence = "w" if mid == 0 else "-"
        rst.append(
            f"[N--{fence}D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[8:11], rst[{reg_idx + 0}:{reg_idx + 3}]{fma_suffix_lo_out}.abs, rst[{reg_idx + 4}:{reg_idx + 7}]{fma_suffix_lo_out}.abs"
        )
        rst.append(
            f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[12:15], rst[{reg_idx + 8}:{reg_idx + 11}]{fma_suffix_lo_out}.abs, rst[{reg_idx + 12}:{reg_idx + 15}]{fma_suffix_lo_out}.abs"
        )

        rst.append(
            f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[8:11], load_scale[8:11], load_scale[12:15]"
        )
        rst.append(
            f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 load_scale[8:9], load_scale[8:9], load_scale[10:11]"
        )
        rst.append(
            f"[Ns--D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST load_scale[{mid}], load_scale[8], load_scale[9]"
        )

    rst.append(f"[N---D---]    FOP.SWPX.BST4 load_scale[8:11], load_scale[0:3]")
    rst.append(f"[N---D---]    FOP.SWPX.BST4 load_scale[12:15], load_scale[4:7]")
    rst.append(
        f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[8:11], load_scale[0:3]"
    )
    rst.append(
        f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[4:7], load_scale[12:15], load_scale[4:7]"
    )

    rst.append(f"[N---D---]    FOP.SWPY.BST4 load_scale[8:11], load_scale[0:3]")
    rst.append(f"[N---D---]    FOP.SWPY.BST4 load_scale[12:15], load_scale[4:7]")
    rst.append(
        f"[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[8:11], load_scale[0:3]"
    )
    rst.append(
        f"[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[4:7], load_scale[12:15], load_scale[4:7]"
    )
    rst.append(f"[Nw-wD---]    SHUFFLE.BFLY load_scale8, load_scale0, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale9, load_scale1, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale10, load_scale2, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale11, load_scale3, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale12, load_scale4, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale13, load_scale5, 4, 31")
    rst.append(f"[N---D---]    SHUFFLE.BFLY load_scale14, load_scale6, 4, 31")
    rst.append(f"[N--sD---]    SHUFFLE.BFLY load_scale15, load_scale7, 4, 31")
    rst.append(
        f"[N--wD-w-]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[0:3], load_scale[8:11]"
    )
    rst.append(
        f"[N---D-w-]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[4:7], load_scale[4:7], load_scale[12:15]"
    )

    eps = np.float32(1e-12).view("uint32")
    finfo = torch.finfo(torch.float8_e4m3fn)  # e4m3?
    finfomax = np.float32(finfo.max).view("uint32")
    finfomin = np.float32(finfo.min).view("uint32")
    rst.append(
        f"[N-w-D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[0:3], load_scale[0:3], ConstI{eps}"
    )
    rst.append(
        f"[Ns--D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 load_scale[4:7], load_scale[4:7], ConstI{eps}"
    )
    rst.append(f"[Nw--D---]    AF32.RCP.BST4 load_scale[0:3], load_scale[0:3]")
    rst.append(f"[N-s-D---]    AF32.RCP.BST4 load_scale[4:7], load_scale[4:7]")
    rst.append(
        f"[N-w-D---]    FOP.MUL.BST4 load_scale[0:3], load_scale[0:3], ConstI{finfomax}"
    )
    rst.append(
        f"[N---D---]    FOP.MUL.BST4 load_scale[4:7], load_scale[4:7], ConstI{finfomax}"
    )

    rst.append("; per_channel scale")

    for mid in range(reg_m_block):
        for nid in range(0, reg_n_block * 2, 4):
            reg_idx = mid * reg_n_block * 2 + nid
            fence = (
                "s" if mid == reg_m_block - 1 and nid == reg_n_block * 2 - 4 else "-"
            )
            rst.append(
                f"[N{fence}--D---]   FOP.MUL.BST4 rst[{reg_idx}:{reg_idx + 3}], rst[{reg_idx}:{reg_idx + 3}]{fma_suffix_lo_out}, load_scale[{mid}]"
            )
    rst.append(f"[Nws-D---]    AF32.RCP.BST4 output_scale_regs[0:3], load_scale[0:3]")
    rst.append(f"[Nsw-D---]    AF32.RCP.BST4 output_scale_regs[4:7], load_scale[4:7]")

    nr_m_in_group = "nr_m"
    batch_reg_name = "batch_id"
    if group_gemm_mode in (1, 3, 4, 5):
        nr_m_in_group = "group_nr_m_max"
    elif group_gemm_mode == 2 or group_gemm_mode == 6:
        batch_reg_name = "group_id"
    if group_gemm_mode in (4, 5):
        if nr_m_block_unalign:
            # the last squad(int m direct) should write fewer regs
            # remain_m = min(tile_m+blk_m, nr_m, group_nr_m_max) - output_m
            rst.append(
                f"[Nws-D---]   INT.ADD remain_m.s32, ConstI{nr_m_block}.s32, tile_m.s32"
            )
            rst.append(
                f"[Nsw-D---]   INT.BYP.TLE.TRB remain_m.s32, remain_m.s32, nr_m.s32.BYP0"
            )
            rst.append(
                f"[Nws-D---]       INT.BYP.TLE.TRB remain_m.s32, remain_m.s32, group_nr_m_max.s32.BYP0"
            )
            rst.append(
                f"[Nww-D---]       INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
            )
        else:
            rst.append(
                f"[Nws-D---]       INT.BYP.TLE.TRB remain_m.s32, nr_m.s32, group_nr_m_max.s32.BYP0"
            )
            rst.append(
                f"[Nww-D---]       INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
            )
    else:
        if nr_m_block_unalign:
            # remain_m = min(tile_m+blk_m, nr_m) - output_m
            rst.append(
                f"[Ns--D---]       INT.ADD remain_m.s32, ConstI{nr_m_block}.s32, tile_m.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.BYP.TLE.TRB remain_m.s32, nr_m.s32, remain_m.s32.BYP0"
            )
            rst.append(
                f"[Ns--D---]       INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
            )
        else:
            rst.append(
                f"[Nsw-D---]       INT.ADD  remain_m.s32, {nr_m_in_group}.s32, output_m.neg.s32"
            )

    if (
        ((not no_batch_split_epi) and group_gemm_mode == 0)
        or group_gemm_mode == 2
        or group_gemm_mode == 6
    ):
        rst.append(f"[Nws-D---]   INT.ADD  remain_n.s32, nr_n.s32, ConstI{127}.s32")
        rst.append(f"[Nsw-D---]   BIT.ROT.LSR remain_n, ConstI{7}, remain_n")
        rst.append(f"[Nws-D---]   INT.MUL  output2_s[0:1].u64, nr_m.u32, remain_n.u32")
        rst.append(
            f"[Nsw-D---]     INT.MUL  output1_s[0:1].u64, output2_s[0].u32, {batch_reg_name}[0].u32"
        )
        rst.append(
            f"[Nws-D---]     INT.MADD  output1_s[1].u32, output2_s[1].u32, output1_s[1].u32, {batch_reg_name}[0].u32"
        )
    rst.append(f"[N--sD---]       FOP.MOV.BST2  temp_s[0:1], amax_ptr[0:1]")
    rst.append(f"[Nw--D---]       INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32")
    # calc output1_s / 128

    rst.append(f"[Nws-D---]   INT.ADD remain_n, ConstI{127}.s32, ldc.s32")
    rst.append(f"[Ns--D---]   BIT.ROT.LSR output_temp, ConstI{7}, tile_n")
    rst.append(f"[Nsw-D---]   BIT.ROT.LSR remain_n, ConstI{7}, remain_n")
    rst.append(
        f"[Nws-D---]       INT.MADD output2_s.s64, remain_n.s32, output_temp.s32, tile_m.s32"
    )
    rst.append(
        f"[Nsw-D---]       INT.MUL  output_temp.s32, ConstI{sqmma_m_block * 4}.s32, remain_n.s32"
    )

    if (
        (not no_batch_split_epi and group_gemm_mode == 0)
        or group_gemm_mode == 2
        or group_gemm_mode == 6
    ):
        rst.append(
            f"[N-s-D---]     INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
        )
    rst.append(
        f"[Nws-D---]       INT.MUL output1_s[0:1].u64, output2_s[0].u32, ConstI{4}.u32"
    )
    rst.append(
        f"[Nsw-D---]       INT.MADD remain_n.s32, remain_n.s32, squad_n_idx.s32, output_m.s32"
    )
    rst.append(
        f"[NwwsD---]       BIT.ROT.LSL remain_n, ConstI{2}, remain_n"
    )  # * size(float)

    for mid in range(reg_m_block):
        fence = "w" if mid == 0 else "-"
        fence = "s" if mid == reg_m_block - 1 else fence
        if mid == max(0, reg_m_block - 2):
            rst.append(
                f"[N-s-D---]       INT.MADD output1_s[1].s32, output2_s[1].s32, output1_s[1].s32, ConstI{4}.s32"
            )
        rst.append(
            f"[N--{fence}D---]       INT.MADD output_offset{mid}.s32, ConstI{mid}.s32, remain_n.s32, output_temp.s32"
        )
    rst.append(f"[N-s-D---]       INT.ADD lsu_store_ptr.s64, output1_s.s64, temp_s.s64")
    rst.append(f"[Ns--D---]   BIT.LUT.AND.TZ p0, ConstI{7}, tid_in_warp")

    for mid in range(reg_m_block):
        rst.append(
            f"[Nws-D---]     INT.BYP.TG.AP p0, remain_m.s32, ConstI{mid * sqmma_m_block}.s32"
        )
        rst.append(
            f"[NswwD---] P0 LSU.ST.2D.L2 output_scale_regs[{mid}], lsu_store_ptr, output_offset[{mid}], 4, 1, 64"
        )
    rst.append(f"[N---Dw--]  CTRL.NOP")
    rst.append(f"OUTPUT_QUANT_END:")


def output_by_reg(
    rst: list,
    output_pack_elem,
    c_dtype: Dtype,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    nid_offset_list,
    dma_offset_stride,
    conv_mode=False,
    arch: MuArch = MuArch.PH1,
    debug_code=None,
    offline_reorder=0,
    no_batch_split_epi=False,
    inline_code_end=None,
    lsu_store_mutex=False,
    store_in_nxt_loop=False,
    group_gemm_mode=0,
    nr_n_block=None,
    nr_m_block=None,
    thread_per_block=None,
    nr_n_squad=None,
    nr_n_block_unalign=False,
    nr_m_block_unalign=False,
    need_nr_n_align=False,
    skip_offset_update=False,
    lsu_robust_store=False,
    is_output_offset_trans=False,
    squad_n_block=0,
    nr_store_reg=8,
    quant_output=False,
    conv_engine_warp_ow=None,
    reuse_output_offset_regs=False,
):
    fix_nr_store_reg = 8
    input_c_dtype_size = c_dtype.value.dsize
    nr_elem_reg = 4 // input_c_dtype_size
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    conv_engine_remain = conv_engine_warp_ow is not None

    fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, atomic_op = (
        get_io_dtype(input_c_dtype_size, c_dtype)
    )
    fp8_output = c_dtype in (Dtype.fp8_e4m3, Dtype.fp8_e5m2)

    # output_base = tile_m * oc + tile_n
    # output_m = (squad_m_idx * warp_m + tid_in_warp / 8 + warp_id % 4 * 4)
    # output_n = (squad_n_idx * warp_n) + tid_in_warp % 8
    # {self.dtype}* output_warp = output_base + output_m * ld_c + output_n
    # pragma unroll
    # for(int mid=0; mid < block_m/16; ++mid)
    # pragma unroll
    # for(int nid=0; nid < block_n/16; ++nid){{
    # output_warp[mid * 16 * nr_n + nid * 16 + 0] = rst[mid * warp_n/16 * 2 + nid * 2 + 0];
    # output_warp[mid * 16 * nr_n + nid * 16 + 8] = rst[mid * warp_n/16 * 2 + nid * 2 + 1];
    # }}
    # debug_code(rst, 'output_offset_base', 1)
    if quant_output:
        output_perchannel_quant(
            rst, reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block
        )
    nr_m_in_group = "nr_m"
    batch_reg_name = "batch_id"
    if group_gemm_mode in (1, 3, 4, 5):
        nr_m_in_group = "group_nr_m_max"
    elif group_gemm_mode == 2 or group_gemm_mode == 6:
        batch_reg_name = "group_id"
    if skip_offset_update and not fp8_output:
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block - 1) * sqmma_m_block}.s32"
        )
    else:
        if group_gemm_mode in (4, 5):
            if nr_m_block_unalign:
                # the last squad(int m direct) should write fewer regs
                # remain_m = min(tile_m+blk_m, nr_m, group_nr_m_max) - output_m
                rst.append(
                    f"[Nws-D---]   INT.ADD remain_m.s32, ConstI{nr_m_block}.s32, tile_m.s32"
                )
                rst.append(
                    f"[Nsw-D---]   INT.BYP.TLE.TRB remain_m.s32, remain_m.s32, nr_m.s32.BYP0"
                )
                rst.append(
                    f"[Nws-D---]     INT.BYP.TLE.TRB remain_m.s32, remain_m.s32, group_nr_m_max.s32.BYP0"
                )
                rst.append(
                    f"[Nww-D---]     INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
                )
            else:
                rst.append(
                    f"[Nws-D---]     INT.BYP.TLE.TRB remain_m.s32, nr_m.s32, group_nr_m_max.s32.BYP0"
                )
                rst.append(
                    f"[Nww-D---]     INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
                )
        else:
            # if conv_engine_warp_ow:
            #   rst.append(f'[Nsw-D---]       BIT.AND.LSL  output_temp, ConstI{lg_thread_in_m}, ConstI3, warp_idx')
            #   rst.append(f'[Nws-D---]       INT.MADD  output_idxs[0].s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32')
            #   rst.append(f'[Nsw-D---]       INT.ADD  output_idxs[1].s32, tow.s32, output_temp_tme0.s32')
            #   pass
            # el
            if nr_m_block_unalign:
                # remain_m = min(tile_m+blk_m, nr_m) - output_m
                rst.append(
                    f"[Ns--D---]     INT.ADD remain_m.s32, ConstI{nr_m_block}.s32, tile_m.s32"
                )
                rst.append(
                    f"[Ns--D---]     INT.BYP.TLE.TRB remain_m.s32, nr_m.s32, remain_m.s32.BYP0"
                )
                rst.append(
                    f"[Ns--D---]     INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
                )
            else:
                rst.append(
                    f"[Nww-D---]     INT.ADD  remain_m.s32, {nr_m_in_group}.s32, output_m.neg.s32"
                )
        if conv_engine_warp_ow:
            ## remain_p = oh - toh
            ## remain_q = ow - (tow + tid_in_squad // thread_in_n)
            ## conv_engine_output : tile_m // 16 * ow * oc + tile_m % 16 * oc
            rst.append(
                f"[Ns--D---]       BIT.AND.LSR  remain_q, ConstI{lg_thread_in_n}, ConstI127, threadIdx_x"
            )
            rst.append(f"[N-s-D---]       INT.ADD  remain_p.s32, oh.s32, toh.neg.s32")
            rst.append(f"[Ns--D---]       INT.ADD  remain_q.s32, remain_q.s32, tow.s32")
            rst.append(
                f"[N-s-D---]       INT.MADD output2_s[0].s32, oc.s32, tile_n.s32, tow.s32"
            )
            rst.append(
                f"[N---D---]       INT.MUL  output_temp.s32, oh_stride.s32, ConstI{input_c_dtype_size}.s32"
            )
            rst.append(
                f"[Nw--D---]       INT.ADD  remain_q.s32, ow.s32, remain_q.neg.s32"
            )
            rst.append(
                f"[N-s-D---]       INT.MADD output2_s[0].s32, oh_stride.s32, output2_s[0].s32, toh.s32"
            )
            rst.append(
                f"[Ns--D---]       INT.ADD  remain_n.s32, ocpg.s32, output_n.neg.s32"
            )
            rst.append(
                f"[N-s-D---]       INT.MADD output2_s[0:1].s64, n_stride.s32, output2_s[0].s32, tn.s32"
            )

        elif conv_mode:
            rst.append(
                f"[Ns--D---]       INT.ADD  remain_n.s32, ocpg.s32, output_n.neg.s32"
            )
            rst.append(
                f"[N-s-D---]       INT.MADD output2_s.s64, oc.s32, tile_n.s32, tile_m.s32"
            )
            rst.append(f"[N---D---]       FOP.MOV  output_temp, oc")
        else:
            if (
                ((not no_batch_split_epi) and group_gemm_mode == 0)
                or group_gemm_mode == 2
                or group_gemm_mode == 6
            ):
                rst.append(
                    f"[N---D---]     INT.MUL  output1_s[0:1].u64, batch_stride_c[0].u32, {batch_reg_name}[0].u32"
                )
            if nr_n_block_unalign:
                # the last squad(int n direct) should write fewer regs
                rst.append(
                    f"[Ns--D---]     INT.ADD remain_n.s32, ConstI{nr_n_block}.s32, tile_n.s32"
                )
                rst.append(
                    f"[Ns--D---]     INT.BYP.TLE.TRB remain_n.s32, nr_n.s32, remain_n.s32.BYP0"
                )
                ## remain_n = min(tile_n+blk_n, nr_n) - output_n
                rst.append(
                    f"[Ns--D---]     INT.ADD  remain_n.s32, remain_n.s32, output_n.neg.s32"
                )
            else:
                rst.append(
                    f"[Ns--D---]     INT.ADD  remain_n.s32, nr_n.s32, output_n.neg.s32"
                )
            if is_output_offset_trans:
                rst.append(
                    f"[Nws-D---]     INT.MADD output_offset0.s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32"
                )
                fc = AutoNFence("sw")
                rst.extend(
                    fast_divmod(
                        "output_offset2",
                        "output_offset3",
                        f"output_offset0",
                        "fast_out_trans_ori",
                        "fast_out_trans_mul",
                        "fast_out_trans_sft",
                        fc,
                        arch=arch,
                        asm_mode=AsmMode.musaasm,
                        temp_div="temp_s",
                        divisor_no_one=True,
                    )
                )
                rst.append(
                    f"[Nsw-D---]     INT.MADD output_offset3.s64, ldc.s32, output_offset3.s32, tile_m.s32"
                )
                rst.append(
                    f"[Nws-D---]     INT.MADD output2_s.s64, out_trans_stride.s32, output_offset3.s32, output_offset2.s32"
                )
            else:
                rst.append(
                    f"[N-s-D---]     INT.MADD output2_s.s64, ldc.s32, tile_n.s32, tile_m.s32"
                )
            rst.append(f"[N---D---]       FOP.MOV  output_temp, ldc")
        rst.append(f"[N---D---]     FOP.MOV  temp_s[0], output_ptr[0]")
        rst.append(f"[N--sD---]     FOP.MOV  temp_s[1], output_ptr[1]")
        rst.append(
            f"[Nw--D---]     INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32"
        )
        if (
            (not conv_mode and not no_batch_split_epi and group_gemm_mode == 0)
            or group_gemm_mode == 2
            or group_gemm_mode == 6
        ):
            rst.append(
                f"[N-s-D---]       INT.MADD output1_s[1].s32, batch_stride_c[1].s32, output1_s[1].s32, {batch_reg_name}[0].s32"
            )
        rst.append(
            f"[Ns--D---]     INT.ADD  remain_n.s32, remain_n.s32, tile_n.neg.s32"
        )
        if not conv_engine_warp_ow:
            rst.append(
                f"[N--sD---]       INT.MUL  output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32"
            )

        if (
            (not no_batch_split_epi and group_gemm_mode == 0 and not conv_mode)
            or group_gemm_mode == 2
            or group_gemm_mode == 6
        ):
            rst.append(
                f"[N-s-D---]       INT.ADD output2_s.s64, output2_s.s64, output1_s.s64"
            )
        if not store_in_nxt_loop:
            rst.append(
                f"[Ns--D---]       INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block - 1) * sqmma_m_block}.s32"
            )
        rst.append(
            f"[N-s-D---]     INT.MUL output1_s[0:1].u64, output2_s[0].u32, ConstI{input_c_dtype_size}.u32"
        )

        if reuse_output_offset_regs:
            rst.append(
                f"[N-s-D---]       INT.MADD output1_s[1].s32, output2_s[1].s32, output1_s[1].s32, ConstI{input_c_dtype_size}.s32"
            )
        else:
            for mid in range(reg_m_block):
                fence = "w" if mid == 0 else "-"
                fence = "s" if mid == reg_m_block - 1 else fence
                if mid == max(0, reg_m_block - 2):
                    rst.append(
                        f"[N-s-D---]       INT.MADD output1_s[1].s32, output2_s[1].s32, output1_s[1].s32, ConstI{input_c_dtype_size}.s32"
                    )
                rst.append(
                    f"[N--{fence}D---]       INT.MADD output_offset{mid}.s32, ConstI{mid}.s32, output_offset_base.s32, output_temp.s32"
                )
        rst.append(
            f"[N-s-D---]     INT.ADD lsu_store_ptr.s64, output1_s.s64, temp_s.s64"
        )

        if store_in_nxt_loop:
            store_in_loop_end_label = "STORE_IN_LOOP_END"
            if no_batch_split_epi:
                rst.append(
                    f"[Ns--D---]     INT.ADD temp_s0.s32, tile_n.s32, ConstI{nr_n_block}.s32"
                )
                rst.append(
                    f"[N-s-D---]     INT.BYP.TL p0, blockidx_xyz_tme.s32, total_tile.s32"
                )
                rst.append(f"[Nsw-D---]     INT.BYP.TLE.AP p0, temp_s0.s32, nr_n.s32")
                rst.append(
                    f"[Nww-D---]     CTRL.BR.ALLP0F _, {store_in_loop_end_label}"
                )
            else:
                rst.append(
                    f"[Ns--D---]     INT.ADD temp_s0.s32, tile_n.s32, ConstI{nr_n_block}.s32"
                )
                rst.append(
                    f"[N-s-D---]     INT.ADD  s_epilog_temp.s32, blockidx_xyz.s32, gridDim_x.s32"
                )
                rst.append(
                    f"[N-s-D---]     INT.BYP.TL p0, s_epilog_temp.s32, total_tile.s32"
                )
                rst.append(f"[Nsw-D---]     INT.BYP.TLE.AP p0, temp_s0.s32, nr_n.s32")
                rst.append(
                    f"[Nww-D---]     CTRL.BR.ALLP0F _, {store_in_loop_end_label}"
                )
                pass
            store_in_next_mainloop(
                rst,
                output_pack_elem,
                c_dtype,
                reg_m_block,
                reg_n_block,
                sqmma_m_block,
                sqmma_n_block,
                nid_offset_list,
                dma_offset_stride,
                conv_mode,
                arch,
                mov_output_to_temp=True,
                nr_store_reg=nr_store_reg,
                group_gemm_mode=group_gemm_mode,
            )
            code_end(rst, inline_code_end=inline_code_end)
            rst.append(f"{store_in_loop_end_label}:")
            rst.append(
                f"[Ns--D---]       INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block - 1) * sqmma_m_block}.s32"
            )

    if conv_engine_remain:
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE p0, remain_p.s32, ConstI{128 // conv_engine_warp_ow - 1}.s32"
        )
        rst.append(f"[Ns--D---]     INT.BYP.TLE.OP p0, remain_q.s32, ConstI{1 - 1}.s32")
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE.OP p0, remain_n.s32, ConstI{(reg_n_block - 1) * sqmma_n_block + sqmma_n_block // 2}.s32"
        )
    elif offline_reorder > 0:
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32"
        )
    else:
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE.OP p0, remain_n.s32, ConstI{(reg_n_block - 1) * sqmma_n_block + sqmma_n_block // 2}.s32"
        )
    # debug_code(rst, 'remain_p', 2)

    if lsu_robust_store:
        # TODO(jialing.you): following code is for gm 5, other configs are not supported
        rst.append(
            f"[Ns--D---]     INT.MUL temp_s0.s32, ConstI{input_c_dtype_size}.s32, base_m_idx.s32"
        )
        rst.append(f"[Ns--D---]     INT.MUL temp_s0.s64, ldc.s32, temp_s0.s32")
        rst.append(f"[N-wwD---]     FOP.MOV.BST2 gm5_robust_ptr[0:1], output_ptr[0:1]")
        rst.append(f"[Ns--D---]     FOP.MOV.BST2 gm5_robust_ptr[2:3], ConstI0")
        rst.append(
            f"[Ns--D---]     INT.ADD gm5_robust_ptr[0:1].s64, gm5_robust_ptr[0:1].s64, temp_s0.s64"
        )
        rst.append(
            f"[Ns--D---]     INT.MUL temp_s0.s64, group_nr_m.s32, ConstI{input_c_dtype_size}.s32"
        )
        rst.append(
            f"[Ns--D---]     INT.MUL gm5_robust_ptr[2].s64, ldc.s32, temp_s0.s32"
        )

    rst.append(f"[Nw--D---]       CTRL.BR.ANYP0T _, STORE_MASK")

    def bst_store_code(with_m_mask=False, store_reg_n_block=reg_n_block):
        ## TODO: merge no_mask m_mask with inverse_m+brsr
        rst.append(f"[N---Dw--]     CTRL.NOP")
        if lsu_store_mutex:
            rst.append(f"[Nww-D---]       CTRL.MUTEX.LOCK.SQUAD 1")
        reg_n_step = max(1, output_pack_elem // 2)
        lsu_p0_mask = ""
        robust_reg = "gm5_robust_ptr[0]" if lsu_robust_store else "NONE"
        reuse_offset_group = 8
        for mid in range(reg_m_block):
            if reuse_output_offset_regs and mid % reuse_offset_group == 0:
                if mid != 0:
                    rst.append(f"[N---Dw--]       CTRL.NOP")
                nr_reuse_offsets = min(reuse_offset_group, reg_m_block - mid)
                for offset_idx in range(nr_reuse_offsets):
                    fence = "w" if offset_idx == 0 else "-"
                    fence = "s" if offset_idx == nr_reuse_offsets - 1 else fence
                    rst.append(
                        f"[N--{fence}D---]     INT.MADD output_offset{offset_idx}.s32, ConstI{mid + offset_idx}.s32, output_offset_base.s32, output_temp.s32"
                    )
            if with_m_mask:
                rst.append(f"[N---Dw--]     CTRL.NOP")
                rst.append(
                    f"[Ns--D---]     INT.BYP.TG p0, remain_m.s32, ConstI{mid * sqmma_m_block}.s32"
                )
                lsu_p0_mask = "P0"
            for nid in range(0, store_reg_n_block, reg_n_step):
                reg_idx = mid * reg_n_block * 2 + nid * 2
                wait_fence = "w" if nid == 0 else "-"
                set_fence = "s" if nid == store_reg_n_block - reg_n_step else "-"
                if cvt_suffix_lo:
                    if output_pack_elem == 1:
                        rst.append(
                            f"[N{wait_fence}--D---]      CVT.RTE.DENORM rst[{reg_idx}]{cvt_suffix_lo}, rst[{reg_idx}].f32, 1"
                        )
                        rst.append(
                            f"[N{set_fence}--D---]       CVT.RTE.DENORM rst[{reg_idx + 1}]{cvt_suffix_lo}, rst[{reg_idx + 1}].f32, 1"
                        )
                    else:
                        max_elem_merge = min(4, output_pack_elem)
                        assert output_pack_elem % max_elem_merge == 0, (
                            "only support output_pack_elem % 4 now"
                        )
                        for i in range(output_pack_elem // max_elem_merge):
                            fence = (
                                set_fence
                                if i == (output_pack_elem // max_elem_merge - 1)
                                else "-"
                            )
                            output_pack_reg = (
                                (i * max_elem_merge) // nr_elem_reg
                                + max(
                                    (nid * 2 + nr_elem_reg - 1) // nr_elem_reg,
                                    nid // reg_n_step,
                                )
                                + mid * reg_n_block * 2
                            )
                            rst.append(
                                f"[N{fence}--D---]     CVT.RTE.DENORM rst[{output_pack_reg}]{cvt_suffix_lo}, rst[{reg_idx + i * max_elem_merge}].f32, {max_elem_merge}"
                            )
                            pass
                else:
                    if output_pack_elem >= 2 and fma_suffix_lo:
                        max_elem_merge = min(4, output_pack_elem)
                        assert output_pack_elem % max_elem_merge == 0, (
                            "only support output_pack_elem % 4 now"
                        )
                        for i in range(output_pack_elem // max_elem_merge):
                            fence = (
                                set_fence
                                if i == (output_pack_elem // max_elem_merge - 1)
                                else "-"
                            )
                            output_pack_reg = format_slice(
                                (i * max_elem_merge) // nr_elem_reg
                                + nid * 2 // nr_elem_reg
                                + mid * reg_n_block * 2,
                                (i * max_elem_merge + max_elem_merge - 1) // nr_elem_reg
                                + nid * 2 // nr_elem_reg
                                + mid * reg_n_block * 2,
                            )
                            rst.append(
                                f"[N{fence}--D---]     FOP.ADD.BST{max_elem_merge} rst[{output_pack_reg}]{fma_suffix_lo}, rst[{reg_idx + i * max_elem_merge}:{reg_idx + max_elem_merge - 1 + i * max_elem_merge}], ConstF0"
                            )
                            pass
                    elif fma_suffix_lo:
                        rst.append(
                            f"[N{wait_fence}--D---]      FOP.ADD rst[{reg_idx}]{fma_suffix_lo}, rst[{reg_idx}], ConstF0"
                        )
                        rst.append(
                            f"[N{set_fence}--D---]       FOP.ADD rst[{reg_idx + 1}]{fma_suffix_lo}, rst[{reg_idx + 1}], ConstF0"
                        )
            reg_idx = mid * reg_n_block * 2
            lsu_wait_offset = "ww" if mid == 0 else "--"
            output_offset_name = (
                f"output_offset{mid % reuse_offset_group}"
                if reuse_output_offset_regs
                else f"output_offset{mid}"
            )
            if output_pack_elem == 1:
                rst.append(
                    f"[Nw{lsu_wait_offset}Ds--]  {lsu_p0_mask}   LSU.ST.2D.L2 rst[{reg_idx}], lsu_store_ptr, {output_offset_name}, {input_c_dtype_size}, {store_reg_n_block * 2}, {input_c_dtype_size * thread_in_n}, ROBUST_REG={robust_reg}"
                )
            else:
                lsu_stride = (
                    nid_offset_list[output_pack_elem // 2] - nid_offset_list[0]
                ) * input_c_dtype_size
                rst.append(
                    f"[Nw{lsu_wait_offset}Ds--]  {lsu_p0_mask}   LSU.ST.2D.L2 rst[{reg_idx}], lsu_store_ptr, {output_offset_name}, {input_c_dtype_size * output_pack_elem}, {store_reg_n_block * 2 // output_pack_elem}, {lsu_stride}, ROBUST_REG={robust_reg}"
                )

        if lsu_store_mutex:
            rst.append(f"[Nww-D---]       CTRL.MUTEX.RELEASE.SQUAD 1")
        if with_m_mask or lsu_robust_store:
            # TODO(jialing.you): lsu_robust_store wait fence here for slot reg reuse;
            # move to next mainloop when slot use optmized
            rst.append(f"[N---Dw--]       CTRL.NOP")
        code_end(rst, inline_code_end=inline_code_end)

    bst_store_code()
    rst.append(f"STORE_MASK:")

    if nr_n_block_unalign and (nr_n_block % 128 % 8) == 0:
        # TODO: check correctness for no_tme_split
        store_reg_n_block = (
            nr_n_block % squad_n_block // 16
            if arch == MuArch.PH1
            else nr_n_block % squad_n_block // 8
        )
        rst.append(
            f"[Ns--D---]     INT.BYP.TL p0, squad_n_idx.s32, ConstI{nr_n_squad - 1}.s32"
        )
        rst.append(
            f"[Ns--D---]     INT.BYP.TLE.OP p0, remain_n.s32, ConstI{(store_reg_n_block - 1) * sqmma_n_block + sqmma_n_block // 2}.s32"
        )
        rst.append(f"[Nw--D---]     CTRL.BR.ANYP0T _, STORE_MASK_BASE_SP")
        bst_store_code(with_m_mask=True, store_reg_n_block=store_reg_n_block)
        rst.append(f"STORE_MASK_BASE_SP:")

    if not conv_engine_remain:
        if offline_reorder == 0:
            rst.append(
                f"[Ns--D---]       INT.BYP.TLE p0, remain_n.s32, ConstI{(reg_n_block - 1) * sqmma_n_block + sqmma_n_block // 2}.s32"
            )
            rst.append(f"[Nw--D---]       CTRL.BR.ANYP0T _, STORE_MASK_BASE")
        bst_store_code(with_m_mask=not lsu_robust_store)
    else:
        rst.append(f"[N---D---]     CTRL.NOP")
    rst.append(f"STORE_MASK_BASE:")

    ## todo optimize m mis align but n align
    rst.append(f"[N---Dw--]       CTRL.NOP")
    if need_nr_n_align:
        code_end(rst, inline_code_end=inline_code_end)
        return
    reg_sorted = []
    for nid in range(reg_n_block):
        reg_id = nid * 2
        reg_sorted.append((reg_id, nid_offset_list[nid]))
        reg_sorted.append((reg_id + 1, nid_offset_list[nid] + dma_offset_stride))
    reg_sorted = sorted(reg_sorted, key=lambda x: x[1])
    lsu_wait_offset = "w"
    for mid in range(reg_m_block):
        ap_modify = ".AP"
        if not conv_engine_remain:
            rst.append(
                f"[Nws-D---]       INT.BYP.TG p0, remain_m.s32, ConstI{mid * sqmma_m_block}.s32"
            )
        else:
            rst.append(f"[Nws-D---]       INT.BYP.TG p0, remain_p.s32, ConstI{mid}.s32")
            rst.append(
                f"[Nws-D---]       INT.BYP.TG.AP p0, remain_q.s32, ConstI{0}.s32"
            )
        for regid, offset in reg_sorted:
            reg_idx = mid * reg_n_block * 2 + regid
            if cvt_suffix_lo != "":
                rst.append(
                    f"[Ns--D---]     CVT.RTE.DENORM rst[{reg_idx}]{cvt_suffix_lo}, rst[{reg_idx}].f32, 1"
                )
            else:
                if fma_suffix_lo:
                    rst.append(
                        f"[Ns--D---]       FOP.ADD rst[{reg_idx}]{fma_suffix_lo}, rst[{reg_idx}], ConstF0"
                    )
            rst.append(
                f"[N-s-D---]       INT.BYP.TG{ap_modify} p0, remain_n.s32, ConstI{offset}.s32"
            )
            add_first_flag = "" if offset == 0 else ".FST"
            rst.append(
                f"[Nws{lsu_wait_offset}D---]   P0  LSU.ST.2D.L2 rst[{reg_idx}], lsu_store_ptr, output_offset_base, {input_c_dtype_size}, 1, {offset * input_c_dtype_size}{add_first_flag}"
            )
            lsu_wait_offset = "-"
        rst.append(
            f"[Nsw-D---]     INT.ADD lsu_store_ptr.s64, lsu_store_ptr.s64, output_temp.s32"
        )
    rst.append("OUTPUT_END:")
    code_end(rst, inline_code_end=inline_code_end)


def atomic_by_tme(
    rst,
    tme_store_mutex,
    c_dtype: Dtype,
    thread_per_block,
    shmem_tme_wb,
    smem_size,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    output_pack_elem,
    squad_m_block,
    squad_n_block,
    online_reorder_oc,
    conv_mode=False,
    conv_engine_mode=False,
    ab_buffer_size=0,
    debug_code=None,
    tme_shmem_base=0,
    offline_reorder=0,
    mu_arch=MuArch.PH1S,
    nid_offset_list=None,
    persistence_mode=False,
    split_k_wgrps=1,
    split_k_mgrps=1,
):
    fc = AutoNFence("sw")
    assert c_dtype.value.dsize == 4, "only support f32 for precision"
    assert mu_arch == MuArch.PH1S, "only PH1S support tme atomic now"
    assert conv_engine_mode == False, "not support conv engine mode now"
    assert tme_store_mutex == False, "not support tme_store_mutex now"
    input_c_dtype_size = c_dtype.value.dsize
    nr_elem_reg = 4 // input_c_dtype_size
    lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
    lg_output_pack_elem = int(math.log2(output_pack_elem))
    need_cvt = False
    reg_m_stride = sqmma_m_block
    reg_n_stride = sqmma_n_block
    thread_per_warp = 32
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    split_warps = split_k_wgrps > 1 or split_k_mgrps == 1
    if split_warps:
        wgrps_per_squad = split_k_wgrps  # warp groups per squad, each group has 4 // wgrps_per_squad warps
        nr_warps_per_wgp = 4 // wgrps_per_squad
        lg_nr_warps_per_wgp = int(math.log2(nr_warps_per_wgp))
        and_warps_per_wgp = nr_warps_per_wgp - 1
    else:  # split m in warp
        mgrps_per_warp = split_k_mgrps  # m groups per warp, each group has thread_in_m // mgrps_per_warp mgps
        nr_m_per_mgp = thread_in_m // mgrps_per_warp
        lg_nr_m_per_mgp = int(math.log2(nr_m_per_mgp))
        and_m_per_wgp = nr_m_per_mgp - 1
    tme_store_dim = 3

    if split_warps:
        shmem_warp_buffer = thread_per_warp * reg_n_block * 2 * input_c_dtype_size
        shmem_per_warp = shmem_warp_buffer * 2
        shmem_tme_store = (
            shmem_per_warp * thread_per_block // thread_per_warp // wgrps_per_squad
        )
    else:
        shmem_warp_buffer = (
            thread_per_warp * reg_n_block * 2 * input_c_dtype_size // mgrps_per_warp
        )
        shmem_per_warp = shmem_warp_buffer * 2
        shmem_tme_store = shmem_per_warp * thread_per_block // thread_per_warp
    use_idle_load_shmem = (
        tme_shmem_base == 0
        and ab_buffer_size > 0
        and shmem_tme_store < ab_buffer_size
        and not tme_store_mutex
        and ab_buffer_size % 256 == 0
        and not persistence_mode
    )
    assert shmem_tme_store <= smem_size, "shmem_tme_store <= smem_size"
    # assert input_c_dtype_size >= 2, 'tme store only support float16 now'
    fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, atomic_op = (
        get_io_dtype(input_c_dtype_size, c_dtype)
    )

    lma_suffix = get_lma_io_suffix(input_c_dtype_size * output_pack_elem)

    real_reg_n_block = reg_n_block // output_pack_elem

    rst.append(
        f"[Nsw-D---]       BIT.AND.LSL  output_temp_tme0, ConstI{lg_thread_in_m}, ConstI3, warp_idx"
    )
    rst.append(
        f"[Nws-D---]       INT.MADD  output_idxs[0].s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32"
    )
    rst.append(
        f"[Nsw-D---]       INT.MADD  output_idxs[1].s32, ConstI{squad_m_block}.s32, tile_m.s32, squad_m_idx.s32"
    )
    rst.append(
        f"[Nws-D---]       INT.ADD  output_idxs[1].s32, output_temp_tme0.s32, output_idxs[1].s32"
    )
    rst.append(f"[Nsw-D---]       FOP.MOV  output_idxs[2], batch_id")

    # output_shmem_idx = warp_idx * shmem_per_warp
    # output_sts = (tid_in_warp % thread_in_n + tid_in_warp / thread_in_n * squad_n_block) * input_c_dtype_size  + output_shmem_idx
    rst.append(
        f"[Nsw-D---]       BIT.AND.LSL  output_temp_tme0, ConstI{lg_input_c_dtype_size + lg_output_pack_elem}, ConstI{thread_in_n - 1}, tid_in_warp"
    )
    if split_warps:
        rst.append(
            f"[Nws-D---]     BIT.ROT.LSR  output_temp_tme1, ConstI{lg_thread_in_n}, tid_in_warp"
        )
        rst.append(
            f"[Nsw-D---]     INT.MADD  output_temp_tme1.s32, ConstI{squad_n_block * input_c_dtype_size}.s32, output_temp_tme0.s32, output_temp_tme1.s32"
        )
    else:
        rst.append(
            f"[Nws-D---]     BIT.ROT.LSR  output_temp_tme1, ConstI{lg_thread_in_n}, tid_in_warp"
        )
        rst.append(
            f"[N-s-D---]     BIT.LUT.AND  output_temp_tme1, ConstI{and_m_per_wgp}, output_temp_tme1"
        )
        rst.append(
            f"[Nsw-D---]     INT.MADD  output_temp_tme1.s32, ConstI{squad_n_block * input_c_dtype_size}.s32, output_temp_tme0.s32, output_temp_tme1.s32"
        )

    if split_warps:
        rst.append(f"[Nw--D---]   BIT.ROT.LSR temp_s0, ConstI2, warp_idx")
        rst.append(
            f"[Ns--D---]   BIT.LUT.AND temp_s1, ConstI{and_warps_per_wgp}, warp_idx"
        )
        rst.append(
            f"[Ns--D---]   INT.MADD temp_s0.s32, ConstI{4 // wgrps_per_squad}.s32, temp_s1.s32, temp_s0.s32"
        )
        rst.append(
            f"[Nws-D---]   INT.MUL  output_shmem_idx0.s32, ConstI{shmem_per_warp}.s32, temp_s0.s32"
        )
    else:
        rst.append(
            f"[Nws-D---]     INT.MUL  output_shmem_idx0.s32, ConstI{shmem_per_warp}.s32, warp_idx.s32"
        )

    if use_idle_load_shmem:
        ## TODO: persistence use other offset, no support persistence mode now
        rst.append(
            f"[Nsw-D---]     INT.MADD  output_shmem_idx0.s32, ConstI{ab_buffer_size}.s32, output_shmem_idx0.s32, tme_buffer_id.s32"
        )
    elif tme_shmem_base > 0:
        rst.append(
            f"[Nsw-D---]     INT.ADD  output_shmem_idx0.s32, ConstI{tme_shmem_base}.s32, output_shmem_idx0.s32"
        )
    rst.append(
        f"[Nws-D---]       INT.ADD  output_shmem_idx1.s32, ConstI{shmem_warp_buffer}.s32, output_shmem_idx0.s32"
    )
    rst.append(
        f"[Nsw-D---]       INT.ADD  output_temp_tme1.s32, output_shmem_idx0.s32, output_temp_tme1.s32"
    )

    n_pos_stride = 8
    nr_offset = reg_n_block * 2 // output_pack_elem
    for nid in range(nr_offset):
        fence = "ww" if nid == 0 else "--"
        fence = "s-" if nid == nr_offset - 1 else fence
        rst.append(
            f"[N{fence}-D---]        INT.ADD  output_sts{nid}.s32, ConstI{input_c_dtype_size * output_pack_elem * thread_in_n * nid}.s32, output_temp_tme1.s32"
        )

    rst.append(f"[N---Dw--]       CTRL.NOP")
    if use_idle_load_shmem:
        pass
    else:
        ## wait all tce closed to free shmem, it can be optimize by use the free shmem
        rst.append(f"[Nww-D---]     ASYNC.SYNC")

    # debug_code(rst, 'output_sts[0:7]', 8)
    if split_warps:
        for wgp in range(wgrps_per_squad):
            rst.append(
                f"[Ns--D---]   BIT.AND.LSR temp_s0, ConstI{lg_nr_warps_per_wgp}, ConstI3, warp_idx"
            )
            rst.append(f"[Ns--D---]   INT.BYP.TE p0, ConstI{wgp}.s32, temp_s0.s32")
            rst.append(f"[Nw--D---]   CTRL.BR.ALLP0F _, TME_ATOMIC_M_END_{wgp}")

            for mid in range(reg_m_block):
                for nid in range(reg_n_block):
                    reg_idx = mid * reg_n_block * 2 + nid * 2
                    wait_tme = "--"
                    if nid == reg_n_block - 1:
                        wait_tme = "w-" if mid % 2 == 0 else "-w"
                        rst.append(f"[N---D-{wait_tme}]     CTRL.NOP")

                lms_sts_offset = mid % 2 * shmem_warp_buffer

                for nid in range(nr_offset):
                    reg_idx = mid * reg_n_block * 2 + nid * 4
                    wait_fence = "ww" if nid == 0 else "--"
                    rst.append(
                        f"[N{wait_fence}-Ds--]   LMA.WR.BST1 rst[{reg_idx}], LM[output_sts{nid + 0} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                    )

                if mid != 0:
                    rst.append(
                        f"[N--sDw--]       INT.ADD  output_idxs[1].s32, ConstI{reg_m_stride}.s32, output_idxs[1].s32"
                    )
                else:
                    rst.append(f"[N---Dw--]       CTRL.NOP")
                rst.append(
                    f"[N--sD---]     TME.ATOMIC_32.TILE.{tme_store_dim}D.L2 output_shmem_idx{mid % 2}, kpart_desc_addr[0], output_idxs[0], tile_c_dims[0], ATOMIC_OP=ADD_F, SWIZZLE=0"
                )

                ## make sure tme read all shmem data
                set_idf_fence = "s-" if mid % 2 == 0 else "-s"
                rst.append(f"[N---D-{set_idf_fence}]        TME.IDF.L2")
            rst.append(f"TME_ATOMIC_M_END_{wgp}:")
            if wgp < wgrps_per_squad and wgrps_per_squad > 1:
                rst.append(f"[Nww-D-ww]     LSU.BARRIER.CONTEXT")
                rst.append(f"[Nww-D---]     ASYNC.SYNC")
    else:
        rst.append(f"[Ns--D---]   FOP.MOV temp_s1, output_idxs[1]")
        for mgp in range(mgrps_per_warp):
            rst.append(
                f"[Ns--D---]   BIT.ROT.LSR output_temp_tme0, ConstI{lg_thread_in_n + lg_nr_m_per_mgp}, tid_in_warp"
            )
            rst.append(
                f"[NswwD---]   INT.BYP.TE p0, ConstI{mgp}.s32, output_temp_tme0.s32"
            )
            rst.append(
                f"[Ns--D---]   INT.ADD output_idxs[1], ConstI{mgp * nr_m_per_mgp}.s32, temp_s1"
            )

            for mid in range(reg_m_block):
                for nid in range(reg_n_block):
                    reg_idx = mid * reg_n_block * 2 + nid * 2
                    wait_tme = "--"
                    if nid == reg_n_block - 1:
                        wait_tme = "w-" if mid % 2 == 0 else "-w"
                        rst.append(f"[N---D-{wait_tme}]     CTRL.NOP")

                lms_sts_offset = mid % 2 * shmem_warp_buffer

                for nid in range(nr_offset):
                    reg_idx = mid * reg_n_block * 2 + nid * 4
                    wait_fence = "ww" if nid == 0 else "--"

                    rst.append(
                        f"[N{wait_fence}-Ds--] P0 LMA.WR.BST1 rst[{reg_idx}], LM[output_sts{nid + 0} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                    )

                if mid != 0:
                    rst.append(
                        f"[N--sDw--]       INT.ADD  output_idxs[1].s32, ConstI{reg_m_stride}.s32, output_idxs[1].s32"
                    )
                else:
                    rst.append(f"[N---Dw--]       CTRL.NOP")
                rst.append(
                    f"[N--sD---]      TME.ATOMIC_32.TILE.{tme_store_dim}D.L2 output_shmem_idx{mid % 2}, kpart_desc_addr[0], output_idxs[0], tile_c_dims[0], ATOMIC_OP=ADD_F, SWIZZLE=0"
                )

                ## make sure tme read all shmem data
                set_idf_fence = "s-" if mid % 2 == 0 else "-s"
                rst.append(f"[N---D-{set_idf_fence}]        TME.IDF.L2")


def output_by_tme(
    rst,
    tme_store_mutex,
    c_dtype: Dtype,
    thread_per_block,
    shmem_tme_wb,
    smem_size,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    output_pack_elem,
    squad_m_block,
    squad_n_block,
    online_reorder_oc,
    conv_mode=False,
    conv_engine_mode=False,
    ab_buffer_size=0,
    debug_code=None,
    tme_shmem_base=0,
    offline_reorder=0,
    mu_arch=MuArch.PH1,
    nid_offset_list=None,
    persistence_mode=False,
    slice_k=False,
):
    fc = AutoNFence("sw")
    input_c_dtype_size = c_dtype.value.dsize
    nr_elem_reg = 4 // input_c_dtype_size
    lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
    lg_output_pack_elem = int(math.log2(output_pack_elem))
    if output_pack_elem > 1:
        assert mu_arch == MuArch.PH1, "output_pack_elem need to support on ph1s"
    need_cvt = input_c_dtype_size <= 2
    reg_m_stride = sqmma_m_block
    reg_n_stride = sqmma_n_block
    thread_per_warp = 32
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    tme_store_dim = 5 if conv_engine_mode else 3
    if tme_store_mutex:
        shmem_per_warp = shmem_tme_wb // 4
        shmem_warp_buffer = shmem_per_warp // 2
        shmem_tme_store = shmem_per_warp * 4
    else:
        shmem_warp_buffer = thread_per_warp * reg_n_block * 2 * input_c_dtype_size
        shmem_per_warp = shmem_warp_buffer * 2
        shmem_tme_store = shmem_per_warp * thread_per_block // thread_per_warp
    # FIXME: maybe hw error when tme use last byte of shmem, limit shmem_tme_store < ab_buffer_size to bypass
    use_idle_load_shmem = (
        tme_shmem_base == 0
        and ab_buffer_size > 0
        and shmem_tme_store < ab_buffer_size
        and not tme_store_mutex
        and ab_buffer_size % 256 == 0
        and not persistence_mode
    )
    assert shmem_tme_store <= smem_size, "shmem_tme_store <= smem_size"
    # assert input_c_dtype_size >= 2, 'tme store only support float16 now'
    fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, _ = get_io_dtype(
        input_c_dtype_size, c_dtype
    )

    lma_suffix = get_lma_io_suffix(input_c_dtype_size * output_pack_elem)

    real_reg_n_block = reg_n_block // output_pack_elem

    rst.append(
        f"[Nsw-D---]       BIT.AND.LSL  output_temp_tme0, ConstI{lg_thread_in_m}, ConstI3, warp_idx"
    )
    rst.append(
        f"[Nws-D---]       INT.MADD  output_idxs[0].s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32"
    )
    if conv_engine_mode:
        rst.append(
            f"[Nsw-D---]     INT.ADD  output_idxs[1].s32, tow.s32, output_temp_tme0.s32"
        )
        rst.append(f"[Nsw-D---]     INT.ADD  output_idxs[2].s32, toh.s32, ConstI0.s32")
        rst.append(f"[Nsw-D---]     INT.ADD  output_idxs[3].s32, tn.s32, ConstI0.s32")
        rst.append(
            f"[Nsw-D---]     INT.ADD  output_idxs[4].s32, s_bidz.s32, ConstI0.s32"
        )
    else:
        rst.append(
            f"[Nsw-D---]     INT.MADD  output_idxs[1].s32, ConstI{squad_m_block}.s32, tile_m.s32, squad_m_idx.s32"
        )
        rst.append(
            f"[Nws-D---]     INT.ADD  output_idxs[1].s32, output_temp_tme0.s32, output_idxs[1].s32"
        )
        if conv_mode:
            rst.append(f"[Nsw-D---]       FOP.MOV  output_idxs[2], s_bidz")
        else:
            rst.append(f"[Nsw-D---]       FOP.MOV  output_idxs[2], batch_id")

    if input_c_dtype_size == 4:
        if mu_arch == MuArch.PH1:
            swizzle_sector_sz, swizzle_line_sz = 16, 256
            swizzle_stride = min(
                shmem_warp_buffer // swizzle_line_sz * swizzle_sector_sz, 128
            )
        else:
            # TODO(jialing.you): unify ph1&&ph1s
            swizzle_sector_sz, swizzle_line_sz = 32, 256
            swizzle_stride = min(
                shmem_warp_buffer // swizzle_line_sz * swizzle_sector_sz, 128
            )
    elif input_c_dtype_size == 2:
        if mu_arch == MuArch.PH1:
            swizzle_sector_sz, swizzle_line_sz = 32, 256
            swizzle_stride = min(
                shmem_warp_buffer // swizzle_line_sz * swizzle_sector_sz, 128
            )
        else:
            swizzle_sector_sz, swizzle_line_sz = 16, 256
            swizzle_stride = min(
                shmem_warp_buffer // swizzle_line_sz * swizzle_sector_sz, 128
            )
    else:
        assert mu_arch == MuArch.PH1 and input_c_dtype_size == 1 and squad_n_block >= 64
        if mu_arch == MuArch.PH1:
            if squad_n_block == 128:
                swizzle_sector_sz, swizzle_line_sz = 16, 256
            elif squad_n_block == 64:
                swizzle_sector_sz, swizzle_line_sz = 16, 128
            else:
                assert False, "squad_n_block need to be ge 64"
            swizzle_stride = min(
                shmem_warp_buffer // swizzle_line_sz * swizzle_sector_sz, 128
            )

    tme_store_sg = f"SG_{swizzle_sector_sz}B"
    tme_store_ss = f"SS_{swizzle_stride}B"
    tme_store_sl = f"SL_{swizzle_line_sz}B"

    # output_shmem_idx = warp_idx * shmem_per_warp
    # output_sts = (tid_in_warp % 8 + tid_in_warp / 8 * squad_n_block) * input_c_dtype_size  + output_shmem_idx
    rst.append(
        f"[Nsw-D---]       BIT.AND.LSL  output_temp_tme0, ConstI{lg_input_c_dtype_size + lg_output_pack_elem}, ConstI{thread_in_n - 1}, tid_in_warp"
    )
    rst.append(
        f"[Nws-D---]       BIT.ROT.LSR  output_temp_tme1, ConstI{lg_thread_in_n}, tid_in_warp"
    )
    rst.append(
        f"[Nsw-D---]       INT.MADD  output_temp_tme1.s32, ConstI{squad_n_block * input_c_dtype_size}.s32, output_temp_tme0.s32, output_temp_tme1.s32"
    )
    if tme_store_mutex:
        ## output_temp_tme0 used as mpe id
        rst.append(f"[Nws-D---]     BIT.LUT.AND  output_temp_tme0, ConstI3, warp_idx")
        rst.append(
            f"[Nws-D---]     INT.MUL  output_shmem_idx0.s32, ConstI{shmem_per_warp}.s32, output_temp_tme0.s32"
        )
    else:
        rst.append(
            f"[Nws-D---]     INT.MUL  output_shmem_idx0.s32, ConstI{shmem_per_warp}.s32, warp_idx.s32"
        )

    if use_idle_load_shmem:
        ## TODO: persistence use other offset, no support persistence mode now
        rst.append(
            f"[Nsw-D---]     INT.MADD  output_shmem_idx0.s32, ConstI{ab_buffer_size}.s32, output_shmem_idx0.s32, tme_buffer_id.s32"
        )
    elif tme_shmem_base > 0:
        rst.append(
            f"[Nsw-D---]     INT.ADD  output_shmem_idx0.s32, ConstI{tme_shmem_base}.s32, output_shmem_idx0.s32"
        )
    rst.append(
        f"[Nws-D---]       INT.ADD  output_shmem_idx1.s32, ConstI{shmem_warp_buffer}.s32, output_shmem_idx0.s32"
    )
    rst.append(
        f"[Nsw-D---]       INT.ADD  output_temp_tme1.s32, output_shmem_idx0.s32, output_temp_tme1.s32"
    )

    n_pos_stride = 8
    # TODO: check PH1 correctness
    if output_pack_elem == 1 and input_c_dtype_size <= 2:
        nr_offset = reg_n_block
        n_pos_stride = reg_n_stride
    else:
        if mu_arch == MuArch.PH1:
            nr_offset = reg_n_block * 2 // output_pack_elem
        else:
            nr_offset = reg_n_block
    for nid in range(nr_offset):
        fence = "ww" if nid == 0 else "--"
        fence = "s-" if nid == nr_offset - 1 else fence
        if output_pack_elem == 1:
            rst.append(
                f"[N{fence}-D---]      INT.ADD  output_sts{nid}.s32, ConstI{input_c_dtype_size * n_pos_stride * nid}.s32, output_temp_tme1.s32"
            )
        else:
            assert nid_offset_list is not None
            rst.append(
                f"[N{fence}-D---]      INT.ADD  output_sts{nid // (output_pack_elem // 2)}.s32, ConstI{input_c_dtype_size * nid_offset_list[nid // (output_pack_elem // 2)]}.s32, output_temp_tme1.s32"
            )
    # debug_code(rst, 'output_sts[8:15]', 8)
    # debug_code(rst, 'output_shmem_idx0', 1, use_temp=True)
    yyy, sft = TME.get_tme_swizzle_functor(
        swizzle_sector_sz, swizzle_stride, swizzle_line_sz
    )
    for nid in range(nr_offset):
        swizzle_functor(
            rst,
            f"output_sts{nid}",
            f"ConstI{yyy}",
            f"ConstI{sft}",
            f"output_temp_tme0",
            [f"[N{fc()}-D---]", f"[N{fc()}-D---]"],
        )

    rst.append(f"[N---Dw--]       CTRL.NOP")
    if use_idle_load_shmem:
        pass
    elif not tme_store_mutex:
        ## wait all tce closed to free shmem, it can be optimize by use the free shmem
        if not slice_k:
            rst.append(f"[Nww-D---]       ASYNC.SYNC")
    else:
        rst.append(f"[Nww-D---]     CTRL.MUTEX.LOCK.PERMPE 1")
    # debug_code(rst, 'output_sts[0:7]', 8)
    for mid in range(reg_m_block):
        lms_sts_offset = mid % 2 * shmem_warp_buffer
        if online_reorder_oc and mu_arch == MuArch.PH1:
            for nid in range(reg_n_block):
                reg_idx = mid * reg_n_block * 2 + nid * 1
                cvt_fence = "s" if nid == reg_n_block - 1 else "-"
                wait_fence = "w" if nid == 0 else "-"
                if need_cvt:
                    rst.append(
                        f"[N{wait_fence}--D---]        FOP.ADD rst[{reg_idx}].F16.E0, rst[{reg_idx}], ConstF0"
                    )
                    rst.append(
                        f"[N{cvt_fence}--D---]     FOP.ADD rst[{reg_idx}].F16.E1, rst[{reg_idx + 8}], ConstF0"
                    )
            nid_step = 1
            for nid in range(0, reg_n_block, nid_step):
                reg_idx = mid * reg_n_block * 2 + nid * 1
                wait_tme = "w" if nid == reg_n_block - nid_step else "-"
                set_fence = "o" if nid == reg_n_block - nid_step else "s"
                wait_fence = "ww" if nid == 0 else "--"
                rst.append(
                    f"[N{wait_fence}-D{set_fence}{wait_tme}-]   LMA.WR.BST1 rst[{reg_idx}],  LM[output_sts{nid} *1 + {lms_sts_offset}].U32, {thread_in_n * input_c_dtype_size}"
                )
        elif offline_reorder > 0:
            nid_step = max(1, output_pack_elem // 2)
            for nid in range(0, reg_n_block, nid_step):
                reg_idx = mid * reg_n_block * 2 + nid * 2
                if cvt_suffix_lo:
                    assert False, "tme offline reorder no support cvt now"
                else:
                    if output_pack_elem >= 2 and fma_suffix_lo:
                        max_elem_merge = min(4, output_pack_elem)
                        assert output_pack_elem % max_elem_merge == 0, (
                            "only support output_pack_elem % 4 now"
                        )
                        for i in range(output_pack_elem // max_elem_merge):
                            fence = (
                                "s"
                                if i == output_pack_elem // max_elem_merge - 1
                                and nid == reg_n_block - nid_step
                                else "-"
                            )
                            output_pack_reg = format_slice(
                                reg_idx + (i * max_elem_merge) // nr_elem_reg,
                                reg_idx
                                + (max_elem_merge - 1 + i * max_elem_merge)
                                // nr_elem_reg,
                            )
                            rst.append(
                                f"[N{fence}--D---]     FOP.ADD.BST{max_elem_merge} rst[{output_pack_reg}]{fma_suffix_lo}, rst[{reg_idx + i * max_elem_merge}:{reg_idx + max_elem_merge - 1 + i * max_elem_merge}], ConstF0"
                            )
                            pass
            wait_tme = "w-" if mid % 2 == 0 else "-w"
            rst.append(f"[N---D-{wait_tme}]       CTRL.NOP")
            for nid in range(0, reg_n_block, nid_step):
                reg_idx = mid * reg_n_block * 2 + nid * 2

                wait_fence = "ww" if nid == 0 else "--"
                assert output_pack_elem == 2, (
                    "tme only support output_pack_elem == 2 now"
                )
                output_pack_reg = format_slice(
                    reg_idx + (i * max_elem_merge) // nr_elem_reg,
                    reg_idx + (max_elem_merge - 1 + i * max_elem_merge) // nr_elem_reg,
                )
                rst.append(
                    f"[N{wait_fence}-Ds--]   LMA.WR.BST1 rst[{output_pack_reg}], LM[output_sts{nid // (output_pack_elem // 2)} *1 + {lms_sts_offset}].{lma_suffix}, {8 * input_c_dtype_size}"
                )
        else:
            for nid in range(reg_n_block):
                reg_idx = mid * reg_n_block * 2 + nid * 2
                cvt_fence = "s" if nid == reg_n_block - 1 else "-"
                wait_tme = "--"
                if nid == reg_n_block - 1:
                    wait_tme = "w-" if mid % 2 == 0 else "-w"
                wait_fence = "w" if nid == 0 else "-"
                if cvt_suffix_lo != "":
                    rst.append(
                        f"[N{wait_fence}--D---]        CVT.RTE.DENORM rst[{reg_idx}]{cvt_suffix_lo}, rst[{reg_idx}].f32, 1"
                    )
                    rst.append(
                        f"[N{cvt_fence}--D-{wait_tme}]     CVT.RTE.DENORM rst[{reg_idx + 1}]{cvt_suffix_lo}, rst[{reg_idx + 1}].f32, 1"
                    )
                else:
                    if fma_suffix_lo:
                        rst.append(
                            f"[N{wait_fence}--D---]      FOP.ADD rst[{reg_idx}]{fma_suffix_lo}, rst[{reg_idx}], ConstF0"
                        )
                        rst.append(
                            f"[N{cvt_fence}--D-{wait_tme}]       FOP.ADD rst[{reg_idx + 1}]{fma_suffix_lo}, rst[{reg_idx + 1}], ConstF0"
                        )
                    else:
                        if nid == reg_n_block - 1:
                            rst.append(f"[N---D-{wait_tme}]       CTRL.NOP")

            nid_step = 1
            for nid in range(0, reg_n_block, nid_step):
                reg_idx = mid * reg_n_block * 2 + nid * 2
                wait_fence = "ww" if nid == 0 else "--"
                if input_c_dtype_size <= 2:
                    rst.append(
                        f"[N{wait_fence}-Ds--]   LMA.WR.BST2 rst[{reg_idx}], LM[output_sts{nid + 0} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                    )
                else:
                    if mu_arch == MuArch.PH1:
                        rst.append(
                            f"[N{wait_fence}-Ds--]   LMA.WR.BST1 rst[{reg_idx}], LM[output_sts{nid * 2 + 0} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                        )
                        rst.append(
                            f"[N---Ds--]   LMA.WR.BST1 rst[{reg_idx + 1}], LM[output_sts{nid * 2 + 1} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                        )
                    else:
                        rst.append(
                            f"[N{wait_fence}-Ds--]   LMA.WR.BST2 rst[{reg_idx}], LM[output_sts{nid + 0} *1 + {lms_sts_offset}].{lma_suffix}, {thread_in_n * input_c_dtype_size}"
                        )
        if mid != 0:
            if conv_engine_mode:
                rst.append(
                    f"[N--sDw--]     INT.ADD  output_idxs[2].s32, ConstI1.s32, output_idxs[2].s32"
                )
            else:
                rst.append(
                    f"[N--sDw--]     INT.ADD  output_idxs[1].s32, ConstI{reg_m_stride}.s32, output_idxs[1].s32"
                )
        else:
            rst.append(f"[N---Dw--]       CTRL.NOP")
        rst.append(
            f"[N--sD---]     TME.ST.{tme_store_dim}D.L2 output_shmem_idx{mid % 2}, c_desc_addr[0], output_idxs[0], tile_c_dims[0] <.{tme_store_sg}_{tme_store_ss}_{tme_store_sl}>"
        )
        ## make sure tme read all shmem data
        set_idf_fence = "s-" if mid % 2 == 0 else "-s"
        rst.append(f"[N---D-{set_idf_fence}]        TME.IDF.L2")
    if tme_store_mutex:
        rst.append(f"[N---Dwww]     CTRL.NOP")
        rst.append(f"[Nww-D---]     CTRL.MUTEX.RELEASE.PERMPE 1")
    rst.append("OUTPUT_END:")
    code_end(rst)


def fast_per_channel_code(
    rst: list,
    output_pack_elem,
    c_dtype: Dtype,
    reg_m_block,
    reg_n_block,
    sqmma_m_block,
    sqmma_n_block,
    nid_offset_list,
    dma_offset_stride,
    conv_mode=False,
    arch: MuArch = MuArch.PH1,
    debug_code=None,
    offline_reorder=0,
    no_batch_split_epi=False,
    inline_code_end=None,
    lsu_store_mutex=False,
    store_in_nxt_loop=False,
    group_gemm_mode=0,
    nr_n_block=None,
    nr_m_block=None,
    thread_per_block=None,
    nr_n_squad=None,
    nr_n_block_unalign=False,
    nr_m_block_unalign=False,
    bscale_dtype=Dtype.float,
    use_compact_scale_regs=False,
    lsu_robust_store=False,
    is_output_offset_trans=False,
    squad_n_block=0,
    b_quant_mode=2,
    use_bscale1=False,
    bscale_group_offset=False,
):
    input_b_scale_name = (
        "input_b_scale1" if b_quant_mode == 5 or use_bscale1 else "input_b_scale"
    )
    thread_in_m = sqmma_m_block // 4
    thread_in_n = sqmma_n_block // 2
    lg_thread_in_n = int(math.log2(thread_in_n))
    lg_thread_in_m = int(math.log2(thread_in_m))
    nid_config_bst = reg_n_block * 2 // output_pack_elem
    max_nid_config_bst = 16
    nid_config_bst_slice = min(max_nid_config_bst, nid_config_bst)
    use_compact_scale_regs = use_compact_scale_regs or thread_per_block <= 512
    batch_reg_name = "batch_id" if group_gemm_mode == 0 else "group_id"
    scale_b_reg = "lds_temp" if use_compact_scale_regs else "load_scale"
    offset_reg = "lds_reg0" if use_compact_scale_regs else "load_scale_offset0"
    offset_reg_b = "lds_reg1" if use_compact_scale_regs else "load_scale_offset0"
    scale_a_reg = "sts_reg" if use_compact_scale_regs else "load_scale"
    fma_suffix_lo, fma_suffix_hi, cvt_suffix_lo, cvt_suffix_hi, _ = get_io_dtype(
        c_dtype.value.dsize, c_dtype
    )
    skip_offset_update = False

    def init_store_offset():
        if group_gemm_mode != 0:
            rst.append(
                f"[Nws-D---]       INT.BYP.TLE.TRB remain_m.s32, nr_m.s32, group_nr_m_max.s32.BYP0"
            )
            rst.append(
                f"[Nsw-D---]       INT.ADD  remain_m.s32, remain_m.s32, output_m.neg.s32"
            )
        else:
            rst.append(
                f"[Nsw-D---]       INT.ADD  remain_m.s32, nr_m.s32, output_m.neg.s32"
            )

        # output_offset2/output_offset3 used as temp
        fc = AutoNFence("sw")
        if is_output_offset_trans:
            rst.append(
                f"[Nws-D---]       INT.MADD output_offset0.s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32"
            )
            rst.extend(
                fast_divmod(
                    "output_offset2",
                    "output_offset3",
                    f"output_offset0",
                    "fast_out_trans_ori",
                    "fast_out_trans_mul",
                    "fast_out_trans_sft",
                    fc,
                    arch=MuArch.PH1,
                    asm_mode=AsmMode.musaasm,
                    temp_div="temp_s",
                    divisor_no_one=True,
                )
            )
            rst.append(
                f"[Nsw-D---]       INT.MADD output_offset3.s64, ldc.s32, output_offset3.s32, tile_m.s32"
            )
            rst.append(
                f"[Nws-D---]       INT.MADD output2_s.s64, out_trans_stride.s32, output_offset3.s32, output_offset2.s32"
            )
        else:
            rst.append(
                f"[N-s-D---]       INT.MADD output2_s.s64, ldc.s32, tile_n.s32, tile_m.s32"
            )
        rst.append(f"[N---D---]     FOP.MOV  output_temp, ldc")
        rst.append(f"[N---D---]     FOP.MOV  temp_s[0], output_ptr[0]")
        rst.append(f"[N--sD---]     FOP.MOV  temp_s[1], output_ptr[1]")
        rst.append(
            f"[Ns--D---]     INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32"
        )
        rst.append(
            f"[N--sD---]     INT.MUL  output_temp.s32, ConstI{c_dtype.size * 16}.s32, output_temp.s32"
        )
        rst.append(f"[Ns--D---]     INT.BYP.TLE p0, remain_m.s32, ConstI112.s32")
        rst.append(
            f"[N-s-D---]     INT.MUL output1_s[0:1].u64, output2_s[0].u32, ConstI{c_dtype.size}.u32"
        )
        rst.append(
            f"[N--wD---]     INT.MADD output_offset0.s32, ConstI0.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset1.s32, ConstI1.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset2.s32, ConstI2.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset3.s32, ConstI3.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset4.s32, ConstI4.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset5.s32, ConstI5.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.MADD output1_s[1].s32, output2_s[1].s32, output1_s[1].s32, ConstI{c_dtype.size}.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset6.s32, ConstI6.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N---D---]     INT.MADD output_offset7.s32, ConstI7.s32, output_offset_base.s32, output_temp.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.ADD lsu_store_ptr.s64, output1_s.s64, temp_s.s64"
        )

    if not use_compact_scale_regs:
        rst.append(f"[Ns--D---]     INT.ADD {offset_reg}.s32, tile_m.s32, output_m.s32")
        if group_gemm_mode == 0:
            rst.append(
                f"[Ns--D---]       INT.MADD {offset_reg}.s32, nr_m.s32, {offset_reg}.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Ns--D---]     INT.MUL {offset_reg}.s32, {offset_reg}.s32, ConstI{float_dtype_size}.s32"
        )
        rst.append(
            f"[Nws-D-s-]     LSU.LD.2D {scale_a_reg}[0], input_a_scale[0:1], {offset_reg}, {float_dtype_size}, {reg_m_block}, {thread_in_m * 4 * float_dtype_size}, _, input_a_scale[0]"
        )
        rst.append(
            f"[Nsw-D---]     INT.ADD {offset_reg_b}.s32, tile_n.s32, output_n.s32"
        )
        if bscale_group_offset:
            rst.append(
                f"[Ns--D---]       INT.MADD {offset_reg_b}.s32, nr_n.s32, {offset_reg_b}.s32, group_id.s32"
            )
        elif group_gemm_mode in (0, 5):
            rst.append(
                f"[Ns--D---]       INT.MADD {offset_reg_b}.s32, nr_n.s32, {offset_reg_b}.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Nws-D---]     INT.MUL {offset_reg_b}.s32, {offset_reg_b}.s32, ConstI{bscale_dtype.size}.s32"
        )
        nid_offset = 0
        rst.append(
            f"[Nww-D--s]     LSU.LD.2D {scale_b_reg}[0], {input_b_scale_name}[0:1], {offset_reg_b}, {bscale_dtype.size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * bscale_dtype.size}, _, {input_b_scale_name}[0]"
        )
    else:
        rst.append(
            f"[Nws-D---]     INT.ADD {offset_reg_b}.s32, tile_n.s32, output_n.s32"
        )
        rst.append(f"[Ns--D---]     INT.ADD {offset_reg}.s32, tile_m.s32, output_m.s32")
        if group_gemm_mode == 0:
            rst.append(
                f"[Ns--D---]       INT.MADD {offset_reg}.s32, nr_m.s32, {offset_reg}.s32, {batch_reg_name}.s32"
            )
        if bscale_group_offset:
            rst.append(
                f"[N-s-D---]       INT.MADD {offset_reg_b}.s32, nr_n.s32, {offset_reg_b}.s32, group_id.s32"
            )
        elif group_gemm_mode in (0, 5):
            rst.append(
                f"[N-s-D---]       INT.MADD {offset_reg_b}.s32, nr_n.s32, {offset_reg_b}.s32, {batch_reg_name}.s32"
            )
        rst.append(
            f"[Ns--D---]     INT.MUL {offset_reg}.s32, {offset_reg}.s32, ConstI{float_dtype_size}.s32"
        )
        rst.append(
            f"[N-s-D---]     INT.MUL {offset_reg_b}.s32, {offset_reg_b}.s32, ConstI{bscale_dtype.size}.s32"
        )
        rst.append(
            f"[Nw--D-s-]     LSU.LD.2D {scale_a_reg}[0], input_a_scale[0:1], {offset_reg}, {float_dtype_size}, {reg_m_block}, {thread_in_m * 4 * float_dtype_size}, _, input_a_scale[0]"
        )
        nid_offset = 0
        rst.append(
            f"[N-w-D--s]     LSU.LD.2D {scale_b_reg}[0], {input_b_scale_name}[0:1], {offset_reg_b}, {bscale_dtype.size * output_pack_elem}, {nid_config_bst_slice}, {thread_in_n * bscale_dtype.size}, _, {input_b_scale_name}[0]"
        )
        init_store_offset()
        skip_offset_update = True
        rst.append(f"[N---Dww-]     CTRL.NOP")
        for mid in range(reg_m_block):
            for nid in range(0, reg_n_block * 2, 4):
                reg_id = mid * reg_n_block * 2 + nid
                wait_flag = "w" if reg_id == 0 else "-"
                flag = (
                    "s"
                    if mid == reg_m_block - 1 and nid == reg_n_block * 2 - 4
                    else wait_flag
                )
                rst.append(
                    f"[N{flag}--D---]        FOP.MUL.BST4 rst[{reg_id}:{reg_id + 3}], {scale_a_reg}[{mid}], rst[{reg_id}:{reg_id + 3}]"
                )

        rst.append(f"[N---Dw-w]     CTRL.NOP")
        for mid in range(reg_m_block):
            if bscale_dtype == Dtype.float:
                for nid in range(nid_offset, nid_config_bst_slice + nid_offset, 4):
                    reg_id = mid * reg_n_block * 2 + nid
                    wait_flag = "w" if reg_id == 0 else "-"
                    flag = (
                        "s"
                        if mid == reg_m_block - 1
                        and nid == nid_config_bst_slice + nid_offset - 4
                        else wait_flag
                    )
                    scale_offset_byte = (nid - nid_offset) * bscale_dtype.size
                    scale_id = scale_offset_byte // 4
                    rst.append(
                        f"[N{flag}--D---]        FOP.MUL.BST4 rst[{reg_id}:{reg_id + 3}], {scale_b_reg}[{scale_id}:{scale_id + 3}], rst[{reg_id}:{reg_id + 3}]"
                    )
            else:
                # TODO: opt by bst4 with mov
                for nid in range(nid_offset, nid_config_bst_slice + nid_offset):
                    reg_id = mid * reg_n_block * 2 + nid
                    wait_flag = "w" if reg_id == 0 else "-"
                    flag = (
                        "s"
                        if mid == reg_m_block - 1
                        and nid == nid_config_bst_slice + nid_offset - 1
                        else wait_flag
                    )
                    scale_id = nid - nid_offset
                    rst.append(
                        f"[N{flag}--D---]        FOP.MUL rst[{reg_id}], {scale_b_reg}[{scale_id}]{bscale_suffix}, rst[{reg_id}]"
                    )
    output_by_reg(
        rst,
        output_pack_elem,
        c_dtype,
        reg_m_block,
        reg_n_block,
        sqmma_m_block,
        sqmma_n_block,
        nid_offset_list,
        dma_offset_stride,
        conv_mode,
        arch,
        debug_code,
        offline_reorder,
        no_batch_split_epi,
        inline_code_end,
        lsu_store_mutex,
        store_in_nxt_loop,
        group_gemm_mode,
        nr_n_block,
        nr_m_block,
        thread_per_block,
        nr_n_squad,
        nr_n_block_unalign,
        nr_m_block_unalign,
        need_nr_n_align=True,
        skip_offset_update=skip_offset_update,
        lsu_robust_store=lsu_robust_store,
        reuse_output_offset_regs=skip_offset_update,
    )
