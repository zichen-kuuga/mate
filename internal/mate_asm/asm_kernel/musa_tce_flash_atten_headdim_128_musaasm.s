<CODE>
from asm_common import assert_predefine_val, init_val, AutoInternal, AutoNFence, AutoStep, UniDict, Dtype, TCE, TME, is_power_2, format_slice, dtype_suffix, s64_mul, MuArch, fast_divmod, uint32_divmod
from asm_epilog import epilog_gemm, output_by_tme, global_code_end
from asm_render import AsmMode
__render_force_has_cluster_barrier__ = True
if True:
  io_dtype_str=init_val('io_dtype', 'half')
  io_dtype=Dtype.from_ctype(io_dtype_str)
  is_persistence=init_val('is_persistence', False)
  compute_dtype_str='float'
  compute_dtype=Dtype.from_ctype(compute_dtype_str)
  compute_dtype_size=compute_dtype.size
  lg_compute_dtype_size = int(math.log2(compute_dtype_size))
  input_suffix = io_dtype.mma_suffix.upper()
  input_dtype_size=io_dtype.size
  lg_input_dtype_size = int(math.log2(input_dtype_size))
  thread_per_block = init_val('thread_per_block', 512)
  warp_size = 32
  squad_size = 128
  nr_warp = thread_per_block // warp_size
  nr_squad = thread_per_block // squad_size
  nr_m_block = init_val('tile_m', 256)
  nr_n_block = init_val('tile_n', 128)
  nr_k_block = init_val('tile_k', 64)
  nr_hdim_block = init_val('tile_hdim', 128)
  key_online_reorder = init_val('key_online_reorder', False)
  key_lsu_load = init_val('key_lsu_load', False)
  is_tme_store = init_val('tme_store', False)
  with_causal=init_val('with_causal', False)
  is_causal_lower_right=init_val('is_causal_lower_right', True)
  is_varlen=init_val('is_varlen', False)
  mask_size=init_val('mask_size', 0)
  with_softmax=init_val('with_softmax', False)
  has_max_logits=init_val('has_max_logits', False)
  # LSE can accumulate the FP32 exp values instead of the packed 16-bit P that
  # P@V consumes. With the FP32 source, softmax_reduce_max() exponentiates and
  # sums while the values are still FP32, and softmax_main_block0/1() only
  # narrow them in place, so the P registers and LM addresses are unchanged.
  # The input-mask path keeps the packed source.
  rowsum_src_16bit = False
  if mask_size > 0:
    rowsum_src_16bit = True
  if is_persistence:
    assert(not is_varlen),  'enable is_varlen must close is_persistence'
  assert not (is_varlen and mask_size > 0), 'varlen does not support input mask'
  assert (with_causal and mask_size == 0) or not with_causal, 'enable causal must close input mask'
  causal_name = '_causal' if with_causal else ''
  if mask_size == 1:
    causal_name='_boolmask'
  elif mask_size == 2:
    causal_name='_halfmask'
  assert nr_m_block % nr_n_block == 0, 'for causal fast calc, assert nr_m_block % nr_n_block == 0'

  causal_use_mov = True
  neginf_float = 'FF800000'
  x_min_float = 'FF7FFFFF'

  log2e=math.log2(math.exp(1))
  only_main_loop=False
  softmax_block = True
  squad_m_block, squad_n_block = nr_m_block // nr_squad, 128
  squad_hdim_block = nr_hdim_block
  reg_m_block = squad_m_block // 16
  reg_n_block = squad_n_block // 16
  reg_hdim_block = squad_hdim_block // 16
  reg_c_layout = f'[{reg_m_block}:{reg_n_block*2}][{reg_n_block*2}:1]'
  reg_acc_layout = f'[{reg_m_block}:{reg_hdim_block*2}][{reg_hdim_block*2}:1]'
  nr_n_squad = nr_n_block // squad_n_block
  nr_m_squad = nr_m_block // squad_m_block
  compute_suffix = 'S32' if io_dtype == Dtype.int8 else 'F32'

  size_of_reg = 4
  # tme_preload = 3 # 3 means 256Byte
  tme_preload = '.128B'
  shmem_qk_size = nr_m_block * nr_n_block * io_dtype.bits // 8
  shmem_q_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8
  shmem_kv_size = nr_n_block * nr_hdim_block * 2 * io_dtype.bits // 8
  lm_qk_base = 0
  lm_q_base = lm_qk_base + shmem_qk_size
  lm_kv_base = lm_q_base + shmem_q_size
  assert nr_k_block in (64 // input_dtype_size, 128 // input_dtype_size), f'nr_k_block({nr_k_block}) check failed'

  suffix_tce_q = 'ROW'
  q_k_idx = 0
  q_m_idx = 1
  ldq_block =nr_k_block

  suffix_tce_key = 'COL'
  key_k_idx = 0
  key_n_idx = 1
  ld_key_block =nr_k_block

  suffix_tce_p = 'ROW'
  p_k_idx = 0
  p_m_idx = 1
  ld_p_block =nr_k_block

  suffix_tce_v = 'ROW'
  v_k_idx = 1
  v_n_idx = 0
  ld_v_block =nr_hdim_block

  tce_m_block = squad_m_block

  smem_size = (shmem_qk_size + shmem_q_size + shmem_kv_size)
  half_shmem_kv_size = shmem_kv_size // 2
  half_shmem_qk_size = shmem_qk_size // 2

  fma_suffix_lo, fma_suffix_hi = '', ''
  fma_dst_dtype_size = input_dtype_size
  cvt_suffix_lo, cvt_suffix_hi = '', ''
  if input_dtype_size == 2:
    if io_dtype == Dtype.half:
      fma_suffix_lo, fma_suffix_hi = '.F16.E0', '.F16.E1'
    elif io_dtype == Dtype.bf16:
      fma_suffix_lo, fma_suffix_hi = '.BF16.E0', '.BF16.E1'
  elif input_dtype_size == 1:
    fma_dst_dtype_size = 4
    if io_dtype == Dtype.int8:
      need_cvt2float = True
      cvt_suffix_lo, cvt_suffix_hi = '.SAT.S8', '.E1.U8_sat'
    elif io_dtype == Dtype.fp8_e4m3:
      cvt_suffix_lo, cvt_suffix_hi = '.E4M3', '.e1.e4m3'
    elif io_dtype == Dtype.fp8_e5m2:
      cvt_suffix_lo, cvt_suffix_hi = '.E5M2', '.e1.e5m2'

  varlen_name = '_varlen' if is_varlen else ''
  tme_load_dim = '3D' if is_varlen else '4D'
  size_of_int=4
</CODE>

<KERNEL_NAME>
`io_dtype.prefix`tce_flash_atten_`thread_per_block`_`nr_m_block`x`nr_n_block`x`nr_hdim_block``varlen_name``causal_name``'_persistence' if is_persistence else ''``'_max_logits' if has_max_logits else ''`
</KERNEL_NAME>
<PARAMS>
<CODE>
rst = []
if is_varlen:
  rst.append(f"""
    output_ptr, void*
    outsl_ptr, void*
    q_desc_addr, struct_S64A64
    input_key_ptr, musa_robust
    key_desc_addr, struct_S64A64
    v_desc_addr, struct_S64A64
    cu_seqlens_q_ptr, int*
    cu_seqlens_k_ptr, int*
    scale, float
    rln2_scale, float
    nr_ln2, float
    batch, int
    nheads, int
    kv_heads, int
    seqlen_q, int
    seqlen_kv, int
    head_dim, int
    head_group_ori, int
    head_group_mul, uint
    head_group_sft, uint
    ldg_key_stride, int
    total_seqlen_q, int
    total_seqlen_stride_k, int
    head_stride_k, int
    total_seqlen_stride_out, int
    head_stride_out, int
    tile_size_q, int
    tile_size_key, int
    tile_size_v, int
    outmax_ptr, void*
    tile_q_dims, many_int3x
    tile_key_dims, many_int3x
    tile_v_dims, many_int3x
  """)
else:
  rst.append(f"""
    output_ptr, void*
    outsl_ptr, void*
    input_mask_ptr, musa_robust
    q_desc_addr, struct_S64A64
    input_key_ptr, musa_robust
    key_desc_0_addr, struct_S64A64
    key_desc_1_addr, struct_S64A64
    v_desc_addr, struct_S64A64
    out_desc_addr, struct_S64A64
    scale, float
    rln2_scale, float
    nr_ln2, float
    batch, int
    nheads, int
    kv_heads, int
    seqlen_q, int
    seqlen_kv, int
    head_dim, int
    head_group_ori, int
    head_group_mul, uint
    head_group_sft, uint
    ldg_key_stride, int
    batch_stride_k, int
    head_stride_k, int
    seq_stride_k, int
    batch_stride_mask, long
    head_stride_mask, long
    seq_stride_mask, int
    batch_stride_out, int
    head_stride_out, int
    seq_stride_out, int
    tile_size_q, int
    tile_size_key, int
    tile_size_v, int
    tile_num, int
    double_block_num_sub1, int
    double_block_num, int
    seqq_mul_heads_div, int
    seqq_mul_heads_mul, uint
    seqq_mul_heads_sft, uint
    seqq_div, int
    seqq_mul, uint
    seqq_sft, uint
    outmax_ptr, void*
    tile_q_dims, many_int4x
    tile_key_dims, many_int4x
    tile_v_dims, many_int4x
    tile_out_dims, many_int4x
  """)
code = '\n'.join(rst)
</CODE>
</PARAMS>


<SMEM>
A`smem_size`
</SMEM>


<REGS>

<CODE>
rst = []
if True:
  # core loop stage reserve
  rst.append('0-8  : warp_idx, squad_idx, tid_in_warp, blkm_id, head_id, batch_id, tile_m, remain_loop, head_kv_id')
  rst.append('i:0-3 : iglobal_key_ptr<0-1>, temp_key_prt<0-1>')
  rst.append('48-111: rst_c<0-63>')
  rst.append('112-175: rst_c_softmax<0-63>')
  if mask_size > 0:
    rst.append('112-175: mask_arr<0-63>')
  rst.append('176-239: rst_acc<0-63>')
  if is_persistence:
    rst.append('a:2-3: double_block_num_, persistent_loop')
    rst.append('a:6-6: tile_idx')
    rst.append('a:5-11: load_persistent_loop, load_tile_idx, load_batch_id, load_head_id, load_blkm_id, load_tile_m, load_head_kv_id')

  rst.append('i:0-3: internal_u64<0-1>, temp<0-1>')
  # bn_mask_bitmask
  rst.append('a:1 : bn_mask')
  ## c_softmax -> shared P sts
  # core use 9-18, 21-32, 33-44
  rst.append('9-10 : ldg_key_tx, ldg_key_ty')
  rst.append('11-12 : ldg_key_ty_temp<0-1>')

  # core use 11-18
  rst.append('11-12 : sts_key_offset2, sts_key_offset3')
  rst.append('a:2-2 : ldg_key_stride_temp')
  # debug
  # rst.append('a:4-4 : zero_init_ar')
  rst.append('a:4-4 : zero_init_ar')

  rst.append('13-14 : sglobal_key_ptr<0-1>')
  rst.append('15-16 : sts_key_offset<0-1>')

  rst.append('17-18: sts_p_offset0, sts_p_offset1')
  rst.append('19-20: init_temp, xor_temp')
  rst.append('19-20: temp_div<0-1>')
  if with_causal and is_causal_lower_right and is_varlen:
    rst.append('18-20: temp_seqlen_k<0-1>, temp_seqlen_k_offset')

  ## tme output use
  rst.append('112-114 : temp_tme<0-2>')
  # init bn_mask
  rst.append('19-19: n_idx_temp0')
  # rst.append('20-28: bn_mask_temp0, bn_mask_temp1, n_idx_temp0, n_idx_temp1, lsr_0, lsr_1, last_loop_blockn, remain_kv_0, remain_kv_1')
  rst.append('21-28: max_m<0-7>')
  if has_max_logits:
    rst.append('21-24: out_max_m<0-3>')
  rst.append('25-32: max_temp<0-7>')
  rst.append('21-28: sum_m<0-7>')
  rst.append('25-32: sum_temp<0-7>')
  rst.append('i:4-7: old_max_m<0-3>')
  rst.append('33-36: alpha_m<0-3>')
  rst.append('37-40: lse_m<0-3>')
  # 41-44:
  rst.append('41-41: reg_m_idx_base')
  rst.append('42-44: ldg_key_base_offset0, ldg_key_base_offset1, sts_key_base_offset')

  rst.append('25-28: lse_m_temp<0-3>')
  # attn_mask
  if mask_size > 0:
    rst.append('9-10 : ldg_mask_ptr<0-1>')
    rst.append('45-46: ldg_mask_temp<0-1>')
    rst.append('47-47: ldg_mask_temp2')
    rst.append('i:0-3: i_ldg_mask_temp0_ptr<0-1>, i_ldg_mask_temp1_ptr<0-1>')
    rst.append('45-47: ldg_mask_offset<0-2>')

  if False:
    rst.append('120-127: causal_border<0-3>, regs_kv_id<0-3>')
    rst.append('120-127: reg_qk_border<0-7>')
    rst.append('112-115 : i_flag_regs<0-3>')

  if is_varlen:
    rst.append('9-9 : cu_seqlens_offset')
    rst.append('a:5-6 : cu_seqlens_q_reg<0-1>')
    rst.append('a:7-7 : actual_seqlen_q')
    rst.append('a:8-9 : cu_seqlens_k_reg<0-1>')
    rst.append('s:12-12 : actual_seqlen_k')

    # Final V-tail cleanup only: reuse finished K-load and max_temp scratch. It
    # must not touch 21-24, which holds the FP32 row-sum from
    # softmax_reduce_max until softmax_reduce_sum folds it.
    rst.append('10-10 : v_tail_smem_offset')
    rst.append('19-20 : v_tail_row, v_tail_valid_rows')
    rst.append('20-20 : v_tail_thread_row')
    rst.append('29-32 : v_tail_zero<0-3>')

  if with_causal:
    # causal_mask
    rst.append('45-46: causal_remain, remain_kv_loop')

  # 27-39

  ## direct output use
  rst.append('48-55: output_offset<0-7>')
  ## output logsumexp
  rst.append('56-56 : sl_out_temp0')
  rst.append('57-60 : sl_out_idx<0-3>')
  rst.append('61-66 : output_offset_base, output_temp, output_m, output_n, remain_m, remain_n')

  rst.append('8-12 : debug_offset, debug_temp<0-3>')

  # core use slot 1-4: tile_q_idxs<0-3>, 5-8: tile_key_idxs<0-3>, 9-12 tile_v_idxs<0-3>
  # slot 5-6 sglobal_key_ptr
  # 7-8: pc_temp0, pc_temp1
  # 1-4 tile_q_idxs
  # 5-8 tile_key_idxs
  # 9-12 tile_v_idxs
  rst.append('s:0-0 : phase_id')
  if is_varlen:
    rst.append('s:1-3 : tile_q_idxs<0-2>')
  else:
    rst.append('s:1-4 : tile_q_idxs<0-3>')
  # reuse tile_q_idxs
  rst.append('s:1-4 : tce_q_desc, tce_key_desc, tce_p_desc, tce_v_desc' )
  rst.append('s:5-7: bar_1_phase_id, bar_2_phase_id, bar_3_phase_id')
  rst.append('s:8: zero_init_sl')
  rst.append('s:8: pc_temp')
  rst.append('s:8: temp_inf')
  if is_varlen:
    rst.append('s:9-11 : tile_v_idxs<0-2>')
  else:
    rst.append('s:9-12 : tile_v_idxs<0-3>')
  rst.append('s:13-14 : sts_q_idx, sts_kv_idx' )
  rst.append('s:15-15 : bar_4_phase_id' )


  # output use slot
  ## direct output use
  rst.append('67-68: o_ptr<0-1>')
  rst.append('99-100: o_2_ptr<0-1>')
  rst.append('i:0-3: output1_s<0-1>, temp_s<0-1>')
  rst.append('s:9-12: output2_s<0-1>, output3_s<0-1>')
  code = '\n'.join(rst)
</CODE>

</REGS>

<FUNC=mov_c_softmax_bn_mask>
<CODE>
rst = []
mov_rst_c_bn_mask(rst)
rst.append(f'[NwwwD---]    CTRL.BASR pc_temp')
code = '\n'.join(rst)
</CODE>
</FUNC>

<FUNC=mov_c_softmax_causal_mask>
<CODE>
rst = []
mov_rst_c_causal_mask(rst)
rst.append(f'[NwwwD---]    CTRL.BASR pc_temp')
code = '\n'.join(rst)
</CODE>
</FUNC>

    ; init stage
<CODE>

def code_end(rst):
  rst.append(f'[N---D--s]		TME.DESC_IV')
  rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
  rst.append(f'[Nww-Dwww]    CTRL.NOP')
  rst.append(f'[N-wsD---]    ASYNC.SYNC')
  rst.append(f'[N--wD---]    CTRL.END')


def init_bn_mask(rst):
  rst.append(f'[Nsw-D---]    BIT.AND.LSL n_idx_temp0, ConstI3, ConstI7, tid_in_warp')
  if is_varlen:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, actual_seqlen_k.s32, n_idx_temp0.neg.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, seqlen_kv.s32, n_idx_temp0.neg.s32')
  rst.append(f'[Nsw-D---]    CVT.RTE bn_mask.F32, bn_mask.S32, 1')


def mov_rst_c_bn_mask(rst):
  pass
  if True:
    # if >= bn_mask rst_c = -inf
    for i in range(4):
      rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, ConstF{i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{0+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{16+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{32+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{48+i}], ConstX{neginf_float}')

    for i in range(4):
      rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, ConstF{4+i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{4+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{20+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{36+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{52+i}], ConstX{neginf_float}')

    for i in range(4):
      rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, ConstF{64+i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{8+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{24+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{40+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{56+i}], ConstX{neginf_float}')

    for i in range(4):
      s_fence = 's' if i == 3 else '-'
      rst.append(f'[N-{s_fence}-D---]    FOP.CMP.GE_GEZ p0, ConstF{68+i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{12+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{28+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c[{44+i}], ConstX{neginf_float}')
      rst.append(f'[N{s_fence}--D---] P0 FOP.MOV.BST1 rst_c[{60+i}], ConstX{neginf_float}')


# 0-8 64-72

def mov_rst_c_causal_mask(rst):
  if with_causal:
    for i in range(2):
      for n_idx in range(reg_n_block):
        for m_idx in range(reg_m_block):
          reg_idx = m_idx * reg_n_block * 2 + i * reg_n_block + n_idx
          wait_fence = 'www' if i == 0 and n_idx == 0 and m_idx == 0 else '---'
          s_fence = 's' if i == 1 and n_idx == reg_n_block - 1 and m_idx == reg_m_block - 1 else '-'
          rst.append(f'[N{wait_fence}D---]    FOP.CMP.GT_GZ p0, causal_remain, ConstF{-(m_idx*reg_n_block * 2) + i * 64 + n_idx}')
          rst.append(f'[N--{s_fence}D---] !P0 FOP.MOV rst_c[{reg_idx}], ConstX{neginf_float}')

def varlen_zero_v_tail(rst, label):
  rst.append(f'[NswwD---]    INT.ADD v_tail_row.s32, tile_v_idxs[2].s32, cu_seqlens_k_reg[0].neg.s32')
  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 INT.ADD v_tail_row.s32, ConstI{nr_k_block}.neg.s32, v_tail_row.s32')
  rst.append(f'[Nws-D---]    INT.ADD v_tail_valid_rows.s32, actual_seqlen_k.s32, v_tail_row.neg.s32')
  rst.append(f'[Nsw-D---]    INT.BYP.TGE p0, v_tail_valid_rows.s32, ConstI{nr_n_block}.s32')
  rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T {label}')
  rst.append(f'[Ns--D---]    BIT.ROT.LSR v_tail_thread_row, ConstI4, threadIdx_x')
  rst.append(f'[Nws-D---]    INT.ADD v_tail_row.s32, v_tail_row.s32, v_tail_thread_row.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL v_tail_smem_offset, ConstI4, threadIdx_x')
  rst.append(f'[Nws-D---]    INT.ADD v_tail_smem_offset.s32, ConstI{lm_kv_base + half_shmem_kv_size}.s32, v_tail_smem_offset.s32')
  rst.append(f'[N--sD---]    FOP.MOV.BST4 v_tail_zero[0:3], ConstF0')
  for i in range(nr_n_block // (thread_per_block // 16)):
    rst.append(f'[NswwD---]    INT.BYP.TGE p0, v_tail_row.s32, actual_seqlen_k.s32')
    rst.append(f'[Nw-sD---] P0 LMA.WR.BST1 v_tail_zero[0], LM[v_tail_smem_offset*1 + {i * thread_per_block * 16}].B128, 16')
    rst.append(f'[N-s-D---]    INT.ADD v_tail_row.s32, ConstI{thread_per_block // 16}.s32, v_tail_row.s32')
  rst.append(f'[NwwwD---]    ASYNC.SYNC')
  rst.append(f'[NwwwD---]    CTRL.NOP')
  rst.append(f'{label}:')


def output_logsumexp(rst, is_tme_store = False):
  if is_tme_store:
    rst.append(f'[Nsw-D---]    BIT.ROT.LSR  output_m, ConstI3, tid_in_warp')
    rst.append(f'[Nws-D---]    BIT.AND.LSL  output_temp, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nsw-D---]    INT.ADD  output_temp.s32, output_m.s32, output_temp.s32')
    rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI64.s32, output_temp.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD  remain_m.s32, seqlen_q.s32, output_m.neg.s32')
    rst.append(f'[Nws-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32')
  # store sl
  # (tid_in_warp // 8 + warp_idx % 4 * 4) * 1 + squad_idx * squad_m_block
  rst.append(f'[Nsw-D---]    BIT.LUT.OR.TZ p0, outsl_ptr[0], outsl_ptr[1]')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T OUTSL_END')
  fc = AutoNFence('ws')

  rst.append(f'[N-{fc()}D---]    FOP.MOV sl_out_idx0, output_m')
  rst.append(f'[N-{fc()}D---]    AF32.LOG2.BST4 lse_m[0], lse_m[0]')
  rst.append(f'[N-{fc()}D---]    FOP.ADD.BST4 lse_m[0:3], lse_m[0:3], old_max_m[0:3]')
  rst.append(f'[N-{fc()}D---]    FOP.MUL.BST4 lse_m[0:3], lse_m[0:3], nr_ln2')
  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx0.s32, tile_m.s32, sl_out_idx0.s32')

  if with_causal and is_causal_lower_right:
    rst.append(f'[NwwwD---]    CTRL.NOP')
    # mask q_idx < q-k
    # temporary use sl_out_temp0 and sl_out_idx0
    if is_varlen:
      rst.append(f'[Ns--D---]    INT.MUL temp_seqlen_k_offset.s32, batch_id.s32, ConstI{size_of_int}.s32')
      rst.append(f'[Nw--Ds--]    LSU.LD.2D temp_seqlen_k[0:1], cu_seqlens_k_ptr[0:1], temp_seqlen_k_offset, 8, 1, _, _, _')
      rst.append(f'[N-s-Dw--]    FOP.MOV sl_out_temp0, actual_seqlen_q')
      rst.append(f'[N--sD---]    INT.ADD temp_seqlen_k.s32, temp_seqlen_k[1].s32, temp_seqlen_k[0].neg.s32')
      rst.append(f'[NswwD---]    INT.ADD sl_out_temp0.s32, temp_seqlen_k.neg.s32, sl_out_temp0.s32')
    else:
      rst.append(f'[N-s-D---]    FOP.MOV sl_out_temp0, seqlen_q')
      rst.append(f'[Nsw-D---]    INT.ADD sl_out_temp0.s32, seqlen_kv.neg.s32, sl_out_temp0.s32')

    rst.append(f'[NwswD---]    INT.ADD sl_out_temp0.s32, sl_out_idx0.neg.s32, sl_out_temp0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TL p0, ConstI{0}.s32, sl_out_temp0.s32')
    rst.append(f'[Nw--D---] P0 FOP.MOV lse_m0, ConstX{neginf_float}')
    if has_max_logits:
      rst.append(f'[N---D---] P0 FOP.MOV old_max_m0, ConstX{neginf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp0, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[0:3], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[4:7], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[8:11], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[12:15], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{16}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m1, ConstX{neginf_float}')
    if has_max_logits:
      rst.append(f'[N---D---] P0 FOP.MOV old_max_m1, ConstX{neginf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp1, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[16:19], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[20:23], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[24:27], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[28:31], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{32}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m2, ConstX{neginf_float}')
    if has_max_logits:
      rst.append(f'[N---D---] P0 FOP.MOV old_max_m2, ConstX{neginf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp2, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[32:35], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[36:39], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[40:43], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[44:47], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{48}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m3, ConstX{neginf_float}')
    if has_max_logits:
      rst.append(f'[N---D---] P0 FOP.MOV old_max_m3, ConstX{neginf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp3, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[48:51], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[52:55], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[56:59], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[60:63], ConstI{0}')

  if is_varlen:
    rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx0.s32, cu_seqlens_q_reg[0].s32, sl_out_idx0.s32')
    rst.append(f'[N-{fc()}D---]    INT.MADD sl_out_temp0.s32, total_seqlen_q.s32, sl_out_idx0.s32, head_id.s32')
    rst.append(f'[N-{fc()}D---]    BIT.ROT.LSL sl_out_idx0, ConstI{lg_compute_dtype_size}, sl_out_temp0')
  else:
    rst.append(f'[N-{fc()}D---]    INT.MADD sl_out_temp0.s32, nheads.s32, head_id.s32, batch_id.s32')
    rst.append(f'[N-{fc()}D---]    INT.MADD sl_out_idx0.s32, seqlen_q.s32, sl_out_idx0.s32, sl_out_temp0.s32')
    rst.append(f'[N-{fc()}D---]    BIT.ROT.LSL sl_out_idx0, ConstI{lg_compute_dtype_size}, sl_out_idx0')

  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx1.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx0.s32')
  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx2.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx1.s32')
  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx3.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx2.s32')

  # sl_out_idx0
  if has_max_logits:
    # old_max is in the log2 domain; return the scaled natural-domain logit.
    rst.append(f'[N-{fc()}D---]    FOP.MUL.BST4 out_max_m[0:3], old_max_m[0:3], nr_ln2')
  rst.append(f'[N-{fc()}D---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_warp')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{0}.s32')
  # 4, 1, 1 x y z
  #
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m0, outsl_ptr[0:1], sl_out_idx0, 4 <.L2>')
  if has_max_logits:
    rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D out_max_m0, outmax_ptr[0:1], sl_out_idx0, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{16}.s32')
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m1, outsl_ptr[0:1], sl_out_idx1, 4 <.L2>')
  if has_max_logits:
    rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D out_max_m1, outmax_ptr[0:1], sl_out_idx1, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{32}.s32')
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m2, outsl_ptr[0:1], sl_out_idx2, 4 <.L2>')
  if has_max_logits:
    rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D out_max_m2, outmax_ptr[0:1], sl_out_idx2, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{48}.s32')
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m3, outsl_ptr[0:1], sl_out_idx3, 4 <.L2>')
  if has_max_logits:
    rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D out_max_m3, outmax_ptr[0:1], sl_out_idx3, 4 <.L2>')
  # rst.append(f'[N-wwD---]    CTRL.NOP')
  rst.append(f'OUTSL_END:')

def output_by_reg_v2(rst):
  # output_base = tile_m * seq_stride_out
  # output_m = (squad_idx * squad_m + tid_in_warp / 8 + warp_id % 4 * 4)
  # output_n = tid_in_warp % 8
  # {self.dtype}* output_warp = output_base + output_m * seq_stride_out + output_n
  # pragma unroll
  # for(int mid=0; mid < squad_m_block/16; ++mid)
  # pragma unroll
  # for(int nid=0; nid < squad_hdim_block/16; ++nid){{
    # output_warp[mid * 16 * seq_stride_out + nid * 16 + 0] = rst[mid * squad_hdim_block/16 * 2 + nid * 2 + 0];
    # output_warp[mid * 16 * seq_stride_out + nid * 16 + 8] = rst[mid * squad_hdim_block/16 * 2 + nid * 2 + 1];
  # }}
  output_pack_elem = 1
  need_cvt = input_dtype_size <= 2
  need_cvt2float = False
  # dma_suffix = dtype_suffix(input_dtype_size)
  dma_suffix = ''
  dma_pack_suffix = dtype_suffix(input_dtype_size * output_pack_elem)

  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % nr_hdim_block + (i * nid_offset_stride) // nr_hdim_block for i in range(reg_hdim_block)]
  real_reg_hdim_block = reg_hdim_block // output_pack_elem

  # output_m = (squad_idx * squad_m + tid_in_warp / 8 + warp_id % 4 * 4)
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR  output_m, ConstI3, tid_in_warp')
  rst.append(f'[Nws-D---]    BIT.AND.LSL  output_temp, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nsw-D---]    INT.ADD  output_temp.s32, output_m.s32, output_temp.s32')
  rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_idx.s32')
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.ADD  remain_m.s32, actual_seqlen_q.s32, output_m.neg.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.ADD  remain_m.s32, seqlen_q.s32, output_m.neg.s32')
  rst.append(f'[Nws-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32')
  # output_n = tid_in_warp % 8
  rst.append(f'[Nsw-D---]    BIT.LUT.AND  output_n, ConstI7, tid_in_warp')
  rst.append(f'[Nws-D---]    INT.ADD  remain_n.s32, head_dim.s32, output_n.neg.s32')
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, total_seqlen_stride_out.s32, output_n.s32, output_m.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_input_dtype_size}, output_offset_base')
    rst.append(f'[Nsw-D---]    FOP.MOV output_temp, total_seqlen_stride_out')
  else:
    rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, seq_stride_out.s32, output_n.s32, output_m.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_input_dtype_size}, output_offset_base')
    rst.append(f'[Nsw-D---]    FOP.MOV output_temp, seq_stride_out')

  rst.append(f'[Nws-D---]    FOP.MOV.BST2 o_ptr[0:1], output_ptr[0:1]')
  # 16 * seq_stride_out
  rst.append(f'[Nws-D---]    INT.MUL output_temp.s32, ConstI{16 * input_dtype_size}.s32, output_temp.s32')
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.MUL output3_s.s64, total_seqlen_stride_out.s32, tile_m.s32')
    rst.append(f'[N---D---]    INT.MUL output2_s.s64, total_seqlen_stride_out.s32, cu_seqlens_q_reg[0].s32')
    rst.append(f'[Nsw-D---]    INT.MUL output1_s.s64, head_stride_out.s32, head_id.s32')
    rst.append(f'[Nws-D---]    INT.ADD output2_s.s64, output3_s.s64, output2_s.s64')
    rst.append(f'[Nsw-D---]    INT.ADD output2_s.s64, output2_s.s64, output1_s.s64')
  else:
    rst.append(f'[Nsw-D---]    INT.MUL output3_s.s64, seq_stride_out.s32, tile_m.s32')
    rst.append(f'[Nws-D---]    INT.MUL output2_s.s64, head_stride_out.s32, head_id.s32')
    rst.append(f'[Nsw-D---]    INT.MUL output1_s.s64, batch_stride_out.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.ADD output2_s.s64, output3_s.s64, output2_s.s64')
    rst.append(f'[Nsw-D---]    INT.ADD output2_s.s64, output2_s.s64, output1_s.s64')

  s64_mul(rst, 'output1_s', 'output2_s', f'ConstI{input_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nws-D---]    INT.ADD o_ptr.s64, o_ptr.s64, output1_s.s64')

  rst.append(f'[Nw--D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')

  if not with_softmax:
    rst.append(f'[N---D-w-]    CTRL.NOP')
    rst.append(f'[Nsw-D---]    ASYNC.SYNC')

  output_logsumexp(rst, False)

  rst.append(f'[NswwD---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block-1) * 16}.s32')
  rst.append(f'[Nws-D---]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T STORE_MASK')

  for mid in range(reg_m_block):
    wait_fence = 'w' if mid == 0 else '-'
    for nid in range(reg_n_block):
      fence = 's' if nid == reg_n_block-1 else '-'
      reg_idx = mid * reg_n_block * 2 + nid * 2
      rst.append(f'[N--{wait_fence}D---]    FOP.MUL rst_acc[{reg_idx}]{fma_suffix_lo}, rst_acc[{reg_idx}], lse_m_temp{mid}')
      rst.append(f'[N{fence}--D---]    FOP.MUL rst_acc[{reg_idx + 1}]{fma_suffix_lo}, rst_acc[{reg_idx + 1}], lse_m_temp{mid}')
    reg_idx = mid * reg_n_block * 2
    last_lsu_st = 'o' if mid == reg_m_block - 1 else 's'
    rst.append(f'[Nw--Ds--]    LSU.ST.2D.L2 rst_acc[{reg_idx}]{dma_suffix}, o_ptr, output_offset{mid}, {input_dtype_size}, 16, 16')

  # rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
  rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')

  rst.append(f'STORE_MASK:')
  reg_sorted = []
  for nid in range(reg_n_block):
    reg_id = nid * 2
    reg_sorted.append((reg_id, nid_offset_list[nid]))
    reg_sorted.append((reg_id+1, nid_offset_list[nid]+dma_offset_stride))
  reg_sorted = sorted(reg_sorted, key=lambda x:x[1])

  fc2 = AutoNFence('sw')
  for mid in range(reg_m_block):
    rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_m.s32, ConstI{mid*16}.s32')
    for regid, offset in reg_sorted:
      reg_idx = mid * reg_n_block * 2 + regid
      fma_wait_cvt = 'w' if need_cvt2float and regid == reg_sorted[0][0]  else '-'
      rst.append(f'[N{fc2()}{fma_wait_cvt}D---]    FOP.MUL rst_acc[{reg_idx}]{fma_suffix_lo}, rst_acc[{reg_idx}], lse_m_temp{mid}')
      rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
      stride_str = f'{input_dtype_size*offset}.FST' if offset != 0 else f'_'
      rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_acc[{reg_idx}]{dma_suffix}, o_ptr, output_offset_base, {input_dtype_size}, 1, {stride_str}')
    rst.append(f'[N{fc2()}-D---]		INT.ADD o_ptr.s64, o_ptr.s64, output_temp.s32')
  # rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
  # code_end(rst)


def init_empty_k(rst):
  for reg_idx in range(0, 64, 4):
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[{reg_idx}:{reg_idx + 3}], ConstI0')
  rst.append(f'[N---D---] P0 FOP.MOV.BST4 lse_m_temp[0:3], ConstI0')
  rst.append(f'[N---D---] P0 FOP.MOV.BST4 lse_m[0:3], ConstI0')
  rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 old_max_m[0:3], ConstX{neginf_float}')


def c_add_input_mask(rst):
  rst.append('; C SOFTMAX add_input_mask')
  if mask_size == 1:
    rst.append(f'[N--sD---]    FOP.MOV temp_inf, ConstX{neginf_float}')
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      if True:
        fence1 = 'sw' if mid == 0 else '--'
        fence2 = 'ws' if mid == reg_m_block - 1 else '--'
        # TODO: MUSA ASM USE INT.BYP.TB1B0.TZ R0.U32, R1.E0.U8, R2.BYP0.U32, SL3.BYP1.U32
        rst.append(f'[N-{fence1}D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 0}].U32, mask_arr[{reg_idx + 4}].E0.U8, rst_c[{reg_idx + 0}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 1}].U32, mask_arr[{reg_idx + 4}].E1.U8, rst_c[{reg_idx + 1}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 2}].U32, mask_arr[{reg_idx + 4}].E2.U8, rst_c[{reg_idx + 2}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 3}].U32, mask_arr[{reg_idx + 4}].E3.U8, rst_c[{reg_idx + 3}].BYP0.U32, temp_inf.BYP1.U32, C0')

        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 4}].U32, mask_arr[{reg_idx + 5}].E0.U8, rst_c[{reg_idx + 4}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 5}].U32, mask_arr[{reg_idx + 5}].E1.U8, rst_c[{reg_idx + 5}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 6}].U32, mask_arr[{reg_idx + 5}].E2.U8, rst_c[{reg_idx + 6}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 7}].U32, mask_arr[{reg_idx + 5}].E3.U8, rst_c[{reg_idx + 7}].BYP0.U32, temp_inf.BYP1.U32, C0')

        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 8}].U32, mask_arr[{reg_idx + 12}].E0.U8, rst_c[{reg_idx + 8}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 9}].U32, mask_arr[{reg_idx + 12}].E1.U8, rst_c[{reg_idx + 9}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 10}].U32, mask_arr[{reg_idx + 12}].E2.U8, rst_c[{reg_idx + 10}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 11}].U32, mask_arr[{reg_idx + 12}].E3.U8, rst_c[{reg_idx + 11}].BYP0.U32, temp_inf.BYP1.U32, C0')

        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 12}].U32, mask_arr[{reg_idx + 13}].E0.U8, rst_c[{reg_idx + 12}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 13}].U32, mask_arr[{reg_idx + 13}].E1.U8, rst_c[{reg_idx + 13}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 14}].U32, mask_arr[{reg_idx + 13}].E2.U8, rst_c[{reg_idx + 14}].BYP0.U32, temp_inf.BYP1.U32, C0')
        rst.append(f'[N-{fence2}D---]    INT.BYP.TZ.TB1B0 rst_c[{reg_idx + 15}].U32, mask_arr[{reg_idx + 13}].E3.U8, rst_c[{reg_idx + 15}].BYP0.U32, temp_inf.BYP1.U32, C0')

      else:
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 4}].RHS_E0.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 0}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 4}].RHS_E1.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 1}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 4}].RHS_E2.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 2}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 4}].RHS_E3.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 3}], ConstX{neginf_float}')

        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 12}].RHS_E0.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 8}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 12}].RHS_E1.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 9}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 12}].RHS_E2.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 10}], ConstX{neginf_float}')
        rst.append(f'[N-swD---]    INT.BYP.TNE p0, ConstI0.E0.U8, mask_arr[{reg_idx + 12}].RHS_E3.U8')
        rst.append(f'[N-wsD---] !P0 FOP.MOV rst_c[{reg_idx + 11}], ConstX{neginf_float}')
  else:
    assert mask_size == 2
    rst.append(f'[N-w-D---]    FOP.ADD.BST4 rst_c[0:3], mask_arr[4:5]{fma_suffix_lo}, rst_c[0:3]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[4:7], mask_arr[6:7]{fma_suffix_lo}, rst_c[4:7]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[8:11], mask_arr[12:13]{fma_suffix_lo}, rst_c[8:11]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[12:15], mask_arr[14:15]{fma_suffix_lo}, rst_c[12:15]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[16:19], mask_arr[20:21]{fma_suffix_lo}, rst_c[16:19]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[20:23], mask_arr[22:23]{fma_suffix_lo}, rst_c[20:23]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[24:27], mask_arr[28:29]{fma_suffix_lo}, rst_c[24:27]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[28:31], mask_arr[30:31]{fma_suffix_lo}, rst_c[28:31]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[32:35], mask_arr[36:37]{fma_suffix_lo}, rst_c[32:35]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[36:39], mask_arr[38:39]{fma_suffix_lo}, rst_c[36:39]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[40:43], mask_arr[44:45]{fma_suffix_lo}, rst_c[40:43]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[44:47], mask_arr[46:47]{fma_suffix_lo}, rst_c[44:47]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[48:51], mask_arr[52:53]{fma_suffix_lo}, rst_c[48:51]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[52:55], mask_arr[54:55]{fma_suffix_lo}, rst_c[52:55]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 rst_c[56:59], mask_arr[60:61]{fma_suffix_lo}, rst_c[56:59]')
    rst.append(f'[N-s-D---]    FOP.ADD.BST4 rst_c[60:63], mask_arr[62:63]{fma_suffix_lo}, rst_c[60:63]')


def softmax_row_sum(rst, mid, reg_idx):
  """Row-sum of the four FP32 column groups of one mid, per lane."""
  rst.append(f'[N--wD---]    FOP.ADD.BST4 sum_temp[4:7], rst_c_softmax[{reg_idx+8}:{reg_idx+11}], rst_c_softmax[{reg_idx+12}:{reg_idx+15}]')
  rst.append(f'[N---D---]    FOP.ADD.BST4 sum_temp[0:3], rst_c_softmax[{reg_idx}:{reg_idx+3}], rst_c_softmax[{reg_idx+4}:{reg_idx+7}]')
  rst.append(f'[N---D---]    FOP.ADD.BST4 sum_temp[0:3], sum_temp[0:3], sum_temp[4:7]')
  rst.append(f'[N---D---]    FOP.ADD sum_temp0, sum_temp0, sum_temp1')
  rst.append(f'[N---D---]    FOP.ADD sum_temp2, sum_temp2, sum_temp3')
  rst.append(f'[N--sD---]    FOP.ADD sum_m{mid}, sum_temp0, sum_temp2')


def softmax_reduce_max(rst, mainloop = False):
  rst.append('; SOFTMAX REDUCE MAX')
  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_temp[4:7], rst_c[{reg_idx+8}:{reg_idx+11}], rst_c[{reg_idx+12}:{reg_idx+15}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_temp[0:3], rst_c[{reg_idx}:{reg_idx+3}], rst_c[{reg_idx+4}:{reg_idx+7}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_temp[0:3], max_temp[0:3], max_temp[4:7]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_temp{0}, max_temp{0}, max_temp{1}')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_temp{2}, max_temp{2}, max_temp{3}')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m{mid}, max_temp{0}, max_temp{2}')

  rst.append(f'[N---D---]    FOP.SWPX.BST4 max_m[{reg_m_block}:{reg_m_block+3}], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_m[{reg_m_block}:{reg_m_block+3}], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.SWPY.BST4 max_m[{reg_m_block}:{reg_m_block+3}], max_m[0:3]')
  rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_m[{reg_m_block}:{reg_m_block+3}], max_m[0:3]')
  for mid in range(reg_m_block):
    fence_s = 's' if mid == reg_m_block-1 else '-'
    fence = 'w' if mid == 0 else fence_s
    rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY max_m{mid+reg_m_block}, max_m{mid}, 4, 31')
  rst.append(f'[N--wD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_m[{reg_m_block}:{reg_m_block+3}], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 max_m[0:3], rln2_scale, max_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_m[0:3], old_max_m[0:3]')
  rst.append(f'[N--{fence_s}D---]    FOP.ADD.BST4 alpha_m[0:3], old_max_m[0:3], max_m[0:3].neg')
  rst.append(f'[N---D---]    FOP.MOV.BST4 old_max_m[0:3], max_m[0:3]')
  rst.append(f'[N-wsD---]    AF32.EXP2.BST4 alpha_m[0], alpha_m[0]')

  if mainloop:
    rst.append(f'[Nws-D---]    INT.BYP.TNE p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[N---D-w-]    CTRL.NOP')
    rst.append(f'[Nsw-D---] P0 ASYNC.ARRIVE phase_id, 1')

  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    cvt_fence = 's' if mid == reg_m_block - 1 else '-'
    wait_fence = 'w' if mid == 0 else '-'
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx}:{reg_idx+3}], rln2_scale, rst_c[{reg_idx}:{reg_idx+3}], max_m{mid}.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], rln2_scale, rst_c[{reg_idx+4}:{reg_idx+7}], max_m{mid}.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], rln2_scale, rst_c[{reg_idx+8}:{reg_idx+11}], max_m{mid}.neg')
    rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], rln2_scale, rst_c[{reg_idx+12}:{reg_idx+15}], max_m{mid}.neg')

  if not rowsum_src_16bit:
    # Exponentiate in FP32 and take the per-lane row-sum here, while the values
    # are still FP32. The P store later only narrows them in place, so its
    # registers and LM addresses stay identical to the 16-bit source path.
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      fence = 'w' if mid == 0 else '-'
      rst.append(f'[N--{fence}D---]    AF32.EXP2.BST4 rst_c_softmax[{reg_idx}], rst_c_softmax[{reg_idx}]')
      rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[{reg_idx+4}], rst_c_softmax[{reg_idx+4}]')
      rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[{reg_idx+8}], rst_c_softmax[{reg_idx+8}]')
      rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[{reg_idx+12}], rst_c_softmax[{reg_idx+12}]')
      softmax_row_sum(rst, mid, reg_idx)
def softmax_exp2(rst):
  rst.append('; SOFTMAX EXP2')
  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    exp_wait_fence = 'w' if mid == 0 else '-'
    exp_set_fence = 's' if mid == reg_m_block - 1 else '-'
    rst.append(f'[N--{exp_wait_fence}D---]    AF32.EXP2 rst_c_softmax[{reg_idx}], rst_c_softmax[{reg_idx}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+1}], rst_c_softmax[{reg_idx+1}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+2}], rst_c_softmax[{reg_idx+2}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+3}], rst_c_softmax[{reg_idx+3}]')

    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}], rst_acc[{reg_idx}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+1}], rst_acc[{reg_idx+1}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+2}], rst_acc[{reg_idx+2}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+3}], rst_acc[{reg_idx+3}], alpha_m{mid}')

    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+4}], rst_c_softmax[{reg_idx+4}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+5}], rst_c_softmax[{reg_idx+5}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+6}], rst_c_softmax[{reg_idx+6}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+7}], rst_c_softmax[{reg_idx+7}]')

    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+4}], rst_acc[{reg_idx+4}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+5}], rst_acc[{reg_idx+5}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+6}], rst_acc[{reg_idx+6}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+7}], rst_acc[{reg_idx+7}], alpha_m{mid}')

    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+8}], rst_c_softmax[{reg_idx+8}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+9}], rst_c_softmax[{reg_idx+9}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+10}], rst_c_softmax[{reg_idx+10}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+11}], rst_c_softmax[{reg_idx+11}]')

    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+8}], rst_acc[{reg_idx+8}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+9}], rst_acc[{reg_idx+9}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+10}], rst_acc[{reg_idx+10}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+11}], rst_acc[{reg_idx+11}], alpha_m{mid}')

    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+12}], rst_c_softmax[{reg_idx+12}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+13}], rst_c_softmax[{reg_idx+13}]')
    rst.append(f'[N---D---]    AF32.EXP2 rst_c_softmax[{reg_idx+14}], rst_c_softmax[{reg_idx+14}]')
    rst.append(f'[N--{exp_set_fence}D---]    AF32.EXP2 rst_c_softmax[{reg_idx+15}], rst_c_softmax[{reg_idx+15}]')

    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+12}], rst_acc[{reg_idx+12}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+13}], rst_acc[{reg_idx+13}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+14}], rst_acc[{reg_idx+14}], alpha_m{mid}')
    rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx+15}], rst_acc[{reg_idx+15}], alpha_m{mid}')


def softmax_reduce_sum(rst):
  rst.append('; SOFTMAX REDUCE SUM')
  if rowsum_src_16bit:
    for mid in range(reg_m_block):
      fence = 'w' if mid == 0 else '-'
      reg_idx = mid * reg_n_block * 2
      rst.append(f'[N--{fence}D---]    FOP.ADD.BST4 sum_temp[4:7], rst_c_softmax[{reg_idx+8}:{reg_idx+9}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+10}:{reg_idx+11}]{fma_suffix_lo}')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_temp[0:3], rst_c_softmax[{reg_idx}:{reg_idx+1}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+2}:{reg_idx+3}]{fma_suffix_lo}')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_temp[0:3], sum_temp[0:3], sum_temp[4:7]')
      rst.append(f'[N---D---]    FOP.ADD sum_temp0, sum_temp0, sum_temp1')
      rst.append(f'[N---D---]    FOP.ADD sum_temp2, sum_temp2, sum_temp3')
      rst.append(f'[N---D---]    FOP.ADD sum_m{mid}, sum_temp0, sum_temp2')
  # FP32 source path: sum_m<0-3> was already accumulated by softmax_reduce_max
  # before the P values were narrowed, so only the cross-lane fold remains.
  rst.append(f'[N---D---]    FOP.SWPX.BST4 sum_m[{reg_m_block}:{reg_m_block+3}], sum_m[0:3]')
  rst.append(f'[N---D---]    FOP.ADD.BST4 sum_m[0:3], sum_m[{reg_m_block}:{reg_m_block+3}], sum_m[0:3]')
  rst.append(f'[N---D---]    FOP.SWPY.BST4 sum_m[{reg_m_block}:{reg_m_block+3}], sum_m[0:3]')
  rst.append(f'[N--sD---]    FOP.ADD.BST4 sum_m[0:3], sum_m[{reg_m_block}:{reg_m_block+3}], sum_m[0:3]')
  for mid in range(reg_m_block):
    fence_s = 's' if mid == reg_m_block-1 else '-'
    fence = 'w' if mid == 0 else fence_s
    rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY sum_m{mid+reg_m_block}, sum_m{mid}, 4, 31')
  rst.append(f'[N--wD---]    FOP.ADD.BST4  sum_m[0:3], sum_m[{reg_m_block}:{reg_m_block+3}], sum_m[0:3]')
  rst.append(f'[N--sD---]    FOP.FMA.BST4 lse_m[0:3], lse_m[0:3], alpha_m[0:3], sum_m[0:3]')

  # Only the non-block softmax path (softmax_exp2 + storeQK) needs the in-place
  # narrowing; the block paths already staged the packed P copy.
  if not rowsum_src_16bit and not softmax_block:
    for mid in range(reg_m_block):
      for nid in range(0, reg_n_block):
        reg_idx = mid * reg_n_block * 2 + nid * 2
        dst_reg_idx = mid * reg_n_block + nid
        cvt_fence = 's' if mid == reg_m_block - 1 and nid == reg_n_block - 1 else '-'
        wait_fence = 'w' if mid == 0 and nid == 0 else '-'
        rst.append(f'[N--{wait_fence}D---]    FOP.FMA rst_c_softmax[{dst_reg_idx}]{fma_suffix_lo}, ConstF1, rst_c_softmax[{reg_idx}], ConstF0')
        rst.append(f'[N--{cvt_fence}D---]    FOP.FMA rst_c_softmax[{dst_reg_idx}]{fma_suffix_hi}, ConstF1, rst_c_softmax[{reg_idx+1}], ConstF0')


def c_softmax_init(rst):
  rst.append('; C SOFTMAX INIT')
  if mask_size == 0:
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      wait_fence = 'w' if mid == 0 else '-'
      cvt_fence = 's' if mid == reg_m_block - 1 else '-'
      rst.append(f'[Nw-{wait_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx}:{reg_idx+3}], rln2_scale, rst_c[{reg_idx}:{reg_idx+3}], ConstF0')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], rln2_scale, rst_c[{reg_idx+4}:{reg_idx+7}], ConstF0')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], rln2_scale, rst_c[{reg_idx+8}:{reg_idx+11}], ConstF0')
      rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], rln2_scale, rst_c[{reg_idx+12}:{reg_idx+15}], ConstF0')


def storeQK_sg16_ss256(rst):
  if not with_softmax:
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx}:{reg_idx+1}]{fma_suffix_lo}, rst_c_softmax[{reg_idx}:{reg_idx+3}], ConstF1')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+2}:{reg_idx+3}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+4}:{reg_idx+7}], ConstF1')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+9}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+8}:{reg_idx+11}], ConstF1')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+10}:{reg_idx+11}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+12}:{reg_idx+15}], ConstF1')
      #rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx}:{reg_idx+1}]{fma_suffix_lo}, ConstF128, ConstF1')
      #rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+2}:{reg_idx+3}]{fma_suffix_lo}, ConstF128, ConstF1')
      #rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+9}]{fma_suffix_lo}, ConstF128, ConstF1')
      #rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[{reg_idx+10}:{reg_idx+11}]{fma_suffix_lo}, ConstF128, ConstF1')

  rst.append('; SOFTMAX STOREQK')
  for mid in range(reg_m_block): # reg_m_block 4  reg_n_block 8
    sts_p_idx = (mid % 2)
    reg_idx = mid * reg_n_block * 2
    set_fence = 'o' if mid == reg_m_block - 1 else 's'
    wait_fence = 'ww' if mid == 0 else '--'
    rst.append(f'[N-{wait_fence}D--o]    LMA.WR.BST1 rst_c_softmax[{reg_idx}], LM[sts_p_offset{sts_p_idx}*1 + {lm_qk_base + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    rst.append(f'[N-{wait_fence}Do--]    LMA.WR.BST1 rst_c_softmax[{reg_idx+8}], LM[sts_p_offset{sts_p_idx}*1 + {lm_qk_base + half_shmem_qk_size + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
  rst.append(f'[Nsw-D---]    ASYNC.SYNC')


def softmax_main_block0(rst, b_m = 0, e_m = reg_m_block, main_loop = False):
  rst.append('; SOFTMAX BLOCK0: EXP2, LMA, UPDATE ACC')
  use_bst = True
  for mid in range(b_m, e_m):
    reg_idx = mid * reg_n_block * 2
    exp_wait_fence = 'w' if mid == 0 else '-'
    exp_set_fence = 's' if mid == e_m - 1 else '-'
    fop_set_fence = 's' if mid == reg_m_block - 1 else '-'
    if rowsum_src_16bit:
      exp_col0 = f'AF32.EXP2.BST4 rst_c_softmax[{reg_idx}]{fma_suffix_lo}, rst_c_softmax[{reg_idx}]'
      exp_col1 = f'AF32.EXP2.BST4 rst_c_softmax[{reg_idx+2}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+4}]'
      exp_col2 = f'AF32.EXP2.BST4 rst_c_softmax[{reg_idx+8}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+8}]'
    else:
      # softmax_reduce_max already exponentiated in FP32; here we only narrow
      # into the same destination pair the 16-bit source path uses.
      exp_col0 = f'FOP.MUL.BST4 rst_c_softmax[{reg_idx}:{reg_idx+1}]{fma_suffix_lo}, rst_c_softmax[{reg_idx}:{reg_idx+3}], ConstF1'
      exp_col1 = f'FOP.MUL.BST4 rst_c_softmax[{reg_idx+2}:{reg_idx+3}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+4}:{reg_idx+7}], ConstF1'
      exp_col2 = f'FOP.MUL.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+9}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+8}:{reg_idx+11}], ConstF1'
    if main_loop:
      rst.append(f'[N--{exp_wait_fence}D---]    {exp_col0}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx}:{reg_idx+3}], rst_acc[{reg_idx}:{reg_idx+3}], alpha_m{mid}')
      rst.append(f'[N---D---]    {exp_col1}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx+4}:{reg_idx+7}], rst_acc[{reg_idx+4}:{reg_idx+7}], alpha_m{mid}')
      rst.append(f'[N--{exp_set_fence}D---]    {exp_col2}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx+8}:{reg_idx+11}], rst_acc[{reg_idx+8}:{reg_idx+11}], alpha_m{mid}')
      rst.append(f'[N-{fop_set_fence}-D---]    FOP.MUL.BST4 rst_acc[{reg_idx+12}:{reg_idx+15}], rst_acc[{reg_idx+12}:{reg_idx+15}], alpha_m{mid}')
    else:
      rst.append(f'[N--{exp_wait_fence}D---]    {exp_col0}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx}:{reg_idx+3}], rst_acc[{reg_idx}:{reg_idx+3}], alpha_m{mid}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx+4}:{reg_idx+7}], rst_acc[{reg_idx+4}:{reg_idx+7}], alpha_m{mid}')
      rst.append(f'[N--{exp_set_fence}D---]    {exp_col1}')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[{reg_idx+8}:{reg_idx+11}], rst_acc[{reg_idx+8}:{reg_idx+11}], alpha_m{mid}')
      rst.append(f'[N-{fop_set_fence}-D---]    FOP.MUL.BST4 rst_acc[{reg_idx+12}:{reg_idx+15}], rst_acc[{reg_idx+12}:{reg_idx+15}], alpha_m{mid}')

  if main_loop and b_m == 0:
    if mask_size > 0:
      pass
      rst.append(f'[N--wD--s]    LSU.LD.2D mask_arr[4:{4+mask_size*2-1}], ldg_mask_ptr[0:1],  _, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
      rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[20:{20+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset0, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
  if main_loop and b_m == 2:
    if mask_size > 0:
      pass
      rst.append(f'[N--wD--s]    LSU.LD.2D mask_arr[36:{36+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset1, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
      rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[52:{52+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset2, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
  for mid in range(b_m, e_m):
    sts_p_idx = (mid % 2)
    reg_idx = mid * reg_n_block * 2
    wait_fence = 'w' if mid == b_m else '-'
    rst.append(f'[N--{wait_fence}D--s]    LMA.WR.BST1 rst_c_softmax[{reg_idx}], LM[sts_p_offset{sts_p_idx}*1 + {lm_qk_base + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
def softmax_main_block1(rst, main_loop = False):
  rst.append('; SOFTMAX BLOCK1: EXP2, LMA')
  rst.append('; SOFTMAX BLOCK N3')
  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    exp_wait_fence = 'w' if mid == 0 else '-'
    exp_set_fence = 's' if mid == reg_m_block - 1 else '-'
    use_bst = True
    if rowsum_src_16bit:
      exp_col0 = f'AF32.EXP2.BST4 rst_c_softmax[{reg_idx+8}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+8}]'
      exp_col1 = f'AF32.EXP2.BST4 rst_c_softmax[{reg_idx+10}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+12}]'
    else:
      exp_col0 = f'FOP.MUL.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+9}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+8}:{reg_idx+11}], ConstF1'
      exp_col1 = f'FOP.MUL.BST4 rst_c_softmax[{reg_idx+10}:{reg_idx+11}]{fma_suffix_lo}, rst_c_softmax[{reg_idx+12}:{reg_idx+15}], ConstF1'
    if main_loop:
      # Columns 8-11 were already exponentiated by softmax_main_block0.
      rst.append(f'[N--{exp_set_fence}D---]    {exp_col1}')
    else:
      rst.append(f'[N---D---]    {exp_col0}')
      rst.append(f'[N--{exp_set_fence}D---]    {exp_col1}')

  if main_loop:
    if mask_size > 0:
      rst.append(f'[N--wDs--]    LSU.LD.2D mask_arr[12:{12+mask_size*2-1}], ldg_mask_ptr[0:1], _, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
      rst.append(f'[N---Ds--]    LSU.LD.2D mask_arr[28:{28+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset0, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
      rst.append(f'[N---Ds--]    LSU.LD.2D mask_arr[44:{44+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset1, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
      rst.append(f'[N---Ds--]    LSU.LD.2D mask_arr[60:{60+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset2, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
  for mid in range(reg_m_block):
    sts_p_idx = (mid % 2)
    reg_idx = mid * reg_n_block * 2
    wait_fence = 'w' if mid == 0 else '-'
    rst.append(f'[N--{wait_fence}Ds--]    LMA.WR.BST1 rst_c_softmax[{reg_idx+8}], LM[sts_p_offset{sts_p_idx}*1 + {lm_qk_base + half_shmem_qk_size + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')

def main_loop(rst, zero_c=False, loop_name=None):
  assert loop_name is not None, 'only support main loop'
  rst.append(f'{loop_name}:')
  # TODO: DEBUG WAIT 1
  rst.append(f'[Nws-D---]    ASYNC.WAIT 1, bar_1_phase_id')
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 3')
  rst.append(f'[N-w-DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{compute_suffix}, tce_q_desc.x0y0.{input_suffix}.{suffix_tce_q}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_key}, {first_tce_c_reg}, _')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_1_phase_id, ConstI1, bar_1_phase_id')
  if mask_size > 0:
    rst.append(f'[N--sD---]    INT.ADD ldg_mask_ptr.s64, ldg_mask_ptr.s64, ConstI{nr_n_block*mask_size}.s32')
  if with_softmax:
    softmax_main_block0(rst, 0, 2, True)

  rst.append(f'[Nws-D---]    ASYNC.WAIT 3, bar_3_phase_id')
  rst.append(f'[N-s-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-s-D---] P0 ASYNC.ADD_TRANS 2, tile_size_v')
  rst.append(f'[N-wsD---] P0 TME.LD.{tme_load_dim} sts_kv_idx, v_desc_addr[0],  tile_v_idxs[0], tile_v_dims[0], 2, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss_v}_{tme_load_sl_v}>')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_3_phase_id, ConstI1, bar_3_phase_id')
  rst.append('; WAIT TCE SYNC FENCE')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N-w-DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{compute_suffix}, tce_q_desc.x0y4.{input_suffix}.{suffix_tce_q}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_key}, {tce_c_reg}, _')
  rst.append(f'[N-s-D---]    ASYNC.ARRIVE phase_id, 2')
  if with_softmax:
    if not softmax_block:
      softmax_exp2(rst)
      if not rowsum_src_16bit:
        softmax_reduce_sum(rst)
      storeQK_sg16_ss256(rst)
    else:
      pass
      softmax_main_block0(rst, 2, 4, True)
  else:
    storeQK_sg16_ss256(rst)

  rst.append(f'[N--sD---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr.s64, ldg_key_stride_temp.s32')
  rst.append('; WAIT TCE/LMA DFENCE')

  rst.append('; WAIT TCE SYNC FENCE')
  rst.append(f'[N---Dw-w]    CTRL.NOP')

  rst.append(f'[N-s-D---]    ASYNC.WAIT 2, bar_2_phase_id')

  rst.append(f'[N-s-D---]    FOP.MOV zero_init_sl, zero_init_ar')
  # TCE PV[0] compute [0-64]
  rst.append(f'[N-w-DS-s]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y0.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y0.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, zero_init_sl')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_2_phase_id, ConstI1, bar_2_phase_id')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 3')
  if with_softmax and softmax_block:
    pass
    softmax_main_block1(rst, True)
  if with_softmax:
    softmax_reduce_sum(rst)

  if mask_size > 0:
    rst.append(f'[N---Dw--]    CTRL.NOP')

  ### if remain_loop > 1
  rst.append(f'[Nws-D---]    ASYNC.WAIT 3, bar_3_phase_id')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_3_phase_id, ConstI1, bar_3_phase_id')
  rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-wwD-s-] P0 LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---D-s-] P0 LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---D-s-] P0 LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N--sD-s-] P0 LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')

  ### else load v
  if is_varlen:
    rst.append(f'[N-swD---]    INT.ADD tile_v_idxs[2].s32, ConstI{nr_n_block}.s32, tile_v_idxs[2].s32')
  else:
    rst.append(f'[N-swD---]    INT.ADD tile_v_idxs[{v_k_idx}].s32, ConstI{nr_n_block}.s32, tile_v_idxs[{v_k_idx}].s32')
  rst.append(f'[N-s-D---]    INT.BYP.TE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-s-D---]    INT.BYP.TLE.AP p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-s-D---] P0 ASYNC.ADD_TRANS 4, tile_size_v')
  rst.append(f'[N-swD---] P0 INT.ADD sts_kv_idx.s32, sts_kv_idx.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[N-wsD---] P0 TME.LD.{tme_load_dim} sts_kv_idx, v_desc_addr[0],  tile_v_idxs[0], tile_v_dims[0], 4, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss_v}_{tme_load_sl_v}>')

  rst.append('; WAIT TCE SYNC FENCE')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N-w-DS-s]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y4.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y1.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, _')

  rst.append(f'[N-swDw--]    INT.BYP.TE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-s-D---] P0 INT.ADD tce_v_desc.s32, ConstI{half_shmem_kv_size}.s32, tce_v_desc.s32')
  rst.append(f'[N-swD---] P0 ASYNC.ARRIVE phase_id, 4')


  if mask_size > 0:
    c_add_input_mask(rst)

  # remain_kv_loop
  if with_causal:
    rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_kv_loop.s32, ConstI1.s32')
  else:
    rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')

  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0T BB0_no_mov_c_softmax_bn_mask')
  # TODO(yunqiao.jiang): musaasm bug
  # if is_varlen:
  if True:
    mov_rst_c_bn_mask(rst)
  else:
    rst.append(f'[Nww-D---]    CTRL.BR pc_temp, mov_c_softmax_bn_mask@musarel32@dword')

  rst.append(f'BB0_no_mov_c_softmax_bn_mask:')

  if with_causal:
    if is_causal_lower_right:
      rst.append(f'[Nsw-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI3.s32')
    else:
      rst.append(f'[Nsw-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI2.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T BB0_no_mov_c_softmax_causal_mask')
    # TODO(yunqiao.jiang): musaasm bug
    # if is_varlen:
    if True:
      mov_rst_c_causal_mask(rst)
    else:
      rst.append(f'[Nww-D---]    CTRL.BR pc_temp, mov_c_softmax_causal_mask@musarel32@dword')
    rst.append(f'BB0_no_mov_c_softmax_causal_mask:')
    rst.append(f'[Nws-D---]    FOP.ADD causal_remain, causal_remain, ConstF{nr_n_block}.neg')


  if with_softmax:
    softmax_reduce_max(rst, True)
  else:
    c_softmax_init(rst)

  rst.append(f'[Ns--D---]    FOP.MOV zero_init_ar, ConstI1')
  # update bn_mask
  rst.append(f'[N--sD---]    FOP.ADD bn_mask, bn_mask, ConstF{nr_n_block}.neg')
  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  if with_causal:
    rst.append(f'[NswwD---]    INT.ADD remain_kv_loop.s32, ConstI1.neg.s32, remain_kv_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T {loop_name}')

def get_block_idx(rst, fc=AutoNFence('ws')):
    rst.extend(fast_divmod('batch_id', 'I0', 'tile_idx', 'seqq_mul_heads_div', 'seqq_mul_heads_mul', 'seqq_mul_heads_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    rst.extend(fast_divmod('head_id', 'blkm_id', 'I0', 'seqq_div', 'seqq_mul', 'seqq_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
rst = []
if True:
  trans_q = False
  trans_key = True
  trans_p = False
  trans_v = False
  load_swizzle_line_sz_q = 256
  load_swizzle_sector_sz_q = TCE.swizzle_pattern_get(trans_q, io_dtype)
  load_swizzle_stride_q = 256

  load_swizzle_line_sz_key = 256
  load_swizzle_sector_sz_key = TCE.swizzle_pattern_get(not trans_key, io_dtype)
  load_swizzle_stride_key = 256

  load_swizzle_line_sz_p = 256
  load_swizzle_sector_sz_p = TCE.swizzle_pattern_get(trans_p, io_dtype)
  load_swizzle_stride_p = 256

  load_swizzle_line_sz_v = 256
  load_swizzle_sector_sz_v = TCE.swizzle_pattern_get(not trans_v, io_dtype)
  load_swizzle_stride_v = 256

  tme_load_sg_q = f'SG_{load_swizzle_sector_sz_q}B'
  tce_load_sg_q = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_q}B']
  tme_load_ss_q = f'SS_{load_swizzle_stride_q}B'
  tme_load_sl_q = f'SL_{load_swizzle_line_sz_q}B'

  tme_load_sg_key = f'SG_{load_swizzle_sector_sz_key}B'
  tce_load_sg_key = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_key}B']
  tme_load_ss_key = f'SS_{load_swizzle_stride_key}B'
  tme_load_sl_key = f'SL_{load_swizzle_line_sz_key}B'

  tme_load_sg_p = f'SG_{load_swizzle_sector_sz_p}B'
  tce_load_sg_p = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_p}B']
  tme_load_ss_p = f'SS_{load_swizzle_stride_p}B'
  tme_load_sl_p = f'SL_{load_swizzle_line_sz_p}B'

  tme_load_sg_v = f'SG_{load_swizzle_sector_sz_v}B'
  tce_load_sg_v = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_v}B']
  tme_load_ss_v = f'SS_{load_swizzle_stride_v}B'
  tme_load_sl_v = f'SL_{load_swizzle_line_sz_v}B'

  tme_n_block = nr_n_block
  lg2_nr_n_block = int(math.log2(nr_n_block))
  zero_c = False
  zero_acc = False
  first_tce_c_reg = '_'
  tce_c_reg = '_' if zero_c else f'rst_c{reg_c_layout}.{compute_suffix}'
  tce_acc_reg = '_' if zero_acc else f'rst_acc{reg_acc_layout}.{compute_suffix}'
  ### NOTE: use shmem sync fence for TCE sync all warps
  rst.append(f'[N---D---]    CTRL.SETIPFMODE 3')
  if is_persistence:
    rst.append(f'[N---D---]    FOP.MOV persistent_loop, ConstI0')
    rst.append(f'[N---D---]		 FOP.MOV double_block_num_, double_block_num')
    rst.append(f'[N---D--o]    LMA.RD.BST1 tile_idx, LM[blockIdx_x].U32, 4')
  else:
    if with_causal:
      rst.append(f'[N---D--s]    LMA.RD.BST1 blkm_id, LM[0*1+blockIdx_z].U32, 4')
      rst.append(f'[N---D--s]    LMA.RD.BST1 head_id, LM[0*1+blockIdx_x].U32, 4')
      rst.append(f'[N---D--o]    LMA.RD.BST1 batch_id, LM[0*1+blockIdx_y].U32, 4')
    else:
      rst.append(f'[N---D--s]    LMA.RD.BST1 blkm_id, LM[0*1+blockIdx_x].U32, 4')
      rst.append(f'[N---D--s]    LMA.RD.BST1 head_id, LM[0*1+blockIdx_y].U32, 4')
      rst.append(f'[N---D--o]    LMA.RD.BST1 batch_id, LM[0*1+blockIdx_z].U32, 4')

  rst.append(f'[Ns--D---]    INT.BYP.TE p0, ConstI0.s32, threadIdx_x.s32')
  rst.append(f'[Nw--D---] P0 ASYNC.INIT_ARRIVAL 1, {nr_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 2, {nr_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 3, {nr_warp}, 0')
  rst.append(f'[N-s-D---] P0 ASYNC.INIT_ARRIVAL 4, {nr_warp}, 0')
  ## NOTE: this sync for all warp read blockidx, make sure async bar is ready
  rst.append(f'[Nsw-D---]    ASYNC.SYNC')
  rst.append(f'[N---D---]    FOP.MOV bar_1_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV bar_2_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV bar_3_phase_id, ConstI0')
  rst.append(f'[Ns--D---]    FOP.MOV bar_4_phase_id, ConstI0')
  if is_varlen:
    rst.append(f'[Nws-D---]    INT.MUL cu_seqlens_offset.s32, batch_id.s32, ConstI{size_of_int}.s32')
    rst.append(f'[N-wwD--s]    LSU.LD.2D cu_seqlens_q_reg[0:1], cu_seqlens_q_ptr[0:1], cu_seqlens_offset, 8, 1, _, _, _')
    rst.append(f'[N---D--o]    LSU.LD.2D cu_seqlens_k_reg[0:1], cu_seqlens_k_ptr[0:1], cu_seqlens_offset, 8, 1, _, _, _')
    rst.append(f'[N---D---]    INT.ADD actual_seqlen_q.s32, cu_seqlens_q_reg[1].s32, cu_seqlens_q_reg[0].neg.s32')
    rst.append(f'[N---D---]    INT.ADD actual_seqlen_k.s32, cu_seqlens_k_reg[1].s32, cu_seqlens_k_reg[0].neg.s32')

  if is_persistence:
    # rst.append('PERSISTENCE_LOOP:')
    get_block_idx(rst)

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, head_id.u32')
  rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR head_kv_id, head_group_sft, temp_div[1]')
  rst.append(f'[Nsw-D---]    INT.BYP.PRB head_kv_id.s32, head_id.s32, head_kv_id.s32.BYP0, p0')
  if False:
    rst.append(f'[N-s-D---]    INT.ADD remain_loop.s32, seqlen_kv.s32, ConstI{nr_n_block-1}.s32')
    rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_n_block}, remain_loop')
    # remain_kv_loop = remain_loop
    if with_causal:
      rst.append(f'[Nws-D---]    INT.ADD remain_kv_loop.s32, ConstI0.s32, remain_loop.s32')
  rst.append(f'[N---D---]    BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')
  rst.append(f'[N---D---]    BIT.ROT.LSR squad_idx, ConstI7, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
  rst.append(f'[Ns--D---]    INT.MUL tile_m.s32, ConstI{nr_m_block}.s32, blkm_id.s32')


  if True:
    rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')

  rst.append(f'[N---D---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')

  if is_varlen:
    rst.append(f'[Nw-sD---]    FOP.MOV tile_q_idxs[2], cu_seqlens_q_reg[0]')
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[1], head_id')
    rst.append(f'[N-swD---]    INT.ADD tile_q_idxs[2].s32, tile_m.s32, tile_q_idxs[2].s32')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_k_idx}], ConstI0')
    rst.append(f'[Nw--D---]    FOP.MOV tile_q_idxs[{q_m_idx}], tile_m')
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], head_id')
    rst.append(f'[N--sD---]    FOP.MOV tile_q_idxs[3], batch_id')
  rst.append(f'[Ns--D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')

  if is_varlen:
    rst.append(f'[NwswD---]    INT.BYP.TL p0, tile_m.s32, actual_seqlen_q.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F GLOBAL_END')
    rst.append(f'[NwswD---]    INT.BYP.TE p0, actual_seqlen_k.s32, ConstI0.s32')
    # The n1 wait below consumes the INT.BYP.TE predicate fence. Non-empty K
    # skips the predicated initialization; empty K executes it and then exits.
    rst.append(f'[N-w-D---]    CTRL.BR.ALLP0F NON_EMPTY_K')
    init_empty_k(rst)
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0T END_LOOP')
    rst.append('NON_EMPTY_K:')

  ## warp_idx 0 and 1 -> TME LOAD
  ## warp_idx 0 -> [0, nr_k_block]
  ## warp_idx 1 -> [nr_k_block, nr_hdim_block]
  rst.append(f'[N-s-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-wwD---] P0 INT.ADD sts_q_idx.s32, ConstI{nr_m_block * nr_k_block * io_dtype.bits//8}.s32, sts_q_idx.s32')
  rst.append(f'[Nsw-D---] P0 INT.ADD tile_q_idxs[{q_k_idx}].s32, ConstI{nr_k_block}.s32, tile_q_idxs[{q_k_idx}].s32')
  rst.append(f'[Nws-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_q')
  ## TME load cache Q
  rst.append(f'[Nws-D---] P0 TME.LD.{tme_load_dim} sts_q_idx, q_desc_addr[0],  tile_q_idxs[0], tile_q_dims[0], 1, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss_q}_{tme_load_sl_q}>')

  # LDLMS load key
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, total_seqlen_stride_k.s32,  cu_seqlens_k_reg[0].s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, head_stride_k.s32, temp_key_prt.s64, head_kv_id.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, batch_stride_k.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, head_stride_k.s32, temp_key_prt.s64, head_kv_id.s32')
  s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')
  # ldg_key_tx = 0-7
  # ldg_key_ty = 0-63
  fc = AutoNFence('ws')
  rst.append(f'[Nws-D---]    BIT.AND.LSL ldg_key_tx, ConstI3, ConstI7, threadIdx_x')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR ldg_key_ty, ConstI3, threadIdx_x')

  # map_rst = {}
  # inner_stride = skip (8)
  # outer_stride = inner_stride * 8 (64)
  # for n in range(128):
  #     inner = n % outer_stride
  #     outer = n // outer_stride * outer_stride
  #     target = (inner * inner_stride) // outer_stride + (inner * inner_stride) % outer_stride + outer
  #     map_rst[n] = target

  # tid0: 0 1 2 3 4 5 6 7 64 65 66 67 68 69 70 71
  # inner = (ty % 64)
  # outer = ty // 64 * 64 ---> 0
  # target = (ty * 8) // 64 + (ty * 8) % 64
  # tid0: 0 64 1 65 2 66 3 67 4 68 5 69 6 70 7 71
  # ty * 8 // 128 + ty * 8 % 128
  # ldg_key_offset0 = ldg_key_ty * seq_stride_k + ldg_key_tx
  # ldg_key_offset1 = (ldg_key_ty + 64) * seq_stride_k + ldg_key_tx
  # ldg_key_stride = nr_block_n * seq_stride_k
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL init_temp, ConstI3, ldg_key_ty')
  # (ty * 8) / 64, (ty * 8) % 64
  rst.append(f'[Nws-D---]    BIT.ROT.LSR ldg_key_ty_temp0, ConstI6, init_temp')
  rst.append(f'[Nsw-D---]    BIT.LUT.AND ldg_key_ty_temp1, ConstI63, init_temp')
  rst.append(f'[Nws-D---]    INT.ADD ldg_key_ty_temp0.s32, ldg_key_ty_temp0.s32, ldg_key_ty_temp1.s32')
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset0.s32, total_seqlen_stride_k.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset0.s32, seq_stride_k.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')
  rst.append(f'[Nws-D---]    INT.MADD sts_key_base_offset.s32, ConstI{nr_k_block}.s32, ldg_key_tx.s32, ldg_key_ty.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL ldg_key_base_offset0, ConstI{lg_input_dtype_size}, ldg_key_base_offset0')
  rst.append(f'[Nws-D---]    BIT.ROT.LSL sts_key_base_offset, ConstI{lg_input_dtype_size}, sts_key_base_offset')

  rst.append(f'[Nsw-D---]    INT.ADD sts_key_base_offset.s32, ConstI{lm_kv_base}.s32, sts_key_base_offset.s32')

  rst.append(f'[Nws-D---]    INT.ADD ldg_key_ty_temp0.s32, ldg_key_ty_temp0.s32, ConstI{64}.s32')
  if is_varlen:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset1.s32, total_seqlen_stride_k.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset1.s32, seq_stride_k.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL ldg_key_base_offset1, ConstI{lg_input_dtype_size}, ldg_key_base_offset1')

  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_key_base_offset')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_key_base_offset, xor_temp, sts_key_base_offset')

  rst.append(f'[Nww-D---]    INT.ADD sts_key_offset1.s32, ConstI{64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset2.s32, ConstI{2 * 64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')
  rst.append(f'[N-s-D---]    INT.ADD sts_key_offset3.s32, ConstI{3 * 64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')

  rst.append(f'[N---D---]    FOP.MOV ldg_key_stride_temp, ldg_key_stride')
  rst.append(f'[N-s-D---]    FOP.MOV sts_key_offset0, sts_key_base_offset')

  rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')

  # ori_sts(temp_tme2) = (tid_in_warp // 8 + warp_idx % 4 * 4) * nr_k_block + (tid_in_warp % 8) * 8 + squad_idx * squad_block_m * nr_k_block
  rst.append(f'[Nsw-D---]    INT.MUL temp_tme2.s32, ConstI{nr_k_block}.s32, reg_m_idx_base.s32')
  rst.append(f'[Nws-D---]    BIT.AND.LSL temp_tme1, ConstI3, ConstI7, tid_in_warp')
  rst.append(f'[Nsw-D---]    INT.ADD temp_tme2.s32, temp_tme2.s32, temp_tme1.s32')
  rst.append(f'[Nws-D---]    BIT.ROT.LSL temp_tme2,  ConstI{lg_input_dtype_size}, temp_tme2')
  rst.append(f'[Nsw-D---]    INT.MADD temp_tme2.s32, ConstI{squad_m_block * nr_k_block * io_dtype.bits // 8}.s32, temp_tme2.s32, squad_idx.s32')

  # xor (warp_id % 4 * 2 + tid_in_warp // 16) * 16)
  rst.append(f'[Nws-D---]    BIT.AND.LSL temp_tme0, ConstI1, ConstI3, warp_idx')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR temp_tme1, ConstI4, tid_in_warp')
  rst.append(f'[Nws-D---]    INT.ADD temp_tme0.s32, temp_tme1.s32, temp_tme0.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL xor_temp, ConstI4, temp_tme0')

  rst.append(f'[Nws-D---]    INT.ADD sts_p_offset0.s32, ConstI{0}.s32, temp_tme2.s32')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset0, xor_temp, sts_p_offset0')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR sts_p_offset1, ConstI{128}, sts_p_offset0')

  if is_persistence:
    pass
    rst.append('PERSISTENCE_LOOP:')

  if True:
    if is_varlen:
      rst.append(f'[N-s-D---]    INT.ADD remain_loop.s32, actual_seqlen_k.s32, ConstI{nr_n_block-1}.s32')
    else:
      rst.append(f'[N-s-D---]    INT.ADD remain_loop.s32, seqlen_kv.s32, ConstI{nr_n_block-1}.s32')

    rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_n_block}, remain_loop')

    # remain_kv_loop = remain_loop
    if with_causal:
      rst.append(f'[Nws-D---]    INT.ADD remain_kv_loop.s32, ConstI0.s32, remain_loop.s32')
      rst.append(f'[Nws-D---]    INT.ADD init_temp.s32, ConstI{nr_m_block}.s32, tile_m.s32')
      if is_causal_lower_right:
        if is_varlen:
          rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, actual_seqlen_k.s32, init_temp.s32')
          rst.append(f'[Nws-D---]    INT.ADD init_temp.s32, actual_seqlen_q.neg.s32, init_temp.s32')
        else:
          rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, seqlen_kv.s32, init_temp.s32')
          rst.append(f'[Nws-D---]    INT.ADD init_temp.s32, seqlen_q.neg.s32, init_temp.s32')

        rst.append(f'[Nsw-D---]    INT.BYP.TG p0, ConstI{nr_n_block}.s32, init_temp.s32')
        rst.append(f'[Nws-D---] P0 FOP.MOV init_temp, ConstI{nr_n_block}')

        rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, ConstI{nr_n_block-1}.s32, init_temp.s32')

      rst.append(f'[Nws-D---]    BIT.ROT.LSR init_temp, ConstI{lg2_nr_n_block}, init_temp')
      rst.append(f'[Nsw-D---]    INT.BYP.TL p0, init_temp.s32, remain_kv_loop.s32')
      rst.append(f'[Nws-D---]    INT.BYP.PRB remain_loop.s32, init_temp.s32, remain_kv_loop.s32.BYP0, p0')

      rst.append(f'[N-w-D---]    CTRL.NOP')


  if mask_size > 0:
    rst.append(f'[N--sD---]    FOP.MOV.BST2 ldg_mask_ptr[0:1], input_mask_ptr[0:1]')
    # [m](tid_in_warp // 8 + warp_idx % 4 * 4 + squad_idx * squad_block_m + tile_m) * seq_stride_mask
    rst.append(f'[Nsw-D---]    INT.ADD ldg_mask_temp2.s32, tile_m.s32, reg_m_idx_base.s32')
    rst.append(f'[Nws-D---]    INT.MADD ldg_mask_temp2.s32, ConstI{squad_m_block}.s32, ldg_mask_temp2.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.MUL ldg_mask_temp.s64, seq_stride_mask.s32, ldg_mask_temp2.s32')

    s64_mul(rst, 'i_ldg_mask_temp0_ptr', 'head_stride_mask', 'head_id', ['[Nws-D---]','[Nsw-D---]','[Nws-D---]'], src1_64bit=False)
    s64_mul(rst, 'i_ldg_mask_temp1_ptr', 'batch_stride_mask', 'batch_id', ['[Nws-D---]','[Nsw-D---]','[Nws-D---]'], src1_64bit=False)
    rst.append(f'[Nws-D---]    INT.ADD ldg_mask_temp.s64, ldg_mask_temp.s64, i_ldg_mask_temp0_ptr.s64')
    rst.append(f'[Nsw-D---]    INT.ADD ldg_mask_temp.s64, ldg_mask_temp.s64, i_ldg_mask_temp1_ptr.s64')
    s64_mul(rst, 'i_ldg_mask_temp0_ptr', 'ldg_mask_temp', f'ConstI{mask_size}', ['[Nws-D---]','[Nsw-D---]','[Nws-D---]'], src1_64bit=False)
    rst.append(f'[NwswD---]    INT.ADD ldg_mask_ptr.s64, ldg_mask_ptr.s64, i_ldg_mask_temp0_ptr.s64')

    rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, ConstI0.s32, seq_stride_mask.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_mask_offset0.s32, ConstI{16*mask_size}.s32, init_temp.s32')
    rst.append(f'[Nsw-D---]    INT.MUL ldg_mask_offset1.s32, ConstI{2*16*mask_size}.s32, init_temp.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_mask_offset2.s32, ConstI{3*16*mask_size}.s32, init_temp.s32')
    # n + 64, add first = 64 * mask_size
    # offset 1 = 1 * 16 * seq_stride_mask
    # offset 2 = 2 * 16 * seq_stride_mask
    # offset 3 = 3 * 16 * seq_stride_mask

  rst.append(f'[Nws-D---]    BIT.AND.LSL temp_tme1, ConstI3, ConstI7, tid_in_warp')  # n_idx of seq_len_kv, tile_n = 0 now
  if with_causal:
    # (tid_in_warp // 8 + warp_idx % 4 * 4)
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, tile_m.s32, reg_m_idx_base.s32')
    rst.append(f'[Nws-D---]    INT.MADD causal_remain.s32, ConstI{squad_m_block}.s32, causal_remain.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, causal_remain.s32, temp_tme1.neg.s32')
    if is_causal_lower_right:
      if is_varlen:
        rst.append(f'[Nws-D---]    INT.ADD causal_remain.s32, actual_seqlen_k.s32, causal_remain.s32')
        rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, actual_seqlen_q.neg.s32, causal_remain.s32')
      else:
        rst.append(f'[Nws-D---]    INT.ADD causal_remain.s32, seqlen_kv.s32, causal_remain.s32')
        rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, seqlen_q.neg.s32, causal_remain.s32')

    rst.append(f'[Nws-D---]    CVT.RTE causal_remain.F32, causal_remain.S32, 1')
    rst.append(f'[Nsw-D---]    FOP.ADD causal_remain, causal_remain, ConstF1')

  if mask_size > 0:
    # [n](tid_in_warp % 8) * 8
    rst.append(f'[Nsw-D---]    INT.MUL init_temp.s32, ConstI{mask_size}.s32, temp_tme1.s32')
    rst.append(f'[NwswD---]    INT.ADD ldg_mask_ptr.s64, ldg_mask_ptr.s64, init_temp.s32')
    rst.append(f'[N-w-D--s]    LSU.LD.2D mask_arr[4:{4+mask_size*2-1}], ldg_mask_ptr[0:1], _,  {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[12:{12+mask_size*2-1}], ldg_mask_ptr[0:1], _, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[20:{20+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset0, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[28:{28+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset0, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[36:{36+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset1, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[44:{44+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset1, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[52:{52+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset2, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D mask_arr[60:{60+mask_size*2-1}], ldg_mask_ptr[0:1], ldg_mask_offset2, {mask_size * 8}, 1, {64*mask_size}.FST, _, input_mask_ptr[0]')



  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 1')

  rst.append(f'[Nw--D---]    FOP.MOV tce_q_desc, ConstI{TCE.tce_lms_desc(lm_q_base, nr_k_block*io_dtype.bits//8, tce_load_sg_q)}')
  rst.append(f'[N---D---]    FOP.MOV tce_key_desc, ConstI{TCE.tce_lms_desc(lm_kv_base, nr_k_block*io_dtype.bits//8, tce_load_sg_key)}')
  rst.append(f'[N---D---]    FOP.MOV tce_p_desc, ConstI{TCE.tce_lms_desc(lm_qk_base, nr_k_block*io_dtype.bits//8, tce_load_sg_p)}')
  rst.append(f'[Nsw-D---]    FOP.MOV tce_v_desc, ConstI{TCE.tce_lms_desc(lm_kv_base, nr_hdim_block*io_dtype.bits//8, tce_load_sg_v)}')

  rst.append(f'[N-s-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N---D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_base}')
  if is_varlen:
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[1], head_kv_id')
    rst.append(f'[N-s-D---]    FOP.MOV tile_v_idxs[2], cu_seqlens_k_reg[0]')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[{v_k_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[{v_n_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[2], head_kv_id')
    rst.append(f'[N-s-D---]    FOP.MOV tile_v_idxs[3], batch_id')

  rst.append(f'[N---D---]    FOP.MOV zero_init_ar, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV.BST4 lse_m[0:3], ConstF0')
  rst.append(f'[N---D---]    FOP.MOV.BST4 old_max_m[0:3], ConstX{neginf_float}')
  if is_varlen:
    rst.append(f'[N-w-D---] P0 INT.ADD tile_v_idxs[2].s32, ConstI{nr_k_block}.s32, tile_v_idxs[2].s32')
  else:
    rst.append(f'[N-w-D---] P0 INT.ADD tile_v_idxs[{v_k_idx}].s32, ConstI{nr_k_block}.s32, tile_v_idxs[{v_k_idx}].s32')
  rst.append(f'[N--sD---] P0 INT.ADD sts_kv_idx.s32, ConstI{nr_n_block * nr_k_block * io_dtype.bits//8}.s32, sts_kv_idx.s32')
  rst.append(f'[Nws-D---]    INT.MADD tce_q_desc.s32, ConstI{squad_m_block * nr_k_block * io_dtype.bits // 8}.s32, tce_q_desc.s32, squad_idx.s32')
  rst.append(f'[Nsw-D---]    INT.MADD tce_p_desc.s32, ConstI{squad_m_block * nr_k_block * io_dtype.bits // 8}.s32, tce_p_desc.s32, squad_idx.s32')


  rst.append(f'[N--sD---]    FOP.MOV ldg_key_stride_temp, ldg_key_stride')
  rst.append(f'[N--wD---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr.s64, ldg_key_stride_temp.s32')
  rst.append(f'[N-w-D---]    INT.ADD sts_key_offset0.s32, sts_key_offset0.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset1.s32, sts_key_offset1.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset2.s32, sts_key_offset2.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[N--sD---]    INT.ADD sts_key_offset3.s32, sts_key_offset3.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[Nws-D---]    ASYNC.WAIT 1, bar_1_phase_id')

  # TCE first QK(0) 64x128x64
  rst.append(f'[N-w-D-sS]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{compute_suffix}, tce_q_desc.x0y0.{input_suffix}.{suffix_tce_q}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_key}, {first_tce_c_reg}, _')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_1_phase_id, ConstI1, bar_1_phase_id')
  ### if remain_loop > 1

  rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-wwDs--] P0 LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---Ds--] P0 LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N---Ds--] P0 LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N--sDs--] P0 LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')

  ### else load V(last)
  rst.append(f'[N-swD---]    INT.BYP.TE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-wsD---]    INT.BYP.TLE.AP p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-swD---] P0 ASYNC.ADD_TRANS 4, tile_size_v')
  rst.append(f'[Ns--D---] P0 INT.ADD sts_kv_idx.s32, sts_kv_idx.s32, ConstI{half_shmem_kv_size}.s32')
  rst.append(f'[NwwsD---] P0 TME.LD.{tme_load_dim} sts_kv_idx, v_desc_addr[0],  tile_v_idxs[0], tile_v_dims[0], 4, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss_v}_{tme_load_sl_v}>')

  init_bn_mask(rst)
  # WAIT TCE SYNC FENCE
  rst.append(f'[N---D-ww]    CTRL.NOP')
  rst.append(f'[N-w-D-sS]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{compute_suffix}, tce_q_desc.x0y4.{input_suffix}.{suffix_tce_q}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_key}, {tce_c_reg}, _')

  rst.append(f'[N-swD--w]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  #  tce update [64-128]
  rst.append(f'[N-wsD---] P0 INT.ADD tce_key_desc.s32, ConstI{half_shmem_kv_size}.s32, tce_key_desc.s32')

  rst.append(f'[N-wsD---]    INT.BYP.TE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-swD---] P0 INT.ADD tce_v_desc.s32, ConstI{half_shmem_kv_size}.s32, tce_v_desc.s32')
  rst.append(f'[N-wsD---] P0 ASYNC.ARRIVE phase_id, 4')
  # mask_wait_fence = 'w' if mask_size > 0 else '-'
  rst.append(f'[N---D-w-]    CTRL.NOP')

  if mask_size > 0:
    c_add_input_mask(rst)

  if with_causal:
    rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_kv_loop.s32, ConstI1.s32')
  else:
    rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')

  rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T BN_MASK_END')
  mov_rst_c_bn_mask(rst)
  rst.append(f'BN_MASK_END:')

  if with_causal:
    if is_causal_lower_right:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI3.s32')
    else:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI2.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T CAUSAL_MASK_END')
    mov_rst_c_causal_mask(rst)
    rst.append(f'CAUSAL_MASK_END:')
    rst.append(f'[Nws-D---]    FOP.ADD causal_remain, causal_remain, ConstF{nr_n_block}.neg')

  if with_softmax:
    softmax_reduce_max(rst)
  else:
    c_softmax_init(rst)

  #if not with_softmax:
  #  rst.append(f'[N---Dw--]    CTRL.NOP')
  #  rst.append(f'[N-wsD---]    ASYNC.SYNC')

  rst.append(f'[N---Dw--]    CTRL.NOP')
  # protect bar 1 reuse
  rst.append(f'[N---D---]    ASYNC.SYNC')
  rst.append(f'[Nws-D---]    INT.BYP.TNE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ARRIVE phase_id, 1')
  rst.append(f'[N--sD---]    FOP.ADD bn_mask, bn_mask, ConstF{nr_n_block}.neg')
  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  if with_causal:
    rst.append(f'[Nsw-D---]    INT.ADD remain_kv_loop.s32, ConstI1.neg.s32, remain_kv_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F LAST_LOOP')

  # MAIN LOOP
  main_loop(rst, loop_name='MAIN_LOOP')
  rst.append(f'[N---D--w]    CTRL.NOP')

  # LAST LOOP
  rst.append('LAST_LOOP:')
  if with_softmax:
    if not softmax_block:
      softmax_exp2(rst)
      if not rowsum_src_16bit:
        softmax_reduce_sum(rst)
      storeQK_sg16_ss256(rst)
    else:
      pass
      softmax_main_block0(rst)
  else:
    storeQK_sg16_ss256(rst)

  rst.append(f'[N---D--w]    CTRL.NOP')

  rst.append(f'[Nws-D---]    ASYNC.WAIT 4, bar_4_phase_id')
  if is_varlen:
    varlen_zero_v_tail(rst, 'VARLEN_V_TAIL_DONE')
  rst.append(f'[N-s-D---]    FOP.MOV zero_init_sl, zero_init_ar')
  # TCE last Out
  rst.append(f'[N-w-DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y0.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y0.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, zero_init_sl')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_4_phase_id, ConstI1, bar_4_phase_id')
  if with_softmax and softmax_block:
    pass
    softmax_main_block1(rst)

  rst.append('; WAIT TCE SYNC FENCE')
  rst.append(f'[N---Dw-w]    CTRL.NOP')
  rst.append(f'[Nw--DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y4.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y1.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if is_persistence:
    rst.append("; PERSISTENCE TILE ID")
    rst.append(f'[Ns--D---]    FOP.MOV double_block_num_, double_block_num')
    for inst in uint32_divmod('temp1', 'temp0', 'load_tile_idx', 'double_block_num_', fc, 'temp_div0', 'temp_div1', 'internal_u64', True, arch=MuArch.PH1, asm_mode=AsmMode.musaasm):
        rst.append(inst)
    rst.append(f'[Nws-D---]		INT.ADD temp0.s32, double_block_num_sub1.s32, temp0.neg.s32')
    rst.append(f'[Nsw-D---]		INT.ADD load_persistent_loop.s32, persistent_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---]		BIT.ROT.LSR temp1, ConstI1, load_persistent_loop')
    rst.append(f'[Nsw-D---]		INT.MUL temp1.s32, double_block_num.s32, temp1.s32')
    rst.append(f'[Nws-D---]		INT.ADD load_tile_idx.s32, temp0.s32, temp1.s32')

    rst.extend(fast_divmod('load_batch_id', 'I0', 'load_tile_idx', 'seqq_mul_heads_div', 'seqq_mul_heads_mul', 'seqq_mul_heads_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    rst.extend(fast_divmod('load_head_id', 'load_blkm_id', 'I0', 'seqq_div', 'seqq_mul', 'seqq_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    # rst.extend(fast_divmod('load_blkm_id', 'load_head_id', 'I0', 'seqq_div', 'seqq_mul', 'seqq_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    # head_group, kv_heads = nheads // head_group
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, load_head_id.u32')
    rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR load_head_kv_id, head_group_sft, temp_div[1]')
    rst.append(f'[Nsw-D---]    INT.BYP.PRB load_head_kv_id.s32, load_head_id.s32, load_head_kv_id.s32.BYP0, p0')
    rst.append(f'[Nws-D---]    INT.MUL load_tile_m.s32, ConstI{nr_m_block}.s32, load_blkm_id.s32')
    if True:
      # sl 0-3
      rst.append(f'[Nww-D---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')
      rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_k_idx}], ConstI0')
      rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_m_idx}], load_tile_m')
      rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], load_head_id')
      rst.append(f'[Ns--D---]    FOP.MOV tile_q_idxs[3], load_batch_id')
      rst.append(f'[N-s-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')

      rst.append(f'[Ns--D---]    INT.BYP.TL p0, load_tile_idx.s32, tile_num.s32')
      rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB0_NO_NEXT_TILE_LOAD')

      rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
      rst.append(f'[Nsw-D---] P0 INT.ADD sts_q_idx.s32, ConstI{nr_m_block * nr_k_block * io_dtype.bits//8}.s32, sts_q_idx.s32')
      rst.append(f'[Nws-D---] P0 INT.ADD tile_q_idxs[{q_k_idx}].s32, ConstI{nr_k_block}.s32, tile_q_idxs[{q_k_idx}].s32')

      # warp 0, 1 load Q, tile_size_q = tile_m * tile_k * sizeof(half)
      rst.append(f'[Nws-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
      rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_q')
      rst.append(f'[Nws-D---] P0 TME.LD.{tme_load_dim} sts_q_idx, q_desc_addr[0], tile_q_idxs[0], tile_q_dims[0], 1, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss_q}_{tme_load_sl_q}>')

      # LDLMS load key i:0-3 iglobal_key_ptr, temp_key_prt s:4-5
      rst.append(f'[Ns--D---]    INT.MUL temp_key_prt.s64, batch_stride_k.s32, load_batch_id.s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, head_stride_k.s32, temp_key_prt.s64, load_head_kv_id.s32')
      s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
      rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')

      rst.append(f'[Ns--D---]    FOP.MOV sts_key_offset0, sts_key_base_offset')
      rst.append(f'[N-w-D---]    INT.ADD sts_key_offset1.s32, ConstI{64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')
      rst.append(f'[N---D---]    INT.ADD sts_key_offset2.s32, ConstI{2 * 64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')
      rst.append(f'[N-s-D---]    INT.ADD sts_key_offset3.s32, ConstI{3 * 64 * nr_k_block * io_dtype.bits//8}.s32, sts_key_base_offset.s32')

      rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
      rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
      rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
      rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_base_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
      rst.append(f'BB0_NO_NEXT_TILE_LOAD:')

  if with_softmax:
    softmax_reduce_sum(rst)
    rst.append(f'[N--sD---]    AF32.RCP.BST4 lse_m_temp[0], lse_m[0]')
    rst.append(f'[N---D-w-]    CTRL.NOP')
  else:
    rst.append(f'[N--sD---]    FOP.MUL.BST4 lse_m_temp[0:3], ConstF1, ConstF1')
    rst.append(f'[N---D-w-]    CTRL.NOP')

  rst.append('END_LOOP:')

  if is_tme_store:
    output_by_tme(rst)
  else:
    pass
    # output_by_reg(rst)
    output_by_reg_v2(rst)

  rst.append('GLOBAL_END:')
  if is_persistence:
    rst.append(f'[Nww-D---]    FOP.MOV batch_id, load_batch_id')
    rst.append(f'[N---D---]    FOP.MOV head_id, load_head_id')
    rst.append(f'[N---D---]    FOP.MOV head_kv_id, load_head_kv_id')
    rst.append(f'[N---D---]    FOP.MOV blkm_id, load_blkm_id')
    rst.append(f'[N---D---]    FOP.MOV tile_m, load_tile_m')
    # rst.append(f'[N---D---]    FOP.MOV tile_idx, load_tile_idx')
    rst.append(f'[Ns--D---]    FOP.MOV persistent_loop, load_persistent_loop')
    rst.append(f'[Nws-D---]		INT.BYP.TL p0, tile_idx.s32, tile_num.s32')
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T PERSISTENCE_LOOP')
  code_end(rst)
  # print('\n'.join(rst))
code = '\n'.join(rst)
</CODE>
