<CODE>
from asm_common import assert_predefine_val, init_val, AutoInternal, AutoNFence, AutoStep, UniDict, Dtype, TCE, TME, is_power_2, format_slice, dtype_suffix, s64_mul, MuArch, fast_divmod, uint32_divmod, u64_add
from asm_epilog import epilog_gemm, output_by_tme, output_by_reg, global_code_end
from asm_render import AsmMode

if True:
  io_dtype_str=init_val('io_dtype', 'half')
  is_persistence=init_val('is_persistence', False)
  __render_force_has_cluster_barrier__ = True
  io_dtype=Dtype.from_ctype(io_dtype_str)
  dkdv_dtype_str=init_val('dkdv_dtype', 'half')
  dkdv_dtype=Dtype.from_ctype(dkdv_dtype_str)
  dkdv_dtype_size=dkdv_dtype.size
  lg_dkdv_dtype_size=int(math.log2(dkdv_dtype_size))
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
  nr_consumer_warp = 256 // warp_size
  nr_producer_warp = 256 // warp_size
  nr_squad = thread_per_block // squad_size
  nr_m_block = init_val('tile_m', 64)
  nr_n_block = init_val('tile_n', 128)
  nr_k_block = init_val('tile_k', 64)
  nr_hdim_block = init_val('tile_hdim', 128)
  is_tme_store = init_val('tme_store', False)
  with_causal=init_val('with_causal', False)
  is_varlen=init_val('is_varlen', False)
  mask_size=init_val('mask_size', 0)
  with_softmax=init_val('with_softmax', False)
  assert (with_causal and mask_size == 0) or not with_causal, 'enable causal must close input mask'
  causal_name = '_causal' if with_causal else ''
  if mask_size == 1:
    causal_name='_boolmask'
  elif mask_size == 2:
    causal_name='_halfmask'

  
  causal_use_mov = True
  neginf_float = 'FF800000'
  x_min_float = 'FF7FFFFF'
  
  max_float = 99999999
  log2e=math.log2(math.exp(1))
  only_main_loop=False
  softmax_block = True
  # MMA1 P = NT(Q, K) dP = NT(dO, V)
  # 切 N
  # 64x64x64 64x64x64
  # RegMBxRegNB 4x4
  mma1_squad_m_block = nr_m_block
  mma1_squad_n_block = nr_n_block // 2
  mma1_squad_k_block = nr_k_block
  mma1_reg_m_block = mma1_squad_m_block // 16
  mma1_reg_n_block = mma1_squad_n_block // 16

  lg_mma1_squad_n_block = int(math.log2(mma1_squad_n_block))
  # MMA2 dQ = NN(dS, K)
  # 切 N
  # 64x64x64 64x64x64
  # RegMBxRegNB 4x4
  mma2_squad_m_block = nr_m_block
  mma2_squad_n_block = nr_hdim_block // 2
  mma2_squad_k_block = nr_k_block
  mma2_reg_m_block = mma2_squad_m_block // 16
  mma2_reg_n_block = mma2_squad_n_block // 16

  # MMA3 dK = TN(dS, Q) dV = TN(P, dO)
  # 64x128x64
  # 切 M
  # RegMBxRegNB 2x4
  mma3_squad_m_block = nr_n_block // 2
  mma3_squad_n_block = nr_hdim_block
  mma3_squad_k_block = nr_m_block
  mma3_reg_m_block = mma3_squad_m_block // 16
  mma3_reg_n_block = mma3_squad_n_block // 16

  reg_c_layout = f'[{mma1_reg_m_block}:{mma1_reg_n_block*2}][{mma1_reg_n_block*2}:1]'
  reg_dq_layout = f'[{mma2_reg_m_block}:{mma2_reg_n_block*2}][{mma2_reg_n_block*2}:1]'
  reg_dkdv_layout = f'[{mma3_reg_m_block}:{mma3_reg_n_block*2}][{mma3_reg_n_block*2}:1]'

  compute_suffix = 'S32' if io_dtype == Dtype.int8 else 'F32'

  size_of_reg = 4
  # tme_preload = 3 # 3 means 256Byte
  tme_preload = '.128B'
  # 32KB qk 16KB ds 16KB
  shmem_qk_size = nr_m_block * nr_n_block * io_dtype.bits // 8
  shmem_ds_size = nr_m_block * nr_n_block * io_dtype.bits // 8
  # 96KB 32KB * 3
  shmem_key_col_size = nr_n_block * nr_hdim_block * io_dtype.bits // 8
  shmem_v_col_size = nr_n_block * nr_hdim_block * io_dtype.bits // 8
  shmem_key_row_size = nr_n_block * nr_hdim_block * io_dtype.bits // 8
  # 64KB 16KB * 4
  shmem_load_buffer0_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8
  shmem_load_buffer1_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8
  shmem_load_buffer2_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8
  shmem_load_buffer3_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8

  half_shmem_qk_size = shmem_qk_size // 2
  half_shmem_ds_size = shmem_ds_size // 2
  half_shmem_key_row_size = shmem_key_row_size // 2
  half_shmem_kv_col_size = shmem_key_col_size // 2
  shmem_load_size = shmem_load_buffer0_size

  lm_qk_base = 0
  lm_ds_a_row_base = lm_qk_base
  lm_ds_a_col_base = lm_qk_base + shmem_qk_size
  lm_key_col_base = lm_ds_a_col_base + shmem_ds_size
  lm_v_col_base = lm_key_col_base + shmem_key_col_size
  lm_key_row_base = lm_v_col_base + shmem_v_col_size
  lm_load_buffer0_base = lm_key_row_base + shmem_key_row_size
  lm_load_buffer1_base = lm_load_buffer0_base + shmem_load_buffer0_size
  lm_load_buffer2_base = lm_load_buffer1_base + shmem_load_buffer1_size
  lm_load_buffer3_base = lm_load_buffer2_base + shmem_load_buffer2_size

  assert nr_k_block in (64 // input_dtype_size, 128 // input_dtype_size), f'nr_k_block({nr_k_block}) check failed'

  suffix_tce_mma1_a = 'ROW'
  suffix_tce_mma1_b = 'COL'

  suffix_tce_mma2_a = 'ROW'
  suffix_tce_mma2_b = 'ROW'

  suffix_tce_mma3_a = 'COL'
  suffix_tce_mma3_b = 'ROW'

  q_do_a_row_k_idx = 0
  q_do_a_row_m_idx = 1
  ld_q_a_row_block =nr_k_block

  key_b_row_k_idx = 1
  key_b_row_n_idx = 0
  ld_key_block =nr_hdim_block

  q_do_b_row_k_idx = 1
  q_do_b_row_n_idx = 0
  ld_q_b_row_block =nr_k_block

  smem_size = (shmem_qk_size + shmem_ds_size + shmem_key_col_size + shmem_v_col_size + shmem_key_row_size + shmem_load_buffer0_size + shmem_load_buffer1_size + shmem_load_buffer2_size + shmem_load_buffer3_size)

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

  dkdv_fp32_name = '_dkdv_fp32' if dkdv_dtype_str == 'float' else ''
  ws_name = '_ws'
  varlen_name = '_varlen' if is_varlen else ''
  enable_dq = True
  
  tme_load_dim = '3D' if is_varlen else '4D'

  is_deterministic = init_val('is_deterministic', False)
  size_of_int=4
</CODE>

<KERNEL_NAME>
`io_dtype.prefix`tce_flash_atten_bwd_`thread_per_block`_`nr_m_block`x`nr_n_block`x`nr_hdim_block``ws_name``varlen_name``causal_name``dkdv_fp32_name``'_persistence' if is_persistence else ''``'_stable' if is_deterministic else ''`
</KERNEL_NAME>
<PARAMS>
<CODE>
rst = []
if is_varlen:
  rst.append(f"""
    dq_ptr, void*
    dk_ptr, void*
    dv_ptr, void*
    do_desc_addr,  struct_S64A64
    q_desc_addr,   struct_S64A64
    key_desc_addr, struct_S64A64
    input_key_ptr, musa_robust
    v_desc_addr, struct_S64A64
    input_v_ptr, musa_robust
    input_lse_ptr, musa_robust
    input_delta_ptr, musa_robust
    cu_seqlens_q_ptr, int*
    cu_seqlens_k_ptr, int*
    scale, float
    rln2_scale, float
    nr_log2e, float
    batch, int
    nheads, int
    kv_heads, int
    seqlen_q, int
    seqlen_kv, int
    headdim_qk, int
    headdim_v, int
    head_group_ori, int
    head_group_mul, uint
    head_group_sft, uint
    batch_stride_dq, int
    head_stride_dq, int
    seq_stride_dq, int
    head_group_stride_dk, int
    total_seqlen_stride_dk, int
    head_stride_dk, int
    head_group_stride_dv, int
    total_seqlen_stride_dv, int
    head_stride_dv, int
    total_seqlen_stride_k, int
    head_stride_k, int
    total_seqlen_stride_v, int
    head_stride_v, int
    batch_stride_lse_delta, int
    head_stride_lse_delta, int
    tile_size_q_do_a_row, int
    tile_size_q_do_b_row, int
    tile_size2, int
    tile_size_key_b_row, int
    tile_q_do_a_row_dims, many_int3x
    tile_q_do_b_row_dims, many_int3x
    tile_key_b_row_dims, many_int3x
  """)
else:
  rst.append(f"""
    dq_ptr, void*
    dk_ptr, void*
    dv_ptr, void*
    dq_desc_addr,  struct_S64A64
    dk_desc_addr,  struct_S64A64
    dv_desc_addr,  struct_S64A64
    do_desc_addr,  struct_S64A64
    q_desc_addr,   struct_S64A64
    key_desc_addr, struct_S64A64
    input_key_ptr, musa_robust
    v_desc_addr, struct_S64A64
    input_v_ptr, musa_robust
    input_mask_ptr, musa_robust
    input_lse_ptr, musa_robust
    input_delta_ptr, musa_robust
    flag_arr, int*
    loop_num, int
    scale, float
    rln2_scale, float
    nr_log2e, float
    batch, int
    nheads, int
    kv_heads, int
    seqlen_q, int
    seqlen_kv, int
    headdim_qk, int
    headdim_v, int
    head_group_ori, int
    head_group_mul, uint
    head_group_sft, uint
    batch_stride_do, int
    head_stride_do, int
    seq_stride_do, int
    batch_stride_dq, int
    head_stride_dq, int
    seq_stride_dq, int
    head_group_stride_dk, int
    batch_stride_dk, int
    head_stride_dk, int
    seq_stride_dk, int
    head_group_stride_dv, int
    batch_stride_dv, int
    head_stride_dv, int
    seq_stride_dv, int
    batch_stride_k, int
    head_stride_k, int
    seq_stride_k, int
    batch_stride_v, int
    head_stride_v, int
    seq_stride_v, int
    batch_stride_mask, long
    head_stride_mask, long
    seq_stride_mask, int
    batch_stride_lse_delta, int
    head_stride_lse_delta, int
    tile_size0, int
    tile_size1, int
    tile_size2, int
    tile_size_q_do_a_row, int
    tile_size_q_do_b_row, int
    tile_size_q_b_row, int
    tile_size_do_b_row, int
    tile_size_key_b_col, int
    tile_size_key_b_row, int
    tile_size_v_b_col, int
    tile_num, int
    double_block_num_sub1, int
    double_block_num, int
    block_num, int
    seqkv_mul_heads_div, int
    seqkv_mul_heads_mul, uint
    seqkv_mul_heads_sft, uint
    seqkv_div, int
    seqkv_mul, uint
    seqkv_sft, uint
    tile_q_do_a_row_dims, many_int4x
    tile_q_do_b_row_dims, many_int4x
    tile_q_b_row_part2_dims, many_int4x
    tile_key_b_col_dims, many_int4x
    tile_key_b_row_dims, many_int4x
    tile_v_b_col_dims, many_int4x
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
producer = True
consumer = True
common = True

if common:
  rst.append('0-8  : warp_idx, squad_idx, tid_in_warp, blkn_id, head_id, batch_id, tile_n, remain_loop, persistent_loop')

  # debug_use
  rst.append('9-10 : debug_temp0, debug_temp1')
  rst.append('11-11 : debug_offset')
  rst.append('s:13-14 : debug_sl<0-1>')
  # LSU.LDLMS, can reuse
  rst.append('9-10 : ldg_kv_tx, ldg_kv_ty')
  rst.append('11-12 : ldg_kv_ty_swizzle_2, ldg_kv_ty_swizzle_3')
  rst.append('13-14 : ldg_kv_ty_temp<0-1>')
  if is_persistence:
    rst.append('14-14 : load_persistent_loop')
    rst.append('15-21 : load_tile_idx, load_batch_id, load_head_id, load_blk_id, load_tile_n, load_head_kv_id, load_head_group_id')
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # reg_n_idx_base = (tid_in_warp % 8)
  rst.append('22-23 : reg_m_idx_base, reg_n_idx_base')

  if is_varlen:
    rst.append('31-31 : cu_seqlens_offset')
    rst.append('18-21 : cu_seqlens_q_reg<0-1>, cu_seqlens_k_reg<0-1>')
    rst.append('27-28 : actual_seqlen_q, actual_seqlen_k')

  # persistence hold ldg_key_offset<0-1>, ldg_v_offset<0-1>, sts_key_offset0.
  rst.append('s:0-0 : phase_id')
  if is_persistence:
    rst.append('a:2-2 : double_block_num_')
  rst.append('a:3-3 : role_idx')

  if True:
    # var not support input mask
    rst.append('a:2-3 : bn_mask, last_bidx')
    # init bn_mask
    rst.append('92-92: n_idx_temp0')
  
  rst.append('i:0-3 : lse_i_reg<0-3>')
  if with_causal:
    rst.append('a:5-7 : causal_remain, causal_sn, causal_bm')

  rst.append('a:8-8 : total_loop')
  rst.append('a:9-10 : head_kv_id, head_group_id')

  rst.append('a:11-11: tile_idx')
  rst.append('i:4-7: temp<0-1>, internal_u64<0-1>')
if producer:
  #### producer
  rst.append('a:1 : tid_in_producer')
  rst.append('0-1 : warp_idx_in_p, squad_idx_in_p')
  # core use slot
  rst.append('s:1-1 : p_loop_phase_id')
  rst.append('s:2-2 : p_loop_bar_id')
  rst.append('s:3-4 : sts_do_idx, sts_q_idx')
  rst.append('s:3-4 : sts_tile_idx0, sts_tile_idx1')

  if is_varlen:
    # rst.append('29-32 : global_cu_seqlens_q_ptr<0-1>, global_cu_seqlens_k_ptr<0-1>')
    # rst.append('18-21 : cu_seqlens_q_reg<0-1>, cu_seqlens_k_reg<0-1>')
    rst.append('s:5-7 : tile_q_do_a_row_idxs<0-2>')
    # rst.append('s:8-8 : p_actual_seqlen_q')
    rst.append('s:9-11 : tile_key_b_row_idxs<0-2>')
    rst.append('s:9-11 : tile_q_do_b_row_idxs<0-2>')
    # rst.append('s:12-12 : p_actual_seqlen_k')
  else:
    rst.append('s:5-8 : tile_q_do_a_row_idxs<0-3>')
    rst.append('s:9-12 : tile_key_b_row_idxs<0-3>')
    rst.append('s:9-12 : tile_q_do_b_row_idxs<0-3>')
  
  ## MMA2
  rst.append('s:13-14 : tce_ds_a_row_desc, tce_key_b_row_desc' )
  rst.append('s:15-15 : s_p_bar246_phase_id' )
  
  rst.append('i:0-3 : iglobal_kv_ptr<0-1>, temp_kv_ptr<0-1>')

  rst.append('47-50 : sglobal_key_ptr<0-1>, sglobal_v_ptr<0-1>')
  rst.append('51-58 : sts_key_offset<0-7>')
  rst.append('59-66 : sts_v_offset<0-7>')
  rst.append('67-70 : ldg_key_offset<0-3>')
  rst.append('71-74 : ldg_v_offset<0-3>')

  if is_deterministic:
    rst.append(f'75: atomic_ConstI1')
    rst.append(f'76-77: flag_id, flag_offset')
    rst.append(f'78-79: flag_ptr<0-1>')
    rst.append(f'80-80: p_bar8_phase_id')

  rst.append('90-91 : sts_key_b_row_idx0, sts_key_b_row_idx1')

  if True:
    rst.append('92-93  : output_dq_offset_base, output_dq_stride')
    rst.append('94-101  : output_dq_offset<0-7>')
    rst.append('102-105 : output_dq_0_ptr<0-1>, output_dq_1_ptr<0-1>')
    rst.append('106-109 : output_dq_2_ptr<0-1>, output_dq_3_ptr<0-1>')
    rst.append('110-110 : output_dq_causal_offset')

  rst.append('112-114  : output_dq_row_stride1, output_dq_row_stride2, output_dq_row_stride3')
  rst.append('115-115  : seq_stride_dq_temp')
  rst.append('116-117  : temp_dq_ptr<0-1>')
  rst.append('118-120  : dq_output_m, dq_output_n, dq_output_temp')

  rst.append('i:4-7  : output_dq_i0_ptr<0-1>, output_dq_i1_ptr<0-1>')

  rst.append('121-123: p_bar2_phase_id, p_bar4_phase_id, p_bar6_phase_id')
  rst.append('124-127: sts_q_a_row_idx, sts_do_a_row_idx, sts_do_b_row_idx, sts_q_b_row_idx')
  rst.append('128-159: rst_c_dq<0-31>')
if consumer:
  #### consumer
  rst.append('a:1 : tid_in_consumer')
  rst.append('0-1 : warp_idx_in_c, squad_idx_in_c')

  # c_mainloop use 9-17
  rst.append('9-9: ldg_lse_delta_offsets0')
  rst.append('10-13: lse_reg<0-3>')
  rst.append('14-17: delta_reg<0-3>')
  rst.append('24-24 : remain_seqlen_q')

  # 18-23
  # var not support input mask
  if mask_size > 0:
    rst.append('29-44 : atten_mask<0-15>')
    rst.append('i:4-7 : iglobal_mask_ptr<0-1>, temp_mask_ptr<0-1>')
    rst.append('18-19 : ldg_mask_ptr<0-1>')
    rst.append('20-21 : ldg_mask_stride, ldg_mask_offset0')
    rst.append('64-64 : ldg_mask_temp0')
    rst.append('25-26 : ldg_mask_offset1, ldg_mask_offset2')
  
  ## rst.append('27-28 : actual_seqlen_q, actual_seqlen_k')
  rst.append('29-30: init_temp, xor_temp')
  rst.append('29-30: temp_div<0-1>')
  if with_causal:
    rst.append('29-31  : causal_m_temp, causal_n_temp, causal_temp')


  if is_varlen or with_causal:
    rst.append('37-44: causal_border<0-3>, regs_kv_id<0-3>')
    rst.append('37-44: reg_qk_border<0-7>')
    rst.append('i:4-7 : i_flag_regs<0-3>')

  # core use
  rst.append('45-46: sts_ds_a_row_offset0, sts_ds_a_row_offset1')
  rst.append('79: sts_ds_p_a_col_offset')

  # temp_qk
  rst.append('29-44: rst_temp_qk<0-15>')
  # mma reg
  rst.append('47-78: rst_c_qk<0-31>')
  rst.append('80-111: rst_c_dp<0-31>')
  rst.append('112-175: rst_c_dk<0-63>')
  rst.append('176-239: rst_c_dv<0-63>')
  ## direct output use
  rst.append('64-66 : temp_tme<0-2>')
  rst.append('67-72 : output_dk_temp, output_dv_temp, output_m, output_n, remain_m, remain_n')
  rst.append('73-75 : output_temp, output_dk_offset_base, output_dv_offset_base')
  rst.append('50-57 : output_dk_offset<0-3>, output_dv_offset<0-3>')
  # core use slot
  rst.append('s:1-1 : c_loop_phase_id')
  rst.append('s:2-2 : c_loop_bar_id')
  rst.append('s:3-3 : c_bar5_phase_id')
  rst.append('s:4-4 : c_bar7_phase_id')
  rst.append('s:13-13 : temp_inf')
  # rst.append('s:13-13 : pc_temp')
  rst.append('s:14-14 : sl_tce_acc_ctrl')
  rst.append('s:15-15 : need_causal')
  ## MMA1
  rst.append('s:5-8 : tce_q_a_row_desc, tce_key_b_col_desc, tce_do_a_row_desc, tce_v_b_col_desc')
  ## MMA3
  rst.append('s:9-12 : tce_p_a_col_desc, tce_do_b_row_desc, tce_ds_a_col_desc, tce_q_b_row_desc')

  rst.append('i:0-7 : output_dk_i0_ptr<0-1>, output_dk_i1_ptr<0-1>, output_dv_i0_ptr<0-1>, output_dv_i1_ptr<0-1>')
  rst.append('96-99: output_dk_ptr<0-1>, output_dv_ptr<0-1>')

  # output use slot
  code = '\n'.join(rst)
</CODE>

</REGS>


; <FUNC=last_loop_store_dv>
; <CODE>
; rst = []
; output_dv_align_mainloop(rst)
; rst.append(f'[NwwwD---]    CTRL.BASR pc_temp')
; code = '\n'.join(rst)
; </CODE>
; </FUNC>

    ; init stage
<CODE>
consumer = True
producer = True
enable_tme_load_q_do_a_row = True
enable_tme_load_do_q_b_row = True
enable_lsu_load_lse = True
enable_output_dq = True
enable_output_dkdv = True
enable_softmax = True
enable_lma_st = True

enable_lsu_load_ky = True

def debug_code(rst, name, nr_reg):
  rst.append(f'[NwswDwww]    INT.MADD debug_offset.s32, ConstI{thread_per_block}.s32, threadIdx_x.s32, blkn_id.s32')
  rst.append(f'[Nsw-D---]    INT.MUL debug_offset.s32, ConstI{4*nr_reg}.s32, debug_offset.s32')
  rst.append(f'[Nws-D---]    LSU.ST.2D.L2 {name}, dq_ptr[0:1], debug_offset, {4*nr_reg}, 1, 1')
  rst.append(f'[Nww-D---]    CTRL.END')

def code_end(rst):
  rst.append(f'[N---Ds--]		TME.DESC_IV')
  rst.append(f'[Nww-D--s]    LSU.BARRIER.CONTEXT')
  rst.append(f'[Nww-Dwww]    CTRL.NOP')
  rst.append(f'[N-wsD---]    ASYNC.SYNC')
  rst.append(f'[N--wD---]    CTRL.END')

def init_bn_mask(rst):
  rst.append(f'[Nsw-D---]    BIT.AND.LSL n_idx_temp0, ConstI3, ConstI7, tid_in_warp')
  rst.append(f'[Nws-D---]    INT.MADD n_idx_temp0.s32, ConstI{mma1_squad_n_block}.s32, n_idx_temp0.s32, squad_idx.s32')
  rst.append(f'[Nsw-D---]    INT.ADD n_idx_temp0.s32, n_idx_temp0.s32, tile_n.s32')
  if is_varlen:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, actual_seqlen_k.s32, n_idx_temp0.neg.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, seqlen_kv.s32, n_idx_temp0.neg.s32')
  rst.append(f'[Nsw-D---]    CVT.RTE bn_mask.F32, bn_mask.S32, 1')

def mov_rst_c_bn_mask_before_exp(rst):
  if True:
    # if >= bn_mask rst_c = -inf
    for i in range(4): 
      wait_fence = 'w' if i == 0 else '-'
      rst.append(f'[N--{wait_fence}D---]    FOP.CMP.GE_GEZ p0, ConstF{i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{0+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{8+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{16+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{24+i}], ConstX{neginf_float}')

    for i in range(4): 
      s_fence = 's' if i == 3 else '-'
      rst.append(f'[N--{s_fence}D---]    FOP.CMP.GE_GEZ p0, ConstF{4+i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{4+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{12+i}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{20+i}], ConstX{neginf_float}')
      rst.append(f'[N-{s_fence}-D---] P0 FOP.MOV.BST1 rst_c_qk[{28+i}], ConstX{neginf_float}')

def mov_rst_c_bn_mask_after_exp(rst):
  pass
  if True:
    # if >= bn_mask rst_c = 0 after exp
    for i in range(4): 
      wait_fence = 'w' if i == 0 else '-'
      rst.append(f'[N--{wait_fence}D---]    FOP.CMP.GE_GEZ p0, ConstF{i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{0+i}], ConstX{0}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{8+i}], ConstX{0}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{16+i}], ConstX{0}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{24+i}], ConstX{0}')

    for i in range(4): 
      s_fence = 's' if i == 3 else '-'
      rst.append(f'[N--{s_fence}D---]    FOP.CMP.GE_GEZ p0, ConstF{4+i}, bn_mask')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{4+i}], ConstX{0}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{12+i}], ConstX{0}')
      rst.append(f'[N---D---] P0 FOP.MOV.BST1 rst_c_qk[{20+i}], ConstX{0}')
      rst.append(f'[N{s_fence}--D---] P0 FOP.MOV.BST1 rst_c_qk[{28+i}], ConstX{0}')

def cal_ldg_kv_sts_kv(rst):
  # 256 threads tid_in_producer
  # LSU LOAD K_COL V_COL skip 8
  # ldg_kv_tx = 0~7 load B128 = K64
  # ldg_kv_ty = (tid % 256) // 8 =  0-31 + (tid // 256) * 64
  # skip 8
  # ldg_swizzle_kv_ty = (ldg_kv_ty * 8 / 64 + ldg_kv_ty * 8 % 64)
  # ldg_key_offset0 = ldg_swizzle_kv_ty * seq_stride_k + ldg_kv_tx
  # ldg_key_offset1 = (ldg_kv_ty + 32) * seq_stride_k + ldg_kv_tx
  # ldg_v_offset0 = ldg_kv_ty * seq_stride_v + ldg_kv_tx
  # ldg_v_offset1 = (ldg_kv_ty + 32) * seq_stride_v + ldg_kv_tx
  fc = AutoNFence('sw')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND init_temp, ConstI255, threadIdx_x')
  # ldg_kv_tx = (tid_in_producer % 8) * 8
  rst.append(f'[N{fc()}-D---]    BIT.AND.LSL ldg_kv_tx, ConstI3, ConstI7, init_temp')
  # ldg_ty = tid_in_producer / 8
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSR ldg_kv_ty, ConstI3, init_temp')
  # rst.append(f'[N{fc()}-D---]    INT.MADD ldg_kv_ty.s32, ConstI{64}.s32, ldg_kv_ty.s32, init_temp.s32')
  # ldg_kv_ty_temp0 = ((ldg_kv_ty * 8) / 64 + (ldg_kv_ty * 8) % 64)
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL init_temp, ConstI3, ldg_kv_ty')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSR ldg_kv_ty_temp0, ConstI6, init_temp')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND ldg_kv_ty_temp1, ConstI63, init_temp')
  # ldg_swizzle_kv_ty = (ldg_kv_ty * 8 / 64 + ldg_kv_ty * 8 % 64)
  rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_temp0.s32, ldg_kv_ty_temp0.s32, ldg_kv_ty_temp1.s32')

  
  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_swizzle_2.s32, ConstI{64}.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset0.s32, total_seqlen_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset0.s32, total_seqlen_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset2.s32, total_seqlen_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_2.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset2.s32, total_seqlen_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_2.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_swizzle_2.s32, ConstI{64}.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset0.s32, seq_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset0.s32, seq_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset2.s32, seq_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_2.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset2.s32, seq_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_2.s32')

  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_key_offset0, ConstI{lg_input_dtype_size}, ldg_key_offset0')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_v_offset0, ConstI{lg_input_dtype_size}, ldg_v_offset0')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_key_offset2, ConstI{lg_input_dtype_size}, ldg_key_offset2')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_v_offset2, ConstI{lg_input_dtype_size}, ldg_v_offset2')


  rst.append(f'[N{fc()}-D---]    INT.MADD sts_key_offset0.s32, ConstI{nr_k_block}.s32, ldg_kv_tx.s32, ldg_kv_ty.s32')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL sts_key_offset0, ConstI{lg_input_dtype_size}, sts_key_offset0')
  rst.append(f'[N{fc()}-D---]    INT.ADD sts_key_offset0.s32, ConstI{lm_key_col_base}.s32, sts_key_offset0.s32')
  # ldg_key_offset1 = {(ldg_kv_ty + 32) * 8 / 64 + (ldg_kv_ty + 32) * 8 % 64} * seq_stride_k + ldg_kv_tx + tile_n
  rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_temp0.s32, ConstI32.s32, ldg_kv_ty.s32')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL init_temp, ConstI3, ldg_kv_ty_temp0')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSR ldg_kv_ty_temp0, ConstI6, init_temp')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND ldg_kv_ty_temp1, ConstI63, init_temp')
  rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_temp0.s32, ldg_kv_ty_temp0.s32, ldg_kv_ty_temp1.s32')

  

  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_swizzle_3.s32, ConstI{64}.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset1.s32, total_seqlen_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset1.s32, total_seqlen_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset3.s32, total_seqlen_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_3.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset3.s32, total_seqlen_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_3.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_kv_ty_swizzle_3.s32, ConstI{64}.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset1.s32, seq_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset1.s32, seq_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_temp0.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_key_offset3.s32, seq_stride_k.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_3.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_v_offset3.s32, seq_stride_v.s32, ldg_kv_tx.s32, ldg_kv_ty_swizzle_3.s32')
  
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_key_offset1, ConstI{lg_input_dtype_size}, ldg_key_offset1')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_v_offset1, ConstI{lg_input_dtype_size}, ldg_v_offset1')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_key_offset3, ConstI{lg_input_dtype_size}, ldg_key_offset3')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_v_offset3, ConstI{lg_input_dtype_size}, ldg_v_offset3')

  rst.append(f'[N{fc()}-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_key_offset0')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.XOR sts_key_offset0, xor_temp, sts_key_offset0')
  rst.append(f'[Nsw-D---]    INT.ADD sts_v_offset0.s32, ConstI{shmem_key_col_size}.s32, sts_key_offset0.s32')
  rst.append(f'[Nww-D---]    INT.ADD sts_key_offset1.s32, ConstI{1 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset2.s32, ConstI{2 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset3.s32, ConstI{3 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[Nw--D---]    FOP.ADD sts_v_offset1, ConstI{1 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N---D---]    FOP.ADD sts_v_offset2, ConstI{2 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N---D---]    FOP.ADD sts_v_offset3, ConstI{3 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset4.s32, ConstI{4 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset5.s32, ConstI{5 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N---D---]    INT.ADD sts_key_offset6.s32, ConstI{6 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N-s-D---]    INT.ADD sts_key_offset7.s32, ConstI{7 * 32 * nr_k_block * io_dtype.bits//8}.s32, sts_key_offset0.s32')
  rst.append(f'[N---D---]    FOP.ADD sts_v_offset4, ConstI{4 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N---D---]    FOP.ADD sts_v_offset5, ConstI{5 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N---D---]    FOP.ADD sts_v_offset6, ConstI{6 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')
  rst.append(f'[N--sD---]    FOP.ADD sts_v_offset7, ConstI{7 * 32 * nr_k_block * io_dtype.bits//8}, sts_v_offset0')

def add_mask(rst):
  rst.append(f'[N--sD---]    INT.ADD ldg_mask_ptr.s64, ldg_mask_ptr.s64, ldg_mask_stride.s32')
  if mask_size == 2:
    for mid in range(mma1_reg_m_block):
      fop_wait_fence = 'w' if mid == 0 else '-'
      fop_set_fence = 's' if mid == mma1_reg_m_block - 1 else '-'
      reg_idx = mid * mma1_reg_n_block * 2
      rst.append(f'[N--{fop_wait_fence}D---]    FOP.FMA.BST4 rst_c_qk[{reg_idx}:{reg_idx+3}], ConstF{log2e}, atten_mask[{reg_idx//2}:{reg_idx//2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx}:{reg_idx+3}]')
      rst.append(f'[N-{fop_set_fence}-D---]    FOP.FMA.BST4 rst_c_qk[{reg_idx+4}:{reg_idx+7}], ConstF{log2e}, atten_mask[{(reg_idx+4)//2}:{(reg_idx+4)//2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx+4}:{reg_idx+7}]')
  else:
    assert mask_size == 1, 'check input mask dtype'
    rst.append(f'[N--sD---]    FOP.MOV temp_inf, ConstX{neginf_float}')
    for mid in range(mma1_reg_m_block):
      s_fence = 'sw' if mid == 0 else '--'
      w_fence = 'sw' if mid == mma1_reg_m_block-1 else '--'
      reg_idx = mid * mma1_reg_n_block * 2
      rst.append(f'[N-{s_fence}D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 0}].U32, atten_mask[{mid*2}].E0.U8, rst_c_qk[{reg_idx + 0}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 1}].U32, atten_mask[{mid*2}].E1.U8, rst_c_qk[{reg_idx + 1}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 2}].U32, atten_mask[{mid*2}].E2.U8, rst_c_qk[{reg_idx + 2}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 3}].U32, atten_mask[{mid*2}].E3.U8, rst_c_qk[{reg_idx + 3}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 4}].U32, atten_mask[{mid*2+1}].E0.U8, rst_c_qk[{reg_idx + 4}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 5}].U32, atten_mask[{mid*2+1}].E1.U8, rst_c_qk[{reg_idx + 5}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N---D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 6}].U32, atten_mask[{mid*2+1}].E2.U8, rst_c_qk[{reg_idx + 6}].BYP0.U32, temp_inf.BYP1.U32, C0')
      rst.append(f'[N-{w_fence}D---]    INT.BYP.TZ.TB1B0 rst_c_qk[{reg_idx + 7}].U32, atten_mask[{mid*2+1}].E3.U8, rst_c_qk[{reg_idx + 7}].BYP0.U32, temp_inf.BYP1.U32, C0')
def mov_rst_c_causal_mask(rst):
  rst.append(f'[N--wD---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[0], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[0:3], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[1], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[8:11], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[8:11]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[2], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[16:19], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[16:19]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[3], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[24:27], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[24:27]')
  rst.append(f'[N---D---]    FOP.ADD.BST4 regs_kv_id[0:3], regs_kv_id[0:3], ConstF4')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[0], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[4:7], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[4:7]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[1], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[12:15], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[12:15]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[2], regs_kv_id[0:3]')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[20:23], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[20:23]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.OR_TST.BST4 i_flag_regs[0:3], causal_border[3], regs_kv_id[0:3]')
  rst.append(f'[N-s-D---]    FOP.FMA.BST4 rst_c_qk[28:31], ConstX{x_min_float}.F32, i_flag_regs[0:3].F32, rst_c_qk[28:31]')

def mov_rst_c_causal_mask_neginf(rst):
  if with_causal:
      for n_idx in range(mma1_reg_n_block * 2):
        for m_idx in range(mma1_reg_m_block):
          reg_idx = m_idx * mma1_reg_n_block * 2 + n_idx
          wait_fence = 'www' if n_idx == 0 and m_idx == 0 else '---'
          s_fence = 's' if n_idx == mma1_reg_n_block * 2 - 1 and m_idx == mma1_reg_m_block - 1 else '-'
          rst.append(f'[N{wait_fence}D---]    FOP.CMP.GT_GZ p0, causal_remain, ConstF{-(m_idx * 16) + n_idx}')
          rst.append(f'[N--{s_fence}D---] !P0 FOP.MOV rst_c_qk[{reg_idx}], ConstX{neginf_float}')


def persistence_helper(rst, prefix='', before_loop_inst=None):
  # tile_idx = (2*persistent_blocks - 1) - (tile_idx % 2*persistent_blocks) + loop_count//2*2*persistent_blocks
  fc_t = AutoNFence('ws')
  # rst.append(f'[N{fc()}-D---]		BIT.LUT.AND temp0, tile_idx, double_block_num_sub1')
  if with_causal:
    rst.append(f'[N{fc_t()}-D---]		FOP.MOV double_block_num_, double_block_num')
    for inst in uint32_divmod('temp1', 'temp0', 'tile_idx', 'double_block_num_', fc_t, 'temp_div0', 'temp_div1', 'internal_u64', True, arch=MuArch.PH1, asm_mode=AsmMode.musaasm):
        rst.append(inst)
    rst.append(f'[N{fc_t()}-D---]		INT.ADD temp0.s32, double_block_num_sub1.s32, temp0.neg.s32')
    rst.append(f'[N{fc_t()}-D---]		INT.ADD persistent_loop.s32, persistent_loop.s32, ConstI1.s32')
    rst.append(f'[N{fc_t()}-D---]		BIT.ROT.LSR temp1, ConstI1, persistent_loop')
    rst.append(f'[N{fc_t()}-D---]		INT.MUL temp1.s32, double_block_num.s32, temp1.s32')
    rst.append(f'[N{fc_t()}-D---]		INT.ADD tile_idx.s32, temp0.s32, temp1.s32')
  else:
    rst.append(f'[N{fc_t()}-D---]		INT.ADD persistent_loop.s32, persistent_loop.s32, ConstI1.s32')
    rst.append(f'[N{fc_t()}-D---]		INT.ADD tile_idx.s32, tile_idx.s32, block_num.s32')
  rst.append(f'[N{fc_t()}-D---]		INT.BYP.TL p0, tile_idx.s32, tile_num.s32')


def output_dk_align_by_reg(rst):
  output_pack_elem = 1
  need_cvt = dkdv_dtype_size <= 2
  need_cvt2float = False
  dma_suffix = ''
  dma_pack_suffix = dtype_suffix(dkdv_dtype_size * output_pack_elem)

  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % mma3_squad_n_block + (i * nid_offset_stride) // mma3_squad_n_block for i in range(mma3_reg_n_block)]
  real_mma3_reg_n_block = mma3_reg_n_block // output_pack_elem

  fc = AutoNFence('sw')

  # output_m = (squad_idx * mma3_squad_m_block + tid_in_warp / 8 + warp_id % 4 * 4)
  rst.append(f'[N{fc()}-D--w]    INT.MADD output_m.s32, ConstI{mma3_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx.s32')
  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, actual_seqlen_k.s32, output_m.neg.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, seqlen_kv.s32, output_m.neg.s32')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_n.neg.s32')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_n.s32, headdim_qk.s32, output_n.neg.s32')

  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_offset_base.s32, total_seqlen_stride_dk.s32, output_n.s32, output_m.s32')
    rst.append(f'[N{fc()}-D---]    FOP.MOV.BST2 output_dk_ptr[0:1], dk_ptr[0:1]')
    rst.append(f'[N{fc()}-D---]    FOP.MOV output_dk_temp, total_seqlen_stride_dk')
    rst.append(f'[N{fc()}-D---]    INT.MUL output_dk_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dk_temp.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_stride_dk.s32,  output_dk_offset_base.s32, head_kv_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, total_seqlen_stride_dk.s32, output_dk_i0_ptr.s64, tile_n.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, total_seqlen_stride_dk.s32, output_dk_i0_ptr.s64, cu_seqlens_k_reg[0].s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_group_stride_dk.s32, output_dk_i0_ptr.s64, head_group_id.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_offset_base.s32, seq_stride_dk.s32, output_n.s32, output_m.s32')
    rst.append(f'[N---D---]    FOP.MOV.BST2 output_dk_ptr[0:1], dk_ptr[0:1]')
    rst.append(f'[N{fc()}-D---]    FOP.MOV output_dk_temp, seq_stride_dk')
    rst.append(f'[N{fc()}-D---]    INT.MUL output_dk_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dk_temp.s32')  
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, batch_stride_dk.s32, output_dk_offset_base.s32, batch_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_stride_dk.s32, output_dk_i0_ptr.s64, head_kv_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, seq_stride_dk.s32, output_dk_i0_ptr.s64, tile_n.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_group_stride_dk.s32, output_dk_i0_ptr.s64, head_group_id.s32')
  
  s64_mul(rst, 'output_dk_i1_ptr', 'output_dk_i0_ptr', f'ConstI{dkdv_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[N{fc()}-D---]    INT.ADD  output_dk_ptr.s64, output_dk_ptr.s64, output_dk_i1_ptr.s64')

  rst.append(f'[N{fc()}-D---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(mma3_reg_m_block-1) * 16}.s32')
  rst.append(f'[N{fc()}-Dwww]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T STORE_DK_MASK')

  for mid in range(mma3_reg_m_block):
    rst.append(f'[N-s-D---]    INT.MUL output_dk_offset[{mid}].s32, ConstI{mid}.s32,  output_dk_temp.s32')
    for nid in range(mma3_reg_n_block):
      wait_fence = 'ww' if mid == 0 and nid == 0 else '--'
      fence = 's' if nid == mma3_reg_n_block-1 else '-'
      reg_idx = mid * mma3_reg_n_block * 2 + nid * 2
      if dkdv_dtype_size == 2:
        rst.append(f'[N{wait_fence}-D---]    FOP.MOV rst_c_dk[{reg_idx}]{fma_suffix_lo}, rst_c_dk[{reg_idx}]')
        rst.append(f'[N{fence}--D---]    FOP.MOV rst_c_dk[{reg_idx + 1}]{fma_suffix_lo}, rst_c_dk[{reg_idx + 1}]')

    reg_idx = mid * mma3_reg_n_block * 2
    rst.append(f'[Nww-Ds--]    LSU.ST.2D.L2 rst_c_dk[{reg_idx}]{dma_suffix}, output_dk_ptr, output_dk_offset{mid}, {dkdv_dtype_size}, 16, {8*dkdv_dtype_size}')

  rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS C_BLOCK_END')

  reg_sorted = []
  for nid in range(mma3_reg_n_block):
    reg_id = nid * 2
    reg_sorted.append((reg_id, nid_offset_list[nid]))
    reg_sorted.append((reg_id+1, nid_offset_list[nid]+dma_offset_stride))
  reg_sorted = sorted(reg_sorted, key=lambda x:x[1])
  if True:
    rst.append(f'STORE_DK_MASK:')
    fc2 = AutoNFence('sw')
    for mid in range(mma3_reg_m_block):
      rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_m.s32, ConstI{mid*16}.s32')
      for regid, offset in reg_sorted:
        reg_idx = mid * mma3_reg_n_block * 2 + regid
        fma_wait_cvt = 'w' if need_cvt2float and regid == reg_sorted[0][0]  else '-'
        if dkdv_dtype_size == 2:
          rst.append(f'[N{fc2()}{fma_wait_cvt}D---]    FOP.MUL rst_c_dk[{reg_idx}]{fma_suffix_lo}, ConstF1, rst_c_dk[{reg_idx}]')
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dk[{reg_idx}]{dma_suffix}, output_dk_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
        else:
          assert dkdv_dtype_size == 4
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dk[{reg_idx}], output_dk_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
      rst.append(f'[Nsw-D---]		INT.ADD output_dk_ptr.s64, output_dk_ptr.s64, output_dk_temp.s32')
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS C_BLOCK_END')
def output_dv_align_mainloop(rst):
  output_pack_elem = 1
  need_cvt = dkdv_dtype_size <= 2
  need_cvt2float = False
  dma_suffix = ''
  dma_pack_suffix = dtype_suffix(dkdv_dtype_size * output_pack_elem)

  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % mma3_squad_n_block + (i * nid_offset_stride) // mma3_squad_n_block for i in range(mma3_reg_n_block)]
  real_mma3_reg_n_block = mma3_reg_n_block // output_pack_elem

  fc = AutoNFence('sw')

  # output_m = (squad_idx * mma3_squad_m_block + tid_in_warp / 8 + warp_id % 4 * 4)
  rst.append(f'[N{fc()}-D---]    INT.MADD output_m.s32, ConstI{mma3_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx.s32')
  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, actual_seqlen_k.s32, output_m.neg.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, seqlen_kv.s32, output_m.neg.s32')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_n.neg.s32')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_n.s32, headdim_v.s32, output_n.neg.s32')

  # base

  if is_varlen:
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_offset_base.s32, total_seqlen_stride_dv.s32, output_n.s32, output_m.s32')
    rst.append(f'[N{fc()}-D---]    FOP.MOV.BST2 output_dv_ptr[0:1], dv_ptr[0:1]')
    rst.append(f'[N{fc()}-D---]    FOP.MOV output_dv_temp, total_seqlen_stride_dv')
    rst.append(f'[N{fc()}-D---]    INT.MUL output_dv_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dv_temp.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_stride_dv.s32,  output_dv_offset_base.s32, head_kv_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, total_seqlen_stride_dv.s32, output_dv_i0_ptr.s64, tile_n.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, total_seqlen_stride_dv.s32, output_dv_i0_ptr.s64, cu_seqlens_k_reg[0].s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_group_stride_dv.s32, output_dv_i0_ptr.s64, head_group_id.s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_offset_base.s32, seq_stride_dv.s32, output_n.s32, output_m.s32')
    rst.append(f'[N{fc()}-D---]    FOP.MOV.BST2 output_dv_ptr[0:1], dv_ptr[0:1]')
    rst.append(f'[N{fc()}-D---]    FOP.MOV output_dv_temp, seq_stride_dv')
    rst.append(f'[N{fc()}-D---]    INT.MUL output_dv_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dv_temp.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, batch_stride_dv.s32, output_dv_offset_base.s32, batch_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_stride_dv.s32, output_dv_i0_ptr.s64, head_kv_id.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, seq_stride_dv.s32, output_dv_i0_ptr.s64, tile_n.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_group_stride_dv.s32, output_dv_i0_ptr.s64, head_group_id.s32')
  
  s64_mul(rst, 'output_dv_i1_ptr', 'output_dv_i0_ptr', f'ConstI{dkdv_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  
  rst.append(f'[N{fc()}-D---]    INT.ADD  output_dv_ptr.s64, output_dv_ptr.s64, output_dv_i1_ptr.s64')
  
  rst.append(f'[N{fc()}-D---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(mma3_reg_m_block-1) * 16}.s32')
  rst.append(f'[N{fc()}-Dwww]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T STORE_DV_MASK')

  for mid in range(mma3_reg_m_block):
    rst.append(f'[N-s-D---]    INT.MUL output_dv_offset[{mid}].s32, ConstI{mid}.s32,  output_dv_temp.s32')
    for nid in range(mma3_reg_n_block):
      wait_fence = 'ww' if mid == 0 and nid == 0 else '--'
      fence = 's' if nid == mma3_reg_n_block-1 else '-'
      reg_idx = mid * mma3_reg_n_block * 2 + nid * 2
      if dkdv_dtype_size == 2:
        rst.append(f'[N{wait_fence}-D---]    FOP.MOV rst_c_dv[{reg_idx}]{fma_suffix_lo}, rst_c_dv[{reg_idx}]')
        rst.append(f'[N{fence}--D---]    FOP.MOV rst_c_dv[{reg_idx + 1}]{fma_suffix_lo}, rst_c_dv[{reg_idx + 1}]')
    reg_idx = mid * mma3_reg_n_block * 2
    rst.append(f'[Nww-D--s]    LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, output_dv_offset{mid}, {dkdv_dtype_size}, 16, {8*dkdv_dtype_size}')

  rst.append(f'[Nww-D---]    CTRL.BR.ALWAYS STORE_DV_END')

  reg_sorted = []
  for nid in range(mma3_reg_n_block):
    reg_id = nid * 2
    reg_sorted.append((reg_id, nid_offset_list[nid]))
    reg_sorted.append((reg_id+1, nid_offset_list[nid]+dma_offset_stride))
  reg_sorted = sorted(reg_sorted, key=lambda x:x[1])
  if True:
    rst.append(f'STORE_DV_MASK:')
    rst.append(f'[N---D--w]    CTRL.NOP')
    fc2 = AutoNFence('sw')
    for mid in range(mma3_reg_m_block):
      rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_m.s32, ConstI{mid*16}.s32')
      for regid, offset in reg_sorted:
        reg_idx = mid * mma3_reg_n_block * 2 + regid
        fma_wait_cvt = 'w' if need_cvt2float and regid == reg_sorted[0][0]  else '-'
        if dkdv_dtype_size == 2:
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}{fma_wait_cvt}D---]    FOP.MUL rst_c_dv[{reg_idx}]{fma_suffix_lo}, ConstF1, rst_c_dv[{reg_idx}]')
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
        else:
          assert dkdv_dtype_size == 4
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
      rst.append(f'[Nws-D---]		INT.ADD output_dv_ptr.s64, output_dv_ptr.s64, output_dv_temp.s32')
  rst.append(f'STORE_DV_END:')

def output_dkdv_by_reg(rst):
  output_pack_elem = 1
  need_cvt = dkdv_dtype_size <= 2
  need_cvt2float = False
  dma_suffix = ''
  dma_pack_suffix = dtype_suffix(dkdv_dtype_size * output_pack_elem)

  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % mma3_squad_n_block + (i * nid_offset_stride) // mma3_squad_n_block for i in range(mma3_reg_n_block)]
  real_mma3_reg_n_block = mma3_reg_n_block // output_pack_elem

  fc = AutoNFence('sw')

  # output_m = (squad_idx * mma3_squad_m_block + tid_in_warp / 8 + warp_id % 4 * 4)
  rst.append(f'[N{fc()}-D---]    INT.MADD output_m.s32, ConstI{mma3_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx.s32')

  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, seqlen_kv.s32, output_m.neg.s32')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_n.neg.s32')
  rst.append(f'[N{fc()}-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
  rst.append(f'[N{fc()}-D---]    INT.ADD  remain_n.s32, headdim_qk.s32, output_n.neg.s32')
  # base
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_offset_base.s32, seq_stride_dk.s32, output_n.s32, output_m.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_offset_base.s32, seq_stride_dv.s32, output_n.s32, output_m.s32')
  rst.append(f'[N{fc()}-D---]    FOP.MOV.BST2 output_dk_ptr[0:1], dk_ptr[0:1]')
  rst.append(f'[N---D---]    FOP.MOV.BST2 output_dv_ptr[0:1], dv_ptr[0:1]')
  rst.append(f'[N---D---]    FOP.MOV output_dk_temp, seq_stride_dk')
  rst.append(f'[N{fc()}-D---]    FOP.MOV output_dv_temp, seq_stride_dv')
  rst.append(f'[N{fc()}-D---]    INT.MUL output_dk_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dk_temp.s32')
  rst.append(f'[N{fc()}-D---]    INT.MUL output_dv_temp.s32, ConstI{16 * dkdv_dtype_size}.s32, output_dv_temp.s32')

  rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, batch_stride_dk.s32, output_dk_offset_base.s32, batch_id.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_stride_dk.s32, output_dk_i0_ptr.s64, head_kv_id.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, seq_stride_dk.s32, output_dk_i0_ptr.s64, tile_n.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dk_i0_ptr.s64, head_group_stride_dk.s32, output_dk_i0_ptr.s64, head_group_id.s32')
  s64_mul(rst, 'output_dk_i1_ptr', 'output_dk_i0_ptr', f'ConstI{dkdv_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[N{fc()}-D---]    INT.ADD  output_dk_ptr.s64, output_dk_ptr.s64, output_dk_i1_ptr.s64')

  rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, batch_stride_dv.s32, output_dv_offset_base, batch_id.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_stride_dv.s32, output_dv_i0_ptr.s64, head_kv_id.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, seq_stride_dv.s32, output_dv_i0_ptr.s64, tile_n.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD output_dv_i0_ptr.s64, head_group_stride_dv.s32, output_dv_i0_ptr.s64, head_group_id.s32')
  s64_mul(rst, 'output_dv_i1_ptr', 'output_dv_i0_ptr', f'ConstI{dkdv_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[N{fc()}-D---]    INT.ADD  output_dv_ptr.s64, output_dv_ptr.s64, output_dv_i1_ptr.s64')

  rst.append(f'[N{fc()}-D---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(mma3_reg_m_block-1) * 16}.s32')
  rst.append(f'[N{fc()}-Dwww]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T STORE_MASK')
  # rst.append(f'[Nww-D---]    CTRL.BR.ALWAYS STORE_MASK')

  for mid in range(mma3_reg_m_block):
    rst.append(f'[N-s-D---]    INT.MUL output_dk_offset[{mid}].s32, ConstI{mid}.s32,  output_dk_temp.s32')
    for nid in range(mma3_reg_n_block):
      wait_fence = 'ww' if mid == 0 and nid == 0 else '--'
      fence = 's' if nid == mma3_reg_n_block-1 else '-'
      reg_idx = mid * mma3_reg_n_block * 2 + nid * 2
      if dkdv_dtype_size == 2:
        rst.append(f'[N{wait_fence}-D---]    FOP.MOV rst_c_dk[{reg_idx}]{fma_suffix_lo}, rst_c_dk[{reg_idx}]')
        rst.append(f'[N{fence}--D---]    FOP.MOV rst_c_dk[{reg_idx + 1}]{fma_suffix_lo}, rst_c_dk[{reg_idx + 1}]')
    reg_idx = mid * mma3_reg_n_block * 2
    rst.append(f'[Nww-Ds--]    LSU.ST.2D.L2 rst_c_dk[{reg_idx}]{dma_suffix}, output_dk_ptr, output_dk_offset{mid}, {dkdv_dtype_size}, 16, {8*dkdv_dtype_size}')

  for mid in range(mma3_reg_m_block):
    rst.append(f'[N-s-D---]    INT.MUL output_dv_offset[{mid}].s32, ConstI{mid}.s32, output_dv_temp.s32')
    for nid in range(mma3_reg_n_block):
      wait_fence = 'ww' if mid == 0 and nid == 0 else '--'
      fence = 's' if nid == mma3_reg_n_block-1 else '-'
      reg_idx = mid * mma3_reg_n_block * 2 + nid * 2
      if dkdv_dtype_size == 2:
        rst.append(f'[N{wait_fence}-D---]    FOP.MOV rst_c_dv[{reg_idx}]{fma_suffix_lo}, rst_c_dv[{reg_idx}]')
        rst.append(f'[N{fence}--D---]    FOP.MOV rst_c_dv[{reg_idx + 1}]{fma_suffix_lo}, rst_c_dv[{reg_idx + 1}]')
    reg_idx = mid * mma3_reg_n_block * 2
    rst.append(f'[Nww-Ds--]    LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, output_dv_offset{mid}, {dkdv_dtype_size}, 16, {8*dkdv_dtype_size}')

  if is_persistence:
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS C_BLOCK_END')
  else:
    code_end(rst)


  rst.append(f'STORE_MASK:')
  reg_sorted = []
  for nid in range(mma3_reg_n_block):
    reg_id = nid * 2
    reg_sorted.append((reg_id, nid_offset_list[nid]))
    reg_sorted.append((reg_id+1, nid_offset_list[nid]+dma_offset_stride))
  reg_sorted = sorted(reg_sorted, key=lambda x:x[1])
  if False:
    fc2 = AutoNFence('sw')
    for mid in range(mma3_reg_m_block):
      rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_m.s32, ConstI{mid*16}.s32')
      for regid, offset in reg_sorted:
        reg_idx = mid * mma3_reg_n_block * 2 + regid
        fma_wait_cvt = 'w' if need_cvt2float and regid == reg_sorted[0][0]  else '-'
        if dkdv_dtype_size == 2:
          rst.append(f'[N{fc2()}{fma_wait_cvt}D---]    FOP.MUL rst_c_dk[{reg_idx}]{fma_suffix_lo}, ConstF1, rst_c_dk[{reg_idx}]')
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dk[{reg_idx}]{dma_suffix}, output_dk_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
          rst.append(f'[N{fc2()}{fma_wait_cvt}D---]    FOP.MUL rst_c_dv[{reg_idx}]{fma_suffix_lo}, ConstF1, rst_c_dv[{reg_idx}]')
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
        else:
          assert dkdv_dtype_size == 4
          stride_str = f'{dkdv_dtype_size*offset}.FST' if offset != 0 else f'_'
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dk[{reg_idx}], output_dk_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_c_dv[{reg_idx}]{dma_suffix}, output_dv_ptr, _, {dkdv_dtype_size}, 1, {stride_str}')
      rst.append(f'[Nsw-D---]		INT.ADD output_dk_ptr.s64, output_dk_ptr.s64, output_dk_temp.s32')
      rst.append(f'[Nws-D---]		INT.ADD output_dv_ptr.s64, output_dv_ptr.s64, output_dv_temp.s32')

  if is_persistence:
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS C_BLOCK_END')
  else:
    code_end(rst)



def output_dq_by_reg_atom(rst):
  for mid in range(mma2_reg_m_block):
    for nid in range(mma2_reg_n_block):
      reg_idx = mid * mma2_reg_n_block * 2 + nid * 2
      fma_wait_cvt = '-'
      last_lsu_st = 'o' if mid == mma2_reg_m_block - 1 and nid == real_mma2_reg_n_block - 1 else 's'
      wato_fence = 'ww' if mid == 0 and nid == 0 else '--'
      rst.append(f'[N{wato_fence}-D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[{reg_idx}], output_dq_{mid*2}_ptr, output_dq_offset{nid} <.L2>')
      rst.append(f'[N---D--{last_lsu_st}]    LSU.ATOM_32.ADD_F _, rst_c_dq[{reg_idx+1}], output_dq_{mid*2+1}_ptr, output_dq_offset{nid} <.L2>')

def c_softmax_init(rst, b_m = 0, e_m = mma1_reg_m_block):
  rst.append('; C SOFTMAX INIT')
  for mid in range(b_m, e_m):
    fop_wait_fence = 'w' if mid == 0 else '-'
    fop_set_fence = 's' if mid == e_m - 1 else '-'
    reg_idx = mid * mma1_reg_n_block * 2
    use_bst = True
    rst.append(f'[N-{fop_wait_fence}-D---]    FOP.FMA.BST4 rst_c_qk[{reg_idx}:{reg_idx+3}], rln2_scale, rst_c_qk[{reg_idx}:{reg_idx+3}], lse_reg[{mid}].neg')
    rst.append(f'[N-{fop_set_fence}-D---]    FOP.FMA.BST4 rst_c_qk[{reg_idx+4}:{reg_idx+7}], rln2_scale, rst_c_qk[{reg_idx+4}:{reg_idx+7}], lse_reg[{mid}].neg')


def ds_init_block0(rst, b_m = 0, e_m = mma1_reg_m_block):
  for mid in range(b_m, e_m):
    reg_idx = mid * mma1_reg_n_block * 2
    fop_wait_fence = 'w' if mid == b_m else '-'
    fop_set_fence = 's' if mid == e_m - 1 else '-'
    rst.append(f'[N-{fop_wait_fence}-D---]    FOP.FMA.BST4 rst_c_dp[{reg_idx}:{reg_idx+3}], scale, rst_c_dp[{reg_idx}:{reg_idx+3}], delta_reg[{mid}].neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_dp[{reg_idx+4}:{reg_idx+7}], scale, rst_c_dp[{reg_idx+4}:{reg_idx+7}], delta_reg[{mid}].neg')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_dp[{reg_idx//2}:{reg_idx//2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx}:{reg_idx+3}], rst_c_dp[{reg_idx}:{reg_idx+3}]')
    rst.append(f'[N{fop_set_fence}--D---]    FOP.MUL.BST4 rst_c_dp[{reg_idx//2+2}:{reg_idx//2+2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx+4}:{reg_idx+7}], rst_c_dp[{reg_idx+4}:{reg_idx+7}]')
  for mid in range(b_m, e_m):
    reg_idx = mid * mma1_reg_n_block * 2
    fop_set_fence = 's' if mid == e_m - 1 else '-'
    # rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_dp[{reg_idx//2}:{reg_idx//2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx}:{reg_idx+3}], rst_c_dp[{reg_idx}:{reg_idx+3}]')
    # rst.append(f'[N{fop_set_fence}--D---]    FOP.MUL.BST4 rst_c_dp[{reg_idx//2+2}:{reg_idx//2+2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx+4}:{reg_idx+7}], rst_c_dp[{reg_idx+4}:{reg_idx+7}]')



def softmax_exp2(rst, b_m = 0, e_m = mma1_reg_m_block):
  rst.append('; SOFTMAX EXP2 BLOCK0')
  for mid in range(b_m, e_m):
    reg_idx = mid * mma1_reg_n_block * 2
    exp_wait_fence = 'w' if mid == b_m else '-'
    exp_set_fence = 's' if mid == e_m - 1 else '-'
    rst.append(f'[N-{exp_wait_fence}-D---]    AF32.EXP2.BST4 rst_c_qk[{reg_idx}], rst_c_qk[{reg_idx}]')
    rst.append(f'[N-{exp_set_fence}-D---]    AF32.EXP2.BST4 rst_c_qk[{reg_idx+4}], rst_c_qk[{reg_idx+4}]')

def c_softmax_cvt(rst, b_m = 0, e_m = mma1_reg_m_block):
  for mid in range(b_m, e_m):
    reg_idx = mid * mma1_reg_n_block * 2
    exp_wait_fence = 'w' if mid == b_m else '-'
    exp_set_fence = 's' if mid == e_m - 1 else '-'
    rst.append(f'[N-{exp_wait_fence}-D---]    FOP.MUL.BST4 rst_temp_qk[{reg_idx//2}:{reg_idx//2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx}:{reg_idx+3}], ConstF1')
    rst.append(f'[N-{exp_set_fence}-D---]    FOP.MUL.BST4 rst_temp_qk[{reg_idx//2+2}:{reg_idx//2+2+1}]{fma_suffix_lo}, rst_c_qk[{reg_idx+4}:{reg_idx+7}], ConstF1')
  if enable_lma_st:
    ## LMA STORE P
    for mid in range(b_m, e_m):
      reg_idx = mid * mma1_reg_n_block
      wait_fence = 'w' if mid == b_m else '-'
      # rst.append(f'[N-{wait_fence}-D--s]    LMA.WR.BST1 rst_temp_qk[{reg_idx}], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')


use_qk_one = False
def softmax_bwd_block0(rst):
  rst.append(f'[N--wD---]    AF32.EXP2.BST4 rst_c_qk[0], rst_c_qk[0]')
  rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_qk[4], rst_c_qk[4]')
  rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_qk[8], rst_c_qk[8]')
  rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_qk[12], rst_c_qk[12]')
  if use_qk_one:
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_temp_qk[0:1]{fma_suffix_lo}, ConstF1, ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[2:3]{fma_suffix_lo}, ConstF1, ConstF1')
  else:  
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_temp_qk[0:1]{fma_suffix_lo}, rst_c_qk[0:3], ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[2:3]{fma_suffix_lo}, rst_c_qk[4:7], ConstF1')

def softmax_bwd_block1(rst):
  if use_qk_one:
    rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_temp_qk[4:5]{fma_suffix_lo}, ConstF1, ConstF1')
    rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_temp_qk[6:7]{fma_suffix_lo}, ConstF1, ConstF1')
  else:
    rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_temp_qk[4:5]{fma_suffix_lo}, rst_c_qk[8:11], ConstF1')
    rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_temp_qk[6:7]{fma_suffix_lo}, rst_c_qk[12:15], ConstF1')
  rst.append(f'[N-w-D---]    AF32.EXP2.BST4 rst_c_qk[16], rst_c_qk[16]')
  rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_qk[20], rst_c_qk[20]')
  rst.append(f'[Nw--D-s-]    LMA.WR.BST1 rst_temp_qk[0], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, 32')
  rst.append(f'[N--wD---]    AF32.EXP2.BST4 rst_c_qk[24], rst_c_qk[24]')
  rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_qk[28], rst_c_qk[28]')
  if use_qk_one:
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_temp_qk[8:9]{fma_suffix_lo}, ConstF1, ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[10:11]{fma_suffix_lo}, ConstF1, ConstF1')
  else:
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_temp_qk[8:9]{fma_suffix_lo}, rst_c_qk[16:19], ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[10:11]{fma_suffix_lo}, rst_c_qk[20:23], ConstF1')

  rst.append(f'[N---D-s-]    LMA.WR.BST1 rst_temp_qk[4], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, 32')
def softmax_bwd_block2(rst):
  # rst.append(f'[Nw--D-s-]    LMA.WR.BST1 rst_temp_qk[8], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, 32')
  if use_qk_one:
    rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_temp_qk[12:13]{fma_suffix_lo}, ConstF1, ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[14:15]{fma_suffix_lo}, ConstF1, ConstF1')
  else:
    rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_temp_qk[12:13]{fma_suffix_lo}, rst_c_qk[24:27], ConstF1')
    rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_temp_qk[14:15]{fma_suffix_lo}, rst_c_qk[28:31], ConstF1')
  # rst.append(f'[Nw--D-s-]    LMA.WR.BST1 rst_temp_qk[12], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, 32')


def get_block_idx(rst, fc=AutoNFence('ws')):
    # seqkv_mul_heads_mul  != 1
    for inst in fast_divmod('batch_id', 'I0', 'tile_idx', 'seqkv_mul_heads_div', 'seqkv_mul_heads_mul', 'seqkv_mul_heads_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm, divisor_no_one=False):
      rst.append(inst)
    # seqkv_mul  != 1
    for inst in fast_divmod('head_id', 'blkn_id', 'I0', 'seqkv_div', 'seqkv_mul', 'seqkv_sft', fc, arch=MuArch.PH1,  asm_mode=AsmMode.musaasm, divisor_no_one=False):
      rst.append(inst)

def init_flag_offset(rst):
  if is_deterministic:
    # flag_offset = (batch_id * nheads + head_id) * loop_num * sizeof(int)
    rst.append(f'[N-s-D---]   INT.MADD flag_offset.s32, nheads.s32, head_id.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]   INT.MUL flag_offset.s32, loop_num.s32, flag_offset.s32')
    rst.append(f'[Nws-D---]   INT.MUL flag_offset.s32, flag_offset.s32, ConstI{size_of_int}.s32')

def producer_main_loop(rst, loop_name=None):
  assert loop_name is not None, 'only support producer main loop'
  rst.append(f'{loop_name}:')
  rst.append(f'[N---D-ww]    FOP.MOV sts_q_idx, sts_q_b_row_idx')
  rst.append(f'[N--sD---]    FOP.MOV sts_do_idx, sts_do_b_row_idx')

  if enable_output_dq:
    pass
    if not is_deterministic:
      rst.append(f'[N--wD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[0], output_dq_0_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[1], output_dq_0_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[2], output_dq_0_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[3], output_dq_0_ptr, output_dq_offset3 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[4], output_dq_0_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[5], output_dq_0_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[6], output_dq_0_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[7], output_dq_0_ptr, output_dq_offset7 <.L2>')
      rst.append(f'[N--wD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[8], output_dq_1_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[9], output_dq_1_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[10], output_dq_1_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[11], output_dq_1_ptr, output_dq_offset3 <.L2>')

  if True:
    # loop0 p_loop_bar_id == 3 wait
    rst.append(f'[Nws-D---]    ASYNC.WAIT p_loop_bar_id, p_loop_phase_id')
    rst.append(f'[N-w-D---]    BIT.LUT.XOR p_loop_phase_id, ConstI1, p_loop_phase_id')
  ### MMA1 QK = NT(Q * K)
  rst.append(f'; MMA1 QK = NT(Q * K)')
  if enable_tme_load_do_q_b_row:
    pass
    rst.append(f'[N-s-D---]    INT.BYP.TE p0, warp_idx_in_p.s32, ConstI0.s32')
    rst.append(f'[N-s-D---] P0 ASYNC.ADD_TRANS 7, tile_size2')
    rst.append(f'[N-swD---] P0 TME.LD.{tme_load_dim} sts_q_idx, q_desc_addr[0], tile_q_do_b_row_idxs[0], tile_q_do_b_row_dims[0], 7, <{tme_preload}.{tme_load_sg_mma3_b}_{tme_load_ss}_{tme_load_sl}>')
    rst.append(f'[N-wsD---] P0 TME.LD.{tme_load_dim} sts_do_idx, do_desc_addr[0], tile_q_do_b_row_idxs[0], tile_q_do_b_row_dims[0], 7, <{tme_preload}.{tme_load_sg_mma3_b}_{tme_load_ss}_{tme_load_sl}>')


  if enable_output_dq:
    pass
    if not is_deterministic:
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[12], output_dq_1_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[13], output_dq_1_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[14], output_dq_1_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[15], output_dq_1_ptr, output_dq_offset7 <.L2>')

  if True:
    rst.append(f'[Ns--D---]    FOP.MOV s_p_bar246_phase_id, p_bar2_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT 2, s_p_bar246_phase_id')

  if is_persistence:
    rst.append(f'[NwswD---]    INT.BYP.TL p0, load_tile_idx.s32, tile_num.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB_NO_LOAD_NEXT_K')

    rst.append(f'[Nww-D--s]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset4], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset5], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_key_offset6], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N--sD--s]    LSU.LDLMS.2D LM[sts_key_offset7], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'BB_NO_LOAD_NEXT_K:')


  rst.append(f'[N-wsD---]    FOP.MOV sts_q_idx, sts_q_a_row_idx')
  rst.append(f'[N-s-D---]    FOP.MOV sts_do_idx, sts_do_a_row_idx')
  if enable_tme_load_q_do_a_row:
    pass
    ### TME LOAD NEXT Q_A_ROW
    if is_varlen:
      rst.append(f'[Nws-D---]    INT.ADD tile_q_do_a_row_idxs[2].s32, tile_q_do_a_row_idxs[2].s32, ConstI{nr_m_block}.s32')
    else:
      rst.append(f'[Nws-D---]    INT.ADD tile_q_do_a_row_idxs[{q_do_a_row_m_idx}].s32, tile_q_do_a_row_idxs[{q_do_a_row_m_idx}].s32, ConstI{nr_m_block}.s32')
    rst.append(f'[N-s-D---]    INT.BYP.TLE p0, warp_idx_in_p.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS p_loop_bar_id, tile_size_q_do_a_row')
    rst.append(f'[N-swD---] P0 TME.LD.{tme_load_dim} sts_q_idx, q_desc_addr[0], tile_q_do_a_row_idxs[0], tile_q_do_a_row_dims[0],  p_loop_bar_id, <{tme_preload}.{tme_load_sg_mma1_a}_{tme_load_ss}_{tme_load_sl}>')

  if True:
    # flip p_bar2_phase_id
    rst.append(f'[N-w-D---]    BIT.LUT.XOR p_bar2_phase_id, ConstI1, p_bar2_phase_id')

  if enable_output_dq:
    pass
    if not is_deterministic:
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[16], output_dq_2_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[17], output_dq_2_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[18], output_dq_2_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[19], output_dq_2_ptr, output_dq_offset3 <.L2>')


  ### MMA1 dP = NT(dO * V)
  rst.append(f'; MMA1 dP = NT(dO * V)')
  if True:
    rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 7')

  if True:
    rst.append(f'[Nsw-D---]    FOP.MOV s_p_bar246_phase_id, p_bar4_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT 4, s_p_bar246_phase_id')


  if is_persistence:
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, load_tile_idx.s32, tile_num.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB_NO_LOAD_NEXT_V')
    rst.append(f'[Nw--D--s]    LSU.LDLMS.2D LM[sts_v_offset0], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset1], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset2], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset3], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset4], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset5], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D--s]    LSU.LDLMS.2D LM[sts_v_offset6], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N--sD--s]    LSU.LDLMS.2D LM[sts_v_offset7], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'BB_NO_LOAD_NEXT_V:')

  if enable_tme_load_q_do_a_row:
    pass
    ### TME LOAD NEXT dO_A_ROW
    rst.append(f'[N-s-D---]    INT.BYP.TLE p0, warp_idx_in_p.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS 5, tile_size_q_do_a_row')
    rst.append(f'[N-s-D---] P0 TME.LD.{tme_load_dim} sts_do_idx, do_desc_addr[0], tile_q_do_a_row_idxs[0], tile_q_do_a_row_dims[0], 5, <{tme_preload}.{tme_load_sg_mma1_a}_{tme_load_ss}_{tme_load_sl}>')
  rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  if True:
    rst.append(f'[Nsw-D---] P0 ASYNC.ARRIVE phase_id, 5')

  if enable_output_dq:
    pass
    if not is_deterministic:
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[20], output_dq_2_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[21], output_dq_2_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[22], output_dq_2_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[23], output_dq_2_ptr, output_dq_offset7 <.L2>')

      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[24], output_dq_3_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[25], output_dq_3_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[26], output_dq_3_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[27], output_dq_3_ptr, output_dq_offset3 <.L2>')

      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[28], output_dq_3_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[29], output_dq_3_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[30], output_dq_3_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N--sD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[31], output_dq_3_ptr, output_dq_offset7 <.L2>')
    # flip p_bar4_phase_id
    rst.append(f'[N-w-D---]    BIT.LUT.XOR p_bar4_phase_id, ConstI1, p_bar4_phase_id')

    rst.append(f'[Nsw-D---]    FOP.MOV s_p_bar246_phase_id, p_bar6_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT 6, s_p_bar246_phase_id')
    # flip p_bar6_phase_id
    rst.append(f'[N-w-D---]    BIT.LUT.XOR p_bar6_phase_id, ConstI1, p_bar6_phase_id')

  rst.append('; WAIT LSU.ATOM DQ DFENCE')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  rst.append(f'; MMA2 dQ = NN(dS * Key)')
  # rst.append(f'[N---D---]    CTRL.MUTEX.LOCK.SQUAD 1')
  rst.append(f'[N---DSs-]    TCE.SQMMA.M{mma2_squad_m_block}N{mma2_squad_n_block}K{mma2_squad_k_block} rst_c_dq{reg_c_layout}.{compute_suffix}, tce_ds_a_row_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, tce_key_b_row_desc.x0y0.{input_suffix}.{suffix_tce_mma2_b}, {first_tce_c_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N---DSs-]    TCE.SQMMA.M{mma2_squad_m_block}N{mma2_squad_n_block}K{mma2_squad_k_block} rst_c_dq{reg_c_layout}.{compute_suffix}, tce_ds_a_row_desc.x0y1.{input_suffix}.{suffix_tce_mma2_a}, tce_key_b_row_desc.x0y1.{input_suffix}.{suffix_tce_mma2_b}, {tce_c_dq_reg}, _')
  # rst.append(f'[N---D---]    CTRL.MUTEX.RELEASE.SQUAD 1')
  rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ARRIVE phase_id, p_loop_bar_id')
  rst.append(f'[Nws-D---] P0 BIT.LUT.XOR p_loop_bar_id, ConstI2, p_loop_bar_id')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if enable_output_dq:
    rst.append(f'[N-s-D---]    INT.BYP.TE p0, remain_loop.s32, total_loop.s32')
    rst.append(f'[N-wwD---] !P0 INT.ADD output_dq_0_ptr.s64, output_dq_0_ptr.s64, output_dq_stride.s32')
    rst.append(f'[N---D---] !P0 INT.ADD output_dq_1_ptr.s64, output_dq_1_ptr.s64, output_dq_stride.s32')
    rst.append(f'[N---D---] !P0 INT.ADD output_dq_2_ptr.s64, output_dq_2_ptr.s64, output_dq_stride.s32')
    rst.append(f'[N--sD---] !P0 INT.ADD output_dq_3_ptr.s64, output_dq_3_ptr.s64, output_dq_stride.s32')

  ##############################################################################
  if is_deterministic:
    rst.append(f'[N---D---]   FOP.MOV flag_ptr[0], flag_arr[0]')
    rst.append(f'[N--sD---]   FOP.MOV flag_ptr[1], flag_arr[1]')
    # jump to DEAD_LOOP if any p0 is TRUE
    rst.append(f'DEAD_LOOP:')
    rst.append(f'[N-s-D---]   INT.BYP.TE p0, threadIdx_x.s32, ConstI256.s32')
    rst.append(f'[N-wwD-o-] P0 LSU.LD.1D flag_id, flag_ptr[0:1], flag_offset, 4, _, _ <.L2>')
    rst.append(f'[N-s-D---] P0 INT.BYP.TNE p0, flag_id.s32, blkn_id.s32')
    rst.append(f'[N-w-D---]   CTRL.BR.ANYP0T DEAD_LOOP')

    #rst.append(f'[N---D---]   ASYNC.SYNC')
    rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 8')
    rst.append(f'[Nsw-D---]    FOP.MOV s_p_bar246_phase_id, p_bar8_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT 8, s_p_bar246_phase_id')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR p_bar8_phase_id, ConstI1, p_bar8_phase_id')

  if is_deterministic:
    pass
    rst.append(f'[N---D-w-]    CTRL.NOP')
    rst.append(f'[N--wD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[0], output_dq_0_ptr, output_dq_offset0 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[1], output_dq_0_ptr, output_dq_offset1 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[2], output_dq_0_ptr, output_dq_offset2 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[3], output_dq_0_ptr, output_dq_offset3 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[4], output_dq_0_ptr, output_dq_offset4 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[5], output_dq_0_ptr, output_dq_offset5 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[6], output_dq_0_ptr, output_dq_offset6 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[7], output_dq_0_ptr, output_dq_offset7 <.L2>')
    rst.append(f'[N--wD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[8], output_dq_1_ptr, output_dq_offset0 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[9], output_dq_1_ptr, output_dq_offset1 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[10], output_dq_1_ptr, output_dq_offset2 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[11], output_dq_1_ptr, output_dq_offset3 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[12], output_dq_1_ptr, output_dq_offset4 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[13], output_dq_1_ptr, output_dq_offset5 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[14], output_dq_1_ptr, output_dq_offset6 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[15], output_dq_1_ptr, output_dq_offset7 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[16], output_dq_2_ptr, output_dq_offset0 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[17], output_dq_2_ptr, output_dq_offset1 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[18], output_dq_2_ptr, output_dq_offset2 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[19], output_dq_2_ptr, output_dq_offset3 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[20], output_dq_2_ptr, output_dq_offset4 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[21], output_dq_2_ptr, output_dq_offset5 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[22], output_dq_2_ptr, output_dq_offset6 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[23], output_dq_2_ptr, output_dq_offset7 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[24], output_dq_3_ptr, output_dq_offset0 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[25], output_dq_3_ptr, output_dq_offset1 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[26], output_dq_3_ptr, output_dq_offset2 <.L2>')
    rst.append(f'[N---Ds--]    LSU.ATOM_32.ADD_F _, rst_c_dq[27], output_dq_3_ptr, output_dq_offset3 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[28], output_dq_3_ptr, output_dq_offset4 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[29], output_dq_3_ptr, output_dq_offset5 <.L2>')
    rst.append(f'[N---D-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[30], output_dq_3_ptr, output_dq_offset6 <.L2>')
    rst.append(f'[N--sD-s-]    LSU.ATOM_32.ADD_F _, rst_c_dq[31], output_dq_3_ptr, output_dq_offset7 <.L2>')
    rst.append(f'[N--wDwww]    CTRL.NOP')

  if is_deterministic:
    # https://confluence.mthreads.com/pages/viewpage.action?pageId=209647253
    rst.append(f'[Nww-D---]		CTRL.MUTEX.LOCK.PERMPE 1')
    rst.append(f'[N---D-o-]   LSU.IDF flag_arr[0:1], _ <.L2>')
    rst.append(f'[N---D---]		CTRL.MUTEX.RELEASE.PERMPE 1')

    #rst.append(f'[N---D---]   ASYNC.SYNC')
    rst.append(f'[Nw--D---]    ASYNC.ARRIVE phase_id, 8')
    rst.append(f'[Nsw-D---]    FOP.MOV s_p_bar246_phase_id, p_bar8_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT 8, s_p_bar246_phase_id')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR p_bar8_phase_id, ConstI1, p_bar8_phase_id')

    rst.append(f'[Nws-D---]   INT.BYP.TE p0, threadIdx_x.s32, ConstI256.s32')
    rst.append(f'[Nsw-D---]   INT.ADD flag_ptr[0:1].S64, flag_ptr[0:1].S64, flag_offset.s32')
    rst.append(f'[NwswD---]   FOP.MOV atomic_ConstI1, ConstI1')
    rst.append(f'[NwwwD-o-] P0 LSU.ATOM_32.ADD _, atomic_ConstI1, flag_ptr[0:1], _ <.L2>')

    rst.append(f'[N-s-D---]   INT.ADD flag_offset.s32, ConstI4.s32, flag_offset.s32')
  ##############################################################################

  if is_varlen:
    rst.append(f'[N-w-D---]    INT.ADD tile_q_do_b_row_idxs[2].s32, tile_q_do_b_row_idxs[2].s32, ConstI{nr_m_block}.s32')
  else:
    rst.append(f'[N-w-D---]    INT.ADD tile_q_do_b_row_idxs[{q_do_b_row_k_idx}].s32, tile_q_do_b_row_idxs[{q_do_b_row_k_idx}].s32, ConstI{nr_m_block}.s32')

  rst.append(f'[Nsw-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T {loop_name}')
def consumer_main_loop(rst, zero_c=False, loop_name=None):
  assert loop_name is not None, 'only support main loop'
  rst.append(f'{loop_name}:')
  # loop0 c_loop_bar_id == 3 arrive
  rst.append(f'[Nsw-D--w]    ASYNC.ARRIVE phase_id, c_loop_bar_id')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR c_loop_bar_id, ConstI2, c_loop_bar_id')
  # loop0 c_loop_bar_id == 1 wait
  rst.append(f'[Nsw-D---]    ASYNC.WAIT c_loop_bar_id, c_loop_phase_id')
  ### MMA1 QK = NT(Q * K)
  # rst.append(f'[N---D---]    CTRL.MUTEX.LOCK.SQUAD 1')
  rst.append(f'; MMA1 QK = NT(Q * K)')
  rst.append(f'[Nw--DSs-]    TCE.SQMMA.M{mma1_squad_m_block}N{mma1_squad_n_block}K{mma1_squad_k_block} rst_c_qk{reg_c_layout}.{compute_suffix}, tce_q_a_row_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_key_b_col_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {first_tce_c_reg}, _')
  if True:
    rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_seqlen_q.s32, ConstI0.s32')
    rst.append(f'[N-w-D---] !P0 FOP.MOV lse_reg[0], ConstF{max_float}')
    rst.append(f'[N--sD---] !P0 FOP.MOV delta_reg[0], ConstF{0}')
    rst.append(f'[N-swD---]    INT.BYP.TG.AP p0, remain_seqlen_q.s32, ConstI16.s32')
    rst.append(f'[N-w-D---] !P0 FOP.MOV lse_reg[1], ConstF{max_float}')
    rst.append(f'[N--sD---] !P0 FOP.MOV delta_reg[1], ConstF{0}')
    rst.append(f'[N-swD---]    INT.BYP.TG.AP p0, remain_seqlen_q.s32, ConstI32.s32')
    rst.append(f'[N-w-D---] !P0 FOP.MOV lse_reg[2], ConstF{max_float}')
    rst.append(f'[N--sD---] !P0 FOP.MOV delta_reg[2], ConstF{0}')
    rst.append(f'[N-swD---]    INT.BYP.TG.AP p0, remain_seqlen_q.s32, ConstI48.s32')
    rst.append(f'[N-w-D---] !P0 FOP.MOV lse_reg[3], ConstF{max_float}')
    rst.append(f'[N--sD---] !P0 FOP.MOV delta_reg[3], ConstF{0}')

  rst.append('; WAIT TCE QK0 SYNC FENCE')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N---DSs-]    TCE.SQMMA.M{mma1_squad_m_block}N{mma1_squad_n_block}K{mma1_squad_k_block} rst_c_qk{reg_c_layout}.{compute_suffix}, tce_q_a_row_desc.x0y1.{input_suffix}.{suffix_tce_mma1_a}, tce_key_b_col_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_c_qk_reg}, _')

  # rst.append(f'[N---D---]    CTRL.MUTEX.RELEASE.SQUAD 1')
  # flip c_loop_phase_id
  rst.append(f'[Nw--D---]    BIT.LUT.XOR c_loop_phase_id, ConstI1, c_loop_phase_id')

  rst.append('; WAIT TCE QK1 SYNC FENCE')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  rst.append(f'[Nsw-D---]    ASYNC.WAIT 5, c_bar5_phase_id')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR c_bar5_phase_id, ConstI1, c_bar5_phase_id')

  ### MMA1 dP = NT(dO * V)
  rst.append(f'; MMA1 dP = NT(dO * V)')
  rst.append(f'[N---DS-s]    TCE.SQMMA.M{mma1_squad_m_block}N{mma1_squad_n_block}K{mma1_squad_k_block} rst_c_dp{reg_c_layout}.{compute_suffix}, tce_do_a_row_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_v_b_col_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {first_tce_c_reg}, _')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  rst.append(f'[N-wsD---]    ASYNC.ARRIVE phase_id, 2')

  if mask_size > 0:
    pass
    add_mask(rst)
  
  rst.append(f'[N-wsD---]    FOP.MUL.BST4 lse_i_reg[0:3], lse_reg[0:3], nr_log2e')

  if mask_size > 0:
    rst.append(f'[N---D---]    FOP.CMP.TE_TZ p0, lse_reg[0], ConstX{neginf_float}')
    rst.append(f'[N---D---]    FOP.MOVC lse_i_reg[0], lse_i_reg[0], ConstF0, p0')

    rst.append(f'[N---D---]    FOP.CMP.TE_TZ p0, lse_reg[1], ConstX{neginf_float}')
    rst.append(f'[N---D---]    FOP.MOVC lse_i_reg[1], lse_i_reg[1], ConstF0, p0')

    rst.append(f'[N---D---]    FOP.CMP.TE_TZ p0, lse_reg[2], ConstX{neginf_float}')
    rst.append(f'[N---D---]    FOP.MOVC lse_i_reg[2], lse_i_reg[2], ConstF0, p0')

    rst.append(f'[N---D---]    FOP.CMP.TE_TZ p0, lse_reg[3], ConstX{neginf_float}')
    rst.append(f'[N---D---]    FOP.MOVC lse_i_reg[3], lse_i_reg[3], ConstF0, p0')

  rst.append(f'[N--wD---]    FOP.FMA.BST4 rst_c_qk[0:3], rln2_scale, rst_c_qk[0:3], lse_i_reg[0].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[4:7], rln2_scale, rst_c_qk[4:7], lse_i_reg[0].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[8:11], rln2_scale, rst_c_qk[8:11], lse_i_reg[1].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[12:15], rln2_scale, rst_c_qk[12:15], lse_i_reg[1].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[16:19], rln2_scale, rst_c_qk[16:19], lse_i_reg[2].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[20:23], rln2_scale, rst_c_qk[20:23], lse_i_reg[2].neg')
  rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_qk[24:27], rln2_scale, rst_c_qk[24:27], lse_i_reg[3].neg')
  rst.append(f'[N--sD---]    FOP.FMA.BST4 rst_c_qk[28:31], rln2_scale, rst_c_qk[28:31], lse_i_reg[3].neg')

  if False:
    rst.append(f'[NswwD---]    INT.BYP.TE p0, last_bidx.s32, blkn_id.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F PRE_BN_MASK_END')
    mov_rst_c_bn_mask_before_exp(rst)
    rst.append(f'PRE_BN_MASK_END:')

  # An unaligned lower-right diagonal can intersect three 64-row blocks.
  if with_causal:
    rst.append(f'[Nsw-D---]    INT.BYP.TL p0, need_causal.s32, ConstI3.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB0_no_mov_c_softmax_causal_mask')
    if causal_use_mov:
      mov_rst_c_causal_mask_neginf(rst)
    else:
      rst.append(f'[N--wD---]    FOP.MOV regs_kv_id[0], ConstF{0}')
      rst.append(f'[N---D---]    FOP.MOV regs_kv_id[1], ConstF{1}')
      rst.append(f'[N---D---]    FOP.MOV causal_border[0], causal_remain')
      rst.append(f'[N---D---]    FOP.ADD causal_border[1], causal_border[0], ConstF16')
      rst.append(f'[N---D---]    FOP.ADD.BST2 causal_border[2:3], causal_border[0:1], ConstF32')
      rst.append(f'[N---D---]    FOP.ADD.BST2 regs_kv_id[2:3], regs_kv_id[0:1], ConstF{2}')
      mov_rst_c_causal_mask(rst)
    rst.append(f'[Nsw-D---]    INT.ADD need_causal.s32, need_causal.s32, ConstI{1}.s32')
    rst.append(f'BB0_no_mov_c_softmax_causal_mask:')

  if enable_softmax:
    if False:
      c_softmax_init(rst)
      softmax_exp2(rst)
      c_softmax_cvt(rst)
    softmax_bwd_block0(rst)

  rst.append(f'[N---DS-s]    TCE.SQMMA.M{mma1_squad_m_block}N{mma1_squad_n_block}K{mma1_squad_k_block} {tce_c_dp_reg}, tce_do_a_row_desc.x0y1.{input_suffix}.{suffix_tce_mma1_a}, tce_v_b_col_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_c_dp_reg}, _')
  if enable_softmax:
    pass
    softmax_bwd_block1(rst)

  rst.append('; WAIT TCE DP1 DFENCE')
  ### MMA3 dV = TN(P * dO)
  rst.append(f'; MMA3 dV = TN(P * dO)')
  rst.append(f'[N-s-D---]    ASYNC.WAIT 7, c_bar7_phase_id')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  # rst.append(f'[N---D---]    CTRL.MUTEX.LOCK.SQUAD 1')
  rst.append(f'[N-w-DSs-]    TCE.SQMMA.M{mma3_squad_m_block}N{mma3_squad_n_block}K32 {tce_c_dv_reg}, tce_p_a_col_desc.x0y0.{input_suffix}.{suffix_tce_mma3_a}, tce_do_b_row_desc.x0y0.{input_suffix}.{suffix_tce_mma3_b}, {tce_c_dv_reg}, sl_tce_acc_ctrl')
  # rst.append(f'[N---D---]    CTRL.MUTEX.RELEASE.SQUAD 1')
  rst.append(f'[N-s-Dw-w]    BIT.LUT.XOR c_bar7_phase_id, ConstI1, c_bar7_phase_id')
  # rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N--wD---]    ASYNC.ARRIVE phase_id, 4')
  if enable_lsu_load_lse:
    rst.append(f'[Nw-sD---]    INT.ADD ldg_lse_delta_offsets0.s32, ldg_lse_delta_offsets0.s32, ConstI{nr_m_block * compute_dtype_size}.s32')
  rst.append(f'[N---D---]    FOP.MUL.BST4 delta_reg[0:3], scale, delta_reg[0:3]')
  softmax_bwd_block2(rst)
  if True:
    rst.append(f'[Nw--D-s-]    LMA.WR.BST2 rst_temp_qk[8], LM[sts_ds_p_a_col_offset*1 + {lm_qk_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16 * nr_k_block * input_dtype_size}')
  if True:
    rst.append(f'[NswwD---]    INT.BYP.TE p0, last_bidx.s32, blkn_id.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BN_MASK_END')
    mov_rst_c_bn_mask_after_exp(rst)
    rst.append(f'BN_MASK_END:')

  if True:
    pass
    ## ds = p * scale * (dp - delta)
    ds_init_block0(rst)

  rst.append(f'[N---D-w-]    CTRL.NOP')

  if mask_size > 0:
    rst.append(f'[Nw--D--s]    LSU.LD.2D atten_mask[0:{mask_size * 2 - 1}], ldg_mask_ptr[0:1],  _, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D atten_mask[{mask_size * 2}:{mask_size * 4 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset0, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D atten_mask[{mask_size * 4}:{mask_size * 6 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset1, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N--sD--s]    LSU.LD.2D atten_mask[{mask_size * 6}:{mask_size * 8 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset2, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')

  rst.append(f'[N---D-sS]    TCE.SQMMA.M{mma3_squad_m_block}N{mma3_squad_n_block}K32 {tce_c_dv_reg}, tce_p_a_col_desc.x0y1.{input_suffix}.{suffix_tce_mma3_a}, tce_do_b_row_desc.x0y1.{input_suffix}.{suffix_tce_mma3_b}, {tce_c_dv_reg}, _')
  if True:
    pass
    rst.append(f'[Nw--D--s]    LMA.WR.BST2 rst_c_dp[0], LM[sts_ds_p_a_col_offset*1 + {lm_ds_a_col_base}].B128, {16 * nr_k_block * input_dtype_size}')

  ### MMA3 dK = TN(dS * Q)
  # use TCE loop0: buffer2
  # use TCE loop1: buffer3
  rst.append('; WAIT LMA')
  rst.append(f'[N---D--w]    CTRL.NOP')
  if enable_lsu_load_lse:
    rst.append(f'[N--wD--s]    LSU.LD.2D lse_reg[0:3], input_lse_ptr[0:1], ldg_lse_delta_offsets0, 4, 4, {1 * 16 * compute_dtype_size}, _, input_lse_ptr[0]')
    rst.append(f'[Nw--D--s]    LSU.LD.2D delta_reg[0:3], input_delta_ptr[0:1], ldg_lse_delta_offsets0, 4, 4, {1 * 16 * compute_dtype_size}, _, input_delta_ptr[0]')


  rst.append(f'; MMA3 dK = TN(dS * Q)')
  rst.append(f'[N---DS-s]    TCE.SQMMA.M{mma3_squad_m_block}N{mma3_squad_n_block}K32 {tce_c_dk_reg}, tce_ds_a_col_desc.x0y0.{input_suffix}.{suffix_tce_mma3_a}, tce_q_b_row_desc.x0y0.{input_suffix}.{suffix_tce_mma3_b}, {tce_c_dk_reg}, sl_tce_acc_ctrl')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  if enable_output_dkdv:
    rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T BB0_NO_STORE_DV')
    # Inline the final dV store to avoid a device subroutine relocation.
    output_dv_align_mainloop(rst)
    rst.append(f'BB0_NO_STORE_DV:')

  if True:
    pass
    rst.append(f'[Nw--Ds--]    LMA.WR.BST2 rst_c_dp[8], LM[sts_ds_p_a_col_offset*1 + {lm_ds_a_col_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16 * nr_k_block * input_dtype_size}')

  if enable_lma_st:
    ## LMA STORE DS_A_ROW 0 1
    for mid in range(0, 4):
      sts_ds_a_row_idx = (mid % 2)
      reg_idx = mid * mma1_reg_n_block
      wait_fence = 'ww' if mid == 0 else '--'
      rst.append(f'[N{wait_fence}-D-s-]    LMA.WR.BST1 rst_c_dp[{reg_idx}], LM[sts_ds_a_row_offset{sts_ds_a_row_idx}*1 + {lm_ds_a_row_base + mid * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')

  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N---DS-s]    TCE.SQMMA.M{mma3_squad_m_block}N{mma3_squad_n_block}K32 {tce_c_dk_reg}, tce_ds_a_col_desc.x0y1.{input_suffix}.{suffix_tce_mma3_a}, tce_q_b_row_desc.x0y1.{input_suffix}.{suffix_tce_mma3_b}, {tce_c_dk_reg}, _')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 6')

  if with_causal:
    rst.append(f'[N---D---]    FOP.ADD causal_remain, causal_remain, ConstF{nr_m_block}')
  rst.append(f'[N--sDw--]    FOP.MOV    sl_tce_acc_ctrl, ConstI1')
  
  if True:
    rst.append(f'[Nws-D---]    INT.ADD remain_seqlen_q.s32, ConstI{nr_m_block}.neg.s32, remain_seqlen_q.s32')

  rst.append(f'[Nsw-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T {loop_name}')



def producer_block(rst, block_name=None):
  rst.append(f'{block_name}:')
  if False:
    rst.append(f'[N-swDw--]    INT.BYP.TG p0, persistent_loop.s32, ConstI0.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T P_BLOCK_PERSISTENCE')

  rst.append(f'[Nsw-D---]    BIT.LUT.AND tid_in_producer, ConstI255, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR warp_idx_in_p, ConstI5, tid_in_producer')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR squad_idx_in_p, ConstI7, tid_in_producer')
  rst.append(f'[N---D---]    FOP.MOV p_loop_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s_p_bar246_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV p_bar2_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV p_bar4_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV p_bar6_phase_id, ConstI0')
  if is_deterministic:
    rst.append(f'[N---D---]    FOP.MOV p_bar8_phase_id, ConstI0')
  rst.append(f'[Ns--D---]    FOP.MOV p_loop_bar_id, ConstI1')
  if True:
    cal_ldg_kv_sts_kv(rst)

  rst.append(f'[Ns--D---]    FOP.MOV seq_stride_dq_temp,  seq_stride_dq')
  for nid in range(mma2_reg_n_block*2): # 8
    fence = 's' if nid == mma2_reg_n_block*2 - 1 else '-'
    rst.append(f'[N{fence}--D---]    FOP.MOV output_dq_offset{nid}, ConstI{nid * 8 * compute_dtype_size}')

  if enable_lsu_load_ky:
    rst.append(f'[Nww-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
    rst.append(f'[N-s-D---]    FOP.MOV.BST2 sglobal_v_ptr[0:1], input_v_ptr[0:1]')
    if is_varlen:
      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, total_seqlen_stride_k.s32, tile_n.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, total_seqlen_stride_k.s32, temp_kv_ptr.s64, cu_seqlens_k_reg[0].s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, head_stride_k.s32, temp_kv_ptr.s64, head_kv_id.s32')
    else:
      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_k.s32, batch_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_k.s32, temp_kv_ptr.s64, head_kv_id.s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_k.s32, temp_kv_ptr.s64, tile_n.s32')
    
    s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_kv_ptr.s64')

    rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset4], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset5], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset6], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset7], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    
    if is_varlen:
      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, total_seqlen_stride_v.s32, tile_n.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, total_seqlen_stride_v.s32, temp_kv_ptr.s64, cu_seqlens_k_reg[0].s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, head_stride_v.s32, temp_kv_ptr.s64, head_kv_id.s32')
    else:
      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_v.s32, batch_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_v.s32, temp_kv_ptr.s64, head_kv_id.s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_v.s32, temp_kv_ptr.s64, tile_n.s32')

    s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_v_ptr.s64, sglobal_v_ptr[0:1].s64, iglobal_kv_ptr.s64')
    rst.append(f'[Nww-D-s-]    LSU.LDLMS.2D LM[sts_v_offset0], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset1], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset2], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset3], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset4], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset5], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset6], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N--sD-s-]    LSU.LDLMS.2D LM[sts_v_offset7], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')

  rst.append(f'[Nw--D---]    INT.MUL output_dq_stride.s32, ConstI{nr_m_block * compute_dtype_size}.s32, seq_stride_dq_temp.s32')
  rst.append(f'[N---D---]    INT.MUL output_dq_row_stride1.s32, ConstI{1 * 16 * compute_dtype_size}.s32, seq_stride_dq_temp.s32')
  rst.append(f'[N---D---]    INT.MUL output_dq_row_stride2.s32, ConstI{2 * 16 * compute_dtype_size}.s32, seq_stride_dq_temp.s32')
  rst.append(f'[Ns--D---]    INT.MUL output_dq_row_stride3.s32, ConstI{3 * 16 * compute_dtype_size}.s32, seq_stride_dq_temp.s32')
  if is_persistence:
    rst.append('P_BLOCK_PERSISTENCE:')
    init_flag_offset(rst)

  if is_varlen:
    rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, actual_seqlen_q.s32, ConstI{nr_m_block-1}.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, seqlen_q.s32, ConstI{nr_m_block-1}.s32')

  rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_m_block}, remain_loop')
  rst.append(f'[Nws-D---]    INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, blkn_id.s32')


  if is_varlen:
    rst.append(f'[NwswD---]    INT.BYP.TL p0, tile_n.s32, actual_seqlen_k.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F P_BLOCK_END')
    rst.append(f'[Nsw-D---]    INT.ADD last_bidx.s32, actual_seqlen_k.s32, ConstI1.neg.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSR last_bidx, ConstI{lg2_nr_n_block}, last_bidx')
  else:
    rst.append(f'[Nsw-D---]    INT.ADD last_bidx.s32, seqlen_kv.s32, ConstI1.neg.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSR last_bidx, ConstI{lg2_nr_n_block}, last_bidx')

  if with_causal:
    if is_varlen:
      # FlashAttention causal masks align the lower-right corners.
      rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, actual_seqlen_q.s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, actual_seqlen_k.neg.s32')
      rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
      rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
      rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
    else:
      # q_start = floor(max(0, tile_n + SQ - SK) / 64).
      rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, seqlen_q.s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, seqlen_kv.neg.s32')
      rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
      rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
      rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
    rst.append(f'[Nsw-D---]    INT.BYP.TG p0, causal_sn.s32, remain_loop.s32')
    rst.append(f'[Nws-D---]    INT.BYP.PRB causal_sn.s32, remain_loop.s32, causal_sn.s32.BYP0, p0')
    rst.append(f'[Nsw-D---]    INT.ADD remain_loop.s32, remain_loop.s32, causal_sn.neg.s32')
    rst.append(f'[Nws-D---]    INT.MUL causal_bm.s32, ConstI{nr_m_block}.s32, causal_sn.s32')
    if is_deterministic:
      rst.append(f'[Nsw-D---]    INT.MADD flag_offset.s32, ConstI{size_of_int}.s32, flag_offset.s32, causal_sn.s32')
    rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F P_BLOCK_END')
  
  rst.append(f'[Nws-D---]    INT.ADD total_loop.s32, ConstI{0}.s32, remain_loop.s32')   
  rst.append(f'[Nww-D---]    FOP.MOV sts_q_a_row_idx, ConstI{lm_load_buffer0_base}')
  rst.append(f'[N---D---]    FOP.MOV sts_do_a_row_idx, ConstI{lm_load_buffer2_base}')
  rst.append(f'[N---D---]    FOP.MOV sts_key_b_row_idx0, ConstI{lm_key_row_base}')
  rst.append(f'[N---D---]    FOP.MOV sts_key_b_row_idx1, ConstI{lm_key_row_base+half_shmem_key_row_size}')

  if is_varlen:
    rst.append(f'[N---D---]    FOP.MOV tile_key_b_row_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_key_b_row_idxs[1], head_kv_id')
    rst.append(f'[Ns--D---]    FOP.MOV tile_key_b_row_idxs[2], cu_seqlens_k_reg[0]')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[1], head_id')
    rst.append(f'[N--sD---]    FOP.MOV tile_q_do_a_row_idxs[2], cu_seqlens_q_reg[0]')
    rst.append(f'[Nws-D---]    INT.ADD tile_key_b_row_idxs[2].s32, tile_key_b_row_idxs[2].s32, tile_n.s32')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[{q_do_a_row_k_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[{q_do_a_row_m_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[2], head_id')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_a_row_idxs[3], batch_id')
    rst.append(f'[N---D---]    FOP.MOV tile_key_b_row_idxs[{key_b_row_k_idx}], tile_n')
    rst.append(f'[N---D---]    FOP.MOV tile_key_b_row_idxs[{key_b_row_n_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_key_b_row_idxs[2], head_kv_id')
    rst.append(f'[Ns--D---]    FOP.MOV tile_key_b_row_idxs[3], batch_id')
  # rst.append(f'[N---D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
  # rst.append(f'[N-s-D---]    FOP.MOV.BST2 sglobal_v_ptr[0:1], input_v_ptr[0:1]')

  if True:
    if with_causal:
      # pass
      if is_varlen:
        rst.append(f'[Ns-wD---]    INT.ADD tile_q_do_a_row_idxs[2].s32, tile_q_do_a_row_idxs[2].s32, causal_bm.s32')
      else:
        rst.append(f'[Ns--D---]    INT.ADD tile_q_do_a_row_idxs[{q_do_a_row_m_idx}].s32, tile_q_do_a_row_idxs[{q_do_a_row_m_idx}].s32, causal_bm.s32')
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_p.s32, ConstI1.s32')
    rst.append(f'[N-w-D---] P0 INT.ADD sts_q_a_row_idx.s32, ConstI{nr_m_block * mma1_squad_k_block * io_dtype.bits//8}.s32, sts_q_a_row_idx.s32')
    rst.append(f'[N---D---] P0 INT.ADD sts_do_a_row_idx.s32, ConstI{nr_m_block * mma1_squad_k_block * io_dtype.bits//8}.s32, sts_do_a_row_idx.s32')
    rst.append(f'[N---D---] P0 INT.ADD sts_key_b_row_idx0.s32, ConstI{mma2_squad_n_block * mma2_squad_k_block * io_dtype.bits//8}.s32, sts_key_b_row_idx0.s32')
    rst.append(f'[N---D---] P0 INT.ADD sts_key_b_row_idx1.s32, ConstI{mma2_squad_n_block * mma2_squad_k_block * io_dtype.bits//8}.s32, sts_key_b_row_idx1.s32')
    if is_varlen:
      rst.append(f'[N--wD---] P0 INT.ADD tile_q_do_a_row_idxs[0].s32, ConstI{mma1_squad_k_block}.s32, tile_q_do_a_row_idxs[0].s32')
      rst.append(f'[N-s-D---] P0 INT.ADD tile_key_b_row_idxs[2].s32, ConstI{mma2_squad_k_block}.s32, tile_key_b_row_idxs[2].s32')
    else:
      rst.append(f'[N---D---] P0 INT.ADD tile_q_do_a_row_idxs[{q_do_a_row_k_idx}].s32, ConstI{mma1_squad_k_block}.s32, tile_q_do_a_row_idxs[{q_do_a_row_k_idx}].s32')
      rst.append(f'[N-s-D---] P0 INT.ADD tile_key_b_row_idxs[{key_b_row_k_idx}].s32, ConstI{mma2_squad_k_block}.s32, tile_key_b_row_idxs[{key_b_row_k_idx}].s32')
    rst.append(f'[Nww-D---]    FOP.MOV sts_q_idx, sts_q_a_row_idx')
    rst.append(f'[N-s-D---]    FOP.MOV sts_do_idx, sts_do_a_row_idx')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[0:3], ConstF0')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[4:7], ConstF0')
    # warp 0 and warp 1 LOAD Q_A_ROW、dO_A_ROW
    rst.append(f'[Nsw-D---]    INT.BYP.TLE p0, warp_idx_in_p.s32, ConstI1.s32')
    ### TME load Q_A_ROW(0) Bar_loop
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS p_loop_bar_id, tile_size_q_do_a_row')
    rst.append(f'[N-w-D---] P0 TME.LD.{tme_load_dim} sts_q_idx, q_desc_addr[0], tile_q_do_a_row_idxs[0], tile_q_do_a_row_dims[0], p_loop_bar_id, <{tme_preload}.{tme_load_sg_mma1_a}_{tme_load_ss}_{tme_load_sl}>')
    ### TME load dO_A_ROW(0) Bar_5
    rst.append(f'[N-s-D---] P0 ASYNC.ADD_TRANS 5, tile_size_q_do_a_row')
    rst.append(f'[N-s-D---] P0 TME.LD.{tme_load_dim} sts_do_idx, do_desc_addr[0], tile_q_do_a_row_idxs[0], tile_q_do_a_row_dims[0], 5, <{tme_preload}.{tme_load_sg_mma1_a}_{tme_load_ss}_{tme_load_sl}>')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[8:11], ConstF0')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[12:15], ConstF0')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[16:19], ConstF0')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[20:23], ConstF0')

  if False and enable_lsu_load_ky:
    rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_k.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_k.s32, temp_kv_ptr.s64, head_kv_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_k.s32, temp_kv_ptr.s64, tile_n.s32')
    s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_kv_ptr.s64')
    rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_v.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_v.s32, temp_kv_ptr.s64, head_kv_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_v.s32, temp_kv_ptr.s64, tile_n.s32')
    s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_v_ptr.s64, sglobal_v_ptr[0:1].s64, iglobal_kv_ptr.s64')

    rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset2], sglobal_key_ptr[0:1], ldg_key_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset3], sglobal_key_ptr[0:1], ldg_key_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset4], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset5], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, 16, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N---Ds--]    LSU.LDLMS.2D LM[sts_key_offset6], sglobal_key_ptr[0:1], ldg_key_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset7], sglobal_key_ptr[0:1], ldg_key_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')

  if False and enable_lsu_load_ky:
    rst.append(f'[Nw--D-s-]    LSU.LDLMS.2D LM[sts_v_offset0], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset1], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset2], sglobal_v_ptr[0:1], ldg_v_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset3], sglobal_v_ptr[0:1], ldg_v_offset1, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset4], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset5], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, 16, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N---D-s-]    LSU.LDLMS.2D LM[sts_v_offset6], sglobal_v_ptr[0:1], ldg_v_offset2, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')
    rst.append(f'[N--sD-s-]    LSU.LDLMS.2D LM[sts_v_offset7], sglobal_v_ptr[0:1], ldg_v_offset3, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_v_ptr[0] <.128B>')

  if enable_output_dq:
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_dq[24:27], ConstF0')
    rst.append(f'[N--sD---]    FOP.MOV.BST4 rst_c_dq[28:31], ConstF0')
    fc = AutoNFence('sw')
    pass
    rst.append(f'[N{fc()}-D---]    INT.MADD dq_output_n.s32, ConstI{mma2_squad_n_block}.s32, reg_n_idx_base.s32, squad_idx_in_p.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD output_dq_offset_base.s32, seq_stride_dq_temp.s32, dq_output_n.s32, reg_m_idx_base.s32')

    if with_causal:
      rst.append(f'[N{fc()}-D---]    INT.MADD output_dq_offset_base.s32, seq_stride_dq_temp.s32, output_dq_offset_base.s32, causal_bm.s32')

    rst.append(f'[Nsw-D---]    FOP.MOV.BST2 temp_dq_ptr[0:1], dq_ptr[0:1]')
    rst.append(f'[Nw--D---]    INT.MADD output_dq_i0_ptr.s64, head_stride_dq.s32, output_dq_offset_base.s32, head_id.s32')
    rst.append(f'[Ns--D---]    INT.MUL output_dq_i1_ptr.s64, batch_stride_dq.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.ADD output_dq_i1_ptr.s64, output_dq_i0_ptr.s64, output_dq_i1_ptr.s64')
    s64_mul(rst, 'output_dq_i0_ptr', 'output_dq_i1_ptr', f'ConstI{compute_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)

    rst.append(f'[N{fc()}-D---]    INT.ADD output_dq_0_ptr.s64, temp_dq_ptr.s64, output_dq_i0_ptr.s64')
    rst.append(f'[N{fc()}-D---]    INT.ADD output_dq_1_ptr.s64, output_dq_0_ptr.s64, output_dq_row_stride1.s32')
    rst.append(f'[N---D---]    INT.ADD output_dq_2_ptr.s64, output_dq_0_ptr.s64, output_dq_row_stride2.s32')
    rst.append(f'[N--sD---]    INT.ADD output_dq_3_ptr.s64, output_dq_0_ptr.s64, output_dq_row_stride3.s32')

  ### for dq TME load Cache Key_B_ROW
  ## warp_idx 0 -> [0, nr_k_block]
  ## warp_idx 1 -> [nr_k_block, nr_hdim_block]
  rst.append(f'[N--wD---]    FOP.MOV sts_tile_idx0, sts_key_b_row_idx0')
  rst.append(f'[N-s-D---]    FOP.MOV sts_tile_idx1, sts_key_b_row_idx1')
  rst.append(f'[NswwD---]    INT.BYP.TLE p0, warp_idx_in_p.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 6, tile_size_key_b_row')
  rst.append(f'[Nws-D---] P0 TME.LD.{tme_load_dim} sts_tile_idx0, key_desc_addr[0], tile_key_b_row_idxs[0], tile_key_b_row_dims[0], 6, <{tme_preload}.{tme_load_sg_mma2_b}_{tme_load_ss}_{tme_load_sl}>')
  # load next NBLOCK
  rst.append(f'[Nsw-D---] P0 FOP.MOV tile_key_b_row_idxs[{key_b_row_n_idx}], ConstI{mma2_squad_n_block}')
  rst.append(f'[Nw-sD---] P0 TME.LD.{tme_load_dim} sts_tile_idx1, key_desc_addr[0], tile_key_b_row_idxs[0], tile_key_b_row_dims[0], 6, <{tme_preload}.{tme_load_sg_mma2_b}_{tme_load_ss}_{tme_load_sl}>')


  ### MMA2
  rst.append(f'[Nw--D---]    FOP.MOV tce_ds_a_row_desc, ConstI{TCE.tce_lms_desc(lm_ds_a_row_base, mma2_squad_k_block*io_dtype.bits//8, tce_load_sg_mma2_a)}')
  rst.append(f'[Ns--D---]    FOP.MOV tce_key_b_row_desc, ConstI{TCE.tce_lms_desc(lm_key_row_base, mma2_squad_n_block*io_dtype.bits//8, tce_load_sg_mma2_b)}')

  ### MMA2 切分 N
  rst.append(f'[Nw--D---]    INT.MADD tce_key_b_row_desc.s32, ConstI{nr_n_block * mma2_squad_k_block * io_dtype.bits // 8}.s32, tce_key_b_row_desc.s32, squad_idx.s32')

  # LOAD Q_DO_B_ROW
  if is_varlen:
    rst.append(f'[N--wD---]    FOP.MOV tile_q_do_b_row_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_b_row_idxs[1], head_id')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_b_row_idxs[2], cu_seqlens_q_reg[0]')
  else:
    rst.append(f'[N--wD---]    FOP.MOV tile_q_do_b_row_idxs[{q_do_b_row_k_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_b_row_idxs[{q_do_b_row_n_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_b_row_idxs[2], head_id')
    rst.append(f'[N---D---]    FOP.MOV tile_q_do_b_row_idxs[3], batch_id')
  rst.append(f'[N---D---]    FOP.MOV sts_q_b_row_idx, ConstI{lm_load_buffer1_base}')
  rst.append(f'[Ns--D---]    FOP.MOV sts_do_b_row_idx, ConstI{lm_load_buffer3_base}')
  if with_causal:
    # pass
    if is_varlen:
      rst.append(f'[Nws-D---]    INT.ADD tile_q_do_b_row_idxs[2].s32, tile_q_do_b_row_idxs[2].s32, causal_bm.s32')
    else:
      rst.append(f'[Nws-D---]    INT.ADD tile_q_do_b_row_idxs[{q_do_b_row_k_idx}].s32, tile_q_do_b_row_idxs[{q_do_b_row_k_idx}].s32, causal_bm.s32')

  if True:
    p_loop_fc=AutoNFence('sw')
    if is_persistence:
      if with_causal:
        rst.append(f'[N{p_loop_fc()}-D---]    FOP.MOV load_tile_idx, tile_idx')
        rst.append(f'[N{p_loop_fc()}-D---]    FOP.MOV load_persistent_loop, persistent_loop')
        # Keep the candidate iteration explicit; lower-right causal has no
        # empty in-range KV tasks for positive SQ and SK.
        rst.append(f'[N{p_loop_fc()}-D---]		FOP.MOV double_block_num_, double_block_num')
        for inst in uint32_divmod('temp1', 'temp0', 'load_tile_idx', 'double_block_num_', p_loop_fc, 'temp_div0', 'temp_div1', 'internal_u64', True, arch=MuArch.PH1, asm_mode=AsmMode.musaasm):
            rst.append(inst)
        rst.append(f'[N{p_loop_fc()}-D---]		INT.ADD temp0.s32, double_block_num_sub1.s32, temp0.neg.s32')
        rst.append(f'[N{p_loop_fc()}-D---]		INT.ADD load_persistent_loop.s32, load_persistent_loop.s32, ConstI1.s32')
        rst.append(f'[N{p_loop_fc()}-D---]		BIT.ROT.LSR temp1, ConstI1, load_persistent_loop')
        rst.append(f'[N{p_loop_fc()}-D---]		INT.MUL temp1.s32, double_block_num.s32, temp1.s32')
        rst.append(f'[N{p_loop_fc()}-D---]		INT.ADD load_tile_idx.s32, temp0.s32, temp1.s32')
      else:
        rst.append(f'[Ns--D---]    INT.ADD load_tile_idx.s32, tile_idx.s32, block_num.s32')

      rst.append(f'[NwswD---]    INT.BYP.TL p0, load_tile_idx.s32, tile_num.s32')
      rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB_NO_LOAD_NEXT_KV_OFFSET')
      rst.append(f'[Nww-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
      rst.append(f'[N-s-D---]    FOP.MOV.BST2 sglobal_v_ptr[0:1], input_v_ptr[0:1]')

      # seqkv_mul_heads_mul  != 1
      for inst in fast_divmod('load_batch_id', 'I0', 'load_tile_idx', 'seqkv_mul_heads_div', 'seqkv_mul_heads_mul', 'seqkv_mul_heads_sft', p_loop_fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm, divisor_no_one=False):
        rst.append(inst)
      # seqkv_mul  != 1
      for inst in fast_divmod('load_head_id', 'load_blk_id', 'I0', 'seqkv_div', 'seqkv_mul', 'seqkv_sft', p_loop_fc, arch=MuArch.PH1,  asm_mode=AsmMode.musaasm, divisor_no_one=False):
        rst.append(inst)
      
      rst.append(f'[Nsw-D---]    INT.MUL load_tile_n.s32, ConstI{nr_n_block}.s32, load_blk_id.s32')
      # Lower-right causal has work for every in-range KV tile when SQ > 0.
      # Do not apply the former upper-left test load_tile_n >= seqlen_q.
      rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
      rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, load_head_id.u32')
      rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR load_head_kv_id, head_group_sft, temp_div[1]')
      rst.append(f'[Nsw-D---]    INT.BYP.PRB load_head_kv_id.s32, load_head_id.s32, load_head_kv_id.s32.BYP0, p0')
      rst.append(f'[Nws-D---]    INT.MADD load_head_group_id.s32, head_group_ori.neg.s32, load_head_id.s32, load_head_kv_id.s32')

      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_k.s32, load_batch_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_k.s32, temp_kv_ptr.s64, load_head_kv_id.s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_k.s32, temp_kv_ptr.s64, load_tile_n.s32')
      s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
      rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_kv_ptr.s64')

      rst.append(f'[Nws-D---]    INT.MUL temp_kv_ptr.s64, batch_stride_v.s32, load_batch_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD temp_kv_ptr.s64, head_stride_v.s32, temp_kv_ptr.s64, load_head_kv_id.s32')
      rst.append(f'[Nws-D---]    INT.MADD temp_kv_ptr.s64, seq_stride_v.s32, temp_kv_ptr.s64, load_tile_n.s32')
      s64_mul(rst, 'iglobal_kv_ptr', 'temp_kv_ptr', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
      rst.append(f'[Nsw-D---]    INT.ADD sglobal_v_ptr.s64, sglobal_v_ptr[0:1].s64, iglobal_kv_ptr.s64')
      rst.append(f'BB_NO_LOAD_NEXT_KV_OFFSET:')


  rst.append(f'[N---Dw-w]    CTRL.NOP')
  rst.append(f'[Nws-D-w-]    ASYNC.ARRIVE phase_id, p_loop_bar_id')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 5')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR p_loop_bar_id, ConstI2, p_loop_bar_id')
  rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F P_BLOCK_END')

  producer_main_loop(rst, "P_MAIN_LOOP")
  
  rst.append('P_STORE_DQ:')
  rst.append(f'[N---Dwww]    CTRL.NOP')

  if enable_output_dq:
    pass
    if not is_deterministic:
      rst.append(f'[NwwwD---]    LSU.ATOM_32.ADD_F _, rst_c_dq[0], output_dq_0_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[1], output_dq_0_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[2], output_dq_0_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[3], output_dq_0_ptr, output_dq_offset3 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[4], output_dq_0_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[5], output_dq_0_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[6], output_dq_0_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[7], output_dq_0_ptr, output_dq_offset7 <.L2>')

      rst.append(f'[N-wwD---]    LSU.ATOM_32.ADD_F _, rst_c_dq[8], output_dq_1_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[9], output_dq_1_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[10], output_dq_1_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[11], output_dq_1_ptr, output_dq_offset3 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[12], output_dq_1_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[13], output_dq_1_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[14], output_dq_1_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[15], output_dq_1_ptr, output_dq_offset7 <.L2>')


      rst.append(f'[N-w-D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[16], output_dq_2_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[17], output_dq_2_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[18], output_dq_2_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[19], output_dq_2_ptr, output_dq_offset3 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[20], output_dq_2_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[21], output_dq_2_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[22], output_dq_2_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[23], output_dq_2_ptr, output_dq_offset7 <.L2>')

      rst.append(f'[N-w-D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[24], output_dq_3_ptr, output_dq_offset0 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[25], output_dq_3_ptr, output_dq_offset1 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[26], output_dq_3_ptr, output_dq_offset2 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[27], output_dq_3_ptr, output_dq_offset3 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[28], output_dq_3_ptr, output_dq_offset4 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[29], output_dq_3_ptr, output_dq_offset5 <.L2>')
      rst.append(f'[N---D---]    LSU.ATOM_32.ADD_F _, rst_c_dq[30], output_dq_3_ptr, output_dq_offset6 <.L2>')
      rst.append(f'[N---D-o-]    LSU.ATOM_32.ADD_F _, rst_c_dq[31], output_dq_3_ptr, output_dq_offset7 <.L2>')
  rst.append('P_BLOCK_END:')

  if is_persistence:
    rst.append(f'[Nww-D---]    FOP.MOV tile_idx, load_tile_idx')
    rst.append(f'[N---D---]    FOP.MOV batch_id, load_batch_id')
    rst.append(f'[N---D---]    FOP.MOV head_id, load_head_id')
    rst.append(f'[N---D---]    FOP.MOV head_kv_id, load_head_kv_id')
    rst.append(f'[N---D---]    FOP.MOV head_group_id, load_head_group_id')
    rst.append(f'[N---D---]    FOP.MOV blkn_id, load_blk_id')
    rst.append(f'[Ns--D---]    FOP.MOV persistent_loop, load_persistent_loop')
    rst.append(f'[Nws-D---]		INT.BYP.TL p0, tile_idx.s32, tile_num.s32')
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T P_BLOCK_PERSISTENCE')
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')
  else:
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')
def consumer_block(rst, block_name=None):
  rst.append(f'{block_name}:')
  if is_persistence:
    pass
    # rst.append(f'[N-swD---]    INT.BYP.TG p0, persistent_loop.s32, ConstI0.s32')
    # rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T C_BLOCK_PERSISTENCE')

  # consumer 256T warp_idx
  rst.append(f'[Nsw-D---]    BIT.LUT.AND tid_in_consumer, ConstI255, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR warp_idx, ConstI5, tid_in_consumer')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR squad_idx, ConstI7, tid_in_consumer')

  rst.append(f'[N---D---]    FOP.MOV c_loop_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV c_bar5_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV c_bar7_phase_id, ConstI0')
  rst.append(f'[Ns--D---]    FOP.MOV c_loop_bar_id, ConstI3')

  ## COMPUTE STS_dS_A_ROW_OFFSET SG16
  # ori_sts(temp_tme2) = (reg_m_idx_base) * nr_k_block + (reg_n_idx_base) * 8 + (squad_idx) * squad_block_m * nr_k_block
  rst.append(f'[Nws-D---]    INT.MUL temp_tme2.s32, ConstI{nr_k_block * input_dtype_size}.s32, reg_m_idx_base.s32')
  rst.append(f'[Nsw-D---]    INT.MADD temp_tme2.s32, ConstI{8 * input_dtype_size}.s32, temp_tme2.s32, reg_n_idx_base.s32')
  rst.append(f'[Nws-D---]    INT.MADD temp_tme2.s32, ConstI{mma1_squad_m_block * nr_k_block * input_dtype_size}.s32, temp_tme2.s32, squad_idx.s32')
  ## STS
  # sg16 xor_code ((warp_id % 4 * 2 + tid_in_warp // 16) * 16) ^ ((mid % 2) * 128)
  rst.append(f'[Ns--D---]    BIT.AND.LSL temp_tme0, ConstI1, ConstI3, warp_idx')
  rst.append(f'[N-s-D---]    BIT.ROT.LSR temp_tme1, ConstI4, tid_in_warp')
  rst.append(f'[Nsw-D---]    INT.ADD temp_tme0.s32, temp_tme1.s32, temp_tme0.s32')
  rst.append(f'[Nws-D---]    BIT.ROT.LSL xor_temp, ConstI4, temp_tme0')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_ds_a_row_offset0, xor_temp, temp_tme2')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR sts_ds_a_row_offset1, ConstI{128}, sts_ds_a_row_offset0')
  # sg32 xor_code ((warp_id % 4 * 2 + tid_in_warp // 16) * 32)
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL xor_temp, ConstI5, temp_tme0')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR sts_ds_p_a_col_offset, xor_temp, temp_tme2')
  ### MMA1
  rst.append(f'[N---D---]    FOP.MOV tce_q_a_row_desc, ConstI{TCE.tce_lms_desc(lm_load_buffer0_base, mma1_squad_k_block*io_dtype.bits//8, tce_load_sg_mma1_a)}')
  rst.append(f'[Ns--D---]    FOP.MOV tce_key_b_col_desc, ConstI{TCE.tce_lms_desc(lm_key_col_base, mma1_squad_k_block*io_dtype.bits//8, tce_load_sg_mma1_b)}')
  rst.append(f'[N---D---]    FOP.MOV tce_do_a_row_desc, ConstI{TCE.tce_lms_desc(lm_load_buffer2_base, mma1_squad_k_block*io_dtype.bits//8, tce_load_sg_mma1_a)}')
  rst.append(f'[N-s-D---]    FOP.MOV tce_v_b_col_desc, ConstI{TCE.tce_lms_desc(lm_v_col_base, mma1_squad_k_block*io_dtype.bits//8, tce_load_sg_mma1_b)}')
  ### MMA3
  # dk
  rst.append(f'[N---D---]    FOP.MOV tce_ds_a_col_desc, ConstI{TCE.tce_lms_desc(lm_ds_a_col_base, mma3_squad_m_block*io_dtype.bits//8, tce_load_sg_mma3_a)}')
  rst.append(f'[N---D---]    FOP.MOV tce_q_b_row_desc, ConstI{TCE.tce_lms_desc(lm_load_buffer1_base, mma3_squad_n_block*io_dtype.bits//8, tce_load_sg_mma3_b)}')
  # dv
  rst.append(f'[N--sD---]    FOP.MOV tce_p_a_col_desc, ConstI{TCE.tce_lms_desc(lm_qk_base, mma3_squad_m_block*io_dtype.bits//8, tce_load_sg_mma3_a)}')
  rst.append(f'[N-s-D---]    FOP.MOV tce_do_b_row_desc, ConstI{TCE.tce_lms_desc(lm_load_buffer3_base, mma3_squad_n_block*io_dtype.bits//8, tce_load_sg_mma3_b)}')

  ### MMA1 切分 N
  rst.append(f'[Nw--D---]    INT.MADD tce_key_b_col_desc.s32, ConstI{nr_n_block * mma1_squad_k_block * io_dtype.bits // 8}.s32, tce_key_b_col_desc.s32, squad_idx.s32')
  rst.append(f'[N-w-D---]    INT.MADD tce_v_b_col_desc.s32, ConstI{nr_n_block * mma1_squad_k_block * io_dtype.bits // 8}.s32, tce_v_b_col_desc.s32, squad_idx.s32')

  ### MMA3 切分 M
  rst.append(f'[N-swD---]    INT.MADD tce_ds_a_col_desc.s32, ConstI{mma3_squad_m_block * mma3_squad_k_block * io_dtype.bits // 8}.s32, tce_ds_a_col_desc.s32, squad_idx.s32')
  rst.append(f'[Ns--D---]    INT.MADD tce_p_a_col_desc.s32, ConstI{mma3_squad_m_block * mma3_squad_k_block * io_dtype.bits // 8}.s32, tce_p_a_col_desc.s32, squad_idx.s32')


  if is_persistence:
    rst.append('C_BLOCK_PERSISTENCE:')
    get_block_idx(rst)

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, head_id.u32')
  rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR head_kv_id, head_group_sft, temp_div[1]')
  rst.append(f'[Nsw-D---]    INT.BYP.PRB head_kv_id.s32, head_id.s32, head_kv_id.s32.BYP0, p0')
  rst.append(f'[Nws-D---]    INT.MADD head_group_id.s32, head_group_ori.neg.s32, head_id.s32, head_kv_id.s32')

  if is_varlen:
    rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, actual_seqlen_q.s32, ConstI{nr_m_block-1}.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, seqlen_q.s32, ConstI{nr_m_block-1}.s32')
  
  if is_varlen:
    rst.append(f'[Nws-D---]    INT.ADD  remain_seqlen_q.s32, actual_seqlen_q.s32, reg_m_idx_base.neg.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD  remain_seqlen_q.s32, seqlen_q.s32, reg_m_idx_base.neg.s32')

  rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_m_block}, remain_loop')
  rst.append(f'[Nws-D---]    INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, blkn_id.s32')
  # Persistent tasks must refresh the KV origin before deriving the tail mask.
  init_bn_mask(rst)

  if is_varlen:
    rst.append(f'[NwswD---]    INT.BYP.TL p0, tile_n.s32, actual_seqlen_k.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F C_BLOCK_END')
    rst.append(f'[Nsw-D---]    INT.ADD last_bidx.s32, actual_seqlen_k.s32, ConstI1.neg.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSR last_bidx, ConstI{lg2_nr_n_block}, last_bidx')
  else:
    rst.append(f'[Nsw-D---]    INT.ADD last_bidx.s32, seqlen_kv.s32, ConstI1.neg.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSR last_bidx, ConstI{lg2_nr_n_block}, last_bidx')
  
  if with_causal:
    if is_varlen:
      # FlashAttention causal masks align the lower-right corners.
      rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, actual_seqlen_q.s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, actual_seqlen_k.neg.s32')
      rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
      rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
      rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
    else:
      rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, seqlen_q.s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, seqlen_kv.neg.s32')
      rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
      rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
      rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
    rst.append(f'[Nsw-D---]    INT.BYP.TG p0, causal_sn.s32, remain_loop.s32')
    rst.append(f'[Nws-D---]    INT.BYP.PRB causal_sn.s32, remain_loop.s32, causal_sn.s32.BYP0, p0')
    rst.append(f'[Nsw-D---]    INT.ADD remain_loop.s32, remain_loop.s32, causal_sn.neg.s32')
    rst.append(f'[Nws-D---]    INT.MUL causal_bm.s32, ConstI{nr_m_block}.s32, causal_sn.s32')
    rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F C_BLOCK_END')
  
  rst.append(f'[Nws-D---]    INT.ADD total_loop.s32, ConstI{0}.s32, remain_loop.s32')

  if mask_size > 0:
    rst.append(f'[Ns--D---]    FOP.MOV.BST2 ldg_mask_ptr[0:1], input_mask_ptr[0:1]')
    # temp_mask_ptr = m_idx * seq_stride_mask + n_idx * 8
    rst.append(f'[Nws-D---]    INT.MUL temp_mask_ptr.s64, seq_stride_mask.s32, reg_m_idx_base.s32')
    rst.append(f'[Nsw-D---]    INT.MADD temp_mask_ptr.s64, ConstI{8}.s32, temp_mask_ptr.s64, reg_n_idx_base.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_mask_ptr.s64, ConstI{mma1_squad_n_block}.s32, temp_mask_ptr.s64, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD temp_mask_ptr.s64, temp_mask_ptr.s64, tile_n.s32')

    s64_mul(rst, 'iglobal_mask_ptr', 'head_stride_mask', 'head_id', ['[Nws-D---]','[Nsw-D---]','[Nws-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD temp_mask_ptr.s64, iglobal_mask_ptr.s64, temp_mask_ptr.s64')
    s64_mul(rst, 'iglobal_mask_ptr', 'batch_stride_mask', 'batch_id', ['[Nws-D---]','[Nsw-D---]','[Nws-D---]'], src1_64bit=False)
    rst.append(f'[Nws-D---]    INT.ADD temp_mask_ptr.s64, iglobal_mask_ptr.s64, temp_mask_ptr.s64')
    s64_mul(rst, 'iglobal_mask_ptr', 'temp_mask_ptr', f'ConstI{mask_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)

    u64_add(rst, 'ldg_mask_ptr', 'iglobal_mask_ptr', 'ldg_mask_ptr', ['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], True, asm_mode=AsmMode.musaasm)
    rst.append(f'[Nws-D---]    INT.ADD ldg_mask_temp0.s32, ConstI0.s32, seq_stride_mask.s32')
    rst.append(f'[N-w-D---]    INT.MUL ldg_mask_offset0.s32, ConstI{16*mask_size}.s32, ldg_mask_temp0.s32')
    rst.append(f'[N---D---]    INT.MUL ldg_mask_offset1.s32, ConstI{2*16*mask_size}.s32, ldg_mask_temp0.s32')
    rst.append(f'[Ns--D---]    INT.MUL ldg_mask_offset2.s32, ConstI{3*16*mask_size}.s32, ldg_mask_temp0.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_mask_stride.s32, ConstI{nr_m_block*mask_size}.s32, ldg_mask_temp0.s32')
    # half 0-15
    # bool 0-7
    rst.append(f'[Nw--D--s]    LSU.LD.2D atten_mask[0:{mask_size * 2 - 1}], ldg_mask_ptr[0:1],  _, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D atten_mask[{mask_size * 2}:{mask_size * 4 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset0, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N---D--s]    LSU.LD.2D atten_mask[{mask_size * 4}:{mask_size * 6 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset1, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')
    rst.append(f'[N--sD--s]    LSU.LD.2D atten_mask[{mask_size * 6}:{mask_size * 8 - 1}], ldg_mask_ptr[0:1],  ldg_mask_offset2, {mask_size * 8}, 1, _, _, input_mask_ptr[0]')


  if with_causal:
    rst.append(f'[N---D---]    FOP.MOV need_causal, ConstI0')

  rst.append(f'[Ns--D---]    FOP.MOV sl_tce_acc_ctrl, ConstI0')

  fc = AutoNFence('sw')
  if is_varlen:
    # MATE uses compact [heads, total_q] LSE and delta.
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_lse_delta_offsets0.s32, reg_m_idx_base.s32, cu_seqlens_q_reg[0].s32')
  else:
    rst.append(f'[N{fc()}-D---]    INT.MADD ldg_lse_delta_offsets0.s32, batch_stride_lse_delta.s32, reg_m_idx_base.s32, batch_id.s32')
  rst.append(f'[N{fc()}-D---]    INT.MADD ldg_lse_delta_offsets0.s32, head_stride_lse_delta.s32, ldg_lse_delta_offsets0.s32, head_id.s32')
  if with_causal:
    rst.append(f'[N{fc()}-D---]    INT.ADD ldg_lse_delta_offsets0.s32, ldg_lse_delta_offsets0.s32, causal_bm.s32')
    if True:
      rst.append(f'[Nws-D---]    INT.ADD  remain_seqlen_q.s32, remain_seqlen_q.s32, causal_bm.neg.s32')
  rst.append(f'[N{fc()}-D---]    BIT.ROT.LSL ldg_lse_delta_offsets0, ConstI{lg_compute_dtype_size}, ldg_lse_delta_offsets0')

  if enable_lsu_load_lse:
    rst.append(f'[Nww-D--s]    LSU.LD.2D lse_reg[0:3], input_lse_ptr[0:1], ldg_lse_delta_offsets0, 4, 4, {1 * 16 * compute_dtype_size}, _, input_lse_ptr[0]')
    rst.append(f'[N--sD--s]    LSU.LD.2D delta_reg[0:3], input_delta_ptr[0:1], ldg_lse_delta_offsets0, 4, 4, {1 * 16 * compute_dtype_size}, _, input_delta_ptr[0]')

  if with_causal:
    rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, reg_m_idx_base.s32, causal_bm.s32')
    if is_varlen:
      rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, actual_seqlen_k.s32')
      rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, actual_seqlen_q.neg.s32')
    else:
      rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, seqlen_kv.s32')
      rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, seqlen_q.neg.s32')
    rst.append(f'[N{fc()}-D---]    BIT.AND.LSL causal_n_temp, ConstI3, ConstI7, tid_in_warp')
    rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, causal_n_temp.neg.s32')
    rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, tile_n.neg.s32')
    rst.append(f'[N{fc()}-D---]    INT.MADD causal_remain.s32, ConstI{mma1_squad_n_block}.s32, causal_remain.s32, squad_idx.neg.s32')
    if causal_use_mov:
      rst.append(f'[N{fc()}-D---]    INT.ADD causal_remain.s32, causal_remain.s32, ConstI{1}.s32')    
    rst.append(f'[N{fc()}-D---]    CVT.RTE causal_remain.F32, causal_remain.S32, 1')



  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F C_BLOCK_END')

  # MAIN LOOP
  consumer_main_loop(rst, loop_name='C_MAIN_LOOP')


  if enable_output_dkdv:
    pass
    rst.append('C_STORE_DK:')
    output_dk_align_by_reg(rst)
  rst.append('C_BLOCK_END:')
  if is_persistence:
    pass
    persistence_helper(rst, prefix="persistence_func")
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T C_BLOCK_PERSISTENCE')
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')
  else:
    rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')
rst = []

if True:
  load_swizzle_line_sz= 256
  load_swizzle_stride = 256
  tme_load_sl = f'SL_{load_swizzle_line_sz}B'
  tme_load_ss = f'SS_{load_swizzle_stride}B'

  # MMA1 NT
  mma1_trans_a = False
  mma1_trans_b = True

  load_swizzle_sector_sz_mma1_a = TCE.swizzle_pattern_get(mma1_trans_a, io_dtype)
  tme_load_sg_mma1_a = f'SG_{load_swizzle_sector_sz_mma1_a}B'
  tce_load_sg_mma1_a = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma1_a}B']

  load_swizzle_sector_sz_mma1_b = TCE.swizzle_pattern_get(not mma1_trans_b, io_dtype)
  tme_load_sg_mma1_b = f'SG_{load_swizzle_sector_sz_mma1_b}B'
  tce_load_sg_mma1_b = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma1_b}B']

  # MMA2 NN
  mma2_trans_a = False
  mma2_trans_b = False

  load_swizzle_sector_sz_mma2_a = TCE.swizzle_pattern_get(mma2_trans_a, io_dtype)
  tme_load_sg_mma2_a = f'SG_{load_swizzle_sector_sz_mma2_a}B'
  tce_load_sg_mma2_a = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma2_a}B']

  load_swizzle_sector_sz_mma2_b = TCE.swizzle_pattern_get(not mma2_trans_b, io_dtype)
  tme_load_sg_mma2_b = f'SG_{load_swizzle_sector_sz_mma2_b}B'
  tce_load_sg_mma2_b = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma2_b}B']

  # MMA3 TN
  mma3_trans_a = True
  mma3_trans_b = False

  load_swizzle_sector_sz_mma3_a = TCE.swizzle_pattern_get(mma3_trans_a, io_dtype)
  tme_load_sg_mma3_a = f'SG_{load_swizzle_sector_sz_mma3_a}B'
  tce_load_sg_mma3_a = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma3_a}B']

  load_swizzle_sector_sz_mma3_b = TCE.swizzle_pattern_get(not mma3_trans_b, io_dtype)
  tme_load_sg_mma3_b = f'SG_{load_swizzle_sector_sz_mma3_b}B'
  tce_load_sg_mma3_b = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_mma3_b}B']

  tme_n_block = nr_n_block
  lg2_nr_n_block = int(math.log2(nr_n_block))
  lg2_nr_m_block = int(math.log2(nr_m_block))
  zero_c_qk = False
  zero_c_dp = False

  first_tce_c_reg = '_'
  tce_c_qk_reg = f'rst_c_qk{reg_c_layout}.{compute_suffix}'
  tce_c_dp_reg = f'rst_c_dp{reg_c_layout}.{compute_suffix}'
  tce_c_dq_reg = f'rst_c_dq{reg_dq_layout}.{compute_suffix}'
  tce_c_dk_reg = f'rst_c_dk{reg_dkdv_layout}.{compute_suffix}'
  tce_c_dv_reg = f'rst_c_dv{reg_dkdv_layout}.{compute_suffix}'

  ### NOTE: use shmem sync fence for TCE sync all warps
  rst.append(f'[N---D---]    CTRL.SETIPFMODE 3')
  if is_persistence:
    rst.append(f'[N-s-D---]		FOP.MOV persistent_loop, ConstI0')
    rst.append(f'[Ns--D---]		FOP.MOV double_block_num_, double_block_num')
    rst.append(f'[N---D--o]    LMA.RD.BST1 tile_idx, LM[0*1+blockIdx_x].U32, 4')
  else:
    rst.append(f'[N---D--s]    LMA.RD.BST1 blkn_id, LM[0*1+blockIdx_x].U32, 4')
    rst.append(f'[N---D--s]    LMA.RD.BST1 head_id, LM[0*1+blockIdx_y].U32, 4')
    rst.append(f'[N---D--o]    LMA.RD.BST1 batch_id, LM[0*1+blockIdx_z].U32, 4')

  rst.append(f'[N-s-D---]    INT.BYP.TE p0, ConstI0.s32, threadIdx_x.s32')
  # bar 1 3 track mainloop
  rst.append(f'[Nsw-D---] P0 ASYNC.INIT_ARRIVAL 1, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 3, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 2, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 4, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 5, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 6, {nr_consumer_warp}, 0')
  if is_deterministic:
    rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 8, {nr_consumer_warp}, 0')
  rst.append(f'[Nsw-D---] P0 ASYNC.INIT_ARRIVAL 7, {nr_consumer_warp}, 0')
  rst.append(f'[Nws-D---]    ASYNC.SYNC')
  rst.append(f'[N---D---]    BIT.ROT.LSR role_idx, ConstI8, threadIdx_x')
  rst.append(f'[N---D---]    BIT.ROT.LSR squad_idx, ConstI7, threadIdx_x')
  rst.append(f'[Nsw-D---]    BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
  rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')
  rst.append(f'[Nsw-D---]    BIT.LUT.AND reg_n_idx_base, ConstI7, tid_in_warp')
  
  if is_varlen:
    rst.append(f'[Nws-D---]    INT.MUL cu_seqlens_offset.s32, batch_id.s32, ConstI{size_of_int}.s32')
    rst.append(f'[N-wwD--s]    LSU.LD.2D cu_seqlens_q_reg[0:1], cu_seqlens_q_ptr[0:1], cu_seqlens_offset, 8, 1, _, _, _')
    rst.append(f'[N---D--o]    LSU.LD.2D cu_seqlens_k_reg[0:1], cu_seqlens_k_ptr[0:1], cu_seqlens_offset, 8, 1, _, _, _')
    rst.append(f'[N---D---]    INT.ADD actual_seqlen_q.s32, cu_seqlens_q_reg[1].s32, cu_seqlens_q_reg[0].neg.s32')
    rst.append(f'[N---D---]    INT.ADD actual_seqlen_k.s32, cu_seqlens_k_reg[1].s32, cu_seqlens_k_reg[0].neg.s32')
  
  if is_persistence and with_causal and not is_varlen:
    # An empty initial task does not imply that this CTA has no later work.
    rst.append('DENSE_INITIAL_TASK:')
  if True:
    if is_persistence:
    #   rst.append('PERSISTENCE_LOOP:')
      get_block_idx(rst)
      init_flag_offset(rst)
    elif is_deterministic:
      init_flag_offset(rst)
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, head_id.u32')
    rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR head_kv_id, head_group_sft, temp_div[1]')
    rst.append(f'[Nsw-D---]    INT.BYP.PRB head_kv_id.s32, head_id.s32, head_kv_id.s32.BYP0, p0')
    rst.append(f'[Nws-D---]    INT.MADD head_group_id.s32, head_group_ori.neg.s32, head_id.s32, head_kv_id.s32')
    if is_varlen:
      rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, actual_seqlen_q.s32, ConstI{nr_m_block-1}.s32')
    else:
      rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, seqlen_q.s32, ConstI{nr_m_block-1}.s32')

    rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_m_block}, remain_loop')
    if is_varlen:
      rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
      rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F GLOBAL_END')
    rst.append(f'[Nws-D---]    INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, blkn_id.s32')

    if is_varlen:
      rst.append(f'[NwswD---]    INT.BYP.TL p0, tile_n.s32, actual_seqlen_k.s32')
      rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F GLOBAL_END')

    if with_causal:
      if is_varlen:
        # FlashAttention causal masks align the lower-right corners.
        rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, actual_seqlen_q.s32')
        rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, actual_seqlen_k.neg.s32')
        rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
        rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
        rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
      else:
        rst.append(f'[Nws-D---]    INT.ADD causal_sn.s32, tile_n.s32, seqlen_q.s32')
        rst.append(f'[Nsw-D---]    INT.ADD causal_sn.s32, causal_sn.s32, seqlen_kv.neg.s32')
        rst.append(f'[Nws-D---]    INT.BYP.TL p0, causal_sn.s32, ConstI0.s32')
        rst.append(f'[Nsw-D---]    INT.BYP.PRB causal_sn.s32, ConstI0.s32, causal_sn.s32.BYP0, p0')
        rst.append(f'[Nws-D---]    BIT.ROT.LSR causal_sn, ConstI{lg2_nr_m_block}, causal_sn')
      rst.append(f'[Nsw-D---]    INT.BYP.TG p0, causal_sn.s32, remain_loop.s32')
      rst.append(f'[Nws-D---]    INT.BYP.PRB causal_sn.s32, remain_loop.s32, causal_sn.s32.BYP0, p0')
      rst.append(f'[Nsw-D---]    INT.ADD remain_loop.s32, remain_loop.s32, causal_sn.neg.s32')
      rst.append(f'[Nws-D---]    INT.MUL causal_bm.s32, ConstI{nr_m_block}.s32, causal_sn.s32')
      rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
      if is_persistence and not is_varlen:
        rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F DENSE_INITIAL_SKIP')
      else:
        rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F GLOBAL_END')

    rst.append(f'[Nws-D---]    INT.ADD total_loop.s32, ConstI{0}.s32, remain_loop.s32')
  
  rst.append(f'[NwwsD---]    INT.BYP.TE p0, role_idx.s32, ConstI1.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T P_BLOCK')

  consumer_block(rst, "C_BLOCK")

  producer_block(rst, "P_BLOCK")

  if is_persistence and with_causal and not is_varlen:
    rst.append('DENSE_INITIAL_SKIP:')
    persistence_helper(rst)
    rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T DENSE_INITIAL_TASK')
  rst.append('GLOBAL_END:')

  code_end(rst)
  # print('\n'.join(rst))
  # assert False
code = '\n'.join(rst)
</CODE>
