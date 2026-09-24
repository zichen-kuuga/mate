<CODE>
from asm_common import assert_predefine_val, init_val, AutoInternal, AutoNFence, AutoStep, UniDict, Dtype, TCE, TME, is_power_2, format_slice, dtype_suffix, s64_mul, MuArch, fast_divmod, uint32_divmod, rcp_hp
from asm_epilog import epilog_gemm, output_by_tme, global_code_end
from asm_render import AsmMode
__render_force_has_cluster_barrier__ = True
if True:
  q_dtype_str = init_val('q_dtype', 'fp8_e4m3')
  q_dtype = Dtype.from_ctype(q_dtype_str)
  key_dtype_str = init_val('key_dtype', 'fp8_e4m3')
  key_dtype = Dtype.from_ctype(key_dtype_str)
  QK_INT8 = init_val('is_qk_int8', True)
  if QK_INT8:
    q_dtype_str = 'int8'
    q_dtype = Dtype.from_ctype(q_dtype_str)
    key_dtype_str = 'int8'
    key_dtype = Dtype.from_ctype(key_dtype_str)
  v_dtype_str = init_val('v_dtype', 'fp8_e4m3')
  v_dtype = Dtype.from_ctype(v_dtype_str)
  out_dtype_str = init_val('out_dtype', 'bfloat16')
  io_dtype_str=init_val('io_dtype', 'fp8_e4m3')
  io_dtype=Dtype.from_ctype(io_dtype_str)
  fast_exp=init_val('fast_exp', True)
  compute_dtype_str='float'
  compute_dtype=Dtype.from_ctype(compute_dtype_str)
  compute_dtype_size=compute_dtype.size
  lg_compute_dtype_size = int(math.log2(compute_dtype_size))
  input_suffix = io_dtype.mma_suffix.upper()
  input_dtype_size=io_dtype.size
  key_dtype_size=key_dtype.size
  v_dtype_size=v_dtype.size
  lg_input_dtype_size = int(math.log2(input_dtype_size))
  lg_key_dtype_size = int(math.log2(key_dtype_size))
  is_e4m3=init_val('is_e4m3', True)
  assert input_dtype_size == 1

  is_aligned = False
  hp_rcp_enable = True

  if q_dtype == Dtype.int8 and key_dtype == Dtype.int8:
    QK_INT8 = True

  max_e4m3 = 448
  recp_max_e4m3 = 1/448
  open_quant = True
  if False:
    q_s = 0.0022
    k_s = 0.0012
    qk_s = q_s * k_s
    v_s = 0.0022
  if False:
    tmp = 0
    max = 0.06375
    tmp_sub_max = 0
    tmp_sum = 128
    tmp_sum_rcp = 1/128

  is_persistence=init_val('is_persistence', False)
  thread_per_block = init_val('thread_per_block', 512)
  warp_size = 32
  squad_size = 128
  nr_warp = thread_per_block // warp_size
  nr_squad = thread_per_block // squad_size
  nr_squad_order_warp = squad_size // warp_size
  nr_m_block = init_val('tile_m', 256)
  nr_n_block = init_val('tile_n', 128)
  nr_k_block = init_val('tile_k', 64)
  nr_hdim_block = init_val('tile_hdim', 128)
  key_online_reorder = init_val('key_online_reorder', False)
  key_lsu_load = init_val('key_lsu_load', False)
  is_tme_store = init_val('tme_store', False)
  with_causal=init_val('with_causal', False)
  is_causal_lower_right=init_val('is_causal_lower_right', True)
  is_kv_cache=init_val('is_kv_cache', False)
  mask_size=init_val('mask_size', 0)
  with_softmax=init_val('with_softmax', False)
  # Quantization mode, default to 0.
  #         0: q_per_tensor, k_per_tensor, v_per_tensor
  #         1: q_per_token, k_per_token, v_per_channel
  #         2: q_per_block128, k_per_block128, v_per_channel
  #         3: q_per_token, k_per_block128, v_per_channel
  #         4: q_per_token, k_per_block16, v_per_channel
  #         5: q_per_block64, k_per_block16, v_per_channel
  #         6: q_per_block128, k_per_block16, v_per_channel
  #         7: q_per_block128, k_per_block128, v_per_block128
  fp8_output=init_val('fp8_output', False)

  quant_mode=init_val('quant_mode', 2)
  is_v_per_block_quant = quant_mode == 7 or quant_mode == 8
  is_v_per_channel = quant_mode >= 1 and quant_mode <= 6
  is_q_per_block_128_quant = quant_mode == 2 or quant_mode == 6 or quant_mode == 7 or quant_mode == 8
  is_key_per_block_128_quant = quant_mode == 2 or quant_mode == 3 or quant_mode == 7 or quant_mode == 8
  is_q_and_key_per_block_128_quant = quant_mode == 2 or quant_mode == 7 or quant_mode == 8
  rowsum_src_16bit = True
  assert (mask_size == 0), 'do not support input mask now'
  assert (with_causal and mask_size == 0) or not with_causal, 'enable causal must close input mask'
  causal_name = '_causal' if with_causal else ''
  if mask_size == 1:
    causal_name='_boolmask'
  elif mask_size == 2:
    causal_name='_halfmask'

  # fastexp_name = '_fastexp' if fast_exp else ''
  fastexp_name = ''
  qk_int8_name = 'qk_int8_' if QK_INT8 else ''
  kv_cache_name = '_kvcache' if is_kv_cache else ''
  quant_mode_name = f'quant_mode_{quant_mode}_'
  fp8_output_name = '_fp8out' if fp8_output else ''

  quant_block_size = 128
  if quant_mode == 5:
    quant_block_size = 64
  lg_quant_block_size = int(math.log2(quant_block_size))

  assert nr_m_block % nr_n_block == 0, 'for causal fast calc, assert nr_m_block % nr_n_block == 0'
  neginf_float = 'FF800000'
  inf_float = '7F800000'
  log2e=math.log2(math.exp(1))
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
  # float scale
  size_of_scale = 4
  # tme_preload = 3 # 3 means 256Byte
  tme_preload = '.128B'
  shmem_qk_size = nr_m_block * nr_n_block * io_dtype.bits // 8
  shmem_q_size = nr_m_block * nr_hdim_block * io_dtype.bits // 8
  shmem_k_size = nr_n_block * nr_hdim_block * 2 * io_dtype.bits // 8
  shmem_v_size = nr_n_block * nr_hdim_block * 2 * io_dtype.bits // 8
  shmem_k_all0_size = nr_n_block * nr_hdim_block * io_dtype.bits // 8
  shmem_q_scale_size = nr_m_block * size_of_scale
  shmem_k_scale_size = nr_n_block * size_of_scale

  lm_qk_base = 0
  lm_q_base = lm_qk_base + shmem_qk_size
  lm_k_base = lm_q_base + shmem_q_size
  lm_v_base = lm_k_base + shmem_k_size
  lm_k_all0_base = lm_v_base + shmem_v_size
  lm_q_scale_base = lm_k_all0_base + shmem_k_all0_size
  lm_k_scale_base = lm_q_scale_base +  shmem_q_scale_size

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

  smem_size = (shmem_qk_size + shmem_q_size + shmem_k_size + shmem_v_size + shmem_k_all0_size + shmem_q_scale_size + shmem_k_scale_size)
  half_shmem_qk_size = shmem_qk_size // 2
  half_shmem_k_size = shmem_k_size // 2
  half_shmem_v_size = shmem_v_size // 2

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

  # bf16 out
  fma_suffix_lo_out = '.BF16.E0'
  output_dtype_size = 2
  lg_output_dtype_size = int(math.log2(output_dtype_size))

  tme_prefetch_load_persist_key = ',INNER_PERSISTENCE=CACHE_NONE, OUTER_PERSISTENCE=CACHE_PERSIST'

  SKIP_P_MUL = True
  EMPTY_TCE = False
  SKIP_T_ROW_SUM = True
  SKIP_BN_MASK = False
  ROWSUM_32 = False
  if QK_INT8:
    pass
    qk_compute_suffix = 'S32'
    q_input_suffix = q_dtype.mma_suffix.upper()
    k_input_suffix = key_dtype.mma_suffix.upper()
  else:
    qk_compute_suffix = compute_suffix
    q_input_suffix = input_suffix
    k_input_suffix = input_suffix

  rescale_threshold = 0
  max_offset = 0
  if SKIP_P_MUL:
    max_offset = 8.0
    sum_scale = 1 / (2**max_offset)
  size_of_int=4
</CODE>

<KERNEL_NAME>
`io_dtype.prefix`tce_flash_atten_`qk_int8_name``quant_mode_name``thread_per_block`_`nr_m_block`x`nr_n_block`x`nr_hdim_block``kv_cache_name``causal_name``'_persistence' if is_persistence else ''``fastexp_name``fp8_output_name`
</KERNEL_NAME>
<PARAMS>
<CODE>
rst = []
# TODO:yunqiao.jiang KV Cache not support quantmode 7 8
if is_kv_cache:
  rst.append(f"""
    output_ptr, void*
    output_scale_ptr, void*
    outsl_ptr, void*
    q_desc_addr, struct_S64A64
    key_desc_addr, struct_S64A64
    v_desc_addr, struct_S64A64
    out_desc_addr, struct_S64A64
    input_mask_ptr, musa_robust
    input_key_ptr, musa_robust
    block_table_addr, musa_robust
    cache_seqlens_addr, musa_robust
    q_scale, musa_robust
    k_scale, musa_robust
    v_scale, musa_robust
    batch_stride_block_table, int
    block_stride_k_cache, int
    page_stride_k_cache, int
    nheads_stride_k_cache, int
    batch_stride_q_scale, int
    seq_stride_q_scale, int
    head_stride_q_scale, int
    block_stride_k_scale, int
    page_stride_k_scale, int
    head_stride_k_scale, int
    batch_stride_v_scale, int
    head_stride_v_scale, int
    scale, float
    rln2_scale, float
    nr_ln2, float
    batch, int
    nheads, int
    kv_heads, int
    seq_q_len, int
    seq_kv_len, int
    head_dim, int
    head_group_ori, int
    head_group_mul, uint
    head_group_sft, uint
    batch_stride_mask, long
    head_stride_mask, long
    seq_stride_mask, int
    batch_stride_out, int
    head_stride_out, int
    seq_stride_out, int
    tile_size_q, int
    tile_size_key, int
    tile_size_v, int
    tile_size_key_scale, int
    tile_num, int
    double_block_num_sub1, int
    double_block_num_div, int
    double_block_num_mul, uint
    double_block_num_sft, uint
    seqq_mul_heads_div, int
    seqq_mul_heads_mul, uint
    seqq_mul_heads_sft, uint
    seqq_div, int
    seqq_mul, uint
    seqq_sft, uint
    tile_q_dims, many_int4x
    tile_key_dims, many_int4x
    tile_v_dims, many_int4x
    tile_out_dims, many_int4x
  """)
else:
  rst.append(f"""
    output_ptr, void*
    output_scale_ptr, void*
    outsl_ptr, void*
    input_mask_ptr, musa_robust
    q_desc_addr, struct_S64A64
    input_key_ptr, musa_robust
    key_desc_0_addr, struct_S64A64
    key_desc_1_addr, struct_S64A64
    v_desc_addr, struct_S64A64
    out_desc_addr, struct_S64A64
    q_scale, musa_robust
    k_scale, musa_robust
    v_scale, musa_robust
    batch_stride_q_scale, int
    seq_stride_q_scale, int
    head_stride_q_scale, int
    batch_stride_k_scale, int
    seq_stride_k_scale, int
    head_stride_k_scale, int
    batch_stride_v_scale, int
    seq_stride_v_scale, int
    head_stride_v_scale, int
    scale, float
    rln2_scale, float
    nr_ln2, float
    batch, int
    nheads, int
    kv_heads, int
    seq_q_len, int
    seq_kv_len, int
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
    tile_size_key_scale, int
    tile_num, int
    double_block_num_sub1, int
    double_block_num_div, int
    double_block_num_mul, uint
    double_block_num_sft, uint
    seqq_mul_heads_div, int
    seqq_mul_heads_mul, uint
    seqq_mul_heads_sft, uint
    seqq_div, int
    seqq_mul, uint
    seqq_sft, uint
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
  rst.append('176-239: rst_acc<0-63>')

  if is_persistence:
    rst.append('a:1-1: persistent_loop')
    rst.append('a:1-1: load_persistent_loop')
    rst.append('a:2-2: tile_idx')
    rst.append('a:2-2: load_tile_idx')
    # rst.append('71-75: load_batch_id, load_head_id, load_blkm_id, load_tile_m, load_head_kv_id')
    rst.append('a:8-11: load_blkm_id, load_head_id, load_batch_id, load_tile_m')
    rst.append('75-75: load_head_kv_id')

  rst.append('i:0-3: internal_u64<0-1>, temp<0-1>')
  ## c_softmax -> shared P sts 
  # core use 9-18, 21-32, 33-44
  rst.append('9-10 : ldg_key_tx, ldg_key_ty')
  rst.append('11-12 : ldg_key_ty_temp<0-1>')

  # core use 11-18
  # TODO:(yunqiao.jiang) sts_key_offset 1 2 3 reuse
  # rst.append('11-12 : sts_key_offset2, sts_key_offset3')
  
  rst.append('i:2-2 : ldg_key_scale_stride_temp')
  # debug
  rst.append('a:3-3 : zero_init_ar')

  rst.append('13-14 : sglobal_key_ptr<0-1>')
  rst.append('15-16 : sts_key_offset<0-1>')

  rst.append('17-18: sts_p_offset0, sts_p_offset1')
  # TODO(wuke): check overlap
  rst.append('9-10 : sts_p_offset2, sts_p_offset3')

  rst.append('19-20: init_temp, xor_temp')
  rst.append('19-20: temp_div<0-1>')
  ## tme output use
  rst.append('112-114 : temp_tme<0-2>')

  rst.append('19-19: n_idx_temp0')

  # regconfig 23 use
  rst.append('23-23: reg_m_idx_base')
  rst.append('19-22: max_col0_m<0-3>')
  rst.append('24-27: max_col1_m<0-3>')
  
  # exp 相关
  rst.append('19-22: rst_round<0-3>')
  rst.append('19-22: rst_exp<0-3>')
  rst.append('24-27: rst_frac<0-3>')
  rst.append('a:4-7: rst_round_back<0-3>')
  rst.append('a:8-11: poly<0-3>')
  if ROWSUM_32:
    rst.append('19-22: rst_p_m0_cast<0-3>')
    rst.append('24-27: rst_p_m1_cast<0-3>')

  rst.append('19-22: max_t0_m<0-3>')
  rst.append('24-27: max_t1_m<0-3>')
  rst.append('24-24: max_scale')
  rst.append('19-22: sum_col0_m<0-3>')
  rst.append('24-27: sum_col1_m<0-3>')
  rst.append('19-22: sum_t0_m<0-3>')
  rst.append('24-27: sum_t1_m<0-3>')
  if SKIP_T_ROW_SUM:
    rst.append('19-22: lse_t0_m<0-3>')
    rst.append('24-27: lse_t1_m<0-3>')
  
  rst.append('24-27: lse_m_temp<0-3>')
  
  rst.append('a:4-7: old_alpha_m<0-3>')
  # 28-31
  # 32-32
  # internal
  rst.append('i:0-0: i_scale_qk')
  rst.append('i:0-3: max_i_m<0-3>')
  rst.append('i:0-3: sum_i_m<0-3>')
  if SKIP_T_ROW_SUM:
    rst.append('i:0-3: lse_i_m<0-3>')
  rst.append('i:0-3: alpha_i_m<0-3>')

  rst.append('i:4-7: old_max_m<0-3>')
  rst.append('33-36: alpha_m<0-3>')
  rst.append('37-40: lse_m<0-3>')
  
  if is_kv_cache:
    rst.append('21-21: seqlen_k_offset')
    # rst.append('a:7-7: actual_seqlen_k')
    rst.append('42-42: actual_seqlen_k')
    rst.append('29-31: cur_page_id, block_table_offset, next_page_id')

  rst.append('25-26: temp_scale_qk<0-1>')
  rst.append('25-25: sts_q_scale_offset')
  rst.append('26-26: stride_q_scale_temp')
  rst.append('27-27: ldg_q_scale_offset')
  if quant_mode == 1:
    # q k per-token
    # key scale reg
    rst.append('a:8-11: q_scale_reg<0-3>')
    rst.append('116-119: k_scale_col0_reg<0-3>')
    rst.append('132-135: k_scale_col1_reg<0-3>')
    rst.append('148-151: k_scale_col2_reg<0-3>')
    rst.append('164-167: k_scale_col3_reg<0-3>')
    # tid == 0, sts_k_scale == lds_k_scale_offset
    rst.append('s:8-8: sts_k_scale_offset')
    rst.append('26-26: ldg_k_scale_offset')
    rst.append('28-28: lds_k_scale_offset')
    rst.append('23-23: lds_q_scale_offset')
    rst.append('s:14-15: sl_k_scale_addr<0-1>')
  elif quant_mode == 3 or quant_mode == 4:
    # q per-token, k per-block(16, 128)
    rst.append('a:8-11: q_scale_reg<0-3>')
    rst.append('11-11: k_scale_reg')
    rst.append('12-12: ldg_k_scale_offset')
    rst.append('23-23: lds_q_scale_offset')
    rst.append('s:14-14 : stride_k_scale_temp')
  elif quant_mode == 2 or quant_mode == 5 or quant_mode == 6:
    # q per-block(64, 128), k per-block(16, 128)
    rst.append('a:8-8: q_scale_reg')
    # rst.append('30-30: q_scale_reg')
    rst.append('11-11: k_scale_reg')
    rst.append('12-12: ldg_k_scale_offset')
    rst.append('s:14-14 : stride_k_scale_temp')
  elif is_v_per_block_quant:
    # q per-block(128), k per-block(128), v per-block(128)
    # TODO:(yunqiao.jiang) not support kv cache
    rst.append('a:8-8: q_scale_reg')
    rst.append('11-11: k_scale_reg')
    rst.append('23-23: ldg_v_scale_offset')
    # TODO:(yunqiao.jiang) debug reg use, use ldlms and lma rd
    # rst.append('a:9-10: v_scale_reg<0-1>')
    # rst.append('28-28: lds_v_scale_offset')
    # TODO:(yunqiao.jiang) USE 29-30 NOT SUPPORT KV CACHE MODE
    rst.append('29-30: v_scale_reg<0-1>')
    rst.append('12-12: ldg_k_scale_offset')
    rst.append('s:14-14 : stride_k_scale_temp')
    rst.append('s:14-14 : stride_v_scale_temp')
  elif quant_mode == 0:
    # q per-tensor, k per-tensor, v per-tensor
    rst.append('a:8-8: q_scale_reg')
    rst.append('11-11: k_scale_reg')
    rst.append('96-96: v_scale_reg0')
  else:
    pass

  # 31-32
  rst.append('32-32: bn_mask')
  # TODO:(yunqiao.jiang) sts_key_base_offset == sts_key_offset0
  rst.append('41-43: ldg_key_base_offset0, ldg_key_base_offset1, sts_key_base_offset')

  # do not support mask now
  if with_causal:
    rst.append('45-46: causal_remain, remain_kv_loop')

  rst.append('44-44: sts_key_switch')
  rst.append('47-47: sts_v_switch')

  ## direct output use
  rst.append('48-55: output_offset<0-7>') 
  # output logsumexp
  rst.append('56-56 : sl_out_temp0')
  rst.append('57-60 : sl_out_idx<0-3>')
  rst.append('61-66 : output_offset_base, output_temp, output_m, output_n, remain_m, remain_n')

  # core use slot 1-4: tile_q_idxs<0-3>, 9-12 tile_v_idxs<0-3>
  rst.append('s:0-0 : phase_id')
  rst.append('s:1-4 : tile_q_idxs<0-3>')
  # reuse tile_q_idxs
  rst.append('s:1-4 : tce_q_desc, tce_key_desc, tce_p_desc, tce_v_desc' )
  rst.append('s:5-7: bar_1_phase_id, bar_2_phase_id, bar_3_phase_id')
  rst.append('s:8: zero_init_sl')
  rst.append('s:8: pc_temp')
  rst.append('s:8: temp_inf')
  rst.append('s:9 : sts_q_idx')
  rst.append('s:9-12 : tile_v_idxs<0-3>')
  rst.append('s:13-13 : sts_v_idx' )
  
  if EMPTY_TCE:
    rst.append('s:14-14 : tce_key_all_zero_desc')
  rst.append('67-68: o_ptr<0-1>')
  if is_v_per_channel:
    rst.append('69-69: ldg_v_scale_offset')
    rst.append("96-111: scale_v<0-15>")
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
  
def q_per_block_scale_load(rst, quant_mode):
  if with_causal:
    # (tid_in_warp // 8 + warp_idx % 4 * 4)
    rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, tile_m.s32, reg_m_idx_base.s32')

  rst.append(f'[Nsw-D---]    BIT.ROT.LSR temp_scale_qk0, ConstI{lg_quant_block_size}, tile_m')
  if is_q_per_block_128_quant: # q block 128
    rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_scale_qk1, ConstI{1}, squad_idx')
    rst.append(f'[Nsw-D---]    INT.ADD temp_scale_qk1.s32, temp_scale_qk1.s32, temp_scale_qk0.s32')
  elif quant_mode == 5: # q block 64
    rst.append(f'[Nsw-D---]    INT.ADD temp_scale_qk1.s32, squad_idx.s32, temp_scale_qk0.s32')

  rst.append(f'[Nws-D---]    INT.MUL ldg_q_scale_offset.s32, seq_stride_q_scale.s32, temp_scale_qk1.s32')
  rst.append(f'[Nsw-D---]    INT.MADD ldg_q_scale_offset.s32, batch_stride_q_scale.s32, ldg_q_scale_offset.s32, batch_id.s32')
  rst.append(f'[Nws-D---]    INT.MADD ldg_q_scale_offset.s32, head_stride_q_scale.s32, ldg_q_scale_offset.s32, head_id.s32')
  rst.append(f'[Nsw-D---]    INT.MUL ldg_q_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_q_scale_offset.s32')

  rst.append(f'[Nws-D---]    INT.MADD sts_q_scale_offset.s32, ConstI{size_of_scale}.s32, ConstI{lm_q_scale_base}.s32, squad_idx.s32')

  rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_q_scale_offset], q_scale[0], ldg_q_scale_offset, 4, 1, _, _, q_scale[0] <.128B>')

def key_per_block128_scale_load(rst):
  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
  else:
    ## per-block scale
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, batch_stride_k_scale.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
    # rst.append(f'[Nws-D---]    INT.MADD ldg_k_scale_offset.s32, seq_stride_k_scale.s32, ldg_k_scale_offset.s32, ConstI{0}.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
    
  rst.append(f'[N-w-Ds--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')

def v_per_block_scale_offset(rst):
  ## per-block scale
  rst.append(f'[Nws-D---]    INT.MUL ldg_v_scale_offset.s32, batch_stride_v_scale.s32, batch_id.s32')
  rst.append(f'[Nsw-D---]    INT.MADD ldg_v_scale_offset.s32, head_stride_v_scale.s32, ldg_v_scale_offset.s32, head_kv_id.s32')
  rst.append(f'[Nws-D---]    INT.MUL ldg_v_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_v_scale_offset.s32')
  rst.append(f'[N---D---]    FOP.MOV v_scale_reg[0], ConstF0')
  rst.append(f'[N---D---]    FOP.MOV v_scale_reg[1], ConstF1')
def key_per_block16_scale_load(rst):
  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
  else:
    ## per-block scale
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, batch_stride_k_scale.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')

  rst.append(f'[Nws-D---]    BIT.LUT.AND temp1, ConstI7, tid_in_warp')
  if is_kv_cache:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, page_stride_k_scale.s32, ldg_k_scale_offset.s32, temp1.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, seq_stride_k_scale.s32, ldg_k_scale_offset.s32, temp1.s32')
  rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')

  rst.append(f'[N-w-Ds--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')


def q_per_token_scale_load(rst):
  ## Q SCALE
  # sts_q_scale_offset
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # sts_q_scale_offset == (squad_id * 64) + reg_m_idx_base * 4(bank elem)
  # sts_q_scale_offset * sizeof(float)
  ## T0 T8 T16 T24
  # reg_m_idx_base * 4(elem) * 4
  rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
  rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')

  if with_causal:
    # (tid_in_warp // 8 + warp_idx % 4 * 4)
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, tile_m.s32, reg_m_idx_base.s32')

  rst.append(f'[Nws-D---]    BIT.ROT.LSL temp0, ConstI4, reg_m_idx_base')
  rst.append(f'[Nsw-D---]    INT.MADD sts_q_scale_offset.s32, ConstI{64 * 4}.s32, temp0.s32, squad_idx.s32')
  rst.append(f'[Nws-D---]    INT.ADD sts_q_scale_offset.s32, ConstI{lm_q_scale_base}.s32, sts_q_scale_offset.s32')

  # ldg_q_scale_offset
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # ldg_q_scale_offset == (squad_id * 64) + reg_m_idx_base
  # ldg_q_scale_offset * sizeof(float)
  # stride = 16 * compute_dtype_size
  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.MADD ldg_q_scale_offset.s32, ConstI{64}.s32, reg_m_idx_base.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD ldg_q_scale_offset.s32, tile_m.s32, ldg_q_scale_offset.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_q_scale_offset.s32, seq_stride_q_scale.s32, ldg_q_scale_offset.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_q_scale_offset.s32, batch_stride_q_scale.s32, ldg_q_scale_offset.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD ldg_q_scale_offset.s32, head_stride_q_scale.s32, ldg_q_scale_offset.s32, head_id.s32')
  else:
    rst.append(f'[Nws-D---]    INT.MADD ldg_q_scale_offset.s32, ConstI{64}.s32, reg_m_idx_base.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD ldg_q_scale_offset.s32, tile_m.s32, ldg_q_scale_offset.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_q_scale_offset.s32, seq_stride_q_scale.s32, ldg_q_scale_offset.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_q_scale_offset.s32, batch_stride_q_scale.s32, ldg_q_scale_offset.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD ldg_q_scale_offset.s32, head_stride_q_scale.s32, ldg_q_scale_offset.s32, head_id.s32')
  # lds_q_scale_offset == sts_q_scale_offset
  # stride_q_scale_temp
  rst.append(f'[N--sD---]    FOP.MOV stride_q_scale_temp, seq_stride_q_scale')
  rst.append(f'[Nsw-D---]    INT.MUL ldg_q_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_q_scale_offset.s32')

  rst.append(f'[NwswD---]    INT.MUL stride_q_scale_temp.s32,  ConstI{16 * size_of_scale}.s32, stride_q_scale_temp.s32')
  rst.append(f'[NwwsDs--]    LSU.LDLMS.2D LM[sts_q_scale_offset], q_scale[0], ldg_q_scale_offset, 4, 4, stride_q_scale_temp, _, q_scale[0] <.128B>')
  rst.append(f'[N---D---]    FOP.MOV lds_q_scale_offset, sts_q_scale_offset')


# per-token scale
def key_per_token_scale_load(rst):
  ## KEY SCALE
  ## TME BLK LOAD KEY SCALE, bar_id == 1, SIZE = 128 * sizeof(float)
  rst.append(f'[N--sD---]    FOP.MOV.BST2 sl_k_scale_addr[0:1], k_scale[0:1]')
  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_id.s32')
  else:
    rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, batch_stride_k_scale.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_id.s32')
  
  rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
  rst.append(f'[NswwD---]    INT.ADD sl_k_scale_addr.s64, sl_k_scale_addr.s64, ldg_k_scale_offset.s32')
  rst.append(f'[Nws-D---]    BIT.AND.LSL lds_k_scale_offset, ConstI5, ConstI7, tid_in_warp')
  rst.append(f'[Nsw-D---]    INT.ADD lds_k_scale_offset.s32, ConstI{lm_k_scale_base}.s32, lds_k_scale_offset.s32')
  ## LMA.RD lds_offset = (tid % 8) * sizeof(float), lds_k_scale_offset = sts_k_scale_offset(tid == 0)
  if quant_mode == 1:
    # load per-token k_scale
    # TODO:(yunqiao.jiang) TME tile load, support other layout like bshd
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---] P0 FOP.MOV sts_k_scale_offset, lds_k_scale_offset')
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_key_scale')
    rst.append(f'[Nws-D---] P0 TME.LD.BLK.1D LM[sts_k_scale_offset+_], sl_k_scale_addr[0:1], tile_size_key_scale, BAR_ID=1 <.128B.SG_NONE_SS_256B_SL_256B>')


def per_token_key_scale(rst):
  rst.append(f'[Nww-Ds--]    LMA.RD.BST1 k_scale_col0_reg[0], LM[lds_k_scale_offset*1 + {0 * 32 * size_of_scale}].B128, {8 * size_of_scale}')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col1_reg[0], LM[lds_k_scale_offset*1 + {1 * 4 * size_of_scale}].B128, {8 * size_of_scale}')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[0:3],   k_scale_col0_reg[0:3], rst_c[0:3]')   
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[16:19], k_scale_col0_reg[0:3], rst_c[16:19]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[32:35], k_scale_col0_reg[0:3], rst_c[32:35]')
  rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[48:51], k_scale_col0_reg[0:3], rst_c[48:51]')
  rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col2_reg[0], LM[lds_k_scale_offset*1 + {64 * size_of_scale}].B128, {8 * size_of_scale}')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[4:7],   k_scale_col1_reg[0:3], rst_c[4:7]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[20:23], k_scale_col1_reg[0:3], rst_c[20:23]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[36:39], k_scale_col1_reg[0:3], rst_c[36:39]')
  rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[52:55], k_scale_col1_reg[0:3], rst_c[52:55]')
  rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col3_reg[0], LM[lds_k_scale_offset*1 + {64 * size_of_scale + 4 * size_of_scale}].B128, {8 * size_of_scale}')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[8:11],  k_scale_col2_reg[0:3], rst_c[8:11]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[24:27], k_scale_col2_reg[0:3], rst_c[24:27]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[40:43], k_scale_col2_reg[0:3], rst_c[40:43]')
  rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[56:59], k_scale_col2_reg[0:3], rst_c[56:59]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[12:15], k_scale_col3_reg[0:3], rst_c[12:15]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[28:31], k_scale_col3_reg[0:3], rst_c[28:31]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[44:47], k_scale_col3_reg[0:3], rst_c[44:47]')
  rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c[60:63], k_scale_col3_reg[0:3], rst_c[60:63]')

def q_per_tensor_scale_load(rst):
  if with_causal:
    # (tid_in_warp // 8 + warp_idx % 4 * 4)
    rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, tile_m.s32, reg_m_idx_base.s32')

  rst.append(f'[Nws-D---]    INT.MADD sts_q_scale_offset.s32, ConstI{size_of_scale}.s32, ConstI{lm_q_scale_base}.s32, squad_idx.s32')
  rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_q_scale_offset], q_scale[0], _, 4, 1, _, _, q_scale[0]')

def key_per_tensor_scale_load(rst):    
  rst.append(f'[N-w-Ds--]    LSU.LD.2D k_scale_reg, k_scale[0:1], _, 4, 1, _, _, k_scale[0]')

def code_end(rst):
  rst.append(f'[N---D--s]		TME.DESC_IV')
  rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
  rst.append(f'[Nww-Dwww]    CTRL.NOP')
  rst.append(f'[N-wsD---]    ASYNC.SYNC')
  rst.append(f'[N--wD---]    CTRL.END')

# 0-8 64-72
def init_bn_mask(rst):
  rst.append(f'[Nsw-D---]    BIT.AND.LSL n_idx_temp0, ConstI3, ConstI7, tid_in_warp')
  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, actual_seqlen_k.s32, n_idx_temp0.neg.s32')
  else:
    rst.append(f'[Nws-D---]    INT.ADD bn_mask.s32, seq_kv_len.s32, n_idx_temp0.neg.s32')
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

def mov_rst_c_causal_mask(rst):
  if with_causal:
    for i in range(2):
      for n_idx in range(reg_n_block):
        for m_idx in range(reg_m_block):
          reg_idx = m_idx * reg_n_block * 2 + i * reg_n_block + n_idx
          w_fence = 'www' if i == 0 and n_idx == 0 and m_idx == 0 else '---'
          s_fence = 's' if i == 1 and n_idx == reg_n_block - 1 and m_idx == reg_m_block - 1 else '-'
          rst.append(f'[N{w_fence}D---]    FOP.CMP.GT_GZ p0, causal_remain, ConstF{-(m_idx*reg_n_block * 2) + i * 64 + n_idx}')
          rst.append(f'[N--{s_fence}D---] !P0 FOP.MOV rst_c[{reg_idx}], ConstX{neginf_float}')


def output_logsumexp(rst, is_tme_store = False):
  if is_tme_store:
    rst.append(f'[Nsw-D---]    BIT.ROT.LSR  output_m, ConstI3, tid_in_warp')
    rst.append(f'[Nws-D---]    BIT.AND.LSL  output_temp, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nsw-D---]    INT.ADD  output_temp.s32, output_m.s32, output_temp.s32')
    rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI64.s32, output_temp.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD  remain_m.s32, seq_q_len.s32, output_m.neg.s32')
    rst.append(f'[Nws-D---]    INT.ADD  remain_m.s32, remain_m.s32, tile_m.neg.s32')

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
    rst.append(f'[N-s-D---]    FOP.MOV sl_out_temp0, seq_q_len')
    if is_kv_cache:
      rst.append(f'[Nsw-D---]    INT.ADD sl_out_temp0.s32, actual_seqlen_k.neg.s32, sl_out_temp0.s32')
    else:
      rst.append(f'[Nsw-D---]    INT.ADD sl_out_temp0.s32, seq_kv_len.neg.s32, sl_out_temp0.s32')

    rst.append(f'[NwswD---]    INT.ADD sl_out_temp0.s32, sl_out_idx0.neg.s32, sl_out_temp0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TL p0, ConstI{0}.s32, sl_out_temp0.s32')
    rst.append(f'[Nw--D---] P0 FOP.MOV lse_m0, ConstX{inf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp0, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[0:3], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[4:7], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[8:11], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[12:15], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{16}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m1, ConstX{inf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp1, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[16:19], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[20:23], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[24:27], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[28:31], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{32}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m2, ConstX{inf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp2, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[32:35], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[36:39], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[40:43], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[44:47], ConstI{0}')
    rst.append(f'[Nws-D---]    INT.BYP.TL p0, ConstI{48}.s32, sl_out_temp0.s32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m3, ConstX{inf_float}')
    rst.append(f'[N---D---] P0 FOP.MOV lse_m_temp3, ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[48:51], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[52:55], ConstI{0}')
    rst.append(f'[N---D---] P0 FOP.MOV.BST4 rst_acc[56:59], ConstI{0}')
    rst.append(f'[Ns--D---] P0 FOP.MOV.BST4 rst_acc[60:63], ConstI{0}')

  # (tid_in_warp // 8 + warp_idx % 4 * 4) * 1 + squad_idx * squad_m_block
  rst.append(f'[Nsw-D---]    BIT.LUT.OR.TZ p0, outsl_ptr[0], outsl_ptr[1]')
  rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T OUTSL_END')

  rst.append(f'[N-{fc()}D---]    INT.MADD sl_out_temp0.s32, nheads.s32, head_id.s32, batch_id.s32')
  rst.append(f'[N-{fc()}D---]    INT.MADD sl_out_idx0.s32, seq_q_len.s32, sl_out_idx0.s32, sl_out_temp0.s32')
  rst.append(f'[N-{fc()}D---]    BIT.ROT.LSL sl_out_idx0, ConstI{lg_compute_dtype_size}, sl_out_idx0')

  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx1.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx0.s32')
  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx2.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx1.s32')
  rst.append(f'[N-{fc()}D---]    INT.ADD sl_out_idx3.s32, ConstI{16 * compute_dtype_size}.s32, sl_out_idx2.s32')

  # those whoes tid is 0, 8, 16, 24... carry the result of lse_m
  rst.append(f'[N-{fc()}D---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_warp')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{0}.s32')
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m0, outsl_ptr[0:1], sl_out_idx0, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{16}.s32') 
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m1, outsl_ptr[0:1], sl_out_idx1, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{32}.s32') 
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m2, outsl_ptr[0:1], sl_out_idx2, 4 <.L2>')
  rst.append(f'[N-{fc()}D---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{48}.s32')
  rst.append(f'[N-{fc()}D---] P0 LSU.ST.1D lse_m3, outsl_ptr[0:1], sl_out_idx3, 4 <.L2>')
  # rst.append(f'[N-wwD---]    CTRL.NOP')
  rst.append(f'OUTSL_END:')

def store_debug(rst, name, offset = None):
  rst.append(f'[NwswD---]    INT.BYP.TL p0, threadIdx_x.s32, ConstI8.s32')
  if offset == None:
    rst.append(f'[N-swD---]    FOP.MOV output_offset0, ConstI0')
  else:
    rst.append(f'[N-swD---]    FOP.MOV output_offset0, {offset}')
  rst.append(f'[N-w-Do--]  P0  LSU.ST.2D.L2 {name}, output_ptr, output_offset0, {4*1}, 1, 8 <.L2>')
  rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')

def output_fp8_quantize_per_channel(rst):
  rst.append("FP8_OUT_QUANT_START:")
  
  import numpy as np
  import torch
  rst.append(f'; REDUCE ABS MAX')
  fma_suffix_lo_out = ''
  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    fence = 'w' if mid == 0 else '-'
    rst.append(f'[N--{fence}D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col0_m[0], rst_acc[{reg_idx}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+5}]{fma_suffix_lo_out}.abs')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col0_m[1], rst_acc[{reg_idx+1}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+6}]{fma_suffix_lo_out}.abs')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col0_m[2], rst_acc[{reg_idx+2}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+7}]{fma_suffix_lo_out}.abs')
    
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col0_m[3], rst_acc[{reg_idx+3}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+4}]{fma_suffix_lo_out}.abs')

    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col1_m[0], rst_acc[{reg_idx+8}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+13}]{fma_suffix_lo_out}.abs')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col1_m[1], rst_acc[{reg_idx+9}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+14}]{fma_suffix_lo_out}.abs')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col1_m[2], rst_acc[{reg_idx+10}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+15}]{fma_suffix_lo_out}.abs')
    
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col1_m[3], rst_acc[{reg_idx+11}]{fma_suffix_lo_out}.abs, rst_acc[{reg_idx+12}]{fma_suffix_lo_out}.abs')

    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_col0_m[0:3], max_col1_m[0:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t0_m[0:1], max_t0_m[0:1], max_t0_m[2:3]')
    rst.append(f'[Ns--D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_i_m[{mid}], max_t0_m[0], max_t0_m[1]')

  rst.append(f'[N---D---]    FOP.SWPX.BST4 max_t1_m[0:3], max_i_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_i_m[0:3]')

  rst.append(f'[N---D---]    FOP.SWPY.BST4 max_t1_m[0:3], max_t0_m[0:3]')
  rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_t0_m[0:3]')
  rst.append(f'[N--wD---]    SHUFFLE.BFLY max_t1_m0, max_t0_m0, 4, 31')
  rst.append(f'[N---D---]    SHUFFLE.BFLY max_t1_m1, max_t0_m1, 4, 31')
  rst.append(f'[N---D---]    SHUFFLE.BFLY max_t1_m2, max_t0_m2, 4, 31')
  rst.append(f'[N--sD---]    SHUFFLE.BFLY max_t1_m3, max_t0_m3, 4, 31')
  rst.append(f'[N--wD-w-]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_t0_m[0:3]')
  
  eps = np.float32(1e-12).view('uint32')
  finfo = torch.finfo(torch.float8_e4m3fn) # e4m3?
  finfomax = np.float32(finfo.max).view('uint32')
  finfomin = np.float32(finfo.min).view('uint32')
  rst.append(f'[Nsw-D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t0_m[0:3], ConstI{eps}')
  if hp_rcp_enable:
    rcp_hp(rst, 'max_t1_m[0:3]', 'max_t0_m[0:3]', 'max_t0_m[0:3]', bst=4)
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 max_t0_m[0:3], max_t1_m[0:3], ConstI{finfomax}')
  else:
    rst.append(f'[Nws-D---]    AF32.RCP.BST4 max_t0_m[0:3], max_t0_m[0:3]')
    rst.append(f'[N-w-D---]    FOP.MUL.BST4 max_t0_m[0:3], max_t0_m[0:3], ConstI{finfomax}')

  output_pack_elem = 1
  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % nr_hdim_block + (i * nid_offset_stride) // nr_hdim_block for i in range(reg_hdim_block)]
  real_reg_hdim_block = reg_hdim_block // output_pack_elem

  rst.append('; per_channel scale')
  for mid in range(reg_m_block):
    for nid in range(0, reg_n_block * 2, 4):
      reg_idx = mid * reg_n_block * 2 + nid
      fence = 's' if mid == reg_m_block-1 and nid == reg_n_block * 2 - 4 else '-'
      rst.append(f'[N-{fence}-D---]   FOP.MUL.BST4 rst_acc[{reg_idx}:{reg_idx+3}], rst_acc[{reg_idx}:{reg_idx+3}]{fma_suffix_lo_out}, max_t0_m[{mid}]')
  if hp_rcp_enable:
    output_scale_reg_name = 'max_t0_m'
    rst.append(f'[Nsw-D---]    AF32.RCP.BST4 max_t0_m[0:3], max_t0_m[0:3]')
  else:
    output_scale_reg_name = 'max_t1_m'
    rcp_hp(rst, 'max_t1_m[0:3]', 'max_t0_m[0:3]', 'max_t0_m[0:3]', bst=4)
  

  rst.append("OUTPUT_SCALE_STORE_START:")
  
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_m, ConstI3, tid_in_warp')
  rst.append(f'[Nws-D---]    BIT.AND.LSL output_temp, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nsw-D---]    INT.ADD output_temp.s32, output_m.s32, output_temp.s32')
  rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_idx.s32')

  rst.append(f'[Nsw-D---]    INT.ADD remain_m.s32, seq_q_len.s32, output_m.neg.s32')
  rst.append(f'[Nws-D---]    INT.ADD remain_m.s32, remain_m.s32, tile_m.neg.s32')
  rst.append(f'[Nsw-D---]    INT.MUL output_offset_base.s32, seq_stride_out.s32, output_m.s32')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR output_offset_base, ConstI{5}, output_offset_base')
  
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_temp, ConstI{7}, seq_stride_out')
  rst.append(f'[Nsw-D---]    INT.MUL output3_s.s64, output_temp.s32, tile_m.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_temp, ConstI{7}, head_stride_out')
  rst.append(f'[Nws-D---]    INT.MUL output2_s.s64, output_temp.s32, head_id.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_temp, ConstI{7}, batch_stride_out')
  rst.append(f'[Nsw-D---]    INT.MUL output1_s.s64, output_temp.s32, batch_id.s32')
  rst.append(f'[Nws-D---]    INT.ADD output2_s.s64, output3_s.s64, output2_s.s64')
  rst.append(f'[Nsw-Dw--]    INT.ADD output2_s.s64, output2_s.s64, output1_s.s64')
  s64_mul(rst, 'output1_s', 'output2_s', f'ConstI{4}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nws-D---]    FOP.MOV.BST2 o_ptr[0:1], output_scale_ptr[0:1]')
  rst.append(f'[Nsw-D---]    INT.ADD o_ptr.s64, o_ptr.s64, output1_s.s64')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_temp, ConstI{1}, seq_stride_out') # //128 * 64 = //2
  rst.append(f'[Nw--D---]    INT.MADD output_offset[0].s32, output_temp.s32, output_offset_base.s32, ConstI0.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, output_temp.s32, output_offset_base.s32, ConstI1.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, output_temp.s32, output_offset_base.s32, ConstI2.s32')
  rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, output_temp.s32, output_offset_base.s32, ConstI3.s32')
  
  rst.append(f'[Nsw-D---]    BIT.LUT.AND output_temp, ConstI{7}, tid_in_warp')
  rst.append(f'[Nws-D---]    INT.BYP.TE p0, output_temp, ConstI{0}')
  rst.append(f'[NswwD---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{0*16}.s32')
  rst.append(f'[Nws-D---] P0  LSU.ST.2D.L2 {output_scale_reg_name}[0], o_ptr, output_offset[0], 4, 1, 64 <.L2>')
  rst.append(f'[NswwD---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{1*16}.s32')
  rst.append(f'[Nws-D---] P0  LSU.ST.2D.L2 {output_scale_reg_name}[1], o_ptr, output_offset[1], 4, 1, 64 <.L2>')
  rst.append(f'[NswwD---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{2*16}.s32')
  rst.append(f'[Nws-D---] P0  LSU.ST.2D.L2 {output_scale_reg_name}[2], o_ptr, output_offset[2], 4, 1, 64 <.L2>')
  rst.append(f'[NswwD---]    INT.BYP.TG.AP p0, remain_m.s32, ConstI{3*16}.s32')
  rst.append(f'[Nw--Ds--] P0  LSU.ST.2D.L2 {output_scale_reg_name}[3], o_ptr, output_offset[3], 4, 1, 64 <.L2>')
  
  rst.append("OUTPUT_SCALE_STORE_END:")
  
  cvt_suffix_lo = '.E4M3'

  rst.append(f'[Nws-D---]    BIT.AND.LSL output_temp, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nsw-D---]    INT.ADD output_temp.s32, output_m.s32, output_temp.s32')


  rst.append(f'[Nsw-D---]    INT.ADD remain_m.s32, seq_q_len.s32, output_m.neg.s32')
  rst.append(f'[Nws-D---]    INT.ADD remain_m.s32, remain_m.s32, tile_m.neg.s32')
  # output_n = tid_in_warp % 8
  rst.append(f'[Nsw-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
  rst.append(f'[Nws-Dw--]    INT.ADD remain_n.s32, head_dim.s32, output_n.neg.s32')
  rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, seq_stride_out.s32, output_n.s32, output_m.s32')
  rst.append(f'[Nws-D---]    FOP.MOV.BST2 o_ptr[0:1], output_ptr[0:1]')
  # 16 * seq_stride_out
  rst.append(f'[Nws-D---]    BIT.ROT.LSL output_temp, ConstI{4}, seq_stride_out')

  rst.append(f'[Nsw-D---]    INT.MUL output3_s.s64, seq_stride_out.s32, tile_m.s32')
  rst.append(f'[Nws-D---]    INT.MUL output2_s.s64, head_stride_out.s32, head_id.s32')
  rst.append(f'[Nsw-D---]    INT.MUL output1_s.s64, batch_stride_out.s32, batch_id.s32')
  rst.append(f'[Nws-D---]    INT.ADD output2_s.s64, output3_s.s64, output2_s.s64')
  rst.append(f'[Nsw-D---]    INT.ADD output2_s.s64, output2_s.s64, output1_s.s64')
  s64_mul(rst, 'output1_s', 'output2_s', f'ConstI{1}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nws-D---]    INT.ADD o_ptr.s64, o_ptr.s64, output1_s.s64')
  
  rst.append(f'[Nw--D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')
  
  
  rst.append('; FP8 out')
  
  for mid in range(reg_m_block):
    for nid in range(0, reg_n_block * 2, 4):
      fence = 's' if mid == reg_m_block- 1 and nid == reg_n_block * 2 - 4 else '-'
      reg_idx = mid * reg_n_block * 2 + nid
      wfence = 'w' if mid == 0 and nid == 0 else '-'
      rst.append(f'[N-{wfence}-D---]    CVT.RTE.DENORM rst_acc[{reg_idx+0}]{cvt_suffix_lo}, rst_acc[{reg_idx+0}].f32, 1')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_acc[{reg_idx+1}]{cvt_suffix_lo}, rst_acc[{reg_idx+1}].f32, 1')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_acc[{reg_idx+2}]{cvt_suffix_lo}, rst_acc[{reg_idx+2}].f32, 1')
      rst.append(f'[N-{fence}-D---]    CVT.RTE.DENORM rst_acc[{reg_idx+3}]{cvt_suffix_lo}, rst_acc[{reg_idx+3}].f32, 1')
  if not is_aligned:
    rst.append(f'[NswwD---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block-1) * 16}.s32')
    rst.append(f'[Nws-D---]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T FP8_STORE_MASK')

  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    rst.append(f'[N-w-Ds--]    LSU.ST.2D.L2 rst_acc[{reg_idx}], o_ptr, output_offset{mid}, 1, 16, 8 <.L2>')
  rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')

  if not is_aligned:
    rst.append(f'FP8_STORE_MASK:')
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
        rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
        stride_str = f'{1*offset}.FST' if offset != 0 else f'_'
        rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_acc[{reg_idx}], o_ptr, output_offset_base, 1, 1, {stride_str} <.L2>')
      rst.append(f'[N{fc2()}-D---]		INT.ADD o_ptr.s64, o_ptr.s64, output_temp.s32')
    # rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
    # code_end(rst)

def output_by_reg(rst):
  # output_base = tile_m * seq_stride_out
  # output_m = (squad_idx * squad_m + warp_id % 4 * 4 + tid_in_warp / 8)
  # output_n = tid_in_warp % 8
  # {self.dtype} * output_warp = output_base + output_m * seq_stride_out + output_n
  # pragma unroll
  # for(int mid = 0; mid < squad_m_block / 16; ++mid)  # 4
  # pragma unroll
  # for(int nid = 0; nid < squad_hdim_block / 16; ++nid){{  # 8
    # output_warp[mid * 16 * seq_stride_out + nid * 16 + 0] = rst[mid * squad_hdim_block/16 * 2 + nid * 2 + 0];
    # output_warp[mid * 16 * seq_stride_out + nid * 16 + 8] = rst[mid * squad_hdim_block/16 * 2 + nid * 2 + 1];
  # }}
  output_pack_elem = 1

  nid_offset_stride = 16 * output_pack_elem
  dma_offset_stride = nid_offset_stride // 2
  nid_offset_list = [(i * nid_offset_stride) % nr_hdim_block + (i * nid_offset_stride) // nr_hdim_block for i in range(reg_hdim_block)]
  real_reg_hdim_block = reg_hdim_block // output_pack_elem
  if is_kv_cache:
    rst.append(f'[Nws-D---]    FOP.MOV seqlen_k_offset, ConstI0')
    rst.append(f'[Nws-D-o-]    LSU.LD.2D actual_seqlen_k, cache_seqlens_addr[0:1], seqlen_k_offset, 4, 1, _, _, _')
  
  # output_m = (squad_idx * squad_m + warp_id % 4 * 4 + tid_in_warp / 8)
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR output_m, ConstI3, tid_in_warp')
  rst.append(f'[Nws-D---]    BIT.AND.LSL output_temp, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nsw-D---]    INT.ADD output_temp.s32, output_m.s32, output_temp.s32')
  rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI{squad_m_block}.s32, output_temp.s32, squad_idx.s32')

  rst.append(f'[Nsw-D---]    INT.ADD remain_m.s32, seq_q_len.s32, output_m.neg.s32')
  rst.append(f'[Nws-D---]    INT.ADD remain_m.s32, remain_m.s32, tile_m.neg.s32')
  # output_n = tid_in_warp % 8
  if not fp8_output:
    rst.append(f'[Nsw-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
    rst.append(f'[Nws-D---]    INT.ADD remain_n.s32, head_dim.s32, output_n.neg.s32')
    rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, seq_stride_out.s32, output_n.s32, output_m.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_output_dtype_size}, output_offset_base')
    rst.append(f'[Nsw-D---]    FOP.MOV output_temp, seq_stride_out')
    rst.append(f'[Nws-D---]    FOP.MOV.BST2 o_ptr[0:1], output_ptr[0:1]')
    # 16 * seq_stride_out
    rst.append(f'[Nws-D---]    INT.MUL output_temp.s32, ConstI{16 * output_dtype_size}.s32, output_temp.s32')

    rst.append(f'[Nsw-D---]    INT.MUL output3_s.s64, seq_stride_out.s32, tile_m.s32')
    rst.append(f'[Nws-D---]    INT.MUL output2_s.s64, head_stride_out.s32, head_id.s32')
    rst.append(f'[Nsw-D---]    INT.MUL output1_s.s64, batch_stride_out.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.ADD output2_s.s64, output3_s.s64, output2_s.s64')
    rst.append(f'[Nsw-D---]    INT.ADD output2_s.s64, output2_s.s64, output1_s.s64')
    s64_mul(rst, 'output1_s', 'output2_s', f'ConstI{output_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nws-D---]    INT.ADD o_ptr.s64, o_ptr.s64, output1_s.s64')

    rst.append(f'[Nw--D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')

  if not with_softmax:
    rst.append(f'[N---D-w-]    CTRL.NOP')
    rst.append(f'[Nsw-D---]    ASYNC.SYNC')

  if with_softmax:
    output_logsumexp(rst, False)

  if SKIP_P_MUL:
    pass
    # rst.append(f'[N---D---]    FOP.MUL.BST4 lse_m_temp[0:3], lse_m_temp[0:3], ConstF{sum_scale}')
  else:
    rst.append(f'[N---D---]    FOP.MUL.BST4 lse_m_temp[0:3], lse_m_temp[0:3], ConstF{recp_max_e4m3}')

  if not is_aligned:
    rst.append(f'[NswwD---]    INT.BYP.TLE p0, remain_m.s32, ConstI{(reg_m_block-1) * 16}.s32')
    rst.append(f'[Nws-D---]    INT.BYP.TLE.OP p0, remain_n.s32, ConstI{nid_offset_list[-1] + dma_offset_stride}.s32')
    rst.append(f'[Nww-D---]    CTRL.BR.ANYP0T STORE_MASK')

  if fp8_output:
    fma_suffix_lo_out_ = ''
  else:
    fma_suffix_lo_out_ = fma_suffix_lo_out

  if True:
    for mid in range(reg_m_block):
      wait_fence = 'w' if mid == 0 else '-'
      for nid in range(reg_n_block):
        fence = 's' if nid == reg_n_block-1 else '-'
        reg_idx = mid * reg_n_block * 2 + nid * 2
        # BF16 out
        if is_v_per_channel:
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}], rst_acc[{reg_idx}], scale_v[{2*nid}]')
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx + 1}], rst_acc[{reg_idx + 1}], scale_v[{2*nid + 1}]')
        else:
          # v per-block or v per-tensor
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}], rst_acc[{reg_idx}], v_scale_reg0')
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx + 1}], rst_acc[{reg_idx + 1}], v_scale_reg0')

        rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}]{fma_suffix_lo_out_}, rst_acc[{reg_idx}], lse_m_temp{mid}')
        rst.append(f'[N-s-D---]    FOP.MUL rst_acc[{reg_idx + 1}]{fma_suffix_lo_out_}, rst_acc[{reg_idx + 1}], lse_m_temp{mid}')
        # FP8 out
        # rst.append(f'[N---D---]    CVT.RTE.DENORM rst_acc[{reg_idx+0}]{cvt_suffix_lo}, rst_acc[{reg_idx+0}].f32, 1')
        # rst.append(f'[N-{fence}-D---]    CVT.RTE.DENORM rst_acc[{reg_idx+1}]{cvt_suffix_lo}, rst_acc[{reg_idx+1}].f32, 1')

      last_lsu_st = 'o' if mid == reg_m_block - 1 else 's'
      # (wuke): LSU没法索引lo hi e0 e1，因此只能放在当前寄存器的前N个byte
      reg_idx = mid * reg_n_block * 2
      if not fp8_output:
        rst.append(f'[N-w-Ds--]    LSU.ST.2D.L2 rst_acc[{reg_idx}], o_ptr, output_offset{mid}, {output_dtype_size}, 16, 16 <.L2>')

    # rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
    if fp8_output:
      rst.append(f'[NwwwD---]   CTRL.BR.ALWAYS FP8_OUT_QUANT_START')
    else:
      rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')

  if not is_aligned:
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
        if is_v_per_channel:
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}], rst_acc[{reg_idx}], scale_v[{regid}]')
        else:
          # v per-block or v per-tensor
          rst.append(f'[N---D---]    FOP.MUL rst_acc[{reg_idx}], rst_acc[{reg_idx}], v_scale_reg0')
        rst.append(f'[N{fc2()}-D---]    FOP.MUL rst_acc[{reg_idx}]{fma_suffix_lo_out_}, rst_acc[{reg_idx}], lse_m_temp{mid}')
        if not fp8_output:
          rst.append(f'[N{fc2()}-D---]    INT.BYP.TG.AP p0, remain_n.s32, ConstI{offset}.s32')
          stride_str = f'{output_dtype_size*offset}.FST' if offset != 0 else f'_'  
          rst.append(f'[N{fc2()}-D---] P0 LSU.ST.2D.L2 rst_acc[{reg_idx}], o_ptr, output_offset_base, {output_dtype_size}, 1, {stride_str} <.L2>')
      rst.append(f'[N{fc2()}-D---]		INT.ADD o_ptr.s64, o_ptr.s64, output_temp.s32')
    # rst.append(f'[NwwwD--o]		LSU.BARRIER.CONTEXT')
    # code_end(rst)
  if fp8_output:
    output_fp8_quantize_per_channel(rst)


def reduce_max(rst):
  rst.append(f'; SOFTMAX REDUCE MAX')
  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    fence = 'w' if mid == 0 else '-'
    rst.append(f'[N--{fence}D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_col0_m[0:2], rst_c[{reg_idx}:{reg_idx+2}], rst_c[{reg_idx+5}:{reg_idx+7}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col0_m[3], rst_c[{reg_idx+3}], rst_c[{reg_idx+4}]')

    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_col1_m[0:2], rst_c[{reg_idx+8}:{reg_idx+10}], rst_c[{reg_idx+13}:{reg_idx+15}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_col1_m[3], rst_c[{reg_idx+11}], rst_c[{reg_idx+12}]')

    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_col0_m[0:3], max_col1_m[0:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t0_m[0:1], max_t0_m[0:1], max_t0_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_i_m[{mid}], max_t0_m[0], max_t0_m[1]')

  if quant_mode == 4 or quant_mode == 5 or quant_mode == 6:
    # key quant block-size 16
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_i_m[0:3], k_scale_reg, max_i_m[0:3]')

  rst.append(f'[N---D---]    FOP.SWPX.BST4 max_t1_m[0:3], max_i_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_i_m[0:3]')

  rst.append(f'[N---D---]    FOP.SWPY.BST4 max_t1_m[0:3], max_t0_m[0:3]')
  rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_t0_m[0:3]')
  if quant_mode == 1 or quant_mode == 3 or quant_mode == 4:
    rst.append(f'[N---D-s-]    LMA.RD.BST1 q_scale_reg[0], LM[lds_q_scale_offset*1 + {0 * 32 * size_of_scale}].B128, {16}')
  else:
    pass
    rst.append(f'[N---D-s-]    LMA.RD.BST1 q_scale_reg, LM[squad_idx*4 + {lm_q_scale_base}].U32, 4')
  rst.append(f'[N--wD---]    SHUFFLE.BFLY max_t1_m0, max_t0_m0, 4, 31')
  rst.append(f'[N---D---]    SHUFFLE.BFLY max_t1_m1, max_t0_m1, 4, 31')
  rst.append(f'[N---D---]    SHUFFLE.BFLY max_t1_m2, max_t0_m2, 4, 31')
  rst.append(f'[N--sD---]    SHUFFLE.BFLY max_t1_m3, max_t0_m3, 4, 31')
  rst.append(f'[N--wD-w-]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_t0_m[0:3], max_t1_m[0:3], max_t0_m[0:3]')
  if quant_mode == 1:
    rst.append(f'[N---D---]    FOP.MUL.BST4 q_scale_reg[0:3], rln2_scale, q_scale_reg[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_t0_m[0:3], q_scale_reg[0:3], max_t0_m[0:3]')
  elif quant_mode == 3:
    rst.append(f'[N---D---]    FOP.MUL max_scale, rln2_scale, k_scale_reg')
    rst.append(f'[N---D---]    FOP.MUL.BST4 q_scale_reg[0:3], max_scale, q_scale_reg[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_t0_m[0:3], q_scale_reg[0:3], max_t0_m[0:3]')  
  elif quant_mode == 4:
    rst.append(f'[N---D---]    FOP.MUL.BST4 q_scale_reg[0:3], rln2_scale, q_scale_reg[0:3]')
    # max_t0_m already mul k_scale_reg
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_t0_m[0:3], q_scale_reg[0:3], max_t0_m[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 q_scale_reg[0:3], k_scale_reg, q_scale_reg[0:3]')
  elif quant_mode == 5 or quant_mode == 6:
    rst.append(f'[N---D---]    FOP.MUL max_scale, rln2_scale, q_scale_reg')
    # max_t0_m already mul k_scale_reg
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_t0_m[0:3], max_scale, max_t0_m[0:3]')
  elif quant_mode == 0 or quant_mode == 2 or quant_mode == 7 or quant_mode == 8:
    # q_and_key_per_block_128_quant
    # q key per-tensor
    rst.append(f'[N---D---]    FOP.MUL max_scale, rln2_scale, q_scale_reg')
    rst.append(f'[N---D---]    FOP.MUL max_scale, max_scale, k_scale_reg')
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_t0_m[0:3], max_scale, max_t0_m[0:3]')
  if SKIP_P_MUL:
    rst.append(f'[N---D---]    FOP.ADD.BST4 max_t0_m[0:3], max_t0_m[0:3], ConstF{max_offset}.neg')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_i_m[0:3], max_t0_m[0:3], old_max_m[0:3]')


def update_max(rst, rescale_threshold=0):
  if rescale_threshold > 0:
    rst.append(f'[N---D---]    FOP.ADD.BST4 alpha_m_temp[0:3], old_max_m[0:3], max_i_m[0:3].neg')
    rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, alpha_m_temp[0], ConstF{rescale_threshold}.neg')
    rst.append(f'[N---D---] P0 FOP.MOV alpha_m[0], ConstF0')
    rst.append(f'[N---D---] !P0 FOP.MOV alpha_m[0], alpha_m_temp[0]')
    rst.append(f'[N---D---] !P0 FOP.MOV old_max_m[0], max_i_m[0]')
    
    rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, alpha_m_temp[1], ConstF{rescale_threshold}.neg')
    rst.append(f'[N---D---] P0 FOP.MOV alpha_m[1], ConstF0')
    rst.append(f'[N---D---] !P0 FOP.MOV alpha_m[1], alpha_m_temp[1]')
    rst.append(f'[N---D---] !P0 FOP.MOV old_max_m[1], max_i_m[1]')
    
    rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, alpha_m_temp[2], ConstF{rescale_threshold}.neg')
    rst.append(f'[N---D---] P0 FOP.MOV alpha_m[2], ConstF0')
    rst.append(f'[N---D---] !P0 FOP.MOV alpha_m[2], alpha_m_temp[2]')
    rst.append(f'[N---D---] !P0 FOP.MOV old_max_m[2], max_i_m[2]')
    
    rst.append(f'[N---D---]    FOP.CMP.GE_GEZ p0, alpha_m_temp[3], ConstF{rescale_threshold}.neg')
    rst.append(f'[N---D---] P0 FOP.MOV alpha_m[3], ConstF0')
    rst.append(f'[N--sD---] !P0 FOP.MOV alpha_m[3], alpha_m_temp[3]')
    rst.append(f'[N---D---] !P0 FOP.MOV old_max_m[3], max_i_m[3]')
  else:
    rst.append(f'[N---D---]    FOP.MOV.BST4 old_alpha_m[0:3], alpha_m[0:3]')
    rst.append(f'[N--sD---]    FOP.ADD.BST4 alpha_m[0:3], old_max_m[0:3], max_i_m[0:3].neg')
    rst.append(f'[N---D---]    FOP.MOV.BST4 old_max_m[0:3], max_i_m[0:3]')
  
  rst.append(f'[N--sD---]    AF32.EXP2.BST4 alpha_m[0], alpha_m[0]')
  
def exp2_e2e(rst, dst_reg_id, src_reg_id):
  rst.append(f'; ============================= exp2 e2e beg=============================')
  # step1: clamped + (2^23)4B400000
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 rst_c_softmax[{src_reg_id}:{src_reg_id+3}], rst_c_softmax[{src_reg_id}:{src_reg_id+3}], ConstF127.neg')
  rst.append(f'[N---D---]    FOP.ADD.RTN.FTZ.BST4 rst_round[0:3], rst_c_softmax[{src_reg_id}:{src_reg_id+3}], ConstX4B400000')

  # step2: rst_c_softmax round int
  rst.append(f'[N-s-D---]    FOP.ADD.FTZ.BST4 rst_round_back[0:3], rst_round[0:3], ConstX4B400000.neg')

  # step3: rst_c_softmax frac
  rst.append(f'[N---D---]    FOP.ADD.FTZ.BST4 rst_frac[0:3], rst_c_softmax[{src_reg_id}:{src_reg_id+3}], rst_round_back[0:3].neg')
 
  # step4:((a3*f + a2)*f + a1)*f + a0
  ## a0 = 1.0f (0x3F800000)
  ## a1 = 0.001343f (0x3F31F519)
  ## a2 = 0.000244f (0x3E6906A4)
  ## a3 = 0.000031f (0x3D9DF09D)
  ## float poly = a3 * f_frac + a2;
  rst.append(f'[N---D---]    FOP.FMA.FTZ.BST4 poly[0:3], ConstX3D9DF09D, rst_frac[0:3], ConstX3E6906A4')
  ## poly = poly * f_frac + a1;
  rst.append(f'[N---D---]    FOP.FMA.FTZ.BST4 poly[0:3], poly[0:3], rst_frac[0:3], ConstX3F31F519')
  ## poly = poly * f_frac + a0;
  rst.append(f'[N--sD---]    FOP.FMA.FTZ.BST4 poly[0:3], poly[0:3], rst_frac[0:3], ConstX3F800000')
  # step5: 结果组合
  rst.append(f'[N-w-D---]    BIT.ROT.LSL rst_exp[0], ConstI23, rst_round[0]')
  rst.append(f'[Ns--D---]    BIT.ROT.LSL rst_exp[1], ConstI23, rst_round[1]')  
  rst.append(f'[N---D---]    BIT.ROT.LSL rst_exp[2], ConstI23, rst_round[2]')
  rst.append(f'[N-s-D---]    BIT.ROT.LSL rst_exp[3], ConstI23, rst_round[3]')
  if ROWSUM_32:
    rst.append(f'[Nw-wD---]    INT.ADD rst_c_softmax[{dst_reg_id}].s32, rst_exp[0].s32, poly[0].s32')
    rst.append(f'[N---D---]    INT.ADD rst_c_softmax[{dst_reg_id+1}].s32, rst_exp[1].s32, poly[1].s32')
    rst.append(f'[N-w-D---]    INT.ADD rst_c_softmax[{dst_reg_id+2}].s32, rst_exp[2].s32, poly[2].s32')
    rst.append(f'[N-s-D---]    INT.ADD rst_c_softmax[{dst_reg_id+3}].s32, rst_exp[3].s32, poly[3].s32')
  else:
    rst.append(f'[Nw-wD---]    INT.ADD rst_exp[0].s32, rst_exp[0].s32, poly[0].s32')
    rst.append(f'[N---D---]    INT.ADD rst_exp[1].s32, rst_exp[1].s32, poly[1].s32')
    rst.append(f'[N-w-D---]    INT.ADD rst_exp[2].s32, rst_exp[2].s32, poly[2].s32')
    rst.append(f'[N-s-D---]    INT.ADD rst_exp[3].s32, rst_exp[3].s32, poly[3].s32')
    rst.append(f'[N-wsD---]    CVT.RTE.DENORM rst_c_softmax[{dst_reg_id}:{dst_reg_id+1}].F16, rst_exp[0:3].F32, 4')
  rst.append(f'; ============================= exp2 e2e end=============================')

def reduce_sum(rst):
  rst.append('; SOFTMAX REDUCE SUM')
  for mid in range(reg_m_block):
    fence = 'w' if mid == 0 else '-'
    reg_idx = mid * reg_n_block * 2
    if ROWSUM_32:
      rst.append(f'[N--{fence}D---]    FOP.ADD.BST4 sum_col1_m[0:3], rst_c_softmax[{reg_idx+8}:{reg_idx+11}], rst_c_softmax[{reg_idx+12}:{reg_idx+15}]')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_col0_m[0:3], rst_c_softmax[{reg_idx}:{reg_idx+3}], rst_c_softmax[{reg_idx+4}:{reg_idx+7}]')
    else:
      rst.append(f'[N--{fence}D---]    FOP.ADD.BST4 sum_col1_m[0:3], rst_c_softmax[{reg_idx+8}:{reg_idx+9}].F16.E0, rst_c_softmax[{reg_idx+10}:{reg_idx+11}].F16.E0')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_col0_m[0:3], rst_c_softmax[{reg_idx}:{reg_idx+1}].F16.E0, rst_c_softmax[{reg_idx+2}:{reg_idx+3}].F16.E0')

    rst.append(f'[N---D---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_col0_m[0:3], sum_col1_m[0:3]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t0_m[0:1], sum_t0_m[0:1], sum_t0_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_i_m{mid}, sum_t0_m[0], sum_t0_m[1]')
  
  if SKIP_T_ROW_SUM:
    pass
  else:
    rst.append(f'[N---D---]    FOP.SWPX.BST4 sum_t1_m[0:3], sum_i_m[0:3]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_t1_m[0:3], sum_i_m[0:3]')
    rst.append(f'[N---D---]    FOP.SWPY.BST4 sum_t1_m[0:3], sum_t0_m[0:3]')
    rst.append(f'[N--sD---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_t1_m[0:3], sum_t0_m[0:3]')
    for mid in range(reg_m_block):
      fence_s = 's' if mid == reg_m_block-1 else '-'
      fence = 'w' if mid == 0 else fence_s
      rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY sum_t1_m{mid}, sum_t0_m{mid}, 4, 31')
    rst.append(f'[N--wD---]    FOP.ADD.BST4 sum_i_m[0:3], sum_t1_m[0:3], sum_t0_m[0:3]')
  
  if SKIP_P_MUL:
    pass
    # rst.append(f'[N---D---]    FOP.MUL.BST4 sum_i_m[0:3], sum_i_m[0:3], ConstF{sum_scale}')
  rst.append(f'[N--sD---]    FOP.FMA.BST4 lse_m[0:3], lse_m[0:3], alpha_m[0:3], sum_i_m[0:3]')


def c_softmax_init(rst):
  rst.append('; C SOFTMAX INIT')
  # TODO(wuke): qaunt, load q_scale_reg & k_scale_reg
  if open_quant:
    rst.append(f'[N---D---]    FOP.MOV temp_scale_qk, ConstF1')
    rst.append(f'[N---D---]    FOP.MOV delta_s, ConstF0')
    # s = s * q_scale_reg * k_scale_reg + delta_s
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c[{reg_idx+0}:{reg_idx+3}], temp_scale_qk, rst_c[{reg_idx+0}:{reg_idx+3}], delta_s')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c[{reg_idx+4}:{reg_idx+7}], temp_scale_qk, rst_c[{reg_idx+4}:{reg_idx+7}], delta_s')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c[{reg_idx+8}:{reg_idx+11}], temp_scale_qk, rst_c[{reg_idx+8}:{reg_idx+11}], delta_s')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c[{reg_idx+12}:{reg_idx+15}], temp_scale_qk, rst_c[{reg_idx+12}:{reg_idx+15}], delta_s')

  for mid in range(reg_m_block):
    reg_idx = mid * reg_n_block * 2
    wait_fence = 'w' if mid == 0 else '-'
    cvt_fence = 's' if mid == reg_m_block - 1 else '-'
    rst.append(f'[NwwwD---]    FOP.MOV.BST4 rst_c_softmax[{reg_idx+0}:{reg_idx+3}], rst_c[{reg_idx+0}:{reg_idx+3}]')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], rst_c[{reg_idx+4}:{reg_idx+7}]')
    rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], rst_c[{reg_idx+8}:{reg_idx+11}]')
    rst.append(f'[N--sD---]    FOP.MOV.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], rst_c[{reg_idx+12}:{reg_idx+15}]')


def main_loop(rst, zero_c=False, loop_name=None):
  assert loop_name is not None, 'only support main loop'
  rst.append(f'{loop_name}:')
  rst.append(f'[Nws-D---]    ASYNC.WAIT 1, bar_1_phase_id')

  rst.append(f'[N---Ds-S]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{qk_compute_suffix}, tce_q_desc.x0y0.{q_input_suffix}.{suffix_tce_q}, tce_key_desc.x0y0.{k_input_suffix}.{suffix_tce_key}, {first_tce_c_reg}, _')
  rst.append(f'[N---D--w]    CTRL.NOP')
  
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_1_phase_id, ConstI1, bar_1_phase_id')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 3')

  if ROWSUM_32:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[0], rst_c_softmax[0]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[4], rst_c_softmax[4]')
    if fast_exp:
      exp2_e2e(rst, 16, 16)
    else:
      rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[16], rst_c_softmax[16]')
  else:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[0].F16.E0, rst_c_softmax[0]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[2].F16.E0, rst_c_softmax[4]')
    if fast_exp:
      exp2_e2e(rst, 16, 16)
    else:
      rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[16].F16.E0, rst_c_softmax[16]')

  if with_softmax:
    rst.append(f'[N---D-s-]    AF32.EXP2.BST4 rst_c_softmax[18].F16.E0, rst_c_softmax[20]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[32].F16.E0, rst_c_softmax[32]')

  rst.append(f'[N---Ds-S]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{qk_compute_suffix}, tce_q_desc.x0y4.{q_input_suffix}.{suffix_tce_q}, tce_key_desc.x0y1.{k_input_suffix}.{suffix_tce_key}, {tce_c_reg}, _')
  if is_v_per_block_quant:
    rst.append(f'[N-s-D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST v_scale_reg[1], ConstF0.0000000001, v_scale_reg[1]')
    rst.append(f'[N-w-D-s-]    AF32.RCP v_scale_reg[1], v_scale_reg[1]')
  
  if with_softmax:
    rst.append(f'[N---D--w]    AF32.EXP2.BST4 rst_c_softmax[34].F16.E0, rst_c_softmax[36]')
    if fast_exp:
      exp2_e2e(rst, 48, 48)
    else:
      rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[48].F16.E0, rst_c_softmax[48]')
    rst.append(f'[N---D--s]    AF32.EXP2.BST4 rst_c_softmax[50].F16.E0, rst_c_softmax[52]')
  
  if with_softmax:
    rst.append(f'[N---D-w-]    CTRL.NOP')
    if is_v_per_block_quant:
      rst.append(f'[N---D---]    FOP.MUL v_scale_reg[0], v_scale_reg[0], v_scale_reg[1]')

    if SKIP_P_MUL:
      if rescale_threshold > 0:
        rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
        rst.append(f'[N--sD---]    FOP.CMP.LT_LZ p0, alpha_i_m0, ConstF{1}')
        rst.append(f'[N--wD---]    CTRL.BR.ALLP0T BB_no_scale_acc_row0')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[0:3], rst_acc[0:3], alpha_i_m0')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[4:7], rst_acc[4:7], alpha_i_m0')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[8:11], rst_acc[8:11], alpha_i_m0')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[12:15], rst_acc[12:15], alpha_i_m0')
        rst.append(f'BB_no_scale_acc_row0:')
      else:
        if is_v_per_block_quant:
          rst.append(f'[N-s-D---]    FOP.MUL.BST4 alpha_i_m[0:3], alpha_m[0:3], v_scale_reg0')
        else:
          rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[0:3], rst_acc[0:3], alpha_i_m0')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[4:7], rst_acc[4:7], alpha_i_m0')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[8:11], rst_acc[8:11], alpha_i_m0')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[12:15], rst_acc[12:15], alpha_i_m0')
      if rescale_threshold > 0:
        rst.append(f'[N--sD---]    FOP.CMP.LT_LZ p0, alpha_i_m1, ConstF{1}')
        rst.append(f'[N--wD---]    CTRL.BR.ALLP0T BB_no_scale_acc_row1')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[16:19], rst_acc[16:19], alpha_i_m1')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[20:23], rst_acc[20:23], alpha_i_m1')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[24:27], rst_acc[24:27], alpha_i_m1')
        rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[28:31], rst_acc[28:31], alpha_i_m1')
        rst.append(f'BB_no_scale_acc_row1:')
      else:
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[16:19], rst_acc[16:19], alpha_i_m1')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[20:23], rst_acc[20:23], alpha_i_m1')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[24:27], rst_acc[24:27], alpha_i_m1')
        rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[28:31], rst_acc[28:31], alpha_i_m1')
        if is_v_per_block_quant:
          # LOAD V scale
          pass
          rst.append(f'[N-s-D---]    INT.MUL stride_v_scale_temp.s32, seq_stride_v_scale.s32, ConstI{size_of_scale}.s32')

      rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_c_softmax[4].E4M3, rst_c_softmax[0].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[5].E4M3, rst_c_softmax[2].f16, 4')

      rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_c_softmax[20].E4M3, rst_c_softmax[16].f16, 4')
      rst.append(f'[Ns--D--w]    CVT.RTE.DENORM rst_c_softmax[21].E4M3, rst_c_softmax[18].f16, 4')

      rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_c_softmax[36].E4M3, rst_c_softmax[32].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[37].E4M3, rst_c_softmax[34].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[52].E4M3, rst_c_softmax[48].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[53].E4M3, rst_c_softmax[50].f16, 4')
    else:
      rst.append(f'[Nw--D---]    FOP.MUL.BST4 rst_c_softmax[4:5].f16, rst_c_softmax[0:1].f16, ConstF448')
      rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_c_softmax[6:7].f16, rst_c_softmax[2:3].f16, ConstF448')

      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[20:21].f16, rst_c_softmax[16:17].f16, ConstF448')
      rst.append(f'[N---D--w]    FOP.MUL.BST4 rst_c_softmax[22:23].f16, rst_c_softmax[18:19].f16, ConstF448')

      rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_c_softmax[36:37].f16, rst_c_softmax[32:33].f16, ConstF448')
      rst.append(f'[N-s-D---]    FOP.MUL.BST4 rst_c_softmax[38:39].f16, rst_c_softmax[34:35].f16, ConstF448')

      rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_c_softmax[52:53].f16, rst_c_softmax[48:49].f16, ConstF448')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[54:55].f16, rst_c_softmax[50:51].f16, ConstF448')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[4].E4M3, rst_c_softmax[4].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[5].E4M3, rst_c_softmax[6].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[20].E4M3, rst_c_softmax[20].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[21].E4M3, rst_c_softmax[22].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[36].E4M3, rst_c_softmax[36].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[37].E4M3, rst_c_softmax[38].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[52].E4M3, rst_c_softmax[52].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[53].E4M3, rst_c_softmax[54].f16, 4')

    if is_v_per_block_quant:
      pass
      # LOAD V scale
      rst.append(f'[N-w-D--s]    LSU.LD.2D v_scale_reg[0:1], v_scale[0:1], ldg_v_scale_offset, 4, 2, stride_v_scale_temp, _, v_scale[0]')
    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_c_softmax[4], LM[sts_p_offset0*1 + 0].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_c_softmax[20], LM[sts_p_offset1*1 + 0].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_c_softmax[36], LM[sts_p_offset2*1 + 0].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_c_softmax[52], LM[sts_p_offset3*1 + 0].U64, 16')

    if rescale_threshold > 0:
      rst.append(f'[N--sD---]    FOP.CMP.LT_LZ p0, alpha_i_m2, ConstF{1}')
      rst.append(f'[N--wD---]    CTRL.BR.ALLP0T BB_no_scale_acc_row2')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[32:35], rst_acc[32:35], alpha_i_m2')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[36:39], rst_acc[36:39], alpha_i_m2')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[40:43], rst_acc[40:43], alpha_i_m2')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[44:47], rst_acc[44:47], alpha_i_m2')
      rst.append(f'BB_no_scale_acc_row2:')
      rst.append(f'[N--sD---]    FOP.CMP.LT_LZ p0, alpha_i_m3, ConstF{1}')
      rst.append(f'[N--wD---]    CTRL.BR.ALLP0T BB_no_scale_acc_row3')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[48:51], rst_acc[48:51], alpha_i_m3')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[52:55], rst_acc[52:55], alpha_i_m3')
      rst.append(f'[N---D---] P0 FOP.MUL.BST4 rst_acc[56:59], rst_acc[56:59], alpha_i_m3')
      rst.append(f'[N--sD---] P0 FOP.MUL.BST4 rst_acc[60:63], rst_acc[60:63], alpha_i_m3')
      rst.append(f'BB_no_scale_acc_row3:')
    else:
      pass
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[32:35], rst_acc[32:35], alpha_i_m2')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[36:39], rst_acc[36:39], alpha_i_m2')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[40:43], rst_acc[40:43], alpha_i_m2')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[44:47], rst_acc[44:47], alpha_i_m2')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[48:51], rst_acc[48:51], alpha_i_m3')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[52:55], rst_acc[52:55], alpha_i_m3')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[56:59], rst_acc[56:59], alpha_i_m3')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_acc[60:63], rst_acc[60:63], alpha_i_m3')
    

  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---]    INT.ADD block_table_offset.s32, block_table_offset.s32, ConstI{size_of_int}.s32')
    rst.append(f'[Nws-D--s] P0 LSU.LD.2D next_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, block_table_addr[0]')

  rst.append(f'[Nws-D---]    ASYNC.WAIT 3, bar_3_phase_id')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_3_phase_id, ConstI1, bar_3_phase_id')

  if quant_mode == 1:
    rst.append(f'[Nww-Ds--]    LMA.RD.BST1 k_scale_col0_reg[0], LM[lds_k_scale_offset*1 + {0 * 32 * size_of_scale}].B128, {8 * size_of_scale}')
    rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col1_reg[0], LM[lds_k_scale_offset*1 + {1 * 4 * size_of_scale}].B128, {8 * size_of_scale}')

  if with_softmax:
    pass
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[8].F16.E0, rst_c_softmax[8]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[10].F16.E0, rst_c_softmax[12]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[24].F16.E0, rst_c_softmax[24]')
    rst.append(f'[N---D-s-]    AF32.EXP2.BST4 rst_c_softmax[26].F16.E0, rst_c_softmax[28]')

  rst.append(f'[N---Dw--]    CTRL.NOP')

  if QK_INT8:
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      cvt_fence = 's' if mid == reg_m_block - 1 else '-'
      wait_fence = 'w' if mid == 0 else '-'
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+0}].f32, rst_c[{reg_idx+0}].s32, 4')
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+4}].f32, rst_c[{reg_idx+4}].s32, 4')
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+8}].f32, rst_c[{reg_idx+8}].s32, 4')
      rst.append(f'[N--{cvt_fence}D---]    CVT.RTE rst_c[{reg_idx+12}].f32, rst_c[{reg_idx+12}].s32, 4')
  
  if quant_mode == 1:
    pass
    # mainloop
    # per_token_key_scale(rst)
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[0:3],   k_scale_col0_reg[0:3], rst_c[0:3]')   
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[16:19], k_scale_col0_reg[0:3], rst_c[16:19]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[32:35], k_scale_col0_reg[0:3], rst_c[32:35]')
    rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[48:51], k_scale_col0_reg[0:3], rst_c[48:51]')
    rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col2_reg[0], LM[lds_k_scale_offset*1 + {64 * size_of_scale}].B128, {8 * size_of_scale}')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[4:7],   k_scale_col1_reg[0:3], rst_c[4:7]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[20:23], k_scale_col1_reg[0:3], rst_c[20:23]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[36:39], k_scale_col1_reg[0:3], rst_c[36:39]')
    rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[52:55], k_scale_col1_reg[0:3], rst_c[52:55]')
    rst.append(f'[N---Ds--]    LMA.RD.BST1 k_scale_col3_reg[0], LM[lds_k_scale_offset*1 + {64 * size_of_scale + 4 * size_of_scale}].B128, {8 * size_of_scale}')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[8:11],  k_scale_col2_reg[0:3], rst_c[8:11]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[24:27], k_scale_col2_reg[0:3], rst_c[24:27]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[40:43], k_scale_col2_reg[0:3], rst_c[40:43]')
    rst.append(f'[N---Dw--]    FOP.MUL.BST4 rst_c[56:59], k_scale_col2_reg[0:3], rst_c[56:59]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[12:15], k_scale_col3_reg[0:3], rst_c[12:15]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[28:31], k_scale_col3_reg[0:3], rst_c[28:31]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c[44:47], k_scale_col3_reg[0:3], rst_c[44:47]')
    rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c[60:63], k_scale_col3_reg[0:3], rst_c[60:63]')

  
  # NO BN MASK
  if not SKIP_BN_MASK:
    # remain_kv_loop
    if with_causal:
      rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_kv_loop.s32, ConstI1.s32')
    else:
      rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')

    rst.append(f'[N-wwD---]    CTRL.BR.ALLP0T BB0_no_mov_c_softmax_bn_mask')
    if False:
      rst.append(f'[N-w-D---]    CTRL.BR pc_temp, mov_c_softmax_bn_mask@musarel32@dword')
    else:
      pass
      if not is_aligned:
        mov_rst_c_bn_mask(rst)
    rst.append(f'BB0_no_mov_c_softmax_bn_mask:')

  if with_causal:
    if is_causal_lower_right:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI3.s32')
    else:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI2.s32')
    rst.append(f'[NwwwD---]    CTRL.BR.ALLP0T BB0_no_mov_c_softmax_causal_mask')
    if False:
      rst.append(f'[Nww-D---]    CTRL.BR pc_temp, mov_c_softmax_causal_mask@musarel32@dword')
    else:
      mov_rst_c_causal_mask(rst)
    rst.append(f'BB0_no_mov_c_softmax_causal_mask:')
    rst.append(f'[Nws-D---]    FOP.ADD causal_remain, causal_remain, ConstF{nr_n_block}.neg')

  reduce_max(rst)

  if EMPTY_TCE:
    rst.append(f'[N---Ds-S]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{qk_compute_suffix}, tce_q_desc.x0y0.{q_input_suffix}.{suffix_tce_q}, tce_key_all_zero_desc.x0y0.{k_input_suffix}.{suffix_tce_key}, {tce_c_reg}, _')
    rst.append(f'[N---D--w]    CTRL.NOP')

  if with_softmax:
    pass
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[40].F16.E0, rst_c_softmax[40]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_softmax[42].F16.E0, rst_c_softmax[44]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[56].F16.E0, rst_c_softmax[56]')
    rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[58].F16.E0, rst_c_softmax[60]')

  rst.append(f'[N---D-ww]    CTRL.NOP')
  if is_v_per_block_quant:
    # update V scale offset
    rst.append(f'[N-s-D---]    INT.ADD ldg_v_scale_offset.s32, stride_v_scale_temp.s32, ldg_v_scale_offset.s32')
  rst.append(f'[N-s-D---]    ASYNC.ARRIVE phase_id, 2')
  if with_softmax:
    if SKIP_P_MUL:
      rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_c_softmax[6].E4M3, rst_c_softmax[8].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[7].E4M3, rst_c_softmax[10].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[22].E4M3, rst_c_softmax[24].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[23].E4M3, rst_c_softmax[26].f16, 4')

      rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_c_softmax[38].E4M3, rst_c_softmax[40].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[39].E4M3, rst_c_softmax[42].f16, 4')

      rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_c_softmax[54].E4M3, rst_c_softmax[56].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[55].E4M3, rst_c_softmax[58].f16, 4')
    else:
      rst.append(f'[Nw--D---]    FOP.MUL.BST4 rst_c_softmax[12:13].f16, rst_c_softmax[8:9].f16, ConstF448')
      rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_c_softmax[14:15].f16, rst_c_softmax[10:11].f16, ConstF448')

      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[28:29].f16, rst_c_softmax[24:25].f16, ConstF448')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[30:31].f16, rst_c_softmax[26:27].f16, ConstF448')

      rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_c_softmax[44:45].f16, rst_c_softmax[40:41].f16, ConstF448')
      rst.append(f'[N-s-D---]    FOP.MUL.BST4 rst_c_softmax[46:47].f16, rst_c_softmax[42:43].f16, ConstF448')

      rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_c_softmax[60:61].f16, rst_c_softmax[56:57].f16, ConstF448')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[62:63].f16, rst_c_softmax[58:59].f16, ConstF448')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[6].E4M3, rst_c_softmax[12].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[7].E4M3, rst_c_softmax[14].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[22].E4M3, rst_c_softmax[28].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[23].E4M3, rst_c_softmax[30].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[38].E4M3, rst_c_softmax[44].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[39].E4M3, rst_c_softmax[46].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[54].E4M3, rst_c_softmax[60].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[55].E4M3, rst_c_softmax[62].f16, 4')

    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_c_softmax[6], LM[sts_p_offset0*1 + 16384].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_c_softmax[22], LM[sts_p_offset1*1 + 16384].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_c_softmax[38], LM[sts_p_offset2*1 + 16384].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_c_softmax[54], LM[sts_p_offset3*1 + 16384].U64, 16')

  # FIXME(wuke): reg reuse with iglobal_key_ptr
  update_max(rst, rescale_threshold)
  
  # LOAD
  if is_kv_cache:
    # (wuke): move forward, next_page_id
    # (wuke): if remain_loop > 1
    # rst.append(f'[Nsw-D---]    INT.ADD block_table_offset.s32, block_table_offset.s32, ConstI{size_of_int}.s32')
    # rst.append(f'[Nws-D--s]    LSU.LD.2D cur_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, _')
    # using i:0-3 :  iglobal_key_ptr<0-1>, temp_key_prt<0-1>'
    #rst.append(f'[Ns--D---]    FOP.MOV cur_page_id, next_page_id')
    rst.append(f'[Nws-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, block_stride_k_cache.s32, next_page_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, nheads_stride_k_cache.s32, temp_key_prt.s64, head_kv_id.s32')
    s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')
  else:
    rst.append(f'[Nws-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr.s64, ldg_key_stride.s32')
  
  ### if remain_loop > 1
  rst.append(f'[Nsw-D---]    INT.ADD sts_key_switch.s32, sts_key_switch.neg.s32, ConstI0.s32')
  rst.append(f'[Nws-D---]    INT.ADD sts_key_offset0.s32, sts_key_switch.s32, sts_key_offset0.s32')
  rst.append(f'[Ns--D---]    INT.ADD sts_key_offset1.s32, sts_key_switch.s32, sts_key_offset1.s32')
  rst.append(f'[N-s-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')

  if True:
    rst.append(f'[Nww-D-s-] P0 LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 8, _, input_key_ptr[0] <.128B>')
    rst.append(f'[N--sD-s-] P0 LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')  
  # wait TME load V
  rst.append('; WAIT LMA FENCE')
  rst.append(f'[N---D--w]    CTRL.NOP')

  rst.append(f'[N-s-D---]    ASYNC.WAIT 2, bar_2_phase_id')  

  if quant_mode == 1:
    # LOAD NEXT Key scale
    # ldg_key_scale_stride_temp
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_key_scale_stride_temp.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_key_scale_stride_temp.s32, head_stride_k_scale.s32, ldg_key_scale_stride_temp.s32, head_id.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_key_scale_stride_temp.s32, ConstI{size_of_scale}.s32, ldg_key_scale_stride_temp.s32')
      rst.append(f'[NswwD---]    INT.ADD sl_k_scale_addr.s64, sl_k_scale_addr.s64, ldg_key_scale_stride_temp.s32')
    else:
      rst.append(f'[Nws-D---]    FOP.MOV ldg_key_scale_stride_temp, ConstI{nr_n_block * size_of_scale}')
      rst.append(f'[Nsw-D---]    INT.ADD sl_k_scale_addr.s64, sl_k_scale_addr.s64, ldg_key_scale_stride_temp.s32')

    rst.append(f'[NwswD---]    INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 FOP.MOV sts_k_scale_offset, lds_k_scale_offset')
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_key_scale')
    rst.append(f'[Nws-D---] P0 TME.LD.BLK.1D LM[sts_k_scale_offset+_], sl_k_scale_addr[0:1], tile_size_key_scale, BAR_ID=1 <.128B.SG_NONE_SS_256B_SL_256B>')


  rst.append(f'[N-wsD---]    FOP.MOV zero_init_sl, zero_init_ar')
  # TCE PV[0] compute [0-64]

  rst.append(f'[N--wDS-s]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y0.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y0.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, zero_init_sl')

  # FIXME(wuke): reg reuse with iglobal_key_ptr
  # update_max(rst, rescale_threshold)

  if with_softmax and rowsum_src_16bit:
    pass
    rst.append('; SOFTMAX REDUCE SUM 0-1')
    for mid in range(0, 2):
      fence = 'w' if mid == 0 else '-'
      reg_idx = mid * reg_n_block * 2
      # (wuke): E4M3 NOT SUPPORTED, use FP16
      rst.append(f'[N--{fence}Dw--]    FOP.ADD.BST4 sum_col1_m[0:3], rst_c_softmax[{reg_idx+8}:{reg_idx+9}].F16.E0, rst_c_softmax[{reg_idx+10}:{reg_idx+11}].F16.E0')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_col0_m[0:3], rst_c_softmax[{reg_idx}:{reg_idx+1}].F16.E0, rst_c_softmax[{reg_idx+2}:{reg_idx+3}].F16.E0')

      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_col0_m[0:3], sum_col1_m[0:3]')
      rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t0_m[0:1], sum_t0_m[0:1], sum_t0_m[2:3]')
      rst.append(f'[N---D---]    FOP.ADD sum_i_m{mid}, sum_t0_m[0], sum_t0_m[1]')

  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_2_phase_id, ConstI1, bar_2_phase_id')

  if True:
    rst.append(f'[Nws-D---]    INT.ADD sts_v_idx.s32, sts_v_idx.s32, sts_v_switch.s32')
    ### load v
    if is_kv_cache:
      rst.append(f'[N-swD---]    FOP.MOV tile_v_idxs[3], cur_page_id')
      rst.append(f'[N-w-D---]    FOP.MOV cur_page_id, next_page_id')
    else:
      rst.append(f'[N-swD---]    INT.ADD tile_v_idxs[{v_k_idx}].s32, ConstI{nr_n_block}.s32, tile_v_idxs[{v_k_idx}].s32')
    rst.append(f'[N-s-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
    rst.append(f'[N-s-D---] P0 ASYNC.ADD_TRANS 2, tile_size_v')
    rst.append(f'[N-wsD---] P0 TME.LD.4D sts_v_idx, v_desc_addr[0], tile_v_idxs[0], tile_v_dims[0], 2, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss_v}_{tme_load_sl_v}>')
  

  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 1')

  rst.append(f'[N---DS-s]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y4.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y1.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if with_softmax and rowsum_src_16bit:
    pass
    rst.append('; SOFTMAX REDUCE SUM 2-3')
    for mid in range(2, 4):
      fence = 'w' if mid == 0 else '-'
      reg_idx = mid * reg_n_block * 2
      # (wuke): E4M3 NOT SUPPORTED, use FP16
      rst.append(f'[N--{fence}D---]    FOP.ADD.BST4 sum_col1_m[0:3], rst_c_softmax[{reg_idx+8}:{reg_idx+9}].F16.E0, rst_c_softmax[{reg_idx+10}:{reg_idx+11}].F16.E0')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_col0_m[0:3], rst_c_softmax[{reg_idx}:{reg_idx+1}].F16.E0, rst_c_softmax[{reg_idx+2}:{reg_idx+3}].F16.E0')

      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_col0_m[0:3], sum_col1_m[0:3]')
      rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t0_m[0:1], sum_t0_m[0:1], sum_t0_m[2:3]')
      rst.append(f'[N---D---]    FOP.ADD sum_i_m{mid}, sum_t0_m[0], sum_t0_m[1]')
    
    if SKIP_T_ROW_SUM:
      pass
    else:
      rst.append(f'[N---D---]    FOP.SWPX.BST4 sum_t1_m[0:3], sum_i_m[0:3]')
      rst.append(f'[N---D---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_t1_m[0:3], sum_i_m[0:3]')
      rst.append(f'[N---D---]    FOP.SWPY.BST4 sum_t1_m[0:3], sum_t0_m[0:3]')
      rst.append(f'[N--sD---]    FOP.ADD.BST4 sum_t0_m[0:3], sum_t1_m[0:3], sum_t0_m[0:3]')

      for mid in range(reg_m_block):
        fence_s = 's' if mid == reg_m_block-1 else '-'
        fence = 'w' if mid == 0 else fence_s
        rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY sum_t1_m{mid}, sum_t0_m{mid}, 4, 31')
      rst.append(f'[N--wD---]    FOP.ADD.BST4 sum_i_m[0:3], sum_t1_m[0:3], sum_t0_m[0:3]')
    

    rst.append(f'[N--sD---]    FOP.FMA.BST4 lse_m[0:3], lse_m[0:3], old_alpha_m[0:3], sum_i_m[0:3]')
  
  ## mainloop sub max
  if quant_mode == 1 or quant_mode == 3 or quant_mode == 4:
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      cvt_fence = 's' if mid == reg_m_block - 1 else '-'
      wait_fence = 'w' if mid == 0 else '-'
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+0}:{reg_idx+3}], q_scale_reg{mid}, rst_c[{reg_idx+0}:{reg_idx+3}], old_max_m{mid}.neg')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], q_scale_reg{mid}, rst_c[{reg_idx+4}:{reg_idx+7}], old_max_m{mid}.neg')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], q_scale_reg{mid}, rst_c[{reg_idx+8}:{reg_idx+11}], old_max_m{mid}.neg')
      rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], q_scale_reg{mid}, rst_c[{reg_idx+12}:{reg_idx+15}], old_max_m{mid}.neg')
  elif quant_mode == 0 or quant_mode == 2 or quant_mode == 5 or quant_mode == 6 or quant_mode == 7 or quant_mode == 8:
    rst.append(f'[N---D---]    FOP.MUL i_scale_qk, q_scale_reg, k_scale_reg')
    rst.append(f'[Ns--D---]    FOP.MUL i_scale_qk, i_scale_qk, rln2_scale')
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      cvt_fence = 's' if mid == reg_m_block - 1 else '-'
      wait_fence = 'w' if mid == 0 else '-'
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+0}:{reg_idx+3}], i_scale_qk, rst_c[{reg_idx+0}:{reg_idx+3}], old_max_m{mid}.neg')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], i_scale_qk, rst_c[{reg_idx+4}:{reg_idx+7}], old_max_m{mid}.neg')
      rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], i_scale_qk, rst_c[{reg_idx+8}:{reg_idx+11}], old_max_m{mid}.neg')
      rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], i_scale_qk, rst_c[{reg_idx+12}:{reg_idx+15}], old_max_m{mid}.neg')
  else:
    pass
  
  # mainloop load next key scale
  if is_key_per_block_128_quant:
    ## quant_mode == 2 or quant_mode == 3 or quant_mode == 7 or quant_mode == 8:
    ## main_loop
    ## per-block128 key scale
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
      # rst.append(f'[Nws-D---]    INT.MUL stride_k_scale_temp.s32, page_stride_k_scale.s32, ConstI{1}.s32')
      # rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI4.s32, ldg_k_scale_offset.s32')
    else:
      # stride = seq_stride_k_scale * ConstI{size_of_scale}
      rst.append(f'[Nws-D---]    INT.MUL stride_k_scale_temp.s32, seq_stride_k_scale.s32, ConstI{size_of_scale}.s32')
      rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
    rst.append(f'[NwwwDs--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')
  elif quant_mode == 4 or quant_mode == 5 or quant_mode == 6:
    ## main_loop
    ## per-block16 key scale
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
      rst.append(f'[Nws-D---]    BIT.LUT.AND stride_k_scale_temp, ConstI7, tid_in_warp')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, page_stride_k_scale.s32, ldg_k_scale_offset.s32, stride_k_scale_temp.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
    else:
      rst.append(f'[Nws-D---]    FOP.MOV stride_k_scale_temp, ConstI{8 * size_of_scale}')
      rst.append(f'[Nsw-D---]    INT.MUL stride_k_scale_temp.s32, seq_stride_k_scale.s32, stride_k_scale_temp.s32')
      rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
    rst.append(f'[NwwwDs--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')    
  else:
    pass

  rst.append(f'[N-s-D---]    INT.ADD tce_v_desc.s32, sts_v_switch.s32, tce_v_desc.s32')
  rst.append(f'[N-s-D---]    INT.ADD tce_key_desc.s32, sts_key_switch.s32, tce_key_desc.s32')
  rst.append(f'[Nsw-D---]    INT.ADD sts_v_switch.s32, sts_v_switch.neg.s32, ConstI0.s32')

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
  # ph1 tce only support ss_256B
  # assert(swizzle_stride > swizzle_sector_sz && swizzle_stride <= swizzle_line_sz)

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
  tce_c_reg =  '_' if zero_c else f'rst_c{reg_c_layout}.{qk_compute_suffix}'
  tce_acc_reg = '_' if zero_acc else f'rst_acc{reg_acc_layout}.{compute_suffix}'
  ### NOTE: use shmem sync fence for TCE sync all warps
  rst.append(f'[N---D---]    CTRL.SETIPFMODE 3')
  if is_persistence:
    rst.append(f'[N---D---]    FOP.MOV persistent_loop, ConstI0')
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
  rst.append(f'[Ns--D---]    FOP.MOV bar_3_phase_id, ConstI0')
  if is_persistence:
    # rst.append('PERSISTENCE_LOOP:')
    get_block_idx(rst)

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, head_id.u32')
  rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR head_kv_id, head_group_sft, temp_div[1]')
  rst.append(f'[Nsw-D---]    INT.BYP.PRB head_kv_id.s32, head_id.s32, head_kv_id.s32.BYP0, p0')

  rst.append(f'[N---D---]    BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')
  rst.append(f'[N---D---]    BIT.ROT.LSR squad_idx, ConstI7, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
  rst.append(f'[Ns--D---]    INT.MUL tile_m.s32, ConstI{nr_m_block}.s32, blkm_id.s32')

  if True:
    # tid_in_warp // 8 + warp_idx % 4 * 4
    rst.append(f'[Nws-D---]    BIT.ROT.LSR temp_tme0, ConstI3, tid_in_warp')
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp_tme1, ConstI2, ConstI3, warp_idx')
    rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp_tme0.s32, temp_tme1.s32')

  if is_kv_cache:
    rst.append(f'[Nws-D---]    FOP.MOV seqlen_k_offset, ConstI0')
    rst.append(f'[N-wwD--s]    LSU.LD.2D actual_seqlen_k, cache_seqlens_addr[0:1], seqlen_k_offset, 4, 1, _, _, _')
    rst.append(f'[Nws-D---]    INT.MUL block_table_offset.s32, batch_stride_block_table.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MUL block_table_offset.s32, ConstI{size_of_int}.s32, block_table_offset.s32')
    rst.append(f'[Nws-D--s]    LSU.LD.2D cur_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, block_table_addr[0]')

  # rst.append(f'[N---D--w]    CTRL.NOP')
  # store_debug(rst, "cur_page_id")

  #### TME load Q
  rst.append(f'[N---D---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')
  if is_kv_cache:
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[0], ConstI0')
    rst.append(f'[Nw--D---]    FOP.MOV tile_q_idxs[1], head_id')
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], tile_m')
    rst.append(f'[N--sD---]    FOP.MOV tile_q_idxs[3], batch_id')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_k_idx}], ConstI0')
    rst.append(f'[Nw--D---]    FOP.MOV tile_q_idxs[{q_m_idx}], tile_m')
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], head_id')
    rst.append(f'[N--sD---]    FOP.MOV tile_q_idxs[3], batch_id')
  
  rst.append(f'[Ns--D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
  # warp_idx 0 and 1 -> TME LOAD
  # warp_idx 0 -> [0, nr_k_block]
  # warp_idx 1 -> [nr_k_block, nr_hdim_block]
  rst.append(f'[N-s-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[NswwD---] P0 INT.ADD sts_q_idx.s32, ConstI{nr_m_block * nr_k_block * io_dtype.bits//8}.s32, sts_q_idx.s32')
  rst.append(f'[Nsw-D---] P0 INT.ADD tile_q_idxs[{q_k_idx}].s32, ConstI{nr_k_block}.s32, tile_q_idxs[{q_k_idx}].s32')
  rst.append(f'[Nws-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_q')
  rst.append(f'[Nws-D---] P0 TME.LD.4D sts_q_idx, q_desc_addr[0], tile_q_idxs[0], tile_q_dims[0], 1, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss_q}_{tme_load_sl_q}>')

  #### LDLMS load key
  if is_kv_cache:  # [num_blocks, page_block_size=128, nheads_kv, headdim=128]
    rst.append(f'[N---D--w]    CTRL.NOP')
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, block_stride_k_cache.s32, cur_page_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, nheads_stride_k_cache.s32, temp_key_prt.s64, head_kv_id.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, batch_stride_k.s32, batch_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, head_stride_k.s32, temp_key_prt.s64, head_kv_id.s32')
  s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{key_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')

  # ldg_key_tx = 0-3
  # ldg_key_ty = 0-127
  fc = AutoNFence('ws')
  rst.append(f'[Nws-D---]    BIT.AND.LSL ldg_key_tx, ConstI4, ConstI3, threadIdx_x')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR ldg_key_ty, ConstI2, threadIdx_x')
  # ldg_key_ty = ((ty % 64) * 8) // 64 + ((ty % 64) * 8) % 64 + ty / 64 * 64
  # ldg_key_offset0 = ldg_key_ty * seq_stride_k + ldg_key_tx
  rst.append(f'[Nws-D---]    BIT.AND.LSL init_temp, ConstI3, ConstI63, ldg_key_ty')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR ldg_key_ty_temp0, ConstI6, init_temp')
  rst.append(f'[Nws-D---]    BIT.LUT.AND ldg_key_ty_temp1, ConstI63, init_temp')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR init_temp, ConstI6, ldg_key_ty')
  rst.append(f'[Nws-D---]    BIT.ROT.LSL init_temp, ConstI6, init_temp')
  rst.append(f'[Nsw-D---]    INT.ADD ldg_key_ty_temp0.s32, ldg_key_ty_temp0.s32, ldg_key_ty_temp1.s32')
  rst.append(f'[Nws-D---]    INT.ADD ldg_key_ty_temp0.s32, ldg_key_ty_temp0.s32, init_temp.s32')

  if is_kv_cache:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset0.s32, page_stride_k_cache.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MADD ldg_key_base_offset0.s32, seq_stride_k.s32, ldg_key_tx.s32, ldg_key_ty_temp0.s32')

  rst.append(f'[Nws-D---]    INT.MADD sts_key_base_offset.s32, ConstI{nr_k_block}.s32, ldg_key_tx.s32, ldg_key_ty.s32')
  rst.append(f'[Nsw-D---]    INT.ADD sts_key_base_offset.s32, ConstI{lm_k_base}.s32, sts_key_base_offset.s32')

  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_key_base_offset')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_key_base_offset, xor_temp, sts_key_base_offset')

  rst.append(f'[Nws-D---]    INT.ADD sts_key_offset1.s32, ConstI{1 * 128 * nr_k_block * key_dtype.bits//8}.s32, sts_key_base_offset.s32')

  rst.append(f'[N-s-D---]    FOP.MOV sts_key_offset0, sts_key_base_offset')
  rst.append(f'[N-w-D---]    FOP.MOV sts_key_switch, ConstI{half_shmem_k_size}')
  rst.append(f'[N-s-D---]    FOP.MOV sts_v_switch, ConstI{half_shmem_v_size}')

  
  # pre load
  rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 8, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')

  if EMPTY_TCE:
    rst.append(f'[Ns--D---]    FOP.MOV.BST4 rst_c[0], ConstF0')
    rst.append(f'[Nw--D--s]    LMA.WR.BST1 rst_c[0], LM[sts_key_offset0*1+65536].B128, 16')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_c[0], LM[sts_key_offset1*1+65536].B128, 16')

  #### (wuke): check sts_p_offset
  # ori_sts(temp_tme2) = (tid_in_warp // 8 + warp_idx % 4 * 4) * nr_k_block + (tid_in_warp % 8) * 8 + squad_idx * squad_block_m * nr_k_block
  rst.append(f'[Nsw-D---]    INT.MUL temp0.s32, ConstI{nr_k_block}.s32, reg_m_idx_base.s32')
  rst.append(f'[Nws-D---]    BIT.AND.LSL temp1, ConstI3, ConstI7, tid_in_warp')
  rst.append(f'[Nsw-D---]    INT.ADD temp0.s32, temp0.s32, temp1.s32')
  # rst.append(f'[Nws-D---]    BIT.ROT.LSL temp_tme2,  ConstI{lg_input_dtype_size}, temp_tme2')
  rst.append(f'[Nsw-D---]    INT.MADD temp0.s32, ConstI{squad_m_block * nr_k_block}.s32, temp0.s32, squad_idx.s32')

  # TODO(wuke): save sts_p_offset1-3
  rst.append(f'[Nws-D---]    INT.ADD sts_p_offset0.s32, ConstI{0 * 16 * nr_k_block}.s32, temp0.s32')
  rst.append(f'[Nsw-D---]    INT.ADD sts_p_offset1.s32, ConstI{1 * 16 * nr_k_block}.s32, temp0.s32')
  rst.append(f'[Nws-D---]    INT.ADD sts_p_offset2.s32, ConstI{2 * 16 * nr_k_block}.s32, temp0.s32')
  rst.append(f'[Nsw-D---]    INT.ADD sts_p_offset3.s32, ConstI{3 * 16 * nr_k_block}.s32, temp0.s32')

  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset0')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset0, xor_temp, sts_p_offset0')
  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset1')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset1, xor_temp, sts_p_offset1')
  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset2')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset2, xor_temp, sts_p_offset2')
  rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset3')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset3, xor_temp, sts_p_offset3')

  if is_persistence:
    pass
    rst.append('PERSISTENCE_LOOP:')
  
  # Quantization mode, default to 0.
  #         0: q_per_tensor, k_per_tensor, v_per_tensor
  #         1: q_per_token, k_per_token, v_per_channel
  #         2: q_per_block128, k_per_block128, v_per_channel
  #         3: q_per_token, k_per_block128, v_per_channel
  #         4: q_per_token, k_per_block16, v_per_channel
  #         5: q_per_block64, k_per_block16, v_per_channel
  #         6: q_per_block128, k_per_block16, v_per_channel
  #         7: q_per_block128, k_per_block128, v_per_block128
  
  # per-tensor
  if quant_mode == 0:
    q_per_tensor_scale_load(rst)
    key_per_tensor_scale_load(rst)

  # q scale load 
  if quant_mode == 1 or quant_mode == 3 or quant_mode == 4:
    q_per_token_scale_load(rst)
  if is_q_per_block_128_quant or quant_mode == 5 :
    q_per_block_scale_load(rst, quant_mode)

  # key scale load
  if quant_mode == 1:
    key_per_token_scale_load(rst)
  if is_key_per_block_128_quant:
    key_per_block128_scale_load(rst)
  if quant_mode == 4 or quant_mode == 5 or quant_mode == 6:
    key_per_block16_scale_load(rst)
  if True:
    if is_kv_cache:
      rst.append(f'[N-s-D---]    INT.ADD remain_loop.s32, actual_seqlen_k.s32, ConstI{nr_n_block-1}.s32')
    else:
      rst.append(f'[N-s-D---]    INT.ADD remain_loop.s32, seq_kv_len.s32, ConstI{nr_n_block-1}.s32')
    
    rst.append(f'[Nsw-D---]    BIT.ROT.LSR remain_loop, ConstI{lg2_nr_n_block}, remain_loop')
    if with_causal:
      rst.append(f'[Nws-D---]    INT.ADD remain_kv_loop.s32, ConstI0.s32, remain_loop.s32')
      rst.append(f'[Nws-D---]    INT.ADD init_temp.s32, ConstI{nr_m_block}.s32, tile_m.s32')
      if is_causal_lower_right:
        if is_kv_cache:
          rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, actual_seqlen_k.s32, init_temp.s32')
        else:
          rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, seq_kv_len.s32, init_temp.s32')
        rst.append(f'[Nws-D---]    INT.ADD init_temp.s32, seq_q_len.neg.s32, init_temp.s32')
        rst.append(f'[Nsw-D---]    INT.BYP.TG p0, ConstI{nr_n_block}.s32, init_temp.s32')
        rst.append(f'[Nws-D---] P0 FOP.MOV init_temp, ConstI{nr_n_block}')
        rst.append(f'[Nsw-D---]    INT.ADD init_temp.s32, ConstI{nr_n_block-1}.s32, init_temp.s32')      
      
      rst.append(f'[Nsw-D---]    BIT.ROT.LSR init_temp, ConstI{lg2_nr_n_block}, init_temp')
      rst.append(f'[Nws-D---]    INT.BYP.TL p0, init_temp.s32, remain_kv_loop.s32') 
      rst.append(f'[Nsw-D---]    INT.BYP.PRB remain_loop.s32, init_temp.s32, remain_kv_loop.s32.BYP0, p0')

  if is_kv_cache:
    rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---]    INT.ADD block_table_offset.s32, block_table_offset.s32, ConstI{size_of_int}.s32')
    rst.append(f'[Nws-D--s] P0 LSU.LD.2D next_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, block_table_addr[0]')


  # rst.append(f'[N---D--w]    CTRL.NOP')
  # store_debug(rst, "next_page_id")

  # (tid % 8) * 8
  rst.append(f'[Nws-D---]    BIT.AND.LSL temp_tme1, ConstI3, ConstI7, tid_in_warp')  # n_idx of seq_len_kv, tile_n = 0 now
  if with_causal:
    # (tid_in_warp // 8 + warp_idx % 4 * 4)
    # FP8 reuse R23
    # rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, tile_m.s32, reg_m_idx_base.s32')
    rst.append(f'[Nws-D---]    INT.MADD causal_remain.s32, ConstI{squad_m_block}.s32, causal_remain.s32, squad_idx.s32')
    rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, causal_remain.s32, temp_tme1.neg.s32')
    if is_causal_lower_right:
      if is_kv_cache:
        rst.append(f'[Nws-D---]    INT.ADD causal_remain.s32, actual_seqlen_k.s32, causal_remain.s32')
      else:
        rst.append(f'[Nws-D---]    INT.ADD causal_remain.s32, seq_kv_len.s32, causal_remain.s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_remain.s32, seq_q_len.neg.s32, causal_remain.s32')
    rst.append(f'[Nws-D---]    CVT.RTE causal_remain.F32, causal_remain.S32, 1')
    rst.append(f'[Nsw-D---]    FOP.ADD causal_remain, causal_remain, ConstF1')

  rst.append(f'[N---Dw--]    CTRL.NOP')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 1')

  rst.append(f'[Nw--D---]    FOP.MOV tce_q_desc, ConstI{TCE.tce_lms_desc(lm_q_base, nr_k_block*io_dtype.bits//8, tce_load_sg_q)}')
  rst.append(f'[N---D---]    FOP.MOV tce_key_desc, ConstI{TCE.tce_lms_desc(lm_k_base, nr_k_block*io_dtype.bits//8, tce_load_sg_key)}')
  if EMPTY_TCE:
    rst.append(f'[N---D---]    FOP.MOV tce_key_all_zero_desc, ConstI{TCE.tce_lms_desc(lm_k_all0_base, nr_k_block*io_dtype.bits//8, tce_load_sg_key)}')
  rst.append(f'[N---D---]    FOP.MOV tce_p_desc, ConstI{TCE.tce_lms_desc(lm_qk_base, nr_k_block*io_dtype.bits//8, tce_load_sg_p)}')
  rst.append(f'[Nsw-D---]    FOP.MOV tce_v_desc, ConstI{TCE.tce_lms_desc(lm_v_base, nr_hdim_block*io_dtype.bits//8, tce_load_sg_v)}')

  rst.append(f'[N-s-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-s-D---]    FOP.MOV sts_v_idx, ConstI{lm_v_base}')
  if is_kv_cache: # [num_blocks, page_block_size=128, nheads_kv, headdim=128]
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[0], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[1], head_kv_id')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[2], ConstI0')
    rst.append(f'[N-s-D---]    FOP.MOV tile_v_idxs[3], cur_page_id')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[{v_k_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[{v_n_idx}], ConstI0')
    rst.append(f'[N---D---]    FOP.MOV tile_v_idxs[2], head_kv_id')
    rst.append(f'[N-s-D---]    FOP.MOV tile_v_idxs[3], batch_id')
  if is_v_per_block_quant:
    v_per_block_scale_offset(rst)
  rst.append(f'[N---D---]    FOP.MOV zero_init_ar, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV.BST4 lse_m[0:3], ConstF0')
  rst.append(f'[N---D---]    FOP.MOV.BST4 old_max_m[0:3], ConstX{neginf_float}')
  if is_kv_cache:
    rst.append(f'[N-w-D---] P0 INT.ADD tile_v_idxs[2].s32, ConstI{nr_k_block}.s32, tile_v_idxs[2].s32')
  else:
    rst.append(f'[N-w-D---] P0 INT.ADD tile_v_idxs[{v_k_idx}].s32, ConstI{nr_k_block}.s32, tile_v_idxs[{v_k_idx}].s32')
  rst.append(f'[N--sD---] P0 INT.ADD sts_v_idx.s32, ConstI{nr_k_block * nr_n_block * io_dtype.bits//8}.s32, sts_v_idx.s32')
  rst.append(f'[Nws-D---]    INT.MADD tce_q_desc.s32, ConstI{squad_m_block * nr_k_block * io_dtype.bits // 8}.s32, tce_q_desc.s32, squad_idx.s32')
  rst.append(f'[Nsw-D---]    INT.MADD tce_p_desc.s32, ConstI{squad_m_block * nr_k_block * io_dtype.bits // 8}.s32, tce_p_desc.s32, squad_idx.s32')

  if is_kv_cache:
    # (wuke): move forward, next_page_id
    # (wuke): if remain_loop > 1
    # rst.append(f'[Nsw-D---]    INT.ADD block_table_offset.s32, block_table_offset.s32, ConstI{size_of_int}.s32')
    # rst.append(f'[Nws-D--s]    LSU.LD.2D cur_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, _')
    rst.append(f'[N---D--w]    CTRL.NOP')
    rst.append(f'[Ns--D---]    FOP.MOV cur_page_id, next_page_id')
    rst.append(f'[Nws-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')
    rst.append(f'[Nsw-D---]    INT.MUL temp_key_prt.s64, block_stride_k_cache.s32, cur_page_id.s32')
    rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, nheads_stride_k_cache.s32, temp_key_prt.s64, head_kv_id.s32')
    s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{input_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
    rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')    
  else:
    rst.append(f'[N--wD---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr.s64, ldg_key_stride.s32')
  rst.append(f'[N-w-D---]    INT.ADD sts_key_offset0.s32, sts_key_offset0.s32, sts_key_switch.s32')
  rst.append(f'[N--sD---]    INT.ADD sts_key_offset1.s32, sts_key_offset1.s32, sts_key_switch.s32')
  rst.append(f'[Nws-D---]    ASYNC.WAIT 1, bar_1_phase_id')
  rst.append(f'[N---D---]    ASYNC.SYNC')
  
  # TCE first QK(0) 64x128x64
  rst.append(f'[N-w-D-sS]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{qk_compute_suffix}, tce_q_desc.x0y0.{q_input_suffix}.{suffix_tce_q}, tce_key_desc.x0y0.{k_input_suffix}.{suffix_tce_key}, {first_tce_c_reg}, _')
  
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_1_phase_id, ConstI1, bar_1_phase_id')

  ### if remain_loop > 1
  rst.append(f'[N-swD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[N-wwDs--] P0 LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 8, _, input_key_ptr[0] <.128B>')
  rst.append(f'[N--sDs--] P0 LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
  ### Load V
  rst.append(f'[N-wsD---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
  rst.append(f'[N-swD---] P0 ASYNC.ADD_TRANS 2, tile_size_v')
  rst.append(f'[NwwsD---] P0 TME.LD.4D sts_v_idx, v_desc_addr[0], tile_v_idxs[0], tile_v_dims[0], 2, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss_v}_{tme_load_sl_v}>')
  
  init_bn_mask(rst)

  # WAIT TCE SYNC FENCE
  rst.append(f'[N---D-ww]    CTRL.NOP') # FIXME(wuke): remove w

  rst.append(f'[N-w-D-sS]    TCE.SQMMA.M{squad_m_block}N{squad_n_block}K{nr_k_block} rst_c{reg_c_layout}.{qk_compute_suffix}, tce_q_desc.x0y4.{q_input_suffix}.{suffix_tce_q}, tce_key_desc.x0y1.{k_input_suffix}.{suffix_tce_key}, {tce_c_reg}, _')
  
  # WAIT TCE SYNC FENCE
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N-wsD---]    INT.ADD tce_key_desc.s32, sts_key_switch.s32, tce_key_desc.s32')

  rst.append(f'[N---D-w-]    CTRL.NOP')


  if QK_INT8:
    for mid in range(reg_m_block):
      reg_idx = mid * reg_n_block * 2
      cvt_fence = 's' if mid == reg_m_block - 1 else '-'
      wait_fence = 'w' if mid == 0 else '-'
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+0}].f32, rst_c[{reg_idx+0}].s32, 4')
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+4}].f32, rst_c[{reg_idx+4}].s32, 4')
      rst.append(f'[N---D---]    CVT.RTE rst_c[{reg_idx+8}].f32, rst_c[{reg_idx+8}].s32, 4')
      rst.append(f'[N--{cvt_fence}D---]    CVT.RTE rst_c[{reg_idx+12}].f32, rst_c[{reg_idx+12}].s32, 4')

  if quant_mode == 1:
    pass
    # not mainloop_
    per_token_key_scale(rst)

  if not SKIP_BN_MASK:
    if with_causal:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_kv_loop.s32, ConstI1.s32')
    else:
      rst.append(f'[NswwD---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    
    rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T BN_MASK_END')
    if not is_aligned:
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
    rst.append(f'[N-s-D---]    FOP.ADD causal_remain, causal_remain, ConstF{nr_n_block}.neg')
  else:
    pass
    if False:
      for mid in range(reg_m_block):
        reg_idx = mid * reg_n_block * 2
        rst.append(f'[N--wD---]    FOP.MOV.BST4 rst_c[{reg_idx + 0}], ConstX{neginf_float}')
        rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c[{reg_idx + 4}], ConstX{neginf_float}')
        rst.append(f'[N---D---]    FOP.MOV.BST4 rst_c[{reg_idx + 8}], ConstX{neginf_float}')
        rst.append(f'[N--sD---]    FOP.MOV.BST4 rst_c[{reg_idx + 12}], ConstX{neginf_float}')
      rst.append(f'[N-swD---]    INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32')
      rst.append(f'[N-wsD---]  P0  FOP.MOV rst_c0, ConstF0')
      rst.append(f'[N-swD---]    INT.BYP.TE p0, threadIdx_x.s32, ConstI8.s32')
      rst.append(f'[N-wsD---]  P0  FOP.MOV.BST2 rst_c0, ConstF0')

  if with_softmax:
    reduce_max(rst)
    update_max(rst)
    # sub max
    if quant_mode == 1 or quant_mode == 3 or quant_mode == 4:
      for mid in range(reg_m_block):
        reg_idx = mid * reg_n_block * 2
        cvt_fence = 's' if mid == reg_m_block - 1 else '-'
        wait_fence = 'w' if mid == 0 else '-'
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+0}:{reg_idx+3}], q_scale_reg{mid}, rst_c[{reg_idx+0}:{reg_idx+3}], old_max_m{mid}.neg')
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], q_scale_reg{mid}, rst_c[{reg_idx+4}:{reg_idx+7}], old_max_m{mid}.neg')
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], q_scale_reg{mid}, rst_c[{reg_idx+8}:{reg_idx+11}], old_max_m{mid}.neg')
        rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], q_scale_reg{mid}, rst_c[{reg_idx+12}:{reg_idx+15}], old_max_m{mid}.neg')
    else:
      assert quant_mode == 0 or quant_mode == 2 or quant_mode == 5 or quant_mode == 6 or quant_mode == 7 or quant_mode == 8, "q and key use one reg scale"
      # store_debug(rst, "k_scale_reg")
      rst.append(f'[N---D---]    FOP.MUL i_scale_qk, q_scale_reg, k_scale_reg')
      rst.append(f'[Ns--D---]    FOP.MUL i_scale_qk, i_scale_qk, rln2_scale')
      for mid in range(reg_m_block):
        reg_idx = mid * reg_n_block * 2
        cvt_fence = 's' if mid == reg_m_block - 1 else '-'
        wait_fence = 'w' if mid == 0 else '-'
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+0}:{reg_idx+3}], i_scale_qk, rst_c[{reg_idx+0}:{reg_idx+3}], old_max_m{mid}.neg')
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+4}:{reg_idx+7}], i_scale_qk, rst_c[{reg_idx+4}:{reg_idx+7}], old_max_m{mid}.neg')
        rst.append(f'[N---D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+8}:{reg_idx+11}], i_scale_qk, rst_c[{reg_idx+8}:{reg_idx+11}], old_max_m{mid}.neg')
        rst.append(f'[N--{cvt_fence}D---]    FOP.FMA.BST4 rst_c_softmax[{reg_idx+12}:{reg_idx+15}], i_scale_qk, rst_c[{reg_idx+12}:{reg_idx+15}], old_max_m{mid}.neg')
  else:
    c_softmax_init(rst)

  # preload mainloop scale
  if quant_mode == 1:
    ## preload
    ## per-token key scale
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_key_scale_stride_temp.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_key_scale_stride_temp.s32, head_stride_k_scale.s32, ldg_key_scale_stride_temp.s32, head_kv_id.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_key_scale_stride_temp.s32, ConstI{size_of_scale}.s32, ldg_key_scale_stride_temp.s32')
      rst.append(f'[NswwD---]    INT.ADD sl_k_scale_addr.s64, sl_k_scale_addr.s64, ldg_key_scale_stride_temp.s32')
    else:
      rst.append(f'[Nws-D---]    FOP.MOV ldg_key_scale_stride_temp, ConstI{nr_n_block * size_of_scale}')
      rst.append(f'[Nsw-D---]    INT.ADD sl_k_scale_addr.s64, sl_k_scale_addr.s64, ldg_key_scale_stride_temp.s32')
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 FOP.MOV sts_k_scale_offset, lds_k_scale_offset')
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_key_scale')
    rst.append(f'[Nws-D---] P0 TME.LD.BLK.1D LM[sts_k_scale_offset+_], sl_k_scale_addr[0:1], tile_size_key_scale, BAR_ID=1 <.128B.SG_NONE_SS_256B_SL_256B>')
  elif quant_mode == 2 or quant_mode == 3 or quant_mode == 7 or quant_mode == 8:
    ## preload
    ## per-block128 key scale
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
      # rst.append(f'[Nws-D---]    INT.MUL stride_k_scale_temp.s32, page_stride_k_scale.s32, ConstI{1}.s32')
      # rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
    else:
      rst.append(f'[Nws-D---]    INT.MUL stride_k_scale_temp.s32, seq_stride_k_scale.s32, ConstI{size_of_scale}.s32')
      rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
    rst.append(f'[NwwwDs--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')
  elif quant_mode == 4 or quant_mode == 5 or quant_mode == 6:
    ## preload
    ## per-block16 key scale
    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, block_stride_k_scale.s32, cur_page_id.s32')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, head_stride_k_scale.s32, ldg_k_scale_offset.s32, head_kv_id.s32')
      rst.append(f'[Nws-D---]    BIT.LUT.AND stride_k_scale_temp, ConstI7, tid_in_warp')
      rst.append(f'[Nsw-D---]    INT.MADD ldg_k_scale_offset.s32, page_stride_k_scale.s32, ldg_k_scale_offset.s32, stride_k_scale_temp.s32')
      rst.append(f'[Nws-D---]    INT.MUL ldg_k_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_k_scale_offset.s32')
    else:
      rst.append(f'[Nws-D---]    FOP.MOV stride_k_scale_temp, ConstI{8 * size_of_scale}')
      rst.append(f'[Nsw-D---]    INT.MUL stride_k_scale_temp.s32, seq_stride_k_scale.s32, stride_k_scale_temp.s32')
      rst.append(f'[Nsw-D---]    INT.ADD ldg_k_scale_offset.s32, stride_k_scale_temp.s32, ldg_k_scale_offset.s32')
    rst.append(f'[NwwwDs--]    LSU.LD.2D k_scale_reg, k_scale[0:1], ldg_k_scale_offset, 4, 1, _, _, k_scale[0]')    
  else:
    pass

  # rst.append(f'[N---Dw--]    CTRL.NOP')
  # store_debug(rst, "k_scale_reg")

  rst.append(f'[N---Dw--]    CTRL.NOP')
  # rst.append(f'[Nws-D---]    INT.BYP.TNE p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 1')

  rst.append(f'[N--sD---]    FOP.ADD bn_mask, bn_mask, ConstF{nr_n_block}.neg')
  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  if with_causal:
    rst.append(f'[Nsw-D---]    INT.ADD remain_kv_loop.s32, ConstI1.neg.s32, remain_kv_loop.s32')
  rst.append(f'[NwswD-w-]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F LAST_LOOP')

  # !!!!!!!!!!!!!!!!!!!!!!!!!!MAIN LOOP!!!!!!!!!!!!!!!!!!!!!!!!!!
  main_loop(rst, loop_name='MAIN_LOOP')
  rst.append(f'[N---D-ww]    CTRL.NOP')

  # !!!!!!!!!!!!!!!!!!!!!!!!!!LAST LOOP!!!!!!!!!!!!!!!!!!!!!!!!!!
  rst.append('LAST_LOOP:')

  rst.append(f'[Nws-D---]    ASYNC.WAIT 1, bar_1_phase_id')
  rst.append(f'[Nsw-D---]    BIT.LUT.XOR bar_1_phase_id, ConstI1, bar_1_phase_id')

  rst.append(f'[Nsw-D---]    ASYNC.ARRIVE phase_id, 2')

  ## LOAD V per-channel scale [B,H,D]
  if is_v_per_channel:
    rst.append(f'[Nws-D---]    INT.MUL ldg_v_scale_offset.s32, batch_stride_v_scale.s32, batch_id.s32')
    rst.append(f'[Nsw-D---]    INT.MADD ldg_v_scale_offset.s32, head_stride_v_scale.s32, ldg_v_scale_offset.s32, head_kv_id.s32')
      
    rst.append(f'[Nws-D---]    BIT.LUT.AND output_n, ConstI7, tid_in_warp')
    rst.append(f'[Nsw-D---]    INT.ADD ldg_v_scale_offset.s32, output_n.s32, ldg_v_scale_offset.s32')
    rst.append(f'[Nws-D---]    INT.MUL ldg_v_scale_offset.s32, ConstI{size_of_scale}.s32, ldg_v_scale_offset.s32')
    rst.append(f'[N-wwDs--]    LSU.LD.2D scale_v, v_scale[0:1], ldg_v_scale_offset,  {compute_dtype_size}, 16, {8 *compute_dtype_size}, _, v_scale[0]')

  if ROWSUM_32:
    rst.append(f'[N--wD---]    AF32.EXP2.BST4 rst_c_softmax[0], rst_c_softmax[0]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[4], rst_c_softmax[4]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[16], rst_c_softmax[16]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_c_softmax[20], rst_c_softmax[20]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[32], rst_c_softmax[32]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_softmax[36], rst_c_softmax[36]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[48], rst_c_softmax[48]')
    rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[52], rst_c_softmax[52]')
    rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_p_m0_cast[0].E4M3, rst_c_softmax[0].f32, 4')
    rst.append(f'[N---D---]    CVT.RTE.DENORM rst_p_m0_cast[1].E4M3, rst_c_softmax[4].f32, 4')
    rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_p_m0_cast[2].E4M3, rst_c_softmax[16].f32, 4')
    rst.append(f'[Ns--D--w]    CVT.RTE.DENORM rst_p_m0_cast[3].E4M3, rst_c_softmax[20].f32, 4')
    rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_p_m1_cast[0].E4M3, rst_c_softmax[32].f32, 4')
    rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_p_m1_cast[1].E4M3, rst_c_softmax[36].f32, 4')
    rst.append(f'[N---D---]    CVT.RTE.DENORM rst_p_m1_cast[2].E4M3, rst_c_softmax[48].f32, 4')
    rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_p_m1_cast[3].E4M3, rst_c_softmax[52].f32, 4')
    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_p_m0_cast[0], LM[sts_p_offset0*1 + 0].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_p_m0_cast[2], LM[sts_p_offset1*1 + 0].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_p_m1_cast[0], LM[sts_p_offset2*1 + 0].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p_m1_cast[2], LM[sts_p_offset3*1 + 0].U64, 16')
  else:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[0].F16.E0, rst_c_softmax[0]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[2].F16.E0, rst_c_softmax[4]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[16].F16.E0, rst_c_softmax[16]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_c_softmax[18].F16.E0, rst_c_softmax[20]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[32].F16.E0, rst_c_softmax[32]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_softmax[34].F16.E0, rst_c_softmax[36]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[48].F16.E0, rst_c_softmax[48]')
    rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[50].F16.E0, rst_c_softmax[52]')
    if SKIP_P_MUL:
      rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_c_softmax[4].E4M3, rst_c_softmax[0].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[5].E4M3, rst_c_softmax[2].f16, 4')

      rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_c_softmax[20].E4M3, rst_c_softmax[16].f16, 4')
      rst.append(f'[Ns--D--w]    CVT.RTE.DENORM rst_c_softmax[21].E4M3, rst_c_softmax[18].f16, 4')

      rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_c_softmax[36].E4M3, rst_c_softmax[32].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[37].E4M3, rst_c_softmax[34].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[52].E4M3, rst_c_softmax[48].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[53].E4M3, rst_c_softmax[50].f16, 4')
    else:
      rst.append(f'[Nw--D---]    FOP.MUL.BST4 rst_c_softmax[4:5].f16, rst_c_softmax[0:1].f16, ConstF448')
      rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_c_softmax[6:7].f16, rst_c_softmax[2:3].f16, ConstF448')

      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[20:21].f16, rst_c_softmax[16:17].f16, ConstF448')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[22:23].f16, rst_c_softmax[18:19].f16, ConstF448')

      rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_c_softmax[36:37].f16, rst_c_softmax[32:33].f16, ConstF448')
      rst.append(f'[N-s-D---]    FOP.MUL.BST4 rst_c_softmax[38:39].f16, rst_c_softmax[34:35].f16, ConstF448')

      rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_c_softmax[52:53].f16, rst_c_softmax[48:49].f16, ConstF448')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[54:55].f16, rst_c_softmax[50:51].f16, ConstF448')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[4].E4M3, rst_c_softmax[4].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[5].E4M3, rst_c_softmax[6].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[20].E4M3, rst_c_softmax[20].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[21].E4M3, rst_c_softmax[22].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[36].E4M3, rst_c_softmax[36].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[37].E4M3, rst_c_softmax[38].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[52].E4M3, rst_c_softmax[52].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[53].E4M3, rst_c_softmax[54].f16, 4')

    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_c_softmax[4], LM[sts_p_offset0*1 + 0].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_c_softmax[20], LM[sts_p_offset1*1 + 0].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_c_softmax[36], LM[sts_p_offset2*1 + 0].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_c_softmax[52], LM[sts_p_offset3*1 + 0].U64, 16')

  if is_v_per_block_quant:
    rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST v_scale_reg[1], ConstF0.0000000001, v_scale_reg[1]')
    rst.append(f'[N-swD---]    AF32.RCP v_scale_reg1, v_scale_reg1')
    rst.append(f'[N-wsD---]    FOP.MUL v_scale_reg0, v_scale_reg0, v_scale_reg1')
    rst.append(f'[N---D---]    FOP.MUL.BST4 alpha_i_m[0:3], alpha_m[0:3], v_scale_reg0')
  else:
    rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')

  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[0:3], rst_acc[0:3], alpha_i_m0')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[4:7], rst_acc[4:7], alpha_i_m0')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[8:11], rst_acc[8:11], alpha_i_m0')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[12:15], rst_acc[12:15], alpha_i_m0')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[16:19], rst_acc[16:19], alpha_i_m1')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[20:23], rst_acc[20:23], alpha_i_m1')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[24:27], rst_acc[24:27], alpha_i_m1')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[28:31], rst_acc[28:31], alpha_i_m1')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[32:35], rst_acc[32:35], alpha_i_m2')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[36:39], rst_acc[36:39], alpha_i_m2')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[40:43], rst_acc[40:43], alpha_i_m2')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[44:47], rst_acc[44:47], alpha_i_m2')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[48:51], rst_acc[48:51], alpha_i_m3')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[52:55], rst_acc[52:55], alpha_i_m3')
  rst.append(f'[N---D---]    FOP.MUL.BST4 rst_acc[56:59], rst_acc[56:59], alpha_i_m3')
  rst.append(f'[N-s-D---]    FOP.MUL.BST4 rst_acc[60:63], rst_acc[60:63], alpha_i_m3')
  if is_v_per_block_quant:
    rst.append(f'[NwswD-s-]    LSU.LD.2D v_scale_reg[0], v_scale[0:1], ldg_v_scale_offset, 4, 1, _, _, v_scale[0]')
  if quant_mode == 0:
    rst.append(f'[NwswD-s-]    LSU.LD.2D v_scale_reg0, v_scale[0:1], _, 4, 1, _, _, v_scale[0]')
  rst.append(f'[N---D--w]    CTRL.NOP')

  rst.append(f'[Nws-D---]    ASYNC.WAIT 2, bar_2_phase_id')
  rst.append(f'[N-s-D---]    FOP.MOV zero_init_sl, zero_init_ar')

  # TCE last Out 
  rst.append(f'[N-w-DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y0.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y0.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, zero_init_sl')
  rst.append(f'[Nsw-Dw--]    BIT.LUT.XOR bar_2_phase_id, ConstI1, bar_2_phase_id')

  if ROWSUM_32:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[8], rst_c_softmax[8]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[12], rst_c_softmax[12]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[24], rst_c_softmax[24]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_c_softmax[28], rst_c_softmax[28]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[40], rst_c_softmax[40]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_softmax[44], rst_c_softmax[44]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[56], rst_c_softmax[56]')
    rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[60], rst_c_softmax[60]')  
    rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_p_m0_cast[0].E4M3, rst_c_softmax[8].f32, 4')
    rst.append(f'[N---D---]    CVT.RTE.DENORM rst_p_m0_cast[1].E4M3, rst_c_softmax[12].f32, 4')
    rst.append(f'[N---D---]    CVT.RTE.DENORM rst_p_m0_cast[2].E4M3, rst_c_softmax[24].f32, 4')
    rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_p_m0_cast[3].E4M3, rst_c_softmax[28].f32, 4')
    rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_p_m1_cast[0].E4M3, rst_c_softmax[40].f32, 4')
    rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_p_m1_cast[1].E4M3, rst_c_softmax[44].f32, 4')
    rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_p_m1_cast[2].E4M3, rst_c_softmax[56].f32, 4')
    rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_p_m1_cast[3].E4M3, rst_c_softmax[60].f32, 4')
    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_p_m0_cast[0], LM[sts_p_offset0*1 + 16384].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_p_m0_cast[2], LM[sts_p_offset1*1 + 16384].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_p_m1_cast[0], LM[sts_p_offset2*1 + 16384].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p_m1_cast[2], LM[sts_p_offset3*1 + 16384].U64, 16')
  else:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[8].F16.E0, rst_c_softmax[8]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[10].F16.E0, rst_c_softmax[12]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[24].F16.E0, rst_c_softmax[24]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_c_softmax[26].F16.E0, rst_c_softmax[28]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[40].F16.E0, rst_c_softmax[40]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_c_softmax[42].F16.E0, rst_c_softmax[44]')

    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_c_softmax[56].F16.E0, rst_c_softmax[56]')
    rst.append(f'[N--sD---]    AF32.EXP2.BST4 rst_c_softmax[58].F16.E0, rst_c_softmax[60]')
    if SKIP_P_MUL:
      rst.append(f'[Nw--D---]    CVT.RTE.DENORM rst_c_softmax[6].E4M3, rst_c_softmax[8].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[7].E4M3, rst_c_softmax[10].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[22].E4M3, rst_c_softmax[24].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[23].E4M3, rst_c_softmax[26].f16, 4')

      rst.append(f'[N-w-D---]    CVT.RTE.DENORM rst_c_softmax[38].E4M3, rst_c_softmax[40].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[39].E4M3, rst_c_softmax[42].f16, 4')

      rst.append(f'[N--wD---]    CVT.RTE.DENORM rst_c_softmax[54].E4M3, rst_c_softmax[56].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[55].E4M3, rst_c_softmax[58].f16, 4')
    else:
      rst.append(f'[Nw--D---]    FOP.MUL.BST4 rst_c_softmax[12:13].f16, rst_c_softmax[8:9].f16, ConstF448')
      rst.append(f'[Ns--D---]    FOP.MUL.BST4 rst_c_softmax[14:15].f16, rst_c_softmax[10:11].f16, ConstF448')

      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[28:29].f16, rst_c_softmax[24:25].f16, ConstF448')
      rst.append(f'[N---D---]    FOP.MUL.BST4 rst_c_softmax[30:31].f16, rst_c_softmax[26:27].f16, ConstF448')

      rst.append(f'[N-w-D---]    FOP.MUL.BST4 rst_c_softmax[44:45].f16, rst_c_softmax[40:41].f16, ConstF448')
      rst.append(f'[N-s-D---]    FOP.MUL.BST4 rst_c_softmax[46:47].f16, rst_c_softmax[42:43].f16, ConstF448')

      rst.append(f'[N--wD---]    FOP.MUL.BST4 rst_c_softmax[60:61].f16, rst_c_softmax[56:57].f16, ConstF448')
      rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_c_softmax[62:63].f16, rst_c_softmax[58:59].f16, ConstF448')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[6].E4M3, rst_c_softmax[12].f16, 4')
      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[7].E4M3, rst_c_softmax[14].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[22].E4M3, rst_c_softmax[28].f16, 4')
      rst.append(f'[Ns--D---]    CVT.RTE.DENORM rst_c_softmax[23].E4M3, rst_c_softmax[30].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[38].E4M3, rst_c_softmax[44].f16, 4')
      rst.append(f'[N-s-D---]    CVT.RTE.DENORM rst_c_softmax[39].E4M3, rst_c_softmax[46].f16, 4')

      rst.append(f'[N---D---]    CVT.RTE.DENORM rst_c_softmax[54].E4M3, rst_c_softmax[60].f16, 4')
      rst.append(f'[N--sD---]    CVT.RTE.DENORM rst_c_softmax[55].E4M3, rst_c_softmax[62].f16, 4')

    rst.append(f'[Nw--D---]    LMA.WR.BST1 rst_c_softmax[6], LM[sts_p_offset0*1 + 16384].U64, 16')
    rst.append(f'[N---D---]    LMA.WR.BST1 rst_c_softmax[22], LM[sts_p_offset1*1 + 16384].U64, 16')
    rst.append(f'[N-w-D---]    LMA.WR.BST1 rst_c_softmax[38], LM[sts_p_offset2*1 + 16384].U64, 16')
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_c_softmax[54], LM[sts_p_offset3*1 + 16384].U64, 16')
  rst.append(f'[N---D--w]    CTRL.NOP') 
  rst.append(f'[Nw--DSs-]    TCE.SQMMA.M{squad_m_block}N{squad_hdim_block}K{nr_k_block} rst_acc{reg_acc_layout}.{compute_suffix}, tce_p_desc.x0y4.{input_suffix}.{suffix_tce_p}, tce_v_desc.x0y1.{input_suffix}.{suffix_tce_v}, {tce_acc_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if is_persistence:
    rst.append("; PERSISTENCE TILE ID")
    rst.extend(fast_divmod('temp1', 'temp0', 'load_tile_idx', 'double_block_num_div', 'double_block_num_mul', 'double_block_num_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))    
    rst.append(f'[Nws-D---]		INT.ADD temp0.s32, double_block_num_sub1.s32, temp0.neg.s32')
    rst.append(f'[Nsw-D---]		INT.ADD load_persistent_loop.s32, persistent_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---]		BIT.ROT.LSR temp1, ConstI1, load_persistent_loop')
    rst.append(f'[Nsw-D---]		INT.MUL temp1.s32, double_block_num_div.s32, temp1.s32')
    rst.append(f'[Nws-D---]		INT.ADD load_tile_idx.s32, temp0.s32, temp1.s32')


    rst.extend(fast_divmod('load_batch_id', 'I0', 'load_tile_idx', 'seqq_mul_heads_div', 'seqq_mul_heads_mul', 'seqq_mul_heads_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    rst.extend(fast_divmod('load_head_id', 'load_blkm_id', 'I0', 'seqq_div', 'seqq_mul', 'seqq_sft', fc, arch=MuArch.PH1, asm_mode=AsmMode.musaasm))
    # head_group, kv_heads = nheads // head_group
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, head_group_ori.s32, ConstI1.s32')
    rst.append(f'[Nsw-D---] !P0 INT.MUL temp_div.u64, head_group_mul.u32, load_head_id.u32')
    rst.append(f'[Nws-D---] !P0 BIT.ROT.LSR load_head_kv_id, head_group_sft, temp_div[1]')
    rst.append(f'[Nsw-D---]    INT.BYP.PRB load_head_kv_id.s32, load_head_id.s32, load_head_kv_id.s32.BYP0, p0')
    rst.append(f'[Nws-D---]    INT.MUL load_tile_m.s32, ConstI{nr_m_block}.s32, load_blkm_id.s32')

    if is_kv_cache:
      rst.append(f'[Nws-D---]    INT.MUL block_table_offset.s32, batch_stride_block_table.s32, load_batch_id.s32')
      rst.append(f'[Nsw-D---]    INT.MUL block_table_offset.s32, ConstI{size_of_int}.s32, block_table_offset.s32')
      rst.append(f'[Nws-D--s]    LSU.LD.2D cur_page_id, block_table_addr[0:1], block_table_offset, 4, 1, _, _, block_table_addr[0]')

    if True:
      # sl 0-3
      # rst.append(f'[Ns--D---]   INT.BYP.TL p0, load_tile_idx.s32, tile_num.s32')
      # rst.append(f'[Nww-D---]    CTRL.BR.ALLP0F BB0_NO_NEXT_TILE_LOAD')

      if is_kv_cache:
        rst.append(f'[Nww-D---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[0], ConstI0')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[1], load_head_id')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], load_tile_m')
        rst.append(f'[Ns--D---]    FOP.MOV tile_q_idxs[3], load_batch_id')
      else:
        rst.append(f'[Nww-D---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_k_idx}], ConstI0')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[{q_m_idx}], load_tile_m')
        rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], load_head_id')
        rst.append(f'[Ns--D---]    FOP.MOV tile_q_idxs[3], load_batch_id')

      rst.append(f'[N-s-D---]    FOP.MOV.BST2 sglobal_key_ptr[0:1], input_key_ptr[0:1]')

      rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx.s32, ConstI1.s32')
      rst.append(f'[Nsw-D---] P0 INT.ADD sts_q_idx.s32, ConstI{nr_m_block * nr_k_block}.s32, sts_q_idx.s32')
      rst.append(f'[Nws-D---] P0 INT.ADD tile_q_idxs[{q_k_idx}].s32, ConstI{nr_k_block}.s32, tile_q_idxs[{q_k_idx}].s32')

      # warp 0, 1 load Q, tile_size_q = tile_m * tile_k * sizeof(half)
      rst.append(f'[Nws-D---]    INT.BYP.TLE p0, warp_idx.s32, ConstI1.s32')
      rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 1, tile_size_q')
      rst.append(f'[Nws-D---] P0 TME.LD.4D sts_q_idx, q_desc_addr[0], tile_q_idxs[0], tile_q_dims[0], 1, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss_q}_{tme_load_sl_q}>')

      # LDLMS load key i:0-3 iglobal_key_ptr, temp_key_prt s:4-5
      if is_kv_cache:
        rst.append(f'[Ns--D---]    INT.MUL temp_key_prt.s64, block_stride_k_cache.s32, cur_page_id.s32')
        rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, nheads_stride_k_cache.s32, temp_key_prt.s64, load_head_kv_id.s32')
      else:
        rst.append(f'[Ns--D---]    INT.MUL temp_key_prt.s64, batch_stride_k.s32, load_batch_id.s32')
        rst.append(f'[Nws-D---]    INT.MADD temp_key_prt.s64, head_stride_k.s32, temp_key_prt.s64, load_head_kv_id.s32')
      s64_mul(rst, 'iglobal_key_ptr', 'temp_key_prt', f'ConstI{key_dtype_size}', ['[Nsw-D---]','[Nws-D---]','[Nsw-D---]'], src1_64bit=False)
      rst.append(f'[Nsw-D---]    INT.ADD sglobal_key_ptr.s64, sglobal_key_ptr[0:1].s64, iglobal_key_ptr.s64')

      rst.append(f'[Ns--D---]    FOP.MOV sts_key_offset0, sts_key_base_offset')
      rst.append(f'[N-s-D---]    INT.ADD sts_key_offset1.s32, ConstI{1 * 128 * nr_k_block}.s32, sts_key_base_offset.s32')
      rst.append(f'[N-w-D---]    FOP.MOV sts_key_switch, ConstI{half_shmem_k_size}')
      rst.append(f'[N-s-D---]    FOP.MOV sts_v_switch, ConstI{half_shmem_v_size}')
      rst.append(f'[Nww-Ds--]    LSU.LDLMS.2D LM[sts_key_offset0], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, 8, _, input_key_ptr[0] <.128B>')
      rst.append(f'[N--sDs--]    LSU.LDLMS.2D LM[sts_key_offset1], sglobal_key_ptr[0:1], ldg_key_base_offset0, 16, 1, {nr_k_block * io_dtype.bits//8}.FST, _, input_key_ptr[0] <.128B>')
      
      rst.append(f'BB0_NO_NEXT_TILE_LOAD:')

  if with_softmax:
    reduce_sum(rst)

    if SKIP_T_ROW_SUM:
      rst.append(f'[N---D---]    FOP.SWPX.BST4 lse_t1_m[0:3], lse_m[0:3]')
      rst.append(f'[N---D---]    FOP.ADD.BST4 lse_t0_m[0:3], lse_t1_m[0:3], lse_m[0:3]')
      rst.append(f'[N---D---]    FOP.SWPY.BST4 lse_t1_m[0:3], lse_t0_m[0:3]')
      rst.append(f'[N--sD---]    FOP.ADD.BST4 lse_t0_m[0:3], lse_t1_m[0:3], lse_t0_m[0:3]')
      for mid in range(reg_m_block):
        fence_s = 's' if mid == reg_m_block-1 else '-'
        fence = 'w' if mid == 0 else fence_s
        rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY lse_t1_m{mid}, lse_t0_m{mid}, 4, 31')
      rst.append(f'[N-wsD---]    FOP.ADD.BST4 lse_m[0:3], lse_t1_m[0:3], lse_t0_m[0:3]')

    rst.append(f'[N-swD---]    AF32.RCP.BST4 lse_m_temp[0], lse_m[0]')
    rst.append(f'[N---D-w-]    CTRL.NOP')
  else:
    rst.append(f'[N--sD---]    FOP.MUL.BST4 lse_m_temp[0:3], ConstF1, ConstF1')
    rst.append(f'[N---D-w-]    CTRL.NOP')

  rst.append('END_LOOP:')

  output_by_reg(rst)
  
  rst.append('GLOBAL_END:')
  if is_persistence:
    rst.append(f'[Nww-D---]    FOP.MOV batch_id, load_batch_id')
    rst.append(f'[N---D---]    FOP.MOV head_id, load_head_id')
    rst.append(f'[N---D---]    FOP.MOV head_kv_id, load_head_kv_id')
    rst.append(f'[N---D---]    FOP.MOV blkm_id, load_blkm_id')
    rst.append(f'[Ns--D---]    FOP.MOV tile_m, load_tile_m')
    rst.append(f'[Nws-D---]		INT.BYP.TL p0, tile_idx.s32, tile_num.s32')
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T PERSISTENCE_LOOP')
  code_end(rst)
  # print('\n'.join(rst))
code = '\n'.join(rst)
</CODE>
