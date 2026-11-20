<CODE>
from asm_common import assert_predefine_val, init_val, AutoInternal, AutoNFence, AutoStep, UniDict, Dtype, TCE, TME, is_power_2, format_slice, dtype_suffix, fast_divmod, MuArch, AsmMode, swizzle_functor, get_map_magic_u, get_fast_divmod_args, CallingCounter, uint32_divmod, round_to_nearest_power_of_2, lop4_lut
from asm_epilog import epilog_gemm, output_by_tme, output_by_reg as _output_by_reg, global_code_end, load_beta_code, output_offset_calc, store_in_next_mainloop, fast_per_channel_code
import warnings

def output_by_reg(rst, *args, **kwargs):
  start = len(rst)
  _output_by_reg(rst, *args, **kwargs)
  if not kwargs.get('reuse_output_offset_regs', False):
    return
  for idx in range(start, len(rst)):
    line = rst[idx]
    if 'LSU.ST.2D.L2' not in line or 'output_offset_base' in line:
      continue
    if 'lsu_store_ptr, output_offset' not in line:
      continue
    rst[idx] = line.replace('[Nw--Ds--]', '[NwwwDs--]', 1)
if True:
  skip_gen_kernel = init_val('skip_gen_kernel', False)
  a_dtype_str = init_val('a_dtype', 'half')
  a_dtype = Dtype.from_ctype(a_dtype_str)
  b_dtype_str = init_val('b_dtype', 'half')
  b_dtype = Dtype.from_ctype(b_dtype_str)
  bias_dtype_str = init_val('bias_dtype', '')
  c_dtype_str = init_val('c_dtype', 'half')
  c_dtype = Dtype.from_ctype(c_dtype_str)
  bscale_dtype_str = init_val('bscale_dtype', 'half')
  bscale_dtype = Dtype.from_ctype(bscale_dtype_str)
  mu_arch = init_val('mu_arch', 'PH1')
  mu_arch = MuArch.from_arch_str(mu_arch)
  if mu_arch != MuArch.PH1:
    raise ValueError('MATE 0.2.8 ASM kernels support MP31 (PH1) only')
  tme_lda_nc = init_val('tme_lda_nc', False)
  tme_ldb_nc = init_val('tme_ldb_nc', False)
  tme_load_persist_a = (',INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_NONE' if mu_arch == MuArch.PH1 else ',INNER_PERSISTENCE=2, OUTER_PERSISTENCE=0') if tme_lda_nc else ''
  tme_load_persist_b = (',INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_NONE' if mu_arch == MuArch.PH1 else ',INNER_PERSISTENCE=2, OUTER_PERSISTENCE=0') if tme_ldb_nc else ''
  less_reg_w4a8_cvt = True
  if tme_lda_nc:
    pass
    # print('PH1' if mu_arch == MuArch.PH1 else 'PH1S')
  scale_dual_buffer = init_val('scale_dual_buffer', False)
  sqmma_m_block, sqmma_n_block = (32, 8) if mu_arch == MuArch.PH1S else (16, 16)
  if bias_dtype_str == '':
    bias_dtype = c_dtype
    if c_dtype == Dtype.int8:
        bias_dtype = Dtype.float
    elif c_dtype in (Dtype.fp8_e4m3, Dtype.fp8_e5m2):
        bias_dtype = Dtype.float
    bias_dtype_str = bias_dtype.value.str
  else:
    bias_dtype = Dtype.from_ctype(bias_dtype_str)

  a_suffix = a_dtype.mma_suffix.upper()
  b_suffix = b_dtype.mma_suffix.upper()
  input_a_dtype_size = a_dtype.size
  input_b_dtype_size = b_dtype.size
  input_c_dtype_size = c_dtype.size
  max_ab_dtype_size = max(input_a_dtype_size, input_b_dtype_size)
  max_ab_dtype = a_dtype if a_dtype.bits > b_dtype.bits else b_dtype
  input_bias_dtype = bias_dtype
  input_bias_dtype_size = input_bias_dtype.size
  float_dtype_size = 4
  lg_input_c_dtype_size = int(math.log2(input_c_dtype_size))
  lg_float_dtype_size = int(math.log2(float_dtype_size))
  thread_per_block = init_val('thread_per_block', 256)
  nr_warp = thread_per_block // 32
  trans_a = init_val('trans_a', False)
  trans_b = init_val('trans_b', False)
  nr_m_block = init_val('tile_m', 256)
  nr_n_block = init_val('tile_n', 128)
  tile_k_byte = init_val('tile_k_bytes', 128)
  nr_k_block = tile_k_byte  * 8 // max(a_dtype.bits, b_dtype.bits)
  nr_buffer = init_val('nr_buffer', 2)
  dead_loop = init_val('dead_loop', -1) # -1 means no dead loop, 0 mean endless loop, x > 1 means loop x time
  asm_mode = init_val('asm_mode', 'musaasm')
  asm_mode = AsmMode.from_asm_mode_str(asm_mode)
  is_tme_store = init_val('tme_store', False)
  no_batch_split_epi = init_val('no_batch_split_epi', False)
  fast_per_channel = init_val('fast_per_channel', False)
  if fast_per_channel:
    assert thread_per_block <= 512, 'fast_per_channel only support block size <= 512'
  is_output_offset_trans = init_val('is_output_offset_trans', False)

  a_bypass_l2 = init_val('a_bypass_l2', False)
  b_bypass_l2 = init_val('b_bypass_l2', False)
  tme_a_l2_policy = '<.L2>' if a_bypass_l2 else ''
  tme_b_l2_policy = '<.L2>' if b_bypass_l2 else ''
  is_fp8_activation = a_dtype in (Dtype.fp8_e4m3, Dtype.fp8_e5m2)
  is_fp8_int4_mode = is_fp8_activation and b_dtype == Dtype.int4
  is_fp8_fp4_mode = is_fp8_activation and b_dtype == Dtype.fp4_e2m1
  is_w4a8_mode = is_fp8_int4_mode or is_fp8_fp4_mode
  w4a8_lds_byte = 8
  ## calculate it
  w4a8_repeat_lds = 128 * 64 // (128 * w4a8_lds_byte)
  w4a8_nr_row_bytes = 64
  w4a8_thread_per_row = w4a8_nr_row_bytes // w4a8_lds_byte
  lg_w4a8_thread_per_row = int(math.log2(w4a8_thread_per_row))




  update_all_blk_id = no_batch_split_epi
  lsu_store_mutex = False
  bench_blk_swizzle = False # only used to profile blk update code
  tme_store_mutex = init_val('tme_store_mutex', False)
  stable_splitk_requested = init_val('stable_splitk', True)
  stable_splitk = stable_splitk_requested
  split_k_wgrps = init_val('split_k_wgrps', 1)
  split_k_mgrps = init_val('split_k_mgrps', 1)
  tme_split = init_val('tme_split', True)
  n_split = init_val('n_split', False)
  is_nsplit_4bit_mode = is_w4a8_mode and n_split
  use_compact_4bit_cvt = is_fp8_int4_mode or is_nsplit_4bit_mode
  if n_split:
    assert tme_split, 'n_split requires tme_split'
    assert thread_per_block == 512 and nr_m_block == 256 and nr_n_block == 256 and tile_k_byte == 128, 'n_split currently supports 512-thread 256x256B128 only'
  slice_k = init_val('slice_k', False)
  slice_k_factor = thread_per_block // 128 if slice_k else 1
  #assert stable_splitk, 'recommand stable split k for hgemm'
  tme_load_early = tme_split
  nr_preload_buffer = nr_buffer if tme_load_early else nr_buffer - 1
  early_exit = False
  use_slot_tme_dim = False
  # group relative
  use_slot_ab_desc = False
  a_desc_reg_name = 'a_desc_addr'
  b_desc_reg_name = 'b_desc_addr'
  if use_slot_ab_desc:
    a_desc_reg_name, b_desc_reg_name = 'tile_x_desc', 'tile_x_desc'
  # quant mode
  a_quant_mode = init_val('aqmode', 0)
  b_quant_mode = init_val('bqmode', 0)
  quant_tile = init_val('qtile', 128)
  scale_dual_buffer = scale_dual_buffer and a_quant_mode > 0 and b_quant_mode > 0 and quant_tile == 128
  nr_n_block_unalign_quant = (nr_n_block > quant_tile and nr_n_block % quant_tile != 0) or (nr_n_block < quant_tile and not (quant_tile / nr_n_block).is_integer())
  nr_n_block_unalign = nr_n_block in (96, 160, 112, 180, 192, 320)
  nr_m_block_unalign = nr_m_block in (160, 112, 180, 192, 320)
  assert not nr_n_block_unalign or not nr_m_block_unalign
  #assert not (scale_dual_buffer and nr_m_block_unalign), "scale_dual_buffer now must ensure m block align"
  assert not (nr_m_block_unalign and not tme_split), "unalign block m must split tme"
  mx_scale = init_val('mx_scale', 0)
  ph1s_mx_scale = mx_scale > 0 and mu_arch == MuArch.PH1S
  ph1_mx_scale = mx_scale == 1 and mu_arch == MuArch.PH1
  mx3_bscale_e8m0 = mx_scale == 3 and mu_arch == MuArch.PH1 and is_fp8_fp4_mode and a_quant_mode < 3 and b_quant_mode == 4
  assert not mx3_bscale_e8m0 or a_dtype == Dtype.fp8_e4m3, "mx_scale 3 currently supports e4m3 temporary B conversion only"
  if n_split:
    if is_fp8_int4_mode:
      assert bias_dtype == c_dtype and c_dtype in (Dtype.bf16, Dtype.half), "n_split S4 requires matching BF16/FP16 bias and output"
      assert a_quant_mode == 2 and b_quant_mode == 4, "n_split S4 requires per-channel A and per-group B"
      assert not trans_a and trans_b, "n_split S4 only supports NT"
      assert mx_scale == 0, "n_split S4 does not use mx_scale"
    elif is_fp8_fp4_mode:
      assert a_dtype == Dtype.fp8_e4m3, "n_split FP4 requires fp8_e4m3 A"
      assert bias_dtype == Dtype.bf16 and c_dtype == Dtype.bf16, "n_split FP4 requires BF16 bias/output"
      assert a_quant_mode == 2 and b_quant_mode == 4, "n_split FP4 requires per-channel A and per-group B"
      assert not trans_a and trans_b, "n_split FP4 only supports NT"
      assert mx_scale == 3, "n_split FP4 requires mx_scale 3"
    else:
      assert mu_arch == MuArch.PH1, "n_split FP8 x FP8 currently supports PH1 only"
      assert a_dtype == Dtype.fp8_e4m3 and b_dtype == Dtype.fp8_e4m3, "n_split FP8 x FP8 supports e4m3 x e4m3 only"
      assert bias_dtype == Dtype.bf16 and c_dtype == Dtype.bf16 and bscale_dtype == Dtype.bf16, "n_split FP8 x FP8 requires BF16 bias/output/B scale"
      assert a_quant_mode == 4 and b_quant_mode == 3, "n_split FP8 x FP8 requires per-group A and per-block B"
      assert not trans_a and trans_b, "n_split FP8 x FP8 only supports NT"
      assert mx_scale == 0, "n_split FP8 x FP8 does not use mx_scale"
  lg_quant_tile = int(math.log2(quant_tile))
  lg_nr_m_block = int(math.log2(nr_m_block))
  scale_load_interval = max(1, quant_tile // nr_k_block)
  block_group_quant_mode = a_quant_mode in [3, 4] or b_quant_mode in [3, 4, 5]
  block_group_quant_mode_ph1 = block_group_quant_mode and mu_arch == MuArch.PH1
  block_group_quant_mode_ph1s = block_group_quant_mode and mu_arch == MuArch.PH1S and not ph1s_mx_scale
  #assert not (nr_m_block_unalign and block_group_quant_mode), "block group quant mode need align block m"
  a_quant_flag = ''
  b_quant_flag = ''
  if a_quant_mode == 3:
    a_quant_flag = '_block'
  elif a_quant_mode == 4:
    a_quant_flag = '_group'
  if b_quant_mode == 3:
    b_quant_flag = '_block'
  elif b_quant_mode == 4:
    b_quant_flag = '_group'
  elif b_quant_mode == 5:
    b_quant_flag = '_blockchannel'
  quant_tile_flag = f'_{quant_tile}' if block_group_quant_mode else ''
  # fixed scale layout
  fsl_a = init_val('fsla', False)
  fsl_b = init_val('fslb', False)
  fixed_scale_layout_flag = ''
  fixed_scale_layout_flag += '_fsla' if fsl_a and block_group_quant_mode else ''
  fixed_scale_layout_flag += '_fslb' if fsl_b and block_group_quant_mode else ''
  ############
  persistence_mode = init_val('persistence_mode', True)
  store_in_nxt_loop = init_val('store_in_nxt_loop', False)
  store_in_nxt_loop = store_in_nxt_loop and persistence_mode and thread_per_block == 512
  loop_store_reg = 4
  assert (persistence_mode and not (is_tme_store and not tme_store_mutex)) or (not persistence_mode), 'persistence only support tme store with mutex or lsu store'
  nr_squad_threads = 128
  squad_m_block, squad_n_block = 128, 128
  if nr_m_block == 32:
    squad_m_block = 32
  elif nr_m_block == 64:
    squad_m_block = 64

  if (nr_n_block == 128 and nr_m_block == 128 and thread_per_block == 256) or (nr_n_block == 64 and nr_m_block == 256 and thread_per_block == 256) or (nr_n_block == 64 and nr_m_block == 128 and thread_per_block == 128) or nr_n_block == 64 or nr_n_block == 96:
    squad_n_block = 64
  elif nr_n_block == 32:
    squad_n_block = 32
  elif nr_n_block == 16:
    squad_n_block = 16
  if n_split:
    squad_m_block = nr_m_block
    squad_n_block = 64

  if mu_arch == MuArch.PH1S and not skip_gen_kernel:
    if squad_n_block == 16 or squad_m_block == 16:
      warnings.warn("squad_m/n_block = 16 is not supported in PH1S", UserWarning)
  nr_scale_a = squad_m_block // quant_tile if a_quant_mode == 3 else (4 if mu_arch == MuArch.PH1S else 8)
  nr_scale_b = squad_n_block // quant_tile if b_quant_mode == 3 else (32  if mu_arch == MuArch.PH1S else 16)
  if n_split and a_quant_mode < 3 and b_quant_mode == 4 and mu_arch == MuArch.PH1 and not ph1_mx_scale and not mx3_bscale_e8m0:
    nr_scale_b = 8
  nr_scale_prod = nr_scale_a * nr_scale_b

  a_k_idx_stride = nr_k_block * min(a_dtype.bits, 8) // 8 if not trans_a else nr_k_block
  b_k_idx_stride = nr_k_block * min(b_dtype.bits, 8) // 8 if trans_b else nr_k_block

  preloadz = False
  mainloop_ldz = init_val('mldz', False)

  squad_n_block_tme = squad_n_block if trans_b else squad_n_block*min(b_dtype.bits, 8)//8
  reg_m_block = squad_m_block // sqmma_m_block
  reg_n_block = squad_n_block // sqmma_n_block
  nr_n_squad = nr_n_block // squad_n_block
  nr_m_squad = nr_m_block // squad_m_block
  nr_n_block_ceil = (nr_n_block + squad_n_block - 1) // squad_n_block * squad_n_block
  if nr_n_block_unalign:
    nr_n_squad = nr_n_block_ceil // squad_n_block
  nr_m_block_ceil = (nr_m_block + squad_m_block - 1) // squad_m_block * squad_m_block
  if nr_m_block_unalign:
    nr_m_squad = nr_m_block_ceil // squad_m_block
  nr_squad = nr_n_squad * nr_m_squad
  chain_bar_base = 1
  buffer_bar_base = nr_squad + chain_bar_base
  use_chain_mode = tme_split
  merge_tme_wait = tme_split
  compute_suffix = 'S32' if c_dtype == Dtype.int8  or a_dtype == b_dtype == Dtype.int8 else 'F32'
  tme_preload = ''#'.256B'
  shmem_a_size = nr_m_block * nr_k_block * a_dtype.bits // 8
  shmem_b_size = nr_n_block * nr_k_block * b_dtype.bits // 8
  w4a8_shmem_b_extra_size = nr_n_block * nr_k_block

  if nr_n_block_unalign:
    shmem_b_size = nr_n_squad * squad_n_block * nr_k_block * b_dtype.bits // 8
  if nr_m_block_unalign:
    shmem_a_size = nr_m_squad * squad_m_block * nr_k_block * b_dtype.bits // 8
  lm_b_w4a8_base = shmem_a_size + shmem_b_size
  tce_b_desc_stride = squad_n_block * nr_k_block * b_dtype.bits // 8
  if is_w4a8_mode:
    shmem_b_size += w4a8_shmem_b_extra_size
    b_suffix = Dtype.fp8_e4m3.mma_suffix.upper()
    tce_b_desc_stride = squad_n_block * nr_k_block

  assert not (is_w4a8_mode and slice_k), "fp8 4-bit B conversion and slice_k cannot be supported simultaneously"
  shmem_a_size_wo_slicek = shmem_a_size
  shmem_b_size_wo_slicek = shmem_b_size
  shmem_a_size = shmem_a_size * slice_k_factor
  shmem_b_size = shmem_b_size * slice_k_factor

  max_ab_dtype_size = max(input_a_dtype_size, input_b_dtype_size)
  lm_a_base = 0
  lm_b_base = lm_a_base + shmem_a_size
  offline_reorder = init_val('offline_reorder', 0)
  online_reorder = init_val('online_reorder', False)
  tme_reorder = init_val('tme_reorder', False)
  interleave_b = init_val('interleave_b', 0)
  assert nr_k_block in (64 // max_ab_dtype_size, 128 // max_ab_dtype_size, 256 // max_ab_dtype_size), f'nr_k_block({nr_k_block}) check failed'
  is_slice_k_block = (thread_per_block == 384 and nr_m_block == 64 and nr_n_block == 16) or (thread_per_block == 256 and nr_m_block == 32 and nr_n_block == 32) or (thread_per_block == 256 and nr_m_block == 64 and nr_n_block == 32) or (thread_per_block == 256 and nr_m_block == 64 and nr_n_block == 64) or (thread_per_block == 256 and nr_m_block == 32 and nr_n_block == 128)
  assert slice_k == is_slice_k_block, "unsupported slice_k config"
  quant_output = init_val('quant_output', False)


  assert nr_k_block in (32 // max_ab_dtype_size, 64 // max_ab_dtype_size, 128 // max_ab_dtype_size, 256 // max_ab_dtype_size), f'nr_k_block({nr_k_block}) check failed'
  if a_dtype != Dtype.tf32 and b_dtype != Dtype.tf32:
    #assert (thread_per_block == 256 and nr_m_block == 256 and (nr_n_block == 128 or nr_n_block == 64)) or (thread_per_block == 256 and nr_m_block == 128 and nr_n_block == 256) or (thread_per_block == 512 and nr_m_block == 256 and nr_n_block == 256) or (thread_per_block == 128 and nr_m_block == 128 and nr_n_block == 128) or (thread_per_block == 768 and nr_m_block == 384 and nr_n_block == 256) or (thread_per_block == 768 and nr_m_block == 256 and nr_n_block == 384) or (thread_per_block == 768 and nr_m_block == 320 and nr_n_block == 256) or (thread_per_block == 768 and nr_m_block == 256 and nr_n_block == 320) or (thread_per_block == 512 and nr_m_block == 192 and nr_n_block == 256) or (thread_per_block == 512 and nr_m_block == 160 and nr_n_block == 256) or (thread_per_block == 128 and nr_m_block == 32 and nr_n_block == 128) or (thread_per_block == 128 and nr_m_block == 64 and nr_n_block == 64) or (((thread_per_block == 256 and nr_m_block == 128) or (thread_per_block == 512 and nr_m_block == 256)) and (nr_n_block == 160 or nr_n_block == 180 or nr_n_block == 192)) or (thread_per_block == 128 and (nr_m_block == 128 or nr_m_block == 64 or nr_m_block == 32) and (nr_n_block == 32 or nr_n_block == 64)) or (slice_k and is_slice_k_block), 'block m/n not support!'
    pass

  suffix_tce_a = 'COL' if trans_a else 'ROW'
  a_k_idx = 1 if trans_a else 0
  a_m_idx = 0 if trans_a else 1

  nr_tme_a = nr_m_squad if trans_a else 1
  tce_m_block = squad_m_block // 2 if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 3 else squad_m_block
  tce_n_block = squad_n_block // 2 if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 else squad_n_block
  if n_split:
    tce_m_block = 128
    tce_n_block = 64

  suffix_tce_b = 'COL' if trans_b else 'ROW'
  b_k_idx = 0 if (trans_b and interleave_b == 0) or (not trans_b and interleave_b) > 0 else 1
  b_n_idx = 1 if (trans_b and interleave_b == 0) or (not trans_b and interleave_b) > 0 else 0

  if trans_b and interleave_b > 0:
    b_k_idx_stride = b_k_idx_stride // interleave_b

  nr_tme_b = 1 if trans_b else nr_n_squad
  tme_warp_used_a = 1
  tme_warp_used_b = 1
  tme_warp_and_a = 0
  tme_warp_and_b = 0

  # TODO: check following tf32 config
  ## tce not support tf32 with 128 block in trans mode
  if ((input_a_dtype_size == 4 and trans_a) or (input_b_dtype_size == 4 and not trans_b)) and (nr_m_block >= 128 and nr_n_block >= 128):
    tce_m_block = min(squad_m_block, 64)
    tce_n_block = 64
    tme_warp_used_a = 2
    tme_warp_used_b = 2
    tme_warp_and_a = 1
    tme_warp_and_b = 1
  elif (input_a_dtype_size == 4 and squad_m_block == 32 and squad_n_block == 128):
    tce_n_block = 64
    nr_tme_b = 1 if trans_b else nr_n_squad * 2
    if tme_split:
      tme_warp_used_b = 2 if not trans_b else 1
      tme_warp_and_b = 1 if not trans_b else 0
  if input_a_dtype_size == 4 and squad_m_block == 128 and squad_n_block == 64 and trans_a:
    assert False, "current tf32 config needs to be supported"

  tce_n1_block = tce_n_block
  tce_reg_m_offset = reg_m_block // (squad_m_block//tce_m_block) * reg_n_block * 2
  tce_reg_n_offset = reg_n_block * 2 // (squad_n_block//tce_n_block)

  nr_buffer_bar = nr_buffer * slice_k_factor
  nr_tme_a_b = (nr_tme_a + nr_tme_b)
  if tme_split:
    nr_tme_a = nr_m_squad
    nr_tme_b = nr_n_squad
    nr_tme_a_b = (nr_tme_a + nr_tme_b)
    nr_buffer_bar = nr_tme_a_b * nr_buffer

  tce_reg_m_inst = squad_m_block // tce_m_block
  tce_reg_n_inst = squad_n_block // tce_n_block
  tme_warp_m_block = nr_m_block // (nr_tme_a * tme_warp_used_a)
  tme_warp_n_block = nr_n_block // (nr_tme_b * tme_warp_used_b)
  if nr_n_block_unalign:
    tme_warp_n_block = nr_n_squad * squad_n_block // (nr_tme_b * tme_warp_used_b)
    tce_n1_block = nr_n_block % squad_n_block
    tce_n1_block_sqmma = round_to_nearest_power_of_2(tce_n1_block)
  if nr_m_block_unalign:
    tme_warp_m_block = nr_m_squad * squad_m_block // (nr_tme_a * tme_warp_used_a)
    tce_m1_block = nr_m_block % squad_m_block
    tce_m1_block_sqmma = round_to_nearest_power_of_2(tce_m1_block)
  a_idx_stride = tce_m_block * tme_warp_used_a * min(a_dtype.bits, 8) // 8
  b_idx_stride = tce_n_block * tme_warp_used_b * min(b_dtype.bits, 8) // 8
  a_sts_stride = shmem_a_size_wo_slicek // nr_tme_a
  b_sts_stride = shmem_b_size_wo_slicek // nr_tme_b

  lda_block = tme_warp_m_block if trans_a else nr_k_block
  ldb_block = nr_k_block if trans_b else tme_warp_n_block
  reg_layout = f'[{tce_m_block//sqmma_m_block}:{tce_n_block//(sqmma_n_block//2)}][{tce_n_block//sqmma_n_block}:1]' if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 else f'[{tce_m_block//sqmma_m_block}:{reg_n_block*2}][{tce_n_block//sqmma_n_block}:1]'
  #if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and mu_arch == MuArch.PH1S:
  #  reg_layout = f'[{tce_m_block//sqmma_m_block}:{tce_n_block//4}][{tce_n_block//sqmma_n_block}:1]'
  nr_tce_regs = tce_m_block * tce_n_block // 128
  nr_c_regs = nr_tce_regs * 2 if scale_dual_buffer else nr_tce_regs
  group_gemm_mode = init_val('gmode', 0)
  enable_k_group_clear = group_gemm_mode == 6
  compact_k_group_clear = (
    enable_k_group_clear
    and mu_arch == MuArch.PH1
    and thread_per_block == 768
    and nr_m_block == 384
    and nr_n_block == 256
    and not block_group_quant_mode
    and not is_w4a8_mode
    and a_dtype != Dtype.tf32
    and b_dtype != Dtype.tf32
    and dead_loop < 0
  )
  stable_splitk = stable_splitk_requested and group_gemm_mode == 0
  if n_split:
    if is_w4a8_mode:
      assert group_gemm_mode in (3, 4), "W4A8 n_split requires gmm_mode=3 or 4"
    else:
      assert group_gemm_mode == 4, "non-W4A8 n_split requires gmm_mode=4"
  allow_scale_uncontig = init_val('allow_scale_uncontig', True)
  use_uncontig_scale_ptr = allow_scale_uncontig and group_gemm_mode in (1, 2) and (a_quant_mode in [3, 4] and b_quant_mode in [3, 4])
  if mu_arch == MuArch.PH1:
    assert not (group_gemm_mode == 6 and block_group_quant_mode and not scale_dual_buffer), "for block_group scale k_group_gemm, you must use scale_dual_buffer"
  else:
    assert not (group_gemm_mode == 6 and block_group_quant_mode and mx_scale == 0 and not scale_dual_buffer), "for block_group scale k_group_gemm, you must use scale_dual_buffer"

  input_a_scale_name = 'input_a_scale'
  input_b_scale_name = 'input_b_scale'
  input_a_scale_src_name = 'input_a_scale'
  input_b_scale_src_name = 'input_b_scale'
  if use_uncontig_scale_ptr:
    input_a_scale_name = "slot_temp"
    if ph1s_mx_scale:
      input_b_scale_name = "slot_temp_1"
    else:
      input_b_scale_name = "slot_temp"
    input_a_scale_src_name = "group_scale_a_ptr"
    input_b_scale_src_name = "group_scale_b_ptr"
  if mx3_bscale_e8m0:
    assert not use_uncontig_scale_ptr, "mx_scale 3 true per-group B scale requires contiguous group storage"

  lsu_robust_store = False # support only for gm 5, but no improvement since wfence caused by slot reuse
  fast_persist_blk_update = init_val('fast_persist_blk_update', False)
  if fast_persist_blk_update:
    assert persistence_mode and not update_all_blk_id and tme_load_early, "current config not support fast_persist_blk_update"

  output_pack_elem = 1
  tme_conv_param = ''
  if tme_reorder:
    output_pack_elem = min(128 // b_dtype.bits, reg_n_block * 2)
    tme_conv_param = f'CONV_PARAM={output_pack_elem}'
  if online_reorder:
    assert not trans_a and trans_b, 'online_reorder only support NT'
    output_pack_elem = 2
  if offline_reorder > 0:
    output_pack_elem = offline_reorder

  lg_sqmma_m_block = int(math.log2(sqmma_m_block))
  lg_output_pack_elem = int(math.log2(output_pack_elem))
  bias_dtype_size = input_c_dtype_size if input_c_dtype_size >=  2 else 4
  lg_bias_dtype_size = int(math.log2(bias_dtype_size))
  shmem_tme_wb, tme_wb_base = 0, 0
  if tme_store_mutex and is_tme_store:
    shmem_tme_wb, tme_wb_base = 8 * 1024, (shmem_a_size + shmem_b_size) * nr_buffer
  elif is_tme_store and persistence_mode:
    thread_per_warp = 32
    shmem_warp_buffer = thread_per_warp * reg_n_block * 2 * input_c_dtype_size
    shmem_per_warp = shmem_warp_buffer * 2
    shmem_tme_store = shmem_per_warp * thread_per_block // thread_per_warp
    shmem_tme_wb, tme_wb_base = shmem_tme_store, (shmem_a_size + shmem_b_size) * nr_buffer

  enable_load_interval = (scale_load_interval != 1)
  smem_size_tme = (shmem_a_size + shmem_b_size) * nr_buffer + shmem_tme_wb
  smem_size_ldlms = nr_squad * 4 * (32 + 32 * 4) * 4 if (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4) else 0 # for load scale
  smem_scale_a_base = smem_size_tme
  smem_scale_b_base = smem_size_tme + nr_squad * 4 * 32 * 4
  assert not (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and (not tme_split or squad_m_block != 128 or squad_n_block != 128 or bscale_dtype_str != 'float'))
  assert not (scale_dual_buffer and (a_quant_mode != 4 or nr_k_block != 128))
  smem_size = smem_size_tme + smem_size_ldlms
  supported_muarch = (MuArch.PH1, MuArch.PH1S)
  if mu_arch in supported_muarch:
    assert smem_size <= mu_arch.value.shmem_size, f'{mu_arch} max shmem size is {mu_arch.value.shmem_size}, now {smem_size}, {nr_m_block}x{nr_n_block}x{tile_k_byte}, k_block = {nr_k_block}, {a_dtype_str}, {b_dtype_str}, {c_dtype_str}'
  ab_buffer_size = shmem_a_size + shmem_b_size
  nid_offset_stride = squad_n_block // (reg_n_block * 2 // output_pack_elem)
  nid_offset_list = [(i * 2) % output_pack_elem + (i * 2) // output_pack_elem * nid_offset_stride for i in range(reg_n_block)]
  dma_offset_stride = nid_offset_stride if output_pack_elem == 1 else 1
  need_cvt2float = compute_suffix != 'F32'
  tile_size = nr_m_block * nr_k_block * a_dtype.bits // 8 // tme_warp_used_a + nr_n_block * nr_k_block * b_dtype.bits // 8 // tme_warp_used_b
  if nr_n_block_unalign or nr_m_block_unalign:
    tile_size = nr_m_block * nr_k_block * a_dtype.bits // 8 // tme_warp_used_a + nr_n_block * nr_k_block * b_dtype.bits // 8 // tme_warp_used_b
  if tme_split:
    tile_size = tile_size // (nr_tme_a + nr_tme_b)
    tile_a_size = nr_m_block * nr_k_block * a_dtype.bits // 8 // tme_warp_used_a // nr_tme_a
    tile_b_size = nr_n_block * nr_k_block * b_dtype.bits // 8 // tme_warp_used_b // nr_tme_b
    if nr_n_block_unalign:
      tile_b_size = nr_n_block_ceil * nr_k_block * b_dtype.bits // 8 // tme_warp_used_b // nr_tme_b
      tile_b1_size = tce_n1_block * nr_n_squad * nr_k_block * b_dtype.bits // 8 // tme_warp_used_b // nr_tme_b
    if nr_m_block_unalign:
      tile_a_size = nr_m_block_ceil * nr_k_block * a_dtype.bits // 8 // tme_warp_used_a // nr_tme_a
      tile_a1_size = tce_m1_block * nr_m_squad * nr_k_block * a_dtype.bits // 8 // tme_warp_used_a // nr_tme_a
  mldz_func_flag = '_mldz' if mainloop_ldz else ''
  scale_a_m_reg_name = 'group_scale_a_m' if fsl_a and group_gemm_mode in (1, ) else 'scale_a_m'
  group_gemm_prefix = f'_gm{group_gemm_mode}' if group_gemm_mode != 0 else ''
  trans_name = f"{'t' if trans_a else 'n'}{'t' if trans_b else 'n'}"
  a_l2_policy_name = f'_abyp' if a_bypass_l2 else ''
  b_l2_policy_name = f'_bbyp' if b_bypass_l2 else ''
  l2_policy_name = f'_l2{a_l2_policy_name}{b_l2_policy_name}' if a_bypass_l2 or b_bypass_l2 else ''
  persistence_suffix = '_persis' if persistence_mode else ''
  buffer_suffix = f'_stage{nr_buffer}'
  tme_nc_label = '_atmenc' if tme_load_persist_a else ''
  tme_nc_label += '_btmenc' if tme_load_persist_b else ''

  # mxscale configs
  if mx_scale == 1:
    mx_scale_flag = '_mxse8m0'
  elif mx_scale == 2:
    mx_scale_flag = '_mxse4m3'
  elif mx_scale == 3:
    mx_scale_flag = '_mxsfe8m0'
  else:
    mx_scale_flag = ''
  ph1s_mxs_mgroup_gemm = ph1s_mx_scale and group_gemm_mode in (1, 3, 4, 5)
  ph1s_mxs_kgroup_gemm = ph1s_mx_scale and group_gemm_mode in (6,)
  fp4_enable = a_dtype_str=='fp4_e2m1' and b_dtype_str=='fp4_e2m1'
  if ph1s_mx_scale > 0:
    assert group_gemm_mode in (0, 1, 3, 4, 5, 6), 'unsupported group gemm mode for ph1s mx scale'
    a_nr_threads_mxs = tce_m_block//4
    a_lg_nr_threads_mxs = int(math.log2(a_nr_threads_mxs))
    b_nr_threads_mxs = tce_n_block//4
    b_lg_nr_threads_mxs = int(math.log2(b_nr_threads_mxs))
    mxs_ld_opt = nr_k_block >= quant_tile and tce_m_block == tce_n_block and tce_m_block == 128
    delta_mxs_k = nr_k_block//quant_tile
    delta_mxs_k_pre = nr_k_block//quant_tile*2
    a_mxs_nr_ld = math.ceil((tce_m_block // 4) * (nr_k_block // 32) / nr_squad_threads)
    b_mxs_nr_ld = math.ceil((tce_n_block // 4) * (nr_k_block // 32) / nr_squad_threads)
    a_mxs_ld_k_stride = nr_k_block//a_mxs_nr_ld//quant_tile
    b_mxs_ld_k_stride = nr_k_block//b_mxs_nr_ld//quant_tile
    assert(a_mxs_nr_ld <= 2 and b_mxs_nr_ld <= 2), "mxs regs requirement exceeds limit"
    assert(quant_tile >= 32 and (quant_tile & (quant_tile - 1) == 0)), "unsupported mx_scale_tile or tce_mn_block"
    assert(not (store_in_nxt_loop and group_gemm_mode > 0)), "mxs currently can't support store_in_nxt_loop and group gemm simutaneously"
    assert((fp4_enable and not trans_a and trans_b) or (not fp4_enable)), "fp4 only support NT"
  if ph1_mx_scale:
    assert(quant_tile in [32, 64, 128]), "quant_tile must be 32, 64 or 128 for ph1 arch"
  ph1_mx_scale_qt32 = ph1_mx_scale and quant_tile == 32
  ph1_mx_scale_qt64 = ph1_mx_scale and quant_tile == 64
  ph1_mx_scale_qt32_64 = ph1_mx_scale_qt32 or ph1_mx_scale_qt64
  ph1_mx_scale_qt128 = ph1_mx_scale and quant_tile == 128
  blk_scale_dtype_size = 1 if ph1_mx_scale else float_dtype_size
  blk_scale_b_dtype_size = 1 if (ph1_mx_scale or mx3_bscale_e8m0) else bscale_dtype.size
  scale_b_ld2d_stride_bytes = 8 if mx3_bscale_e8m0 else 8 * blk_scale_b_dtype_size
  scale_b_ld2d_stride_shift = int(math.log2(scale_b_ld2d_stride_bytes))
  bscale_load_suffix = ''
  if bscale_dtype in (Dtype.half, Dtype.bf16) and not (ph1_mx_scale or mx3_bscale_e8m0):
    bscale_load_suffix = f'.{bscale_dtype.mma_suffix.upper()}.E0'
  scale_b_scalar_src = f'scale_b_val{bscale_load_suffix}' if bscale_load_suffix else 'scale_b_val'

  def load_scale_b_to_f32(rst, dst, wait_first=False):
    if not bscale_load_suffix:
      for chunk_start in range(0, nr_scale_b, 4):
        wait_ndf = 'w' if wait_first and chunk_start == 0 else '-'
        set_ndf = 's' if chunk_start == nr_scale_b - 4 else '-'
        rst.append(f'[N{wait_ndf}{set_ndf}-D---]     FOP.MOV.BST4 {dst}[{chunk_start}:{chunk_start+3}], scale_b_val[{chunk_start}:{chunk_start+3}]')
      return
    for i in range(nr_scale_b):
      wait_ndf = 'w' if wait_first and i == 0 else '-'
      set_ndf = 's' if i == nr_scale_b - 1 else '-'
      rst.append(f'[N{wait_ndf}{set_ndf}-D---]     FOP.MUL {dst}[{i}], scale_b_val[{i}]{bscale_load_suffix}, ConstF1')

  def load_scale_b_scalar_to_f32(rst, dst, prefix):
    if bscale_load_suffix:
      rst.append(f'[{prefix}]     FOP.MUL {dst}, {scale_b_scalar_src}, ConstF1')
    else:
      rst.append(f'[{prefix}]     FOP.MOV {dst}, scale_b_val')

  scale_dual_buffer_label = '_scaledualbuffer' if scale_dual_buffer else ''
  interleave_label = f'_interleave{interleave_b}' if interleave_b > 0 else ''
  fast_perchannel_label = '_fastchan' if fast_per_channel else ''
  fast_persist_blk_update_label = '_fastblkupdate' if fast_persist_blk_update else ''
  output_offset_trans_label = '_outtrans' if is_output_offset_trans else ''
  quant_output_label = '_fp8quantout' if quant_output else ''
  stable_splitk_label = '_stable' if stable_splitk_requested else ''
  n_split_label = '_nsplit' if n_split else ''
  gemm_func_name = f'{a_dtype.prefix}{b_dtype.prefix}{bias_dtype.prefix}{c_dtype.prefix}s{bscale_dtype.prefix}gemm{group_gemm_prefix}_{trans_name}_tce_{thread_per_block}_{nr_m_block}x{nr_n_block}B{tile_k_byte}_epilogue{mldz_func_flag}{a_quant_flag}{b_quant_flag}{mx_scale_flag}{quant_tile_flag}{fixed_scale_layout_flag}{l2_policy_name}{persistence_suffix}{buffer_suffix}{tme_nc_label}{scale_dual_buffer_label}{interleave_label}{fast_perchannel_label}{fast_persist_blk_update_label}{output_offset_trans_label}{quant_output_label}{n_split_label}{stable_splitk_label}'
</CODE>

<KERNEL_NAME>
`gemm_func_name`
</KERNEL_NAME>
<PARAMS>
output_ptr, void*
amax_ptr, void*
a_desc_addr, struct_S64A64
b_desc_addr, struct_S64A64
c_desc_addr, struct_S64A64
kpart_desc_addr, struct_S64A64
input_bias, musa_robust
input_z, musa_robust
input_a_scale, musa_robust
input_b_scale, musa_robust
input_a_scale1, musa_robust
input_b_scale1, musa_robust
input_d_scale, musa_robust
rcp_scale_o, float
k_part_buffer, void*
k_part_flag_ptr, int*
group_idx_ptr, musa_robust
`"group_mstart_idx_ptr, musa_robust" if group_gemm_mode == 5 else "group_scale_idx_ptr, musa_robust"`
group_scale_a_robust_vec, int*
group_scale_b_robust_vec, int*
sync_out_flag_ptr, int*
mask_blky_per_group, int
alpha, float
beta, float
gamma, float
act_param, float
scale_a_mode, int
scale_b_mode, int
scale_d_mode, int
scale_a_m, int
scale_a_k, int
scale_b_k, int
scale_b_n, int
batch_stride_scale_a, int
batch_stride_scale_b, int
quant_tile, int
amax_mode, int
act_mode, int
nr_m, int
nr_n, int
nr_k, int
nr_group, int
ldc, int
ldz, int
out_trans_stride, int
fast_out_trans_ori, int
fast_out_trans_mul, int
fast_out_trans_sft, int
total_tile, int
mask_m_max, int
macro_bidx_max, int
batch_stride_c, long
batch_stride_z, long
k_part, int
k_part_block, int
ldkpart, int
kpart_batch_stride_c, long
fast_xytile_ori, int
fast_xytile_mul, int
fast_xytile_sft, int
fast_batch_ori, int
fast_batch_mul, int
fast_batch_sft, int
nr_block_group_ori, int
nr_block_group_mul, int
nr_block_group_sft, int
gridx_ori, int
gridx_mul, int
gridx_sft, int
cluster_dimx, int
macro_bid_max, int
switch_swizzle, int
max_tile_y, int
macro_tile_x_ori, int
macro_tile_x_mul, uint
macro_tile_x_sft, uint
res_tile_x_ori, int
res_tile_x_mul, uint
res_tile_x_sft, uint
macro_tile_size_ori, int
macro_tile_size_mul, uint
macro_tile_size_sft, uint
tile_a_dims, many_int3x
tile_b_dims, many_int3x
tile_c_dims, many_int3x
tile_x1_dims, many_int3x
</PARAMS>
<SMEM>
A`smem_size`
</SMEM>


<REGS>

<CODE>
rst = []
if True:
  ## bidz used as group_id, batch_id used as m_offset, tile_m need to cal by m_offset?
  ## squad_idx_wait_flag.e0 = squad_id, e1 = tme_wait_bar, e2 = tme_store_bar
  # core loop stage reserve
  ## TODO: compress squad_m_idx/squad_n_idx/warp_idx/squad_idx to one reg
  core_loop_reg_map = '0-9  : split_k_id, batch_id, blockidx_xy, warp_idx, tid_in_warp, squad_m_idx, squad_n_idx, tile_m, tile_n, squad_idx_wait_flag'
  if mu_arch == MuArch.PH1S:
    rst.append('s:16-21: blockidx_xyz_tme, tme_warp_idx, buffer_phase_id, chain_phase_id, chain_bar_id, chain_arrive_bar_id')
    ## iconst_nr_buffer_bar_base_flag.E0=nr_buffer, E1=buffer_bar_base, E2=tme_load_flag
    inter_reg_map = 'i:0-3: iconst_nr_buffer_bar_base_flag, sts_x_warp_offset, blockidx_xyz, nr_k_tme'
  else:
    inter_reg_map = 'i:0-7: iconst_nr_buffer_bar_base_flag, sts_x_warp_offset, blockidx_xyz, nr_k_tme, blockidx_xyz_tme, tme_warp_idx, buffer_phase_id, chain_phase_id'
  if not use_chain_mode:
    inter_reg_map = inter_reg_map.replace('chain_phase_id,', 'chain_phase_id_bak,')
  blk_reg_map = 'a:1-3: bidx, bidy, bidz'
  nr_k_tme_reg_name = 'nr_k_tme'

  if no_batch_split_epi and group_gemm_mode == 0:
    core_loop_reg_map = core_loop_reg_map.replace('batch_id,', 'batch_id_bak,')
    inter_reg_map = inter_reg_map.replace('blockidx_xyz,', 'blockidx_xyz_bak,')
    inter_reg_map = inter_reg_map.replace(nr_k_tme_reg_name, 'group_nr_m_max,')
    nr_k_tme_reg_name = 'nr_k'
  elif group_gemm_mode == 2 or group_gemm_mode == 6:
    ## do not change sequence,
    core_loop_reg_map = core_loop_reg_map.replace('split_k_id,', 'base_k_idx,')
    core_loop_reg_map = core_loop_reg_map.replace('batch_id,', 'group_nr_k,')
    blk_reg_map = blk_reg_map.replace('bidz', 'group_id')
  elif group_gemm_mode == 3:
    core_loop_reg_map = core_loop_reg_map.replace('split_k_id,', 'group_id_offset,')
    core_loop_reg_map = core_loop_reg_map.replace('batch_id,', 'group_id_load_offset,')
    inter_reg_map = inter_reg_map.replace(nr_k_tme_reg_name, 'group_nr_m_max,')
    nr_k_tme_reg_name = 'nr_k'
    blk_reg_map = blk_reg_map.replace('bidz', 'group_id')
    rst.append(f'i:2-3: internal_u64<0-1>')
  elif group_gemm_mode in (1, 4, 5):
    core_loop_reg_map = core_loop_reg_map.replace('split_k_id,', 'group_id_tme,')
    core_loop_reg_map = core_loop_reg_map.replace('batch_id,', 'base_m_idx,')
    ## NOTE: inner_bidy, current_m_block_cumsum will be destoryed in swizzle code
    inter_reg_map = inter_reg_map.replace('blockidx_xyz,', 'inner_bidy,')
    inter_reg_map = inter_reg_map.replace(nr_k_tme_reg_name, 'current_m_block_cumsum,')
    nr_k_tme_reg_name = 'nr_k'
    blk_reg_map = blk_reg_map.replace('bidz', 'group_id')
    rst.append(f'13-13: blockidx_xy_in_group')
    rst.append(f'13-13: temp_group')
    rst.append(f'i:2-3: internal_u64<0-1>')
    if fast_persist_blk_update:
      # reuse with current_m_block_cumsum
      rst.append(f'i:3  : current_m_block_cumsum_tme')
    else:
      rst.append(f'a:2  : current_m_block_cumsum_tme')

  rst.append(core_loop_reg_map)
  rst.append(inter_reg_map)
  rst.append(blk_reg_map)
  rst.append('a:0-3: a_rst<0-3>')
  # epilog/reg store commom use
  rst.append('10-13 : output_offset_base, output_m, output_n, output_temp')
  rst.append('13-13 : dead_loop_cnt')


  rst.append('32-159: rst<0-127>')

  ## last loop no use
  if tme_load_early:
    rst.append('14-16: remain_k, tce_a_desc_base, tce_b_desc_base')
    ## peristence temp
    if group_gemm_mode == 2 or group_gemm_mode == 6:
      rst.append('17-18: blockidx_xy_tme, xxx_tme')
      if group_gemm_mode == 2:
        rst.append('19: group_id_tme')
      else:
        rst.append('19: temp_group')
    elif group_gemm_mode == 1:
      rst.append('17-17: inner_bidy_tme')
      rst.append('198-198: base_m_idx_tme')
    elif group_gemm_mode in (4, 5):
      if fast_persist_blk_update:
        # reuse with inner_bidy
        rst.append('i:2: inner_bidy_tme')
        rst.append('a:2: base_m_idx_tme')
      else:
        rst.append('17-18: inner_bidy_tme, base_m_idx_tme')
    elif group_gemm_mode in (1, 3):
      rst.append('17-19: inner_bidy_tme, base_m_idx_tme, group_id_tme')
    else:
      rst.append('17-19: blockidx_xy_tme, split_k_id_tme, bidz_tme')
    rst.append('17-19: tme_tile_n, tme_tile_k, batch_id_tme')
    rst.append('17-17: tme_tile_m')
    if no_batch_split_epi:
      rst.append('17-19: res_or_macro_tile_x<0-2>')
    if store_in_nxt_loop:
      rst.append('160-232: temp_store<0-63>, lsu_store_buff<0-7>, temp_store_next_line')
      if mu_arch == MuArch.PH1:
        rst.append('233-234: tile_m_remain, temp_store_cnt')
    # rst.append('17-24: blockidx_xy_tme, dead_loop_cnt, split_k_id_tme, batch_id_tme, bidz_tme, tme_tile_n, tme_tile_m, tme_tile_k')

    # share init_load_beta_offset, init_output1x
    rst.append('20-31: init_load_beta_offset, loop_ldz_cnt, init_output1x<0-1>, loop_ldz<0-7>')
    if ph1s_mx_scale:
      assert not mainloop_ldz, "ph1s_mx_scale and mainloop_ldz not supported simutaniously"
      if store_in_nxt_loop: # for mx scale
          # avoid to use 21/22-27
          rst.append('20-20: a_mxs_ld_offset_base')
          rst.append('28-31: mxs_a_<0-1>, b_mxs_ld_offset_base, a_mxs_ld_offset0_pre')
          rst.append('28-28: a_mxs_ld_offset0')
          rst.append('233-239: mxs_b_<0-1>, b_mxs_ld_offset0_pre, mxs_tce_<0-3>')
          rst.append('233-233: b_mxs_ld_offset0')
      else:
          assert not mainloop_ldz, "ph1s_mx_scale and mainloop_ldz not supported simutaniously"
          rst.append('160-163: mxs_tce_<0-3>') # to avoid conflict with ldz/beta/bias
          rst.append('20-27: a_mxs_ld_offset_base, b_mxs_ld_offset_base, b_mxs_ld_offset0_pre, mxs_a_<0-1>, mxs_b_<0-1>, a_mxs_ld_offset0_pre')
          rst.append('23-23: a_mxs_ld_offset0')
          rst.append('25-25: b_mxs_ld_offset0')
          if ph1s_mxs_mgroup_gemm:
            rst.append('28-29: tile_m_inner_mxs, group_nr_m_mxs')
  else:
    rst.append('14-18: remain_k, tce_a_desc_base, tce_b_desc_base, sts_a_warp_offset, sts_b_warp_offset')
    ## peristence temp
    rst.append('19-25: blockidx_xy_tme, split_k_id_tme, batch_id_tme, bidz_tme, tme_tile_n, tme_tile_m, tme_tile_k')
    rst.append('26-29: loop_ldz_cnt, init_load_beta_offset, init_output1x<0-1>')
    # no split ldz is used for 128-thread kernel
    if mainloop_ldz:
      # don't need mx scale for tf32
      if input_a_dtype_size == 4 and input_b_dtype_size == 4:
        rst.append('160-167: loop_ldz<0-7>')
      else:
        # 32x128 & 64x64
        if nr_c_regs < 128:
          rst.append('152-159: loop_ldz<0-7>')
        else:
          assert not use_uncontig_scale_ptr
          rst.append('231-238: loop_ldz<0-7>')

    if ph1s_mx_scale:
      assert not mainloop_ldz, "ph1s_mx_scale and mainloop_ldz not supported simutaniously"
      rst.append('160-165: mxs_tce_<0-3>, a_mxs_ld_offset_base, b_mxs_ld_offset_base') # to avoid conflict with ldz/beta/bias
      rst.append('26-31: b_mxs_ld_offset0_pre, mxs_a_<0-1>, mxs_b_<0-1>, a_mxs_ld_offset0_pre')
      rst.append('27-27: a_mxs_ld_offset0')
      rst.append('29-29: b_mxs_ld_offset0')
      if ph1s_mxs_mgroup_gemm:
        rst.append('166-167: tile_m_inner_mxs, group_nr_m_mxs')

  ### used for tme init but not use when persistence go back

  # a_quant, b_quant
  if (a_quant_mode in [3, 4] and b_quant_mode in [3, 4]) or (a_quant_mode < 3 and b_quant_mode == 4):
    rst.append('20-21: scale_a_m_idx, scale_b_n_idx')
    rst.append('160-160: scale_load_flag')
    if ((ph1_mx_scale_qt32 or ph1_mx_scale_qt64) and [a_quant_mode, b_quant_mode] != [4, 4]) \
      or (ph1_mx_scale_qt128 and [a_quant_mode, b_quant_mode] not in [[3, 3], [4, 4]]):
      rst.append('161-162: scale_a_load_offset, scale_b_load_offset')
      rst.append('163-163: group_scale_a_m')
      rst.append('164-165: scale_a_load_stride, scale_b_load_stride')
      scale_a_begin = 166
      rst.append('`scale_a_begin`-`scale_a_begin+2*nr_scale_a-1`: scale_a_val<0-`nr_scale_a-1`>, scale_a_val_curr<0-`nr_scale_a-1`>')
      scale_b_begin = scale_a_begin + 2 * nr_scale_a
      rst.append('`scale_b_begin`-`scale_b_begin+2*nr_scale_b-1`: scale_b_val<0-`nr_scale_b-1`>, scale_b_val_curr<0-`nr_scale_b-1`>')
      scale_a_div_begin = scale_b_begin + 2 * nr_scale_b
      nr_scale_a_div = nr_scale_a // 2 if ph1_mx_scale_qt32 and [a_quant_mode, b_quant_mode] == [4, 3] else nr_scale_a
      rst.append('`scale_a_div_begin`-`scale_a_div_begin+nr_scale_a_div-1`: scale_a_div<0-`nr_scale_a_div-1`>')
      scale_b_div_begin = scale_a_div_begin + nr_scale_a_div
      rst.append('`scale_b_div_begin`-`scale_b_div_begin+nr_scale_b-1`: scale_b_div<0-`nr_scale_b-1`>')
      if b_quant_mode == 3:
        scale_ab_begin = scale_b_div_begin + nr_scale_b
        rst.append('`scale_ab_begin`-`scale_ab_begin+nr_scale_prod-1`: scale_ab_temp<0-`nr_scale_prod-1`>')
    else:
      if not (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and mu_arch == MuArch.PH1S):
        if a_quant_mode < 3 and b_quant_mode == 4:
          rst.append('163-164: scale_b_load_offset_next, scale_b_load_offset')
        else:
          rst.append('163-164: scale_a_load_offset, scale_b_load_offset')
      if a_quant_mode == 3 and b_quant_mode == 3:
        rst.append('161-162: scale_a_val, scale_b_val')
        rst.append('165-167: scale_ab_curr, scale_ab_next, scale_div')
        rst.append('167-167: scale_ab_rcp')
        rst.append('168-168: group_scale_a_m')
      elif a_quant_mode == 4 and b_quant_mode == 3:
        if scale_dual_buffer:
          rst.append('162-162: scale_b_val')
          rst.append('161-161: scale_a_load_stride')
          rst.append('165-165: group_scale_a_m')
          rst.append('166-229: scale_ab_buffer<0-63>')
          rst.append('231-231: scale_a_load_offset_2')
          if not group_gemm_mode:
            rst.append('232-239: scale_a_val<0-7>')
          else:
            rst.append('a:4-11: scale_a_val<0-7>')    #TODO: only need 4 scale_a_val here
          assert not nr_n_block_unalign_quant, 'need align_quant'
        else:
          if nr_n_block_unalign_quant:
            assert trans_b and not fsl_b
            # TODO: PH1S?
            rst.append('161-162: scale_a_load_stride, scale_b_load_stride')
            rst.append('165-165: group_scale_a_m')
            rst.append('166-181: scale_a_val<0-7>, scale_a_val_curr<0-7>')
            rst.append('182-189: scale_b_val<0-3>, scale_b_val_curr<0-3>')
            rst.append('190-192: scale_b_load_offset1, scale_b_load_offset2, scale_b_load_offset3')
            rst.append('193-200: scale_a_rcp<0-7>')
            rst.append('193-200: scale_a_div<0-7>')
            rst.append('201-204: scale_b_rcp<0-3>')
            rst.append('201-204: scale_b_div<0-3>')
            rst.append('205-236: scale_ab_val<0-31>')
          else:
            rst.append('162-162: scale_b_val')
            rst.append('161-161: scale_a_load_stride')
            rst.append('165-165: group_scale_a_m')
            if mu_arch == MuArch.PH1S:
              rst.append('166-169: scale_a_val<0-3>')
              rst.append('170-173: scale_ab_next<0-3>')
              rst.append('174-177: scale_div<0-3>')
              rst.append('174-177: scale_ab_rcp<0-3>')
              rst.append('178-181: scale_ab_curr<0-3>')
            elif n_split:
              rst.append('166-181: scale_ab_curr<0-15>')
              rst.append('182-197: scale_a_val<0-15>')
              rst.append('198-213: scale_ab_next<0-15>')
              rst.append('214-229: scale_div<0-15>')
              rst.append('214-229: scale_ab_rcp<0-15>')
            else:
              rst.append('166-173: scale_a_val<0-7>')
              rst.append('174-181: scale_ab_next<0-7>')
              rst.append('182-189: scale_div<0-7>')
              rst.append('182-189: scale_ab_rcp<0-7>')
              rst.append('190-197: scale_ab_curr<0-7>')
      elif a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
        rst.append('162-162: scale_b_load_stride')
        rst.append('166-181: scale_ab_curr<0-15>')
        rst.append('182-197: scale_b_val<0-15>')
        rst.append('182-197: scale_ab_next<0-15>')
        rst.append('214-229: scale_div<0-15>')
        rst.append('214-229: scale_ab_rcp<0-15>')
      elif a_quant_mode == 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
        rst.append('161-161: scale_a_val')
        rst.append('162-162: scale_b_load_stride')
        rst.append('165-165: group_scale_a_m')
        rst.append('166-181: scale_b_val<0-15>')
        rst.append('182-197: scale_ab_next<0-15>')
        rst.append('198-213: scale_div<0-15>')
        rst.append('198-213: scale_ab_rcp<0-15>')
        rst.append('214-229: scale_ab_curr<0-15>')
      else:
        # 44
        if scale_dual_buffer:
          assert not group_gemm_mode or group_gemm_mode == 6, 'can only handle gmm mode 6'
          assert not nr_n_block_unalign_quant, 'need align_quant'
          assert trans_a or fsl_a, 'must trans a or fixed_scale_layout a in scale_dual_buffer'
          assert not trans_b or fsl_b, 'only support not transb or fixed_scale_layout b in scale_dual_buffer'
          if mu_arch == MuArch.PH1S:
            assert not enable_load_interval, "ph1s scale dual buffer needs quant tile equals to k tile"
            rst.append('160-223: scale_ab_buffer<0-63>')
            rst.append('224-239: scale_b_val<0-15>')
            rst.append('a:4 : smem_scale_b_load_offset')
            rst.append('a:5 : smem_scale_a_load_offset')
            rst.append('a: 6-7: scale_a_load_offset, scale_b_load_offset')
            rst.append('a: 8-11: scale_a_val<0-3>')
          else:
            rst.append('161-161: smem_scale_b_st_offset')
            rst.append('229-229: smem_scale_b_load_offset')
            rst.append('162-162: group_scale_a_m')
            rst.append('165-228: scale_ab_buffer<0-63>')
            rst.append('230-237: scale_b_val<0-7>')
            rst.append('238-239: smem_scale_a_st_offset, smem_scale_a_load_offset')
            rst.append('a:4-11: scale_a_val<0-7>')
        else:
          if mu_arch == MuArch.PH1S:  # for both 34 and 44
            rst.append('s: 24-25: scale_a_load_stride, scale_b_load_stride')
            rst.append('165-172: scale_a_val<0-3>, scale_a_val_curr<0-3>')
            rst.append('173-236: scale_b_val<0-31>, scale_b_val_curr<0-31>')
            rst.append('237-237: scale_a_rcp')
            rst.append('238-238: scale_a_div')
            rst.append('237-237: scale_b_rcp')
            rst.append('238-238: scale_b_div')
          else:
            rst.append('161-162: scale_a_load_stride, scale_b_load_stride')
            rst.append('165-165: group_scale_a_m')
            rst.append('166-181: scale_a_val<0-7>, scale_a_val_curr<0-7>')
            rst.append('182-213: scale_b_val<0-15>, scale_b_val_curr<0-15>')
            rst.append('214-221: scale_a_rcp<0-7>')
            rst.append('214-221: scale_a_div<0-7>')
            rst.append('214-229: scale_b_rcp<0-15>')
            rst.append('214-229: scale_b_div<0-15>')
    if a_quant_mode == 3:
      rst.append('230-230: scale_a_m_group_base')
    elif (a_quant_mode == 4 or b_quant_mode == 4) and group_gemm_mode == 2:
      rst.append('230-230: scale_k_group_base')
    if use_uncontig_scale_ptr:
      if mu_arch == MuArch.PH1S:
        rst.append('a: 4-11: group_scale_a_ptr<0-3>, group_scale_b_ptr<0-3>')
      elif group_gemm_mode == 1:
        rst.append('229-236: group_scale_a_ptr<0-3>, group_scale_b_ptr<0-3>')
      else:
        rst.append('231-238: group_scale_a_ptr<0-3>, group_scale_b_ptr<0-3>')
    if group_gemm_mode == 2:
      pass
  if is_w4a8_mode or (thread_per_block <= 512 and fast_per_channel):
    if less_reg_w4a8_cvt and use_compact_4bit_cvt:
      rst.append('198-235: lds_reg<0-7>, sts_reg<0-15>, lds_temp<0-7>, lds_offset, sts_offset<0-1>, lds_offset_base, sts_offset_base<0-1>')
    else:
      rst.append('160-229: lds_offset, sts_offset<0-1>, lds_offset_base, sts_offset_base<0-1>, lds_reg<0-15>, sts_reg<0-31>, lds_temp<0-15>')
    if b_quant_mode == 5:
      rst.append('230-236: scale_b_val, scale_ab_curr, scale_ab_next, scale_div, scale_ab_rcp, scale_b_load_offset, scale_load_flag')
      rst.append('a: 5: scale_b_n_idx')
  if group_gemm_mode == 1:
    rst.append('199-199: offset_blk_temp')
  if group_gemm_mode in (1, 4, 5):
    if mu_arch == MuArch.PH1S and b_quant_mode == 4:
      rst.append('161-162: group_nr_m, group_nr_m_tme')
      rst.append('239: group_nr_m_max')
    elif thread_per_block > 512:
      rst.append('a: 5-7: group_nr_m, group_nr_m_tme, group_nr_m_max')
    else:
      rst.append('237-239: group_nr_m, group_nr_m_tme, group_nr_m_max')
  if group_gemm_mode == 6:
    if enable_k_group_clear:
      # for k_group
      if mu_arch == MuArch.PH1S:
        rst.append('223-229: clear_remain_k, skip_loop, remain_loop, start_k, clear_m_idx, clear_sts_offset, clear_sts_offset_use')
        ## overlap clear_m_idx
        rst.append('222: clear_swizzle_temp')
        rst.append('232-239: clear_zero_reg<0-7>')
        rst.append('a: 11: clear_k_idx')
      else:
        if compact_k_group_clear:
          rst.append('a:4: clear_sts_offset')
          rst.append('a:7: start_k')
          rst.append('a:7: clear_sts_offset_use')
          rst.append('14: remain_loop')
          rst.append('10-13: clear_remain_k, skip_loop, clear_m_idx, clear_k_idx')
          rst.append('10-13: clear_zero_reg<0-3>')
        else:
          rst.append('a:4-11: clear_remain_k, skip_loop, remain_loop, start_k, clear_k_idx, clear_m_idx, clear_sts_offset, clear_sts_offset_use')
          ## overlap clear_m_idx
          rst.append('a:9-9: clear_swizzle_temp')
          rst.append('230-237: clear_zero_reg<0-7>')
    if mu_arch == MuArch.PH1S:
      rst.append('s: 26-27: group_id_tme, base_k_idx_tme')
    elif scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4:
      rst.append('161-162: group_id_tme, base_k_idx_tme')
    elif thread_per_block > 512:
      rst.append('a: 5-6: group_id_tme, base_k_idx_tme')
    else:
      rst.append('238-239: group_id_tme, base_k_idx_tme')

  if mx3_bscale_e8m0:
    rst.append('236: mx3_saved_tile_n')

  if ph1s_mxs_mgroup_gemm and a_quant_mode == 3:
    rst.append(f'a:8-9: scale_a_m_block, scale_a_m_block_cum')

  #rst.append('32-159: rst<0-127>')



  # epilog use
  rst.append('13-30 : epilog_temp, load_bias_offset0, load_bias<0-15>')
  rst.append('14-30 : load_scale_offset0, load_scale<0-15>')
  rst.append('14-30 : load_beta<0-15>, load_beta_offset')
  rst.append('14-31 : splitk_offset, splitk_flag_offset, load_splitk<0-15>')
  rst.append('16-31 : splitk_offset_nid<0-15>')
  rst.append('16-31 : act_temp<0-15>')
  # direct output use
  rst.append('14-15 : remain_m, remain_n')
  ### direct output store use
  rst.append('22-31 : lsu_store_ptr<0-1>, output_offset<0-7>')
  rst.append('22-31 : init_tid_in_squad, init_lds_n, init_lds_k, init_temp<0-6>')
  ## tme output use
  rst.append('13-31 : output_temp_tme<0-2>, output_sts<0-15>')
  rst.append('120-124: debug_offset, debug_temp<0-3>')
  # rst.append('234-237: debug_xxx<0-3>')
  if quant_output:
    rst.append('a: 4-11: output_scale_regs<0-7>')

  # init swizzle use
  rst.append('s:1-2:  macro_x, macro_res')
  rst.append('s:2-2:  mini_x')
  # core use slot
  rst.append('s:0-0 : pc_temp')
  if tme_load_early:
    rst.append('s:0-5 : phase_id, sts_x_idx, unused_yyy, wait_tme_bar_offset, tce_a_desc, tce_b_desc')
    rst.append('s:6-15: temp_s<0-1>, tile_x_desc<0-1>, tile_x_idxs<0-2>, tile_k_idx, tme_buffer_id, tce_buffer_id')
    if ph1s_mx_scale:
      rst.append('s:22-25: s_mxs_scale_k_idx, s_mxs_scale_k_idx_pre, s_mxs_a_stride, s_mxs_b_stride')
      if ph1s_mxs_mgroup_gemm:
        rst.append('s:6-9 : slot_temp<0-3>')
        rst.append('s:26-29: slot_temp_1<0-3>')
      elif store_in_nxt_loop:
        rst.append('s:26-27 : tile_m_remain, temp_store_cnt')
    else:
      rst.append('s:6-9 : slot_temp<0-3>')
      if store_in_nxt_loop and mu_arch == MuArch.PH1S:
        rst.append('s:22-23 : tile_m_remain, temp_store_cnt')
  else:
    rst.append('s:0-5 : phase_id, sts_a_idx, sts_b_idx, wait_tme_bar_offset, tce_a_desc, tce_b_desc')
    rst.append('s:6-15: temp_s<0-1>, tile_a_idxs<0-2>, tile_b_idxs<0-2>, tme_buffer_id, tce_buffer_id')
    if ph1s_mx_scale:
      rst.append('s:30-31: s_mxs_scale_k_idx, s_mxs_scale_k_idx_pre')
      rst.append('168-169: s_mxs_a_stride, s_mxs_b_stride')
      if ph1s_mxs_mgroup_gemm:
        rst.append('s:22-25 : slot_temp<0-3>')
        rst.append('s:26-29: slot_temp_1<0-3>')
      elif store_in_nxt_loop:
        rst.append('s:26-27 : tile_m_remain, temp_store_cnt')

  # output use slot
  ## epilog output use
  rst.append('s:0-4: output1_s<0-1>, output2_s<0-1>, s_epilog_temp')
  ## tme output use
  rst.append('s:0-5: output_idxs<0-2>, output_shmem_idx0, output_shmem_idx1, s_output_tme_temp')
  rst.append('14-29 : load_slicek<0-15>')
  if lsu_robust_store:
    rst.append(f's:0-3  : gm5_robust_ptr<0-3>')
  # print('reg', '\n'.join(rst))
  code = '\n'.join(rst)
</CODE>

</REGS>


    ; init stage
<CODE>

def exit_block(rst, reg_name, val):
  rst.append(f'[Ns--D---]		INT.BYP.TE p0, ConstI{val}.s32, {reg_name}.s32')
  rst.append(f'[Nww-D---]   CTRL.BR.ALLP0F _, BLOCK_EXIT')
  rst.append(f'[NwwwD---]		CTRL.END')
  rst.append(f'BLOCK_EXIT:')
  rst.append(f'[NwwwD---]		CTRL.NOP')

def debug_code(rst, name, nr_reg, use_temp=False, use_blk_xyz=False, only_t0=False, condition=None):
  rst.append(f'[NwwwDwww]		CTRL.NOP')
  if False:
    rst.append(f'[NswwD---]   FOP.MOV debug_temp0, gridDim_x')
    rst.append(f'[Ns--D---]   INT.MUL debug_temp0.s32, gridDim_y.s32, debug_temp0.s32')
    rst.append(f'[Ns--D---]   INT.MADD debug_temp1.s32, gridDim_x.s32, bidx.s32, bidy.s32')
    rst.append(f'[Ns--D---]   INT.MADD debug_temp1.s32, debug_temp0.s32, debug_temp1.s32, bidz.s32')
    rst.append(f'[Ns--D---]		INT.MADD debug_offset.s32, blockDim_x.s32, threadIdx_x.s32, debug_temp1.s32')
    rst.append(f'[Ns--D---]		INT.MUL debug_offset.s32, ConstI{4*nr_reg}.s32, debug_offset.s32')
  elif use_blk_xyz:
    blk_id_name = 'blockidx_xy' if group_gemm_mode not in (1, ) else 'blockidx_xyz'
    if condition is not None:
      rst.append(f'[Ns--D---]   INT.BYP.TE p0, {blk_id_name}.s32, ConstI{condition}.s32')
      rst.append(f'[Nww-D---]   CTRL.BR.ALLP0F _, DEBUG_CONTIG')
    if only_t0:
      rst.append(f'[NswwD---]		INT.MUL debug_offset.s32, ConstI{4*nr_reg}.s32, {blk_id_name}.s32')
    else:
      rst.append(f'[NswwD---]		INT.MADD debug_offset.s32, blockDim_x.s32, threadIdx_x.s32, blockidx_xy.s32')
      # rst.append(f'[NswwD---]		INT.MADD debug_offset.s32, ConstI0.s32, threadIdx_x.s32, blockidx_xy.s32')
      rst.append(f'[Ns--D---]		INT.MUL debug_offset.s32, ConstI{4*nr_reg}.s32, debug_offset.s32')
  else:
    rst.append(f'[Ns--D---]		INT.MADD debug_offset.s32, blockDim_x.s32, threadIdx_x.s32, bidx.s32')
    rst.append(f'[Ns--D---]		INT.MUL debug_offset.s32, ConstI{4*nr_reg}.s32, debug_offset.s32')
  p0_sym = ''
  if only_t0:
    p0_sym = 'P0'
    rst.append(f'[Ns--D---]		INT.BYP.TE p0, ConstI0.s32, threadIdx_x.s32')
  if use_temp:
    for i in range(nr_reg):
      fence = 'ww' if i == 0 else '--'
      fence = 's-' if i == nr_reg - 1 else fence
      rst.append(f'[N{fence}-D---]		FOP.MOV debug_temp[{i}], {name}[{i}]')
    rst.append(f'[Nws-D---]	{p0_sym}	LSU.ST.2D.L2 debug_temp[0], output_ptr[0:1], debug_offset, {4*nr_reg}, 1, 1')
  else:
    rst.append(f'[Nsw-D---]	{p0_sym}	LSU.ST.2D.L2 {name}, output_ptr[0:1], debug_offset, {4*nr_reg}, 1, 1')
  if mu_arch == MuArch.PH1S:
    rst.append(f'[N---Ds--]		TME.DESC_INV_CONTEXT')
  else:
    rst.append(f'[N---Ds--]		TME.DESC_IV')
  rst.append(f'[N---Dw--]		CTRL.END')
  if condition is not None:
    rst.append(f'DEBUG_CONTIG:')
    rst.append(f'[N---D---]		CTRL.NOP')
def fill_shmem(rst, const_name, nr_buffer, start_buffer):
  # ConstX3c003c00 is half2{1, 1}
  rst.append(f'[NwwwDwww]		CTRL.NOP')
  for b_idx in range(start_buffer, start_buffer+nr_buffer):
    for i in range(nr_m_block * nr_k_block // thread_per_block // 2):
      rst.append(f'[Nw--D--s]		LMA.ST.U32.BST1 {const_name}, [threadIdx_x X4 + {i * thread_per_block * 4 + lm_a_base + b_idx * ab_buffer_size}], burst_stride=4')
    for i in range(nr_n_block * nr_k_block // thread_per_block // 2):
      rst.append(f'[Nw--D--s]		LMA.ST.U32.BST1 {const_name}, [threadIdx_x X4 + {i * thread_per_block * 4 + lm_b_base + b_idx * ab_buffer_size}], burst_stride=4')
  rst.append(f'[N---D--w]		CTRL.NOP')

def dump_shmem(rst, base_offset=0, enable_a=True, enable_b=True):
  rst.append(f'[NwswDwww]		INT.MUL debug_offset.s32, ConstI{input_a_dtype_size}.s32, threadIdx_x.s32')
  nr_m_store = nr_m_block * nr_k_block // thread_per_block
  nr_n_store = nr_n_block * nr_k_block // thread_per_block
  ldst_suffix='.l' if input_a_dtype_size == 2 else ''
  ldst_suffix='.e0' if input_a_dtype_size == 1 else ldst_suffix
  lma_prefix_a = 'B' if input_a_dtype_size*8 in (8, 128) else 'U'
  lma_prefix_b = 'B' if input_b_dtype_size*8 in (8, 128) else 'U'
  if a_dtype.bits < 8:
    nr_m_store = nr_m_store // 2
  if enable_a:
    for i in range(nr_m_store):
        rst.append(f'[N-swD---]		LMA.LD.{lma_prefix_a}{input_a_dtype_size*8}.BST1 debug_temp0{ldst_suffix}, [threadIdx_x X{input_a_dtype_size} + {i * thread_per_block * input_a_dtype_size + lm_a_base + base_offset}], burst_stride=4')
        rst.append(f'[N-wsD---]		LSU.ST.B{input_a_dtype_size*8} debug_temp0{ldst_suffix}, output_ptr, debug_offset, _, _, _, l1_l2_hint=no_override, l3_hint=normal, chrnt=l1, slc=new, persist=0')
        rst.append(f'[N-swD---]		INT.ADD debug_offset.s32 ConstI{thread_per_block*input_a_dtype_size}.s32, debug_offset.s32')
  if enable_b:
    for i in range(nr_n_store):
        rst.append(f'[N-swD---]		LMA.LD.{lma_prefix_b}{input_a_dtype_size*8}.BST1 debug_temp0{ldst_suffix}, [threadIdx_x X{input_a_dtype_size} + {i * thread_per_block * input_a_dtype_size + lm_b_base + base_offset}], burst_stride=4')
        rst.append(f'[N-wsD---]		LSU.ST.B{input_a_dtype_size*8} debug_temp0{ldst_suffix}, output_ptr, debug_offset, _, _, _, l1_l2_hint=no_override, l3_hint=normal, chrnt=l1, slc=new, persist=0')
        rst.append(f'[N-swD---]		INT.ADD debug_offset.s32 ConstI{thread_per_block*input_a_dtype_size}.s32, debug_offset.s32')
  rst.append(f'[NwwwD---]		CTRL.END')

def update_tile_m(rst, fence='[N---D---]'):
  if group_gemm_mode in (1, 4, 5):
    rst.append(f'{fence}		INT.MADD tile_m.s32, ConstI{nr_m_block}.s32, base_m_idx.s32, inner_bidy.s32')
  elif group_gemm_mode == 3:
    rst.append(f'[Nsw-D---]     FOP.MOV tile_m, group_id_offset')
  else:
    rst.append(f'{fence}		INT.MUL tile_m.s32, ConstI{nr_m_block}.s32, bidy.s32')

def update_scale_ptr(rst, group_reg_name):
  if use_uncontig_scale_ptr:
    rst.append(f'[Nws-D---]     BIT.ROT.LSL group_scale_a_ptr[0], ConstI4, {group_reg_name}')
    rst.append(f'[Ns--D---]     BIT.ROT.LSL group_scale_b_ptr[0], ConstI4, {group_reg_name}')
    rst.append(f'[N-w-D-s-]     LSU.LD.2D group_scale_a_ptr[0:3], group_scale_a_robust_vec[0:1], group_scale_a_ptr[0], 16, 1, _,  _, _')
    rst.append(f'[Nw--D-s-]     LSU.LD.2D group_scale_b_ptr[0:3], group_scale_b_robust_vec[0:1], group_scale_b_ptr[0], 16, 1, _,  _, _')
    if ph1s_mxs_mgroup_gemm:
      rst.append(f'[Ns--D---]     INT.MUL tile_m_inner_mxs.s32, ConstI{nr_m_block}.s32, inner_bidy.s32')
      rst.append(f'[N-s-D---]     FOP.MOV group_nr_m_mxs, group_nr_m')
      rst.append(f'[Nww-D-w-]     CTRL.NOP')
    else:
      rst.append(f'[N---D-w-]     CTRL.NOP')
  elif ph1s_mxs_mgroup_gemm and group_gemm_mode == 3:
    rst.append(f'[Ns--D---]     FOP.MOV tile_m_inner_mxs, group_id_offset')
    if a_quant_mode == 3:
      rst.append(f'[N-s-D---]     BIT.ROT.LSR scale_a_m_block_cum, ConstI{lg_quant_tile}, ConstI{nr_m_block + quant_tile -1}')
      rst.append(f'[N-s-D---]     INT.MUL scale_a_m_block_cum.s32, scale_a_m_block_cum.s32, bidy.s32')
  elif ph1s_mxs_mgroup_gemm and group_gemm_mode in (4, 5):
    rst.append(f'[Ns--D---]     INT.MUL tile_m_inner_mxs.s32, ConstI{nr_m_block}.s32, inner_bidy.s32')
    # Keep the MXScale M stride live outside mxs_tce_[0:3]. On PH1S,
    # group_nr_m can alias mxs_tce_[1] after the first scale load.
    rst.append(f'[N-s-D---]     FOP.MOV group_nr_m_mxs, group_nr_m')


def update_group_reg(rst, lable_suffix, tme_temp_update=False, forbid_scale_ptr_update=False):
  group_reg_name = 'group_id_tme' if tme_temp_update and not no_batch_split_epi else 'group_id'
  # TODO: check blockidx_xy before block swizzle
  block_id_reg_name = 'blockidx_xyz_tme' if tme_temp_update and not no_batch_split_epi else 'blockidx_xy'
  if group_gemm_mode == 3:
    # group_id_offset = block_m * bidy
    # group_id = group_idx_ptr[group_id_offset]
    # group_nr_m_max = group_id_offset + block_m
    # tile_m = group_id_offset

    if fast_persist_blk_update and (not tme_temp_update and lable_suffix !=""):
      pass
      rst.append(f'[Nws-D---]     FOP.MOV {group_reg_name}, group_id_tme')
    else:
      rst.append(f'[Nws-D---]     INT.MUL group_id_offset.s32, ConstI{nr_m_block}.s32, bidy.s32')
      rst.append(f'[Nsw-D---]     BIT.ROT.LSL group_id_load_offset, ConstI2, group_id_offset')
      rst.append(f'[Nww-D-o-]     LSU.LD.2D {group_reg_name}, group_idx_ptr[0:1], group_id_load_offset, 4, 1, _, _, group_idx_ptr[0]')
      if not tme_temp_update and not forbid_scale_ptr_update:
        update_scale_ptr(rst, group_reg_name)

  else:
    if fast_persist_blk_update and (not tme_temp_update and lable_suffix !=""):
      pass
    else:
      rst.append(f'[Nws-D---]     BIT.ROT.LSL base_k_idx, ConstI2, {group_reg_name}')
      rst.append(f'[Nww-D-s-]     LSU.LD.2D base_k_idx, group_idx_ptr[0:1], base_k_idx, 8, 1, _,  _, group_idx_ptr[0]')
      if (a_quant_mode == 4 or b_quant_mode == 4):
        rst.append(f'[Nws-D---]     BIT.ROT.LSL scale_k_group_base, ConstI2, {group_reg_name}')
        rst.append(f'[Nww-D-s-]     LSU.LD.2D scale_k_group_base, group_scale_idx_ptr[0:1], scale_k_group_base, 4, 1, _,  _, group_scale_idx_ptr[0]')

      rst.append(f'[N---D-w-]     CTRL.NOP')



def blk_swizzle(rst, lable_suffix='', xyz_reg='blockidx_xy', bench_blk_swizzle=False, tme_temp_update=False, forbid_scale_ptr_update=False):
  # macro_x, macro_res = blockidx_xy / macro_tile_size, blockidx_xy % macro_tile_size
  # if blockidx_xy >= macro_bid_max:
  #   bidy, mini_x = macro_res / res_tile_x, macro_res % res_tile_x
  #   if bidy % 2 == 1:
  #     mini_x = res_tile_x - 1 - mini_x
  # else:
  #   bidy, mini_x = macro_res / macro_tile_x, macro_res % macro_tile_x
  #   if bidy % 2 == 1:
  #     mini_x = macro_tile_x - 1 - mini_x
  # bidx = macro_tile_x * macro_x + mini_x
  # if macro_x % 2 == 1:
  #     bidy = max_tile_y - bidy
  # bidx = macro_x * macro_tile_x + mini_x
  # if switch_flag:
  #     bidx, bidy = bidy, bidx
  swizzle_block = []
  last_fop_fence = '-' if group_gemm_mode in (1, 4, 5) and not bench_blk_swizzle else 's'
  if not persistence_mode and group_gemm_mode == 0:
    swizzle_block.append(f'[Nws-D---]   INT.BYP.TE p0, ConstI0.s32, macro_bid_max.s32')
    swizzle_block.append(f'[Nws-D---]   INT.BYP.TE.AP p0, ConstI0.s32, switch_swizzle.s32')
    swizzle_block.append(f'[Nww-D---]   CTRL.BR.ANYP0T _, {lable_suffix}SWIZZLE_END')
  if bench_blk_swizzle:
    swizzle_block.append(f'[N-s-D---]   FOP.MOV output_temp, ConstI10000')
    swizzle_block.append('SWIZZLE_BENCH_LABEL:')
    swizzle_block.append(f'[Nww-D---]   CTRL.NOP')
  if no_batch_split_epi:
    if True:
      swizzle_block.append(f'[NwwsD---]   INT.BYP.TL p0, {xyz_reg}.s32, macro_bid_max.s32')
      swizzle_block.extend(fast_divmod('macro_x', 'macro_res', f'{xyz_reg}', 'macro_tile_size_ori', 'macro_tile_size_mul', 'macro_tile_size_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s', divisor_no_one=True))

      swizzle_block.append(f'[N--wD---]   CTRL.BR.ALLP0F _, {lable_suffix}SWIZZLE_RES')
      swizzle_block.extend(fast_divmod('bidy', 'mini_x', 'macro_res', 'macro_tile_x_ori', 'macro_tile_x_mul', 'macro_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, bidy, ConstI{1}')
      swizzle_block.append(f'[Nsw-D---] P0  INT.ADD.CIN mini_x.s32, macro_tile_x_ori.neg.s32, mini_x.s32')

      swizzle_block.append(f'[N---D---]   CTRL.BR.ALWAYS _, {lable_suffix}SWIZZLE_LAST')
      swizzle_block.append(f'{lable_suffix}SWIZZLE_RES:')
      swizzle_block.extend(fast_divmod('bidy', 'mini_x', 'macro_res', 'res_tile_x_ori', 'res_tile_x_mul', 'res_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, bidy, ConstI{1}')
      swizzle_block.append(f'[Nsw-D---] P0  INT.ADD.CIN mini_x.s32, res_tile_x_ori.neg.s32, mini_x.s32')

      swizzle_block.append(f'{lable_suffix}SWIZZLE_LAST:')
      swizzle_block.append(f'[Nws-D---]   BIT.LUT.AND.TNZ p0, macro_x, ConstI{1}')
      swizzle_block.append(f'[Ns--D---]   INT.MADD bidx.s32, macro_tile_x_ori.s32, mini_x.abs.s32, macro_x.s32')
      swizzle_block.append(f'[N-s-D---] P0  INT.ADD bidy.s32, max_tile_y.s32, bidy.neg.s32')

      swizzle_block.append(f'[N--sD---]   INT.BYP.TE p0, ConstI1.s32, switch_swizzle.s32')
      swizzle_block.append(f'[NwwwD---] P0  FOP.MOV temp_s0, bidx')
      swizzle_block.append(f'[N---D---] P0  FOP.MOV bidx, bidy')
      swizzle_block.append(f'[N{last_fop_fence}--D---] P0  FOP.MOV bidy, temp_s0')
    else:
      swizzle_block.append(f'[NwwsD---]   INT.BYP.TL p0, {xyz_reg}.s32, macro_bid_max.s32')
      swizzle_block.append(f'[Nws-D---]  INT.MUL temp_s.u64, macro_tile_size_mul.u32, blockidx_xy.u32')
      swizzle_block.append(f'[N--sD---]  FOP.MOVC.BST3 res_or_macro_tile_x[0:2], res_tile_x_ori.inc, macro_tile_x_ori.inc, p0')
      swizzle_block.append(f'[Nsw-D---]  BIT.ROT.LSR macro_x, macro_tile_size_sft, temp_s[1]')
      swizzle_block.append(f'[NwswD---]  INT.MADD macro_res.s32, macro_tile_size_ori.neg.s32, blockidx_xy.s32, macro_x.s32')

      swizzle_block.extend(fast_divmod('bidy', 'mini_x', 'macro_res', 'res_or_macro_tile_x[0]', 'res_or_macro_tile_x[1]', 'res_or_macro_tile_x[2]', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, bidy, ConstI{1}')
      swizzle_block.append(f'[Nsw-D---] P0  INT.ADD.CIN mini_x.s32, res_or_macro_tile_x[0].neg.s32, mini_x.s32')

      swizzle_block.append(f'[Nws-D---]   BIT.LUT.AND.TNZ p0, macro_x, ConstI{1}')
      swizzle_block.append(f'[Ns--D---]   INT.MADD bidx.s32, macro_tile_x_ori.s32, mini_x.abs.s32, macro_x.s32')
      swizzle_block.append(f'[N-s-D---] P0  INT.ADD bidy.s32, max_tile_y.s32, bidy.neg.s32')

      swizzle_block.append(f'[N--sD---]   INT.BYP.TE p0, ConstI1.s32, switch_swizzle.s32')
      swizzle_block.append(f'[NwwwD---] P0  FOP.MOV temp_s0, bidx')
      swizzle_block.append(f'[N---D---] P0  FOP.MOV bidx, bidy')
      swizzle_block.append(f'[N{last_fop_fence}--D---] P0  FOP.MOV bidy, temp_s0')

    swizzle_block.append(f'{lable_suffix}SWIZZLE_END:')
    if bench_blk_swizzle:
      swizzle_block.append(f'[N-s-D---]   INT.ADD output_temp.s32, output_temp.s32, ConstI1.s32.neg')
      swizzle_block.append(f'[Nws-D---]   INT.BYP.TE p0, output_temp.s32, ConstI0.s32')
      swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALLP0F _, SWIZZLE_BENCH_LABEL')
      swizzle_block.append(f'[Nww-D---]   CTRL.END')
  else:
    if group_gemm_mode in (1, 4, 5):
        group_reg_name = 'group_id_tme' if tme_temp_update and not no_batch_split_epi else 'group_id'
        cumsum_reg_name = 'current_m_block_cumsum_tme' if tme_temp_update and not no_batch_split_epi else 'current_m_block_cumsum'
        inner_bidy_reg_name = 'inner_bidy_tme' if tme_temp_update and not no_batch_split_epi else 'inner_bidy'
        base_m_idx_reg_name = 'base_m_idx_tme' if tme_temp_update and not no_batch_split_epi else 'base_m_idx'
        group_nr_m_reg_name = 'group_nr_m_tme' if tme_temp_update and not no_batch_split_epi else 'group_nr_m'
        offset_blk_reg_name = {1:'offset_blk_temp', 5:"tid_in_warp", 4:base_m_idx_reg_name}[group_gemm_mode]
        label_end = f'{lable_suffix}_GROUP_END'
        label_start = f'{lable_suffix}_GROUP_START'

        # temp_current_m_block_cumsum use temp_s1
        # while True:
        #   if group_id >= nr_group:
        #       break
        #   group_nr_m = m_offset[group_id]
        #   offset_blk = div_ceil(group_nr_m, block_m)
        #   temp_current_m_block_cumsum = current_m_block_cumsum + offset_blk
        #   if blk_id < temp_current_m_block_cumsum * nr_blk_n:
        #       break
        #   group_id += 1
        #   current_m_block_cumsum = temp_current_m_block_cumsum

        if fast_persist_blk_update and (not tme_temp_update and lable_suffix !=""):
          swizzle_block.append(f'{label_start}:')
          swizzle_block.append(f'[Nws-D---]		INT.BYP.TGE p0, {group_reg_name}.s32, nr_group.s32')
          swizzle_block.append(f'[N-w-D---]		CTRL.BR.ANYP0T _, {lable_suffix}SWIZZLE_END')
          swizzle_block.append(f'[N---D---]		FOP.MOV {group_nr_m_reg_name}, group_nr_m_tme')
          swizzle_block.append(f'[N---D---]		FOP.MOV {group_reg_name}, group_id_tme')
          swizzle_block.append(f'[Ns--D---]   FOP.MOV {base_m_idx_reg_name}, base_m_idx_tme')
          swizzle_block.append(f'{lable_suffix}SWIZZLE_END:')
        else:
          swizzle_block.append(f'{label_start}:')
          swizzle_block.append(f'[Nws-D---]		INT.BYP.TGE p0, {group_reg_name}.s32, nr_group.s32')
          swizzle_block.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {lable_suffix}SWIZZLE_END')
          # group_nr_m use temp_group
          swizzle_block.append(f'[Nws-D---]		BIT.ROT.LSL temp_group, ConstI2, {group_reg_name}')
          swizzle_block.append(f'[Nww-D-o-]		LSU.LD.2D {group_nr_m_reg_name}, group_idx_ptr[0:1], temp_group, 4, 1, _,  _, group_idx_ptr[0]')
          # swizzle_block.append(f'[Nws-D---]		INT.BYP.TLE.TRB {group_nr_m_reg_name}.s32, {group_nr_m_reg_name}.s32, mask_m_max.s32.BYP0')
          swizzle_block.append(f'[Nsw-D---]		INT.ADD temp_s0.s32, ConstI{nr_m_block - 1}.s32, {group_nr_m_reg_name}.s32')
          if is_power_2(nr_m_block):
            swizzle_block.append(f'[Nws-D---]		BIT.ROT.LSR temp_s0, ConstI{lg_nr_m_block}, temp_s0')
          else:
            nr_m_block_fast = get_fast_divmod_args(nr_m_block)
            swizzle_block.extend(fast_divmod('temp_group', None, 'temp_s0', f'ConstI{nr_m_block}', f'ConstI{nr_m_block_fast[0]}', f'ConstI{nr_m_block_fast[1]}', fc, arch=MuArch.PH1, asm_mode=asm_mode, divisor_no_one=True, temp_div='temp_s'))
            swizzle_block.append(f'[Nsw-D---]    FOP.MOV temp_s0, temp_group')

          swizzle_block.append(f'[Nsw-D---]		INT.ADD temp_s1.s32, {cumsum_reg_name}.s32, temp_s0.s32')
          swizzle_block.append(f'[Nws-D---]		INT.MUL temp_group.s32, gridx_ori.s32, temp_s1.s32')
          swizzle_block.append(f'[Nws-D---]		INT.BYP.TL p0, {xyz_reg}.s32, temp_group.s32')
          swizzle_block.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {label_end}')
          swizzle_block.append(f'[Nsw-D---]		INT.ADD {group_reg_name}.s32, ConstI1.s32, {group_reg_name}.s32')
          if group_gemm_mode == 1:
            swizzle_block.append(f'[N-s-D---]   INT.ADD {base_m_idx_reg_name}.s32, {group_nr_m_reg_name}.s32, {base_m_idx_reg_name}.s32')
          swizzle_block.append(f'[Ns--D---]		FOP.MOV {cumsum_reg_name}, temp_s1')
          if ph1s_mxs_mgroup_gemm and group_gemm_mode == 5 and a_quant_mode == 3 and not tme_temp_update:
            swizzle_block.append(f'[Ns--D---]		INT.ADD temp_s1.s32, ConstI{quant_tile - 1}.s32, {group_nr_m_reg_name}.s32')
            swizzle_block.append(f'[Ns--D---]		BIT.ROT.LSR temp_s1, ConstI{lg_quant_tile}, temp_s1')
            swizzle_block.append(f'[Ns--D---]		INT.ADD scale_a_m_block_cum.s32, scale_a_m_block_cum.s32, temp_s1.s32')
          swizzle_block.append(f'[N---D---]		CTRL.BR.ALWAYS _, {label_start}')
          swizzle_block.append(f'{label_end}:')

          ## macro_tile_size -> bidx
          ## macro_bid_max -> bidx
          ## offset_blk - 1 -> {base_m_idx_reg_name}

          # macro_tile_size = macro_tile_x * offset_blk
          # macro_bidx_max = grid_x // macro_tile_x * macro_tile_x
          # macro_bid_max = grid_x // macro_tile_x * macro_tile_x * offset_blk
          # macro_x, macro_res = (  ## div dynamic
          #     blockidx_xy_ingroup // macro_tile_size,
          #     blockidx_xy_ingroup % macro_tile_size,
          # )
          # if blockidx_xy_ingroup >= macro_bid_max:
          #     inner_bidy, mini_x = macro_res // res_tile_x, macro_res % res_tile_x
          #     if inner_bidy % 2 == 1:
          #         mini_x = res_tile_x - 1 - mini_x
          # else:
          #     inner_bidy, mini_x = macro_res // macro_tile_x, macro_res % macro_tile_x
          #     if inner_bidy % 2 == 1:
          #         mini_x = macro_tile_x - 1 - mini_x
          # if macro_x % 2 == 1:
          #     inner_bidy = offset_blk - 1 - inner_bidy
          # bidx = macro_x * macro_tile_x + mini_x
          # bidy = group_id * mask_max_m // block_m + inner_bidy

          grp_mstart_ld_wfc = '-w-' if group_gemm_mode == 5 else '---'

          if group_gemm_mode == 5:
            swizzle_block.append(f'[Nws-D---]     BIT.ROT.LSL {base_m_idx_reg_name}, ConstI2, {group_reg_name}')
            swizzle_block.append(f'[N-w-D-s-]     LSU.LD.2D {base_m_idx_reg_name}, group_mstart_idx_ptr[0:1], {base_m_idx_reg_name}, 4, 1, _,  _, group_mstart_idx_ptr[0]')

          if persistence_mode:
            # move current_m_block_cumsum for reuse with internal_u64
            swizzle_block.append(f'[N--sD---]		FOP.MOV warp_idx, current_m_block_cumsum')
          swizzle_block.append(f'[Ns--D---]		INT.MADD blockidx_xy_in_group.s32, gridx_ori.neg.s32, {xyz_reg}.s32, {cumsum_reg_name}.s32')
          swizzle_block.append(f'[N---D---]		INT.ADD {offset_blk_reg_name}.s32, temp_s0.s32, ConstI1.s32.neg')
          swizzle_block.append(f'[N-swD---]		INT.MUL bidx.s32, macro_tile_x_ori.s32, temp_s0.s32')
          swizzle_block.extend(uint32_divmod('macro_x', 'macro_res', 'blockidx_xy_in_group', f'bidx', fc, 'temp_s0', 'temp_s1', 'internal_u64', True, arch=mu_arch, asm_mode=AsmMode.musaasm, use_cvt_inst=True))
          if persistence_mode:
            swizzle_block.append(f'[N-s-D---]		FOP.MOV current_m_block_cumsum, warp_idx')
            swizzle_block.append(f'[N-w-D---]		BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')

          swizzle_block.append(f'[Nws-D---]		INT.ADD bidx.s32, {offset_blk_reg_name}.s32, ConstI1.s32')
          swizzle_block.append(f'[Nsw-D---]		INT.MUL bidx.s32, macro_bidx_max.s32, bidx.s32')
          swizzle_block.append(f'[Nsw-D---]   INT.BYP.TL p0, blockidx_xy_in_group.s32, bidx.s32')
          swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALLP0F _, {lable_suffix}SWIZZLE_RES')
          swizzle_block.extend(fast_divmod(f'{inner_bidy_reg_name}', 'mini_x', 'macro_res', 'macro_tile_x_ori', 'macro_tile_x_mul', 'macro_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
          swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, {inner_bidy_reg_name}, ConstI{1}')
          swizzle_block.append(f'[Nws-D---] P0  INT.ADD temp_s0.s32, macro_tile_x_ori.s32, ConstI{1}.neg.s32')
          swizzle_block.append(f'[Nsw-D---] P0  INT.ADD mini_x.s32, temp_s0.s32, mini_x.neg.s32')

          swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALWAYS _, {lable_suffix}SWIZZLE_LAST')
          swizzle_block.append(f'{lable_suffix}SWIZZLE_RES:')
          swizzle_block.extend(fast_divmod(f'{inner_bidy_reg_name}', 'mini_x', 'macro_res', 'res_tile_x_ori', 'res_tile_x_mul', 'res_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
          swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, {inner_bidy_reg_name}, ConstI{1}')
          swizzle_block.append(f'[Nws-D---] P0  INT.ADD temp_s0.s32, res_tile_x_ori.s32, ConstI{1}.neg.s32')
          swizzle_block.append(f'[Nsw-D---] P0  INT.ADD mini_x.s32, temp_s0.s32, mini_x.neg.s32')

          swizzle_block.append(f'{lable_suffix}SWIZZLE_LAST:')
          swizzle_block.append(f'[Nsw-D---]   INT.MADD bidx.s32, macro_tile_x_ori.s32, mini_x.s32, macro_x.s32')
          swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, macro_x, ConstI{1}')
          swizzle_block.append(f'[Nsw-D---] P0  INT.ADD {inner_bidy_reg_name}.s32, {offset_blk_reg_name}.s32, {inner_bidy_reg_name}.neg.s32')
          swizzle_block.append(f'[Nws-D---]   INT.BYP.TE p0, ConstI1.s32, switch_swizzle.s32')
          swizzle_block.append(f'[Nww-D---] P0  FOP.MOV temp_s0, bidx')
          swizzle_block.append(f'[N---D---] P0  FOP.MOV bidx, {inner_bidy_reg_name}')
          swizzle_block.append(f'[N-s-D{grp_mstart_ld_wfc}] P0  FOP.MOV {inner_bidy_reg_name}, temp_s0')

          if group_gemm_mode == 5:
            swizzle_block.append(f'[Nsw-D---]		BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
          if group_gemm_mode == 4:
            swizzle_block.append(f'[NswwD---]     INT.MUL {base_m_idx_reg_name}.s32, mask_m_max.s32, {group_reg_name}.s32')

          swizzle_block.append(f'{lable_suffix}SWIZZLE_END:')
          if not tme_temp_update and not forbid_scale_ptr_update:
            update_scale_ptr(swizzle_block, group_reg_name)
    else:
      if group_gemm_mode == 6:
        # base_k_idx is for scale
        # temp_group = bid / tilexy
        # bid += gridx
        # while true:
        #   while group_nr_k = groupidx[group_id] == 0
        #     group_id ++
        #   if bid < (temp_group + 1) * tilexy:
        #     break
        #   base_k_idx += (group_nr_k + 127) // 128
        #   base_k_idx_tme += group_nr_k
        #   temp_group ++
        #   group_id ++
        #
        if persistence_mode:
          xy_reg = "blockidx_xy_tme" if tme_temp_update else "blockidx_xy"
          group_reg_name = 'group_id_tme' if tme_temp_update and not no_batch_split_epi else 'group_id'
          label_start = f'{lable_suffix}_GROUP_START'
          label_end = f'{lable_suffix}_GROUP_END'
          label_empty_end = f'{lable_suffix}_GROUP_EMPTY_END'
          if lable_suffix == '':
            swizzle_block.append(f'[N-s-D---]    FOP.MOV temp_group, ConstI0')
          else:
            swizzle_block.extend(fast_divmod(f'temp_group', None, f'{xyz_reg}', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
            swizzle_block.append(f'[Nsw-D---]   INT.ADD {xyz_reg}.s32, {xyz_reg}.s32, gridDim_x.s32')
          swizzle_block.append(f'[N-s-D---]   INT.MADD temp_group.s32, fast_xytile_ori.s32, fast_xytile_ori.s32, temp_group.s32')
          swizzle_block.append(f'[Ns--D---]   INT.MUL xxx_tme.s32, {group_reg_name}.s32, ConstI{4}.s32')
          swizzle_block.append(f'{label_start}:')
          swizzle_block.append(f'[N-s-D---]   INT.BYP.TGE p0, {group_reg_name}.s32, nr_group.s32')
          swizzle_block.append(f'[N-w-D---]   CTRL.BR.ALLP0T _, {lable_suffix}SWIZZLE_END')
          swizzle_block.append(f'[Nww-D-o-]		LSU.LD.2D group_nr_k, group_idx_ptr[0:1], xxx_tme, 4, 1, _,  _, group_idx_ptr[0]')
          swizzle_block.append(f'[N-s-D---]   INT.BYP.TE p0, group_nr_k.s32, ConstI{0}.s32')
          swizzle_block.append(f'[N-w-D---]   CTRL.BR.ALLP0F _, {label_empty_end}')
          swizzle_block.append(f'[Nws-D---]   INT.ADD {group_reg_name}.s32, {group_reg_name}.s32, ConstI{1}.s32')
          swizzle_block.append(f'[Ns--D---]   INT.ADD xxx_tme.s32, xxx_tme.s32, ConstI{4}.s32')
          swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALWAYS _, {label_start}')
          swizzle_block.append(f'{label_empty_end}:')
          swizzle_block.append(f'[Nsw-D---]   INT.BYP.TL p0, {xyz_reg}.s32, temp_group.s32')
          swizzle_block.append(f'[Nw--D---]   CTRL.BR.ALLP0T _, {label_end}')
          if lable_suffix == '' or tme_temp_update:
            swizzle_block.append(f'[N---D---]   INT.ADD base_k_idx_tme.s32, base_k_idx_tme.s32, group_nr_k.s32')
          if block_group_quant_mode and not tme_temp_update:
            swizzle_block.append(f'[Ns--D---]   INT.ADD temp_s0.s32, group_nr_k.s32, ConstI{quant_tile-1}.s32')
            swizzle_block.append(f'[Ns--D---]   BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
            swizzle_block.append(f'[Nw--D---]   INT.ADD base_k_idx.s32, base_k_idx.s32, temp_s0.s32')
          swizzle_block.append(f'[N---D---]   INT.ADD temp_group.s32, temp_group.s32, fast_xytile_ori.s32')
          swizzle_block.append(f'[N---D---]   INT.ADD {group_reg_name}.s32, {group_reg_name}.s32, ConstI{1}.s32')
          swizzle_block.append(f'[Ns--D---]   INT.ADD xxx_tme.s32, xxx_tme.s32, ConstI{4}.s32')
          swizzle_block.append(f'[Nw--D---]   CTRL.BR.ALWAYS _, {label_start}')
          swizzle_block.append(f'{label_end}:')
          swizzle_block.extend(fast_divmod(f'temp_group', f'{xy_reg}', f'{xyz_reg}', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
        else:
          label_start = f'{lable_suffix}_GROUP_START'
          label_end = f'{lable_suffix}_GROUP_END'
          label_empty_end = f'{lable_suffix}_GROUP_EMPTY_END'
          xy_reg = "blockidx_xy"
          swizzle_block.append(f'[N---D---]    FOP.MOV temp_group, ConstI0')
          swizzle_block.append(f'[N-s-D---]    FOP.MOV xxx_tme, ConstI0')
          swizzle_block.append(f'[N-s-D---]   INT.BYP.TGE p0, group_id.s32, nr_group.s32')
          swizzle_block.append(f'[N-w-D---]   CTRL.BR.ALLP0T _, {lable_suffix}SWIZZLE_END')
          swizzle_block.append(f'{label_start}:')
          swizzle_block.append(f'[Nww-D-o-]		LSU.LD.2D group_nr_k, group_idx_ptr[0:1], xxx_tme, 4, 1, _,  _, group_idx_ptr[0]')
          swizzle_block.append(f'[Ns--D---]   INT.BYP.TE p0, temp_group.s32, group_id.s32')
          swizzle_block.append(f'[Nw--D---]   CTRL.BR.ANYP0T _, {label_end}')
          if lable_suffix == '' or tme_temp_update:
            swizzle_block.append(f'[N---D---]   INT.ADD base_k_idx_tme.s32, base_k_idx_tme.s32, group_nr_k.s32')
          if block_group_quant_mode and not tme_temp_update:
            swizzle_block.append(f'[Ns--D---]   INT.ADD temp_s0.s32, group_nr_k.s32, ConstI{quant_tile-1}.s32')
            swizzle_block.append(f'[Ns--D---]   BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
            swizzle_block.append(f'[Nw--D---]   INT.ADD base_k_idx.s32, base_k_idx.s32, temp_s0.s32')
          swizzle_block.append(f'[N---D---]   INT.ADD xxx_tme.s32, xxx_tme.s32, ConstI{4}.s32')
          swizzle_block.append(f'[Ns--D---]   INT.ADD temp_group.s32, temp_group.s32, ConstI{1}.s32')
          swizzle_block.append(f'[Ns--D---]   INT.BYP.TLE p0, temp_group.s32, group_id.s32')
          swizzle_block.append(f'[Nw--D---]   CTRL.BR.ANYP0T _, {label_start}')
          swizzle_block.append(f'{label_end}:')
          swizzle_block.append(f'[Ns--D---]   INT.BYP.TE p0, group_nr_k.s32, ConstI0.s32')
          swizzle_block.append(f'[NwwwD---]		CTRL.BR.ANYP0T _, GLOBAL_CODE_END_FINAL')

      if fast_persist_blk_update and (not tme_temp_update and lable_suffix !=""):
        pass
        # macro_x, mini_x, macro_res
        # bidy, bidx
      else:
        swizzle_block.extend(fast_divmod('macro_x', 'macro_res', f'{xy_reg if group_gemm_mode == 6 else xyz_reg}', 'macro_tile_size_ori', 'macro_tile_size_mul', 'macro_tile_size_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))

        swizzle_block.append(f'[Nsw-D---]   INT.BYP.TL p0, {xy_reg if group_gemm_mode == 6 else xyz_reg}.s32, macro_bid_max.s32')
        swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALLP0F _, {lable_suffix}SWIZZLE_RES')
        swizzle_block.extend(fast_divmod('bidy', 'mini_x', 'macro_res', 'macro_tile_x_ori', 'macro_tile_x_mul', 'macro_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
        swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, bidy, ConstI{1}')
        swizzle_block.append(f'[Nws-D---] P0  INT.ADD temp_s0.s32, macro_tile_x_ori.s32, ConstI{1}.neg.s32')
        swizzle_block.append(f'[Nsw-D---] P0  INT.ADD mini_x.s32, temp_s0.s32, mini_x.neg.s32')


        swizzle_block.append(f'[Nww-D---]   CTRL.BR.ALWAYS _, {lable_suffix}SWIZZLE_LAST')
        swizzle_block.append(f'{lable_suffix}SWIZZLE_RES:')
        swizzle_block.extend(fast_divmod('bidy', 'mini_x', 'macro_res', 'res_tile_x_ori', 'res_tile_x_mul', 'res_tile_x_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
        swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, bidy, ConstI{1}')
        swizzle_block.append(f'[Nws-D---] P0  INT.ADD temp_s0.s32, res_tile_x_ori.s32, ConstI{1}.neg.s32')
        swizzle_block.append(f'[Nsw-D---] P0  INT.ADD mini_x.s32, temp_s0.s32, mini_x.neg.s32')

        swizzle_block.append(f'{lable_suffix}SWIZZLE_LAST:')
        swizzle_block.append(f'[Nsw-D---]   INT.MADD bidx.s32, macro_tile_x_ori.s32, mini_x.s32, macro_x.s32')
        swizzle_block.append(f'[Nsw-D---]   BIT.LUT.AND.TNZ p0, macro_x, ConstI{1}')
        swizzle_block.append(f'[Nsw-D---] P0  INT.ADD bidy.s32, max_tile_y.s32, bidy.neg.s32')

        swizzle_block.append(f'[Nws-D---]   INT.BYP.TE p0, ConstI1.s32, switch_swizzle.s32')
        swizzle_block.append(f'[Nww-D---] P0  FOP.MOV temp_s0, bidx')
        swizzle_block.append(f'[N---D---] P0  FOP.MOV bidx, bidy')
        swizzle_block.append(f'[N{last_fop_fence}--D---] P0  FOP.MOV bidy, temp_s0')
        swizzle_block.append(f'{lable_suffix}SWIZZLE_END:')
    if group_gemm_mode in (2, 3):
      # swizzle_block = []
      update_group_reg(swizzle_block, lable_suffix=lable_suffix, tme_temp_update=tme_temp_update, forbid_scale_ptr_update=forbid_scale_ptr_update)
  rst.extend(swizzle_block)


def ab_mxs_ld_baseoffset_calc(rst):
    mxs_nr_m_reg = 'scale_a_m'
    if ph1s_mxs_mgroup_gemm:
      if group_gemm_mode == 3:
          mxs_nr_m_reg = f'ConstI{nr_m_block}'
      else:
          mxs_nr_m_reg = 'group_nr_m_mxs'
      if a_quant_mode == 3:
        rst.append(f'[Ns--D---]	    INT.ADD scale_a_m_block.s32, ConstI{quant_tile-1}.s32, {mxs_nr_m_reg}.s32')
        rst.append(f'[Ns--D---]	    BIT.ROT.LSR scale_a_m_block, ConstI{lg_quant_tile}, scale_a_m_block')
        mxs_nr_m_reg = 'scale_a_m_block'
      rst.append(f'[Nww-D---]	    INT.MUL s_mxs_a_stride.s32, {mxs_nr_m_reg}.s32, ConstI{a_mxs_ld_k_stride}.s32')
      rst.append(f'[N---D---]	    INT.MUL s_mxs_b_stride.s32, scale_b_n.s32, ConstI{b_mxs_ld_k_stride}.s32')

    nr_tilen_threads = quant_tile // 4
    lg_nr_tilen_threads_sft = int(math.log2(nr_tilen_threads))
    if mxs_ld_opt:
      if a_quant_mode == 4 and b_quant_mode == 4:
        rst.append(f'[Nsw-Dw--]		BIT.AND.LSL temp_s0, ConstI5, ConstI3, warp_idx')
        rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[Nw-sD---]		BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
        rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, tid_in_warp.s32')
        rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, tid_in_warp.s32')
        rst.append(f'[Nw-wD---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s0.s32')
        rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, tile_m_inner_mxs.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
            rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
            rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
            rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
            rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, base_m_idx.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')

        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
          rst.append(f'[Nw--D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
          rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 4 and b_quant_mode == 3:
          rst.append(f'[Nsw-Dw--]		BIT.AND.LSL temp_s0, ConstI5, ConstI3, warp_idx')
          rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
          if ph1s_mxs_mgroup_gemm:
            if group_gemm_mode == 3:
              rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
            else:
              rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
          rst.append(f'[Nw-sD---]		BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
          rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, tid_in_warp.s32')
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, tid_in_warp.s32')
          rst.append(f'[Nw-sD---]		BIT.ROT.LSR b_mxs_ld_offset_base, ConstI{lg_quant_tile}, b_mxs_ld_offset_base')
          rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[N-swD---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s0.s32')
          if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, tile_m_inner_mxs.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          elif group_gemm_mode == 4:
              rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
              rst.append(f'[N-s-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
              rst.append(f'[Nww-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
              rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          elif group_gemm_mode == 5:
            rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, base_m_idx.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
            rst.append(f'[N-w-D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
            rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 3 and b_quant_mode == 3:
          rst.append(f'[Nsw-Dw--]		BIT.AND.LSL temp_s0, ConstI5, ConstI3, warp_idx')
          rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
          if ph1s_mxs_mgroup_gemm:
            if group_gemm_mode == 3:
              rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
            else:
              rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
          rst.append(f'[Nw-sD---]		BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
          rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, tid_in_warp.s32')
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, tid_in_warp.s32')
          rst.append(f'[Nw--D---]		BIT.ROT.LSR b_mxs_ld_offset_base, ConstI{lg_quant_tile}, b_mxs_ld_offset_base')
          rst.append(f'[N-s-D---]		BIT.ROT.LSR a_mxs_ld_offset_base, ConstI{lg_quant_tile}, a_mxs_ld_offset_base')
          rst.append(f'[NswwD---]		INT.MADD a_mxs_ld_offset_base.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[N-swD---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s0.s32')
          if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          elif group_gemm_mode == 4:
              rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
              rst.append(f'[N-s-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
              rst.append(f'[Nww-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
              rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          elif group_gemm_mode == 5:
            rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
          if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
            rst.append(f'[N-w-D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
            rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 3 and b_quant_mode == 4:
        rst.append(f'[Nsw-Dw--]		BIT.AND.LSL temp_s0, ConstI5, ConstI3, warp_idx')
        rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[Nw-sD---]		BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, temp_s0')
        rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, tid_in_warp.s32')
        rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, tid_in_warp.s32')
        rst.append(f'[Nw-wD---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s0.s32')
        rst.append(f'[N-s-D---]		BIT.ROT.LSR a_mxs_ld_offset_base, ConstI{lg_quant_tile}, a_mxs_ld_offset_base')
        rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
            rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
            rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
            rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
            rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')

        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
          rst.append(f'[Nw--D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
          rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')

      if group_gemm_mode == 6:
        rst.append(f'[N---D---]		FOP.MOV s_mxs_scale_k_idx, base_k_idx')
        rst.append(f'[Ns--D---]		FOP.MOV s_mxs_scale_k_idx_pre, base_k_idx')
      else:
        rst.append(f'[N---D---]		FOP.MOV s_mxs_scale_k_idx, ConstI0')
        rst.append(f'[Ns--D---]		FOP.MOV s_mxs_scale_k_idx_pre, ConstI0')
    else:
      if a_quant_mode == 4 and b_quant_mode == 4:
        rst.append(f'[Nsw-Dw--]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        rst.append(f'[N---D---]		BIT.LUT.AND a_mxs_ld_offset0, ConstI{a_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[N-s-D---]		BIT.LUT.AND b_mxs_ld_offset0, ConstI{b_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0.s32')
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, tile_m_inner_mxs.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
          rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
          rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
          rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, base_m_idx.s32')
          rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
          rst.append(f'[N-w-D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
          rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 4 and b_quant_mode == 3:
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[Ns--Dw--]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[N-s-Dw--]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        rst.append(f'[N---D---]		BIT.LUT.AND a_mxs_ld_offset0, ConstI{a_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Ns--D---]		BIT.LUT.AND b_mxs_ld_offset0, ConstI{b_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0.s32')
        rst.append(f'[Nsw-D---]		BIT.ROT.LSR b_mxs_ld_offset_base, ConstI{lg_quant_tile}, b_mxs_ld_offset_base')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, tile_m_inner_mxs.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
          rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
          rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
          rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, base_m_idx.s32')
          rst.append(f'[Nws-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
            rst.append(f'[Nw--D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
            rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 3 and b_quant_mode == 3:
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[Ns--Dw--]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[N-s-Dw--]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        rst.append(f'[N---D---]		BIT.LUT.AND a_mxs_ld_offset0, ConstI{a_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Ns--D---]		BIT.LUT.AND b_mxs_ld_offset0, ConstI{b_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0.s32')
        rst.append(f'[N-w-D---]		BIT.ROT.LSR b_mxs_ld_offset_base, ConstI{lg_quant_tile}, b_mxs_ld_offset_base')
        rst.append(f'[Ns--D---]		BIT.ROT.LSR a_mxs_ld_offset_base, ConstI{lg_quant_tile}, a_mxs_ld_offset_base')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
          rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
          rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
          rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
          rst.append(f'[Nws-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
            rst.append(f'[Nw--D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
            rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')
      elif a_quant_mode == 3 and b_quant_mode == 4:
        rst.append(f'[Nsw-Dw--]		INT.MADD b_mxs_ld_offset_base.s32, ConstI{tce_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        rst.append(f'[N---D---]		BIT.LUT.AND a_mxs_ld_offset0, ConstI{a_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[N-s-D---]		BIT.LUT.AND b_mxs_ld_offset0, ConstI{b_nr_threads_mxs-1}, threadIdx_x')
        rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset_base.s32, ConstI4.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0.s32')
        if ph1s_mxs_mgroup_gemm:
          if group_gemm_mode == 3:
            rst.append(f'[N-s-D---]		INT.MUL a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, squad_m_idx.s32')
          else:
            rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m_inner_mxs.s32, squad_m_idx.s32')
        else:
          rst.append(f'[N-s-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI{tce_m_block}.s32, tile_m.s32, squad_m_idx.s32')
        rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, ConstI4.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[Ns--D---]		BIT.ROT.LSR a_mxs_ld_offset_base, ConstI{lg_quant_tile}, a_mxs_ld_offset_base')
        if group_gemm_mode == 3:
            rst.append(f'[Nws-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
            rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
            rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 4:
          rst.append(f'[N---D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nws-D---]		INT.MUL temp_s0.s32, scale_a_k.s32, group_id.s32')
          rst.append(f'[N-w-D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_m.s32, a_mxs_ld_offset_base.s32, temp_s0.s32')
          rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        elif group_gemm_mode == 5:
          rst.append(f'[N-s-D---]		INT.MUL temp_s1.s32, scale_b_k.s32, group_id.s32')
          rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset_base.s32, scale_a_k.s32, a_mxs_ld_offset_base.s32, scale_a_m_block_cum.s32')
          rst.append(f'[N-s-D---]		INT.MADD b_mxs_ld_offset_base.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, temp_s1.s32')
        if not no_batch_split_epi and not ph1s_mxs_mgroup_gemm and not ph1s_mxs_kgroup_gemm:
          rst.append(f'[N-w-D---]		INT.MADD b_mxs_ld_offset_base.s32, batch_stride_scale_b.s32, b_mxs_ld_offset_base.s32, batch_id.s32')
          rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset_base.s32, batch_stride_scale_a.s32, a_mxs_ld_offset_base.s32, batch_id.s32')

      if group_gemm_mode == 6:
        if mxs_ld_opt:
          rst.append(f'[Ns--D---]		FOP.MOV s_mxs_scale_k_idx, base_k_idx')
        else:
          rst.append(f'[Ns--D---]		BIT.ROT.LSL s_mxs_scale_k_idx, ConstI{lg_quant_tile}, base_k_idx')
      else:
        rst.append(f'[Ns--D---]		FOP.MOV s_mxs_scale_k_idx, ConstI0')


def ab_mxs_ld(rst, persistence_ld=False):
    # ty_in_mxs = tid % 128 // (tce_m_block//4)
    # tx_in_mxs = tid % 128 %  (tce_m_block//4)
    # pergroup_a_mxs_ld_offset0 = (tile_m + squad_m_idx * tce_m_block + tx_in_mxs * 4 + 0) + (s_mxs_scale_k_idx + ty_in_mxs * 32 + reg_id * (nr_k_block//mxs_nr_ld)) / Nc * scale_a_m
    # perblock_a_mxs_ld_offset0 = (tile_m + squad_m_idx * tce_m_block + tx_in_mxs // nr_tilen_threads * Nc) / Nc + (s_mxs_scale_k_idx + ty_in_mxs * 32 + reg_id * (nr_k_block//mxs_nr_ld)) / Nc * scale_a_m
    # pergroup_a_mxs_ld_offset0_pre = (tile_m + squad_m_idx * tce_m_block + tx_in_mxs * 4 + 0) + (s_mxs_scale_k_idx + nr_k_block + ty_in_mxs * 32 + reg_id * (nr_k_block//mxs_nr_ld)) / Nc * scale_a_m
    # pergroup_b_mxs_ld_offset0 = (tile_n + squad_n_idx * tce_n_block + tx_in_mxs * 4 + 0) + (s_mxs_scale_k_idx + ty_in_mxs * 32 + reg_id * (nr_k_block//mxs_nr_ld)) / Nc * scale_b_n
    # perblock_b_mxs_ld_offset0 = (tile_n + squad_n_idx * tce_n_block + tx_in_mxs // nr_tilen_threads * Nc) / Nc + (s_mxs_scale_k_idx + ty_in_mxs * 32 + reg_id * (nr_k_block//mxs_nr_ld)) / Nc * scale_b_n
    mxs_nr_m_reg = 'scale_a_m'
    if ph1s_mxs_mgroup_gemm:
      if group_gemm_mode == 3:
        mxs_nr_m_reg = f'ConstI{nr_m_block}'
      else:
        mxs_nr_m_reg = 'group_nr_m_mxs'
      if a_quant_mode == 3:
        mxs_nr_m_reg = 'scale_a_m_block'
    if persistence_ld:
      rst.append(f'[N---Dw--]		CTRL.NOP')
    mxs_a_burst_x = 4 if a_quant_mode == 4 else 1
    mxs_b_burst_x = 4 if b_quant_mode == 4 else 1
    if mxs_ld_opt:
      bst_stride_a = 's_mxs_a_stride' if a_mxs_ld_k_stride > 0 else '_'
      bst_stride_b = 's_mxs_b_stride' if b_mxs_ld_k_stride > 0 else '_'
      mxs_input_a_name = input_a_scale_name if ph1s_mxs_mgroup_gemm else 'input_a_scale'
      mxs_input_b_name = input_b_scale_name if ph1s_mxs_mgroup_gemm else 'input_b_scale'

      rst.append(f'[Nsw-D---]		INT.MADD a_mxs_ld_offset0.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, s_mxs_scale_k_idx.s32')
      rst.append(f'[Nw--D---]		INT.MADD a_mxs_ld_offset0_pre.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, s_mxs_scale_k_idx_pre.s32')
      if ph1s_mxs_mgroup_gemm and use_uncontig_scale_ptr:
        pass
        rst.append(f'[N-w-D---]      FOP.MOV.BST4 {input_a_scale_name}[0:3], {input_a_scale_src_name}[0:3]')
        rst.append(f'[N-s-D---]      FOP.MOV.BST4 {input_b_scale_name}[0:3], {input_b_scale_src_name}[0:3]')
      rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset0.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, s_mxs_scale_k_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset0_pre.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, s_mxs_scale_k_idx_pre.s32')

      rst.append(f'[Nww-D-s-]	    LSU.LD.2D mxs_a_[0], {mxs_input_a_name}[0:1], a_mxs_ld_offset0, {mxs_a_burst_x}, {a_mxs_nr_ld}, {bst_stride_a}, _, {mxs_input_a_name}[0]')
      rst.append(f'[N---D-s-]	    LSU.LD.2D mxs_b_[0], {mxs_input_b_name}[0:1], b_mxs_ld_offset0, {mxs_b_burst_x}, {b_mxs_nr_ld}, {bst_stride_b}, _, {mxs_input_b_name}[0]')
      rst.append(f'[N---D-s-]	    LSU.PREFETCH.2D {mxs_input_a_name}[0:1], a_mxs_ld_offset0_pre, {mxs_a_burst_x}, {a_mxs_nr_ld}, {bst_stride_a}, ROBUST_REG={mxs_input_a_name}[0]')
      rst.append(f'[N-s-D-s-]	    LSU.PREFETCH.2D {mxs_input_b_name}[0:1], b_mxs_ld_offset0_pre, {mxs_b_burst_x}, {b_mxs_nr_ld}, {bst_stride_b}, ROBUST_REG={mxs_input_b_name}[0]')
    else:
      bst_stride_a = 's_mxs_a_stride' if a_mxs_ld_k_stride > 0 else '_'
      bst_stride_b = 's_mxs_b_stride' if b_mxs_ld_k_stride > 0 else '_'
      mxs_input_a_name = input_a_scale_name if ph1s_mxs_mgroup_gemm else 'input_a_scale'
      mxs_input_b_name = input_b_scale_name if ph1s_mxs_mgroup_gemm else 'input_b_scale'

      if tce_m_block == tce_n_block:
        rst.append(f'[Ns--D---]		BIT.AND.LSR a_mxs_ld_offset0, ConstI{a_lg_nr_threads_mxs}, ConstI127, threadIdx_x')
        rst.append(f'[Nws-D---]		INT.MADD a_mxs_ld_offset0.s32, ConstI32.s32, s_mxs_scale_k_idx.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[Nsw-D---]		INT.ADD a_mxs_ld_offset0_pre.s32, ConstI{nr_k_block}.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[Nw--D---]		BIT.ROT.LSR a_mxs_ld_offset0, ConstI{lg_quant_tile}, a_mxs_ld_offset0')
        rst.append(f'[Nws-D---]		BIT.ROT.LSR a_mxs_ld_offset0_pre, ConstI{lg_quant_tile}, a_mxs_ld_offset0_pre')
        rst.append(f'[Nsw-D---]		INT.MADD b_mxs_ld_offset0.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        if ph1s_mxs_mgroup_gemm and use_uncontig_scale_ptr:
          rst.append(f'[N-w-D---]      FOP.MOV.BST4 {input_a_scale_name}[0:3], {input_a_scale_src_name}[0:3]')
          rst.append(f'[N-s-D---]      FOP.MOV.BST4 {input_b_scale_name}[0:3], {input_b_scale_src_name}[0:3]')
        rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset0.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset0_pre.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, a_mxs_ld_offset0_pre.s32')
        rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset0_pre.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0_pre.s32')
      else:
        rst.append(f'[N---D---]		BIT.AND.LSR a_mxs_ld_offset0, ConstI{a_lg_nr_threads_mxs}, ConstI127, threadIdx_x')
        rst.append(f'[Ns--D---]		BIT.AND.LSR b_mxs_ld_offset0, ConstI{b_lg_nr_threads_mxs}, ConstI127, threadIdx_x')
        rst.append(f'[Nww-D---]		INT.MADD a_mxs_ld_offset0.s32, ConstI32.s32, s_mxs_scale_k_idx.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset0.s32, ConstI32.s32, s_mxs_scale_k_idx.s32, b_mxs_ld_offset0.s32')
        rst.append(f'[Nw--D---]		INT.ADD a_mxs_ld_offset0_pre.s32, ConstI{nr_k_block}.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[Ns--D---]		INT.ADD b_mxs_ld_offset0_pre.s32, ConstI{nr_k_block}.s32, b_mxs_ld_offset0.s32')
        rst.append(f'[Nw--D---]		BIT.ROT.LSR a_mxs_ld_offset0, ConstI{lg_quant_tile}, a_mxs_ld_offset0')
        rst.append(f'[N---D---]		BIT.ROT.LSR b_mxs_ld_offset0, ConstI{lg_quant_tile}, b_mxs_ld_offset0')
        rst.append(f'[N---D---]		BIT.ROT.LSR a_mxs_ld_offset0_pre, ConstI{lg_quant_tile}, a_mxs_ld_offset0_pre')
        rst.append(f'[Ns--D---]		BIT.ROT.LSR b_mxs_ld_offset0_pre, ConstI{lg_quant_tile}, b_mxs_ld_offset0_pre')
        rst.append(f'[Ns--D---]		INT.MADD b_mxs_ld_offset0.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0.s32')
        if ph1s_mxs_mgroup_gemm and use_uncontig_scale_ptr:
          rst.append(f'[N-w-D---]      FOP.MOV.BST4 {input_a_scale_name}[0:3], {input_a_scale_src_name}[0:3]')
          rst.append(f'[N-s-D---]      FOP.MOV.BST4 {input_b_scale_name}[0:3], {input_b_scale_src_name}[0:3]')
        rst.append(f'[N---D---]		INT.MADD a_mxs_ld_offset0.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0.s32')
        rst.append(f'[N---D---]		INT.MADD b_mxs_ld_offset0_pre.s32, scale_b_n.s32, b_mxs_ld_offset_base.s32, b_mxs_ld_offset0_pre.s32')
        rst.append(f'[Ns--D---]		INT.MADD a_mxs_ld_offset0_pre.s32, {mxs_nr_m_reg}.s32, a_mxs_ld_offset_base.s32, a_mxs_ld_offset0_pre.s32')
      rst.append(f'[Nww-D-s-]	    LSU.LD.2D mxs_a_[0], {mxs_input_a_name}[0:1], a_mxs_ld_offset0, {mxs_a_burst_x}, {a_mxs_nr_ld}, {bst_stride_a}, _, {mxs_input_a_name}[0]')
      rst.append(f'[N---D-s-]	    LSU.LD.2D mxs_b_[0], {mxs_input_b_name}[0:1], b_mxs_ld_offset0, {mxs_b_burst_x}, {b_mxs_nr_ld}, {bst_stride_b}, _, {mxs_input_b_name}[0]')
      rst.append(f'[N---D-s-]	    LSU.PREFETCH.2D {mxs_input_a_name}[0:1], a_mxs_ld_offset0_pre, {mxs_a_burst_x}, {a_mxs_nr_ld}, {bst_stride_a}, ROBUST_REG={mxs_input_a_name}[0]')
      rst.append(f'[N-s-D-s-]	    LSU.PREFETCH.2D {mxs_input_b_name}[0:1], b_mxs_ld_offset0_pre, {mxs_b_burst_x}, {b_mxs_nr_ld}, {bst_stride_b}, ROBUST_REG={mxs_input_b_name}[0]')


def init_tme(rst, persistence_init=False, suffix='', tme_temp_update=False):
  split_k_reg_name = 'split_k_id_tme' if persistence_init else 'split_k_id'
  batch_reg_name = 'batch_id_tme' if persistence_init else 'batch_id'

  if group_gemm_mode in (1, 3, 4, 5):
    batch_reg_name = "group_id_tme" if tme_temp_update and not no_batch_split_epi else "group_id"
    base_m_idx_reg_name = "base_m_idx_tme" if tme_temp_update and not no_batch_split_epi else "base_m_idx"
    inner_bidy_reg_name = "inner_bidy_tme" if tme_temp_update and not no_batch_split_epi else "inner_bidy"
  if not persistence_init:
    tile_n_capture_fence = '[NwwsD---]' if mx3_bscale_e8m0 else '[Nww-D---]'
    rst.append(f'{tile_n_capture_fence}		INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, bidx.s32')
    update_tile_m(rst)
    if mx3_bscale_e8m0:
      rst.append(f'[N-swD---]		FOP.MOV mx3_saved_tile_n, tile_n')
    if group_gemm_mode in (1, 4, 5):
      assert not tme_temp_update
      rst.append(f'[N---D---]		INT.ADD  group_nr_m_max.s32, group_nr_m.s32, {base_m_idx_reg_name}.s32')
    elif group_gemm_mode == 3:
      rst.append(f'[N-w-D---]     INT.ADD group_nr_m_max.s32, ConstI{nr_m_block}.s32, group_id_offset.s32')

    if tme_warp_used_a == tme_warp_used_b: # == 1 or 2
      rst.append(f'[N-s-D---]          BIT.LUT.AND tme_warp_idx, ConstI{tme_warp_and_a}, warp_idx')
    elif tme_warp_used_a != 1:
      rst.append(f'[N-s-D---]          BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI1, warp_idx')
      rst.append(f'[N-s-D---]          INT.BYP.PRB tme_warp_idx.s32, ConstI1.s32, ConstI0.s32.BYP0, p0')
    elif tme_warp_used_b != 1:
      rst.append(f'[N-s-D---]          BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI3, warp_idx')
      rst.append(f'[N-s-D---]          INT.BYP.PRB tme_warp_idx.s32, ConstI1.s32, ConstI0.s32.BYP0, p0')

    if no_batch_split_epi or group_gemm_mode in (1, 3, 4, 5):
      rst.append(f'[Nsw-D---]		INT.ADD remain_k.s32, nr_k.s32, ConstI{nr_k_block}.neg.s32')
    elif group_gemm_mode == 2:
      rst.append(f'[Nsw-D---]		INT.ADD remain_k.s32, group_nr_k.s32, base_k_idx.neg.s32')
      rst.append(f'[N---D---]		INT.ADD {nr_k_tme_reg_name}.s32, group_nr_k.s32, base_k_idx.neg.s32')
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
    elif group_gemm_mode == 6:
      rst.append(f'[N-s-D---]   FOP.MOV {nr_k_tme_reg_name}, group_nr_k')
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, group_nr_k.s32, ConstI{nr_k_block}.neg.s32')
    else:
      if slice_k:
        rst.append(f'[Ns--D---]		INT.MADD remain_k.s32, k_part_block.neg.s32, nr_k.s32, squad_idx_wait_flag.u8.e0')
        rst.append(f'[Ns--D---]		INT.BYP.TL.TB1B0 remain_k.s32, remain_k.s32.BYP1, k_part_block.s32.BYP0')
        rst.append(f'[Ns--D---]		INT.MADD {nr_k_tme_reg_name}.s32, k_part_block.s32, remain_k.s32, squad_idx_wait_flag.u8.e0')
        rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
        rst.append(f'[N-s-D---]		INT.MUL tme_tile_k.s32, k_part_block.s32, squad_idx_wait_flag.u8.e0')
      else:
        rst.append(f'[Ns--D---]		INT.MADD remain_k.s32, k_part_block.neg.s32, nr_k.s32, split_k_id.s32')
        rst.append(f'[Ns--D---]		INT.BYP.TL.TB1B0 remain_k.s32, remain_k.s32.BYP1, k_part_block.s32.BYP0')
        rst.append(f'[Ns--D---]		INT.MADD {nr_k_tme_reg_name}.s32, k_part_block.s32, remain_k.s32, split_k_id.s32')
        rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
        rst.append(f'[N-s-D---]		INT.MUL tme_tile_k.s32, k_part_block.s32, {split_k_reg_name}.s32')
        if fp4_enable and not tme_load_early:
          rst.append(f'[Ns--D---]		BIT.ROT.LSR {nr_k_tme_reg_name}, ConstI1, {nr_k_tme_reg_name}')
  else:
    if not (no_batch_split_epi or group_gemm_mode != 0):
      rst.append(f'[Ns--D---]		INT.MADD {nr_k_tme_reg_name}.s32, k_part_block.neg.s32, nr_k.s32, {split_k_reg_name}.s32')
      rst.append(f'[Ns--D---]		INT.BYP.TL.TB1B0 {nr_k_tme_reg_name}.s32, {nr_k_tme_reg_name}.s32.BYP1, k_part_block.s32.BYP0')
      rst.append(f'[Ns--D---]		INT.MADD {nr_k_tme_reg_name}.s32, k_part_block.s32, {nr_k_tme_reg_name}.s32, {split_k_reg_name}.s32')
      rst.append(f'[N-s-D---]		INT.MUL tme_tile_k.s32, k_part_block.s32, {split_k_reg_name}.s32')
      if fp4_enable and not tme_load_early:
        rst.append(f'[Ns--D---]		BIT.ROT.LSR {nr_k_tme_reg_name}, ConstI1, {nr_k_tme_reg_name}')
    elif group_gemm_mode == 2:
      rst.append(f'[N---D---]		INT.ADD {nr_k_tme_reg_name}.s32, group_nr_k.s32, base_k_idx.neg.s32')
    elif group_gemm_mode == 6:
      rst.append(f'[N---D---]   FOP.MOV {nr_k_tme_reg_name}, group_nr_k')



  if tme_load_early:
    label_end_name = f'LOAD_INIT_{suffix}_END'
    label_b_name = f'LOAD_INIT_B_{suffix}'
    rst.append(f'[Nww-D---]		INT.ADD temp_s1.s8, ConstI{nr_tme_a+1}.neg.s8, iconst_nr_buffer_bar_base_flag.s8.e2')
    rst.append(f'[N-s-D---]		INT.ADD temp_s0.s8, ConstI1.neg.s8, iconst_nr_buffer_bar_base_flag.s8.e2')

    if n_split:
      rst.append(f'[Ns--D---]		INT.BYP.TE p0, iconst_nr_buffer_bar_base_flag.u8.e2, ConstI0.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {label_end_name}')
      rst.append(f'[Ns--D---]		INT.BYP.TG p0, iconst_nr_buffer_bar_base_flag.u8.e2, ConstI{nr_tme_a}.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {label_b_name}')
    else:
      rst.append(f'[Ns--D---]		BIT.LUT.AND.TNZ p0, ConstI2, warp_idx')
      rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {label_b_name}')

    if group_gemm_mode in (1, 4, 5):
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_m.s32, ConstI{nr_m_block}.s32, {base_m_idx_reg_name}.s32, {inner_bidy_reg_name}.s32')
      if trans_a and a_dtype.bits < 8:
        rst.append(f'[Ns--D---]     BIT.ROT.LSR tme_tile_m, ConstI{int(math.log2(8//a_dtype.bits))}, tme_tile_m')
    elif group_gemm_mode == 3:
      rst.append(f'[Ns--D---]		INT.MUL tme_tile_m.s32, ConstI{nr_m_block}.s32, bidy.s32')
    else:
      rst.append(f'[Ns--D---]		INT.MUL tme_tile_m.s32, ConstI{tme_m_block}.s32, bidy.s32')
    rst.append(f'[N-s-D---]		INT.MADD sts_x_warp_offset.s32, ConstI{squad_m_block*nr_k_block*a_dtype.bits//8}.s32, ConstI{lm_a_base}.s32, temp_s0.s32')
    if n_split:
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_m.s32, ConstI{nr_k_block*a_dtype.bits//8}.s32, tme_tile_m.s32, temp_s0.s32')
    elif trans_a and a_dtype.bits < 8:
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_m.s32, ConstI{squad_m_block*min(a_dtype.bits, 8)//8}.s32, tme_tile_m.s32, temp_s0.s32')
    else:
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_m.s32, ConstI{squad_m_block}.s32, tme_tile_m.s32, temp_s0.s32')
    if tme_warp_and_a != 0:
      rst.append(f'[N-s-D---]		INT.MADD sts_x_warp_offset.s32, ConstI{tme_warp_m_block*nr_k_block*a_dtype.bits//8}.s32, sts_x_warp_offset.s32, tme_warp_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_m.s32, ConstI{tme_warp_m_block}.s32, tme_tile_m.s32, tme_warp_idx.s32')
    if use_slot_ab_desc:
      rst.append(f'[N---D---]		FOP.MOV.BST2 {a_desc_reg_name}[0:1], a_desc_addr[0:1]')
    if no_batch_split_epi or group_gemm_mode != 0:
      if group_gemm_mode == 6:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{a_k_idx}], base_k_idx_tme')
      elif group_gemm_mode == 2:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{a_k_idx}], base_k_idx')
      else:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{a_k_idx}], ConstI0')
      rst.append(f'[N---D---]		FOP.MOV tile_k_idx, ConstI0')
      rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[2], ConstI0')
    else:
      if not trans_a and a_dtype.bits < 8:
        rst.append(f'[Nsw-D---]		BIT.ROT.LSR tile_x_idxs[{a_k_idx}], ConstI1, tme_tile_k')
      else:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{a_k_idx}], tme_tile_k')
      rst.append(f'[N---D---]		FOP.MOV tile_k_idx, tme_tile_k')
      rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[2], {batch_reg_name}')
    rst.append(f'[Ns--D---]		FOP.MOV tile_x_idxs[{a_m_idx}], tme_tile_m')
    rst.append(f'[Nww-D---]		CTRL.BR.ALWAYS _, {label_end_name}')

    rst.append(f'{label_b_name}:')
    rst.append(f'[Ns--D---]		INT.MUL tme_tile_n.s32, ConstI{tme_n_block}.s32, bidx.s32')
    rst.append(f'[N-s-D---]		INT.MADD sts_x_warp_offset.s32, ConstI{squad_n_block*nr_k_block*b_dtype.bits//8}.s32, ConstI{lm_b_base}.s32, temp_s1.s32')
    rst.append(f'[Ns--D---]		INT.MADD tme_tile_n.s32, ConstI{squad_n_block_tme}.s32, tme_tile_n.s32, temp_s1.s32')
    if tme_warp_and_b != 0:
      rst.append(f'[N-s-D---]		INT.MADD sts_x_warp_offset.s32, ConstI{tme_warp_n_block*nr_k_block*b_dtype.bits//8}.s32, sts_x_warp_offset.s32, tme_warp_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD tme_tile_n.s32, ConstI{tme_warp_n_block}.s32, tme_tile_n.s32, tme_warp_idx.s32')
    if use_slot_ab_desc:
      rst.append(f'[N---D---]		FOP.MOV.BST2 {b_desc_reg_name}[0:1], b_desc_addr[0:1]')
    if no_batch_split_epi or group_gemm_mode != 0:
      if group_gemm_mode == 6:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{b_k_idx}], base_k_idx_tme')
      elif group_gemm_mode == 2:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{b_k_idx}], base_k_idx')
      else:
        rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{b_k_idx}], ConstI0')
      rst.append(f'[N---D---]		FOP.MOV tile_k_idx, ConstI0')
      if not trans_b and interleave_b > 0:
        rst.append(f'[Nw--D---]		BIT.ROT.LSR tile_x_idxs[{b_n_idx}], ConstI{int(math.log2(interleave_b))}, tme_tile_n')
      else:
        rst.append(f'[Nw--D---]		FOP.MOV tile_x_idxs[{b_n_idx}], tme_tile_n')
      if group_gemm_mode in (1, 3, 4, 5):
        rst.append(f'[Ns--D---]		FOP.MOV tile_x_idxs[2], {batch_reg_name}')
      else:
        rst.append(f'[Ns--D---]		FOP.MOV tile_x_idxs[2], ConstI0')
    else:
      if trans_b and interleave_b > 0:
        rst.append(f'[N---D---]		BIT.ROT.LSR tile_x_idxs[{b_k_idx}], ConstI{int(math.log2(interleave_b))}, tme_tile_k')
      else:
        if trans_b and b_dtype.bits < 8:
          rst.append(f'[Ns--D---]		BIT.ROT.LSR tile_x_idxs[{b_k_idx}], ConstI1, tme_tile_k')
        else:
          rst.append(f'[N---D---]		FOP.MOV tile_x_idxs[{b_k_idx}], tme_tile_k')
      rst.append(f'[N---D---]		FOP.MOV tile_k_idx, tme_tile_k')
      if not trans_b and interleave_b > 0:
        rst.append(f'[Nw--D---]		BIT.ROT.LSR tile_x_idxs[{b_n_idx}], ConstI{int(math.log2(interleave_b))}, tme_tile_n')
      else:
        rst.append(f'[Nw--D---]		FOP.MOV tile_x_idxs[{b_n_idx}], tme_tile_n')
      rst.append(f'[Ns--D---]		FOP.MOV tile_x_idxs[2], {batch_reg_name}')
    rst.append(f'{label_end_name}:')
  else:
    rst.append(f'[Nww-D---]		INT.MUL tme_tile_n.s32, ConstI{tme_n_block}.s32, bidx.s32')
    rst.append(f'[Ns--D---]		INT.MUL tme_tile_m.s32, ConstI{tme_m_block}.s32, bidy.s32')
    if not persistence_init:
      rst.append(f'[Nww-D---]		INT.MADD sts_a_warp_offset.s32, ConstI{tme_warp_m_block*nr_k_block*a_dtype.bits//8}.s32, ConstI{lm_a_base}.s32, tme_warp_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD sts_b_warp_offset.s32, ConstI{tme_warp_n_block*nr_k_block*b_dtype.bits//8}.s32, ConstI{lm_b_base}.s32, tme_warp_idx.s32')
      if slice_k:
        rst.append(f'[Nw--D---]		INT.MADD sts_a_warp_offset.s32, ConstI{shmem_a_size_wo_slicek}.s32, sts_a_warp_offset.s32, squad_idx_wait_flag.u8.e0')
        rst.append(f'[N---D---]		INT.MADD sts_b_warp_offset.s32, ConstI{shmem_b_size_wo_slicek}.s32, sts_b_warp_offset.s32, squad_idx_wait_flag.u8.e0')
    if group_gemm_mode == 0:
      if slice_k:
        rst.append(f'[Nww-D---]		INT.MUL tme_tile_k.s32, k_part_block.s32, squad_idx_wait_flag.u8.e0')
      else:
        rst.append(f'[Nww-D---]		INT.MUL tme_tile_k.s32, k_part_block.s32, {split_k_reg_name}.s32')
    rst.append(f'[Nw--D---]		INT.MADD tme_tile_m.s32, ConstI{tme_warp_m_block}.s32, tme_tile_m.s32, tme_warp_idx.s32')
    rst.append(f'[Ns--D---]		INT.MADD tme_tile_n.s32, ConstI{tme_warp_n_block}.s32, tme_tile_n.s32, tme_warp_idx.s32')
    ## NOTE: all buffer id in range [1, nr_buffer], bar0 is reserved for async.sync
    if a_dtype.bits < 8 and not trans_a:
      rst.append(f'[Ns--D---]		BIT.ROT.LSR tile_a_idxs[{a_k_idx}], ConstI1, tme_tile_k')
    else:
      rst.append(f'[Nw--D---]		FOP.MOV tile_a_idxs[{a_k_idx}], tme_tile_k')
    rst.append(f'[N---D---]		FOP.MOV tile_a_idxs[{a_m_idx}], tme_tile_m')
    rst.append(f'[N---D---]		FOP.MOV tile_a_idxs[2], {batch_reg_name}')
    if b_dtype.bits < 8 and trans_b:
      rst.append(f'[Ns--D---]		BIT.ROT.LSR tile_b_idxs[{b_k_idx}], ConstI1, tme_tile_k')
    else:
      rst.append(f'[N---D---]		FOP.MOV tile_b_idxs[{b_k_idx}], tme_tile_k')
    rst.append(f'[N---D---]		FOP.MOV tile_b_idxs[{b_n_idx}], tme_tile_n')
    rst.append(f'[Ns--D---]		FOP.MOV tile_b_idxs[2], {batch_reg_name}')
def update_sts(rst, predict=''):
  pass
  if tme_load_early:
    rst.append(f'[Nww-D---]	{predict}	INT.MADD sts_x_idx.s32, ConstI{ab_buffer_size}.s32, sts_x_warp_offset.s32, tme_buffer_id.s32')
  else:
    rst.append(f'[Nww-D---]	{predict}	INT.MADD sts_a_idx.s32, ConstI{ab_buffer_size}.s32, sts_a_warp_offset.s32, tme_buffer_id.s32')
    rst.append(f'[Ns--D---]	{predict}	INT.MADD sts_b_idx.s32, ConstI{ab_buffer_size}.s32, sts_b_warp_offset.s32, tme_buffer_id.s32')

def sync_out_code(rst, prefix=''):
  end_label = f'{prefix}_SYNC_OUT_END'
  rst.append(f'[Nws-D---]		BIT.LUT.OR.TZ p0, sync_out_flag_ptr[1], sync_out_flag_ptr[0]')
  rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {end_label}')
  rst.append(f'[N---Dwww]		CTRL.NOP')
  rst.append(f'[Nww-D---]   CTRL.MUTEX.LOCK.PERMPE 1')
  rst.append(f'[N---D-o-]		LSU.IDF k_part_flag_ptr[0:1], _ <.L2>')
  rst.append(f'[N---D---]   CTRL.MUTEX.RELEASE.PERMPE 1')
  rst.append(f'[N---D---]		ASYNC.SYNC')

  rst.append(f'[Ns--D---]		INT.BYP.TE p0, threadIdx_x.s32, ConstI0.s32')
  # offset = group_id * nr_mblk_per_group + tile_m - base_m_idx
  rst.append(f'[Nws-D---]	P0	INT.ADD load_bias_offset0.s32, tile_m.s32, base_m_idx.s32.neg')
  rst.append(f'[Nsw-D---]	P0	BIT.ROT.LSR load_bias_offset0, ConstI{lg_nr_m_block}, load_bias_offset0')
  rst.append(f'[Nws-D---]	P0	INT.MADD load_bias_offset0, mask_blky_per_group.s32, load_bias_offset0.s32, group_id.s32')
  rst.append(f'[Nsw-D---]	P0	BIT.ROT.LSL load_bias_offset0, ConstI{2}, load_bias_offset0')
  rst.append(f'[Nws-D---]	P0	FOP.MOV epilog_temp, ConstI1')
  rst.append(f'[Nww-D-o-]	P0	LSU.ATOM_32.ADD _, epilog_temp, sync_out_flag_ptr[0:1], load_bias_offset0 <.L2>')
  rst.append(f'[Nww-D--o]		LSU.BARRIER.CONTEXT')
  rst.append(f'{end_label}:')

def persistence_helper(rst, prefix='', before_loop_inst=None):
  if group_gemm_mode == 4:
    sync_out_code(rst, prefix=prefix)
  if not tme_split:
    assert tme_warp_and_a == tme_warp_and_b, "tme_warp_and_a eq tme_warp_and_b is required currently for non tme split"
    rst.append(f'[Ns--D---]		BIT.LUT.AND tme_warp_idx, ConstI{tme_warp_and_a}, warp_idx')
    rst.append(f'[Nw--D---]		INT.MADD sts_a_warp_offset.s32, ConstI{tme_warp_m_block*nr_k_block*a_dtype.bits//8}.s32, ConstI{lm_a_base}.s32, tme_warp_idx.s32')
    rst.append(f'[Ns--D---]		INT.MADD sts_b_warp_offset.s32, ConstI{tme_warp_n_block*nr_k_block*b_dtype.bits//8}.s32, ConstI{lm_b_base}.s32, tme_warp_idx.s32')

  ## TODO: may persistence_helper mov to store stage
  if no_batch_split_epi:
    if group_gemm_mode in (1, 4, 5):
      rst.append(f'[Nww-D---]		INT.ADD  group_nr_m_max.s32, group_nr_m.s32, base_m_idx.s32')
    elif group_gemm_mode == 3:
      rst.append(f'[Nww-D---]     INT.ADD group_nr_m_max.s32, ConstI{nr_m_block}.s32, group_id_offset.s32')
    rst.append(f'[Ns--D---]		INT.ADD blockidx_xy.s32, blockidx_xy.s32, gridDim_x.s32')
    if not update_all_blk_id:
      blk_swizzle(rst, lable_suffix=f'PERSISTENCE_END_{prefix}', xyz_reg='blockidx_xy')
    if group_gemm_mode != 0:
      update_scale_ptr(rst, 'group_id')
  else:
    if group_gemm_mode == 6:
      pass
    elif group_gemm_mode in (1, 3, 4, 5):
      rst.append(f'[Nsw-D---]		INT.ADD blockidx_xy.s32, blockidx_xy.s32, gridDim_x.s32')
    else:
      rst.append(f'[Ns--D---]		INT.ADD blockidx_xyz.s32, blockidx_xyz.s32, gridDim_x.s32')
      if group_gemm_mode == 2:
        rst.extend(fast_divmod('group_id', 'blockidx_xy', 'blockidx_xyz', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      else:
        rst.extend(fast_divmod('bidz', 'blockidx_xy', 'blockidx_xyz', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
        rst.extend(fast_divmod('split_k_id', 'batch_id', 'bidz', 'fast_batch_ori', 'fast_batch_mul', 'fast_batch_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
    if group_gemm_mode == 6:
      blk_swizzle(rst, lable_suffix=f'PERSISTENCE_END_{prefix}', xyz_reg='blockidx_xyz')
    else:
      blk_swizzle(rst, lable_suffix=f'PERSISTENCE_END_{prefix}', xyz_reg='blockidx_xy')
    if group_gemm_mode in (1, 4, 5):
      rst.append(f'[Nsw-D---]		INT.ADD  group_nr_m_max.s32, group_nr_m.s32, base_m_idx.s32')
    elif group_gemm_mode == 3:
      rst.append(f'[Nsw-D---]     INT.ADD group_nr_m_max.s32, ConstI{nr_m_block}.s32, group_id_offset.s32')
  update_sts(rst)

  if before_loop_inst is not None:
    before_loop_inst(rst, prefix=f'PERSISTENCE_END_{prefix}')



  if no_batch_split_epi:
    rst.append(f'[N-s-D---]		INT.BYP.TL p0, blockidx_xy.s32, total_tile.s32')
    tile_n_capture_fence = '[NwwsD---]' if mx3_bscale_e8m0 else '[Nww-D---]'
    rst.append(f'{tile_n_capture_fence}		INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, bidx.s32')
    update_tile_m(rst)
    if mx3_bscale_e8m0:
      rst.append(f'[N-swD---]		FOP.MOV mx3_saved_tile_n, tile_n')
    if group_gemm_mode == 2:
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, group_nr_k.s32, base_k_idx.neg.s32')
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
    else:
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, nr_k.s32, ConstI{nr_k_block}.neg.s32')
    if ph1s_mx_scale:
      ab_mxs_ld_baseoffset_calc(rst)
      ab_mxs_ld(rst, persistence_ld=True)
  else:
    if group_gemm_mode in (3,):
      rst.append(f'[N-s-D---]		INT.BYP.TL p0, blockidx_xy.s32, total_tile.s32')
    elif group_gemm_mode in (1, 4, 5):
      rst.append(f'[N-s-D---]		INT.BYP.TL p0, blockidx_xy.s32, total_tile.s32')
      rst.append(f'[N-s-D---]		INT.BYP.TL.AP p0, group_id.s32, nr_group.s32')
    elif group_gemm_mode == 6:
      rst.append(f'[N-s-D---]		INT.BYP.TL p0, group_id.s32, nr_group.s32')
    else:
      rst.append(f'[N-s-D---]		INT.BYP.TL p0, blockidx_xyz.s32, total_tile.s32')
    tile_n_capture_fence = '[NwwsD---]' if mx3_bscale_e8m0 else '[Nww-D---]'
    rst.append(f'{tile_n_capture_fence}		INT.MUL tile_n.s32, ConstI{nr_n_block}.s32, bidx.s32')
    update_tile_m(rst)
    if mx3_bscale_e8m0:
      rst.append(f'[N-swD---]		FOP.MOV mx3_saved_tile_n, tile_n')
    if group_gemm_mode == 2:
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, group_nr_k.s32, base_k_idx.neg.s32')
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
    elif group_gemm_mode == 6:
      rst.append(f'[Ns--D---]	  INT.ADD remain_k.s32, group_nr_k.s32, ConstI{nr_k_block}.neg.s32')
    elif group_gemm_mode in (1, 3, 4, 5):
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, nr_k.s32, ConstI{nr_k_block}.neg.s32')
    else:
      rst.append(f'[Ns--D---]		INT.MADD remain_k.s32, k_part_block.neg.s32, nr_k.s32, split_k_id.s32')
      rst.append(f'[Ns--D---]		INT.BYP.TL.TB1B0 remain_k.s32, remain_k.s32.BYP1, k_part_block.s32.BYP0')
      rst.append(f'[Ns--D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
    if ph1s_mx_scale:
      ab_mxs_ld_baseoffset_calc(rst)
      ab_mxs_ld(rst, persistence_ld=True)

  rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T _, PERSISTENCE_LOOP')

def k_mask_init_code(rst):
  b_dtype_bit = b_dtype.bits
  b_elem_per_reg = 32 // b_dtype_bit
  rst.append(f'[Nw--D---]		FOP.MOV clear_lms_mask[0], ConstI{0xffffffff}')
  rst.append(f'[N---D---]		FOP.MOV clear_lms_mask[1], ConstI{0xffffffff}')
  rst.append(f'[N---D---]		FOP.MOV clear_lms_mask[2], ConstI{0xffffffff}')
  rst.append(f'[Ns--D---]		FOP.MOV clear_lms_mask[3], ConstI{0xffffffff}')
  rst.append(f'[N-s-D---]		INT.MADD init_temp0.s32, k_part_block.neg.s32, nr_k.s32, split_k_id.s32')
  rst.append(f'[N-s-D---]		INT.BYP.TL.TB1B0 init_temp0.s32, init_temp0.s32.BYP1, k_part_block.s32.BYP0')
  rst.append(f'[Nws-D---]		BIT.LUT.AND init_temp0, ConstI{nr_k_block-1}, init_temp0')
  rst.append(f'[NswwD---]		INT.BYP.TE p0, ConstI{0}.s32, init_temp0.s32')
  rst.append(f'[Nws-D---]		INT.BYP.PRB init_temp0.s32, ConstI{nr_k_block}.s32, init_temp0.s32.BYP0, p0')
  if trans_b:
    rst.append(f'[Nsw-D---]		INT.ADD init_temp0.s32, tx_ld_b.neg.s32, init_temp0.s32')
    rst.append(f'[Nws-D---]		INT.BYP.TGE.TRB init_temp0.s32, ConstI0.s32, init_temp0.s32.BYP0')
    rst.append(f'[Nsw-D---]		INT.BYP.TLE.TRB init_temp0.s32, ConstI{nr_k_block // ldb_tx}.s32, init_temp0.BYP0.s32')
    rst.append(f'[Nw--D---]		INT.ADD init_temp1.s32, init_temp0.s32, ConstI{b_elem_per_reg * 1}.neg.s32')
    rst.append(f'[N---D---]		INT.ADD init_temp2.s32, init_temp0.s32, ConstI{b_elem_per_reg * 2}.neg.s32')
    rst.append(f'[Ns--D---]		INT.ADD init_temp3.s32, init_temp0.s32, ConstI{b_elem_per_reg * 3}.neg.s32')
    rst.append(f'[Nw--D---]		INT.BYP.TLE.TRB init_temp0.s32, ConstI{b_elem_per_reg}.s32, init_temp0.s32.BYP0')
    rst.append(f'[N---D---]		INT.BYP.TLE.TRB init_temp1.s32, ConstI{b_elem_per_reg}.s32, init_temp1.s32.BYP0')
    rst.append(f'[N---D---]		INT.BYP.TLE.TRB init_temp2.s32, ConstI{b_elem_per_reg}.s32, init_temp2.s32.BYP0')
    rst.append(f'[Ns--D---]		INT.BYP.TLE.TRB init_temp3.s32, ConstI{b_elem_per_reg}.s32, init_temp3.s32.BYP0')
    rst.append(f'[Nw--D---]		INT.BYP.TGE.TRB init_temp0.s32, ConstI0.s32, init_temp0.s32.BYP0')
    rst.append(f'[N---D---]		INT.BYP.TGE.TRB init_temp1.s32, ConstI0.s32, init_temp1.s32.BYP0')
    rst.append(f'[N---D---]		INT.BYP.TGE.TRB init_temp2.s32, ConstI0.s32, init_temp2.s32.BYP0')
    rst.append(f'[Ns--D---]		INT.BYP.TGE.TRB init_temp3.s32, ConstI0.s32, init_temp3.s32.BYP0')
    rst.append(f'[Nw--D---]		INT.ADD init_temp0.s32, ConstI{b_elem_per_reg}.s32, init_temp0.neg.s32')
    rst.append(f'[N---D---]		INT.ADD init_temp1.s32, ConstI{b_elem_per_reg}.s32, init_temp1.neg.s32')
    rst.append(f'[N---D---]		INT.ADD init_temp2.s32, ConstI{b_elem_per_reg}.s32, init_temp2.neg.s32')
    rst.append(f'[Ns--D---]		INT.ADD init_temp3.s32, ConstI{b_elem_per_reg}.s32, init_temp3.neg.s32')
    rst.append(f'[Nw--D---]		BIT.ROT.LSL init_temp0, ConstI{lg_input_b_dtype_bit}, init_temp0')
    rst.append(f'[N---D---]		BIT.ROT.LSL init_temp1, ConstI{lg_input_b_dtype_bit}, init_temp1')
    rst.append(f'[N---D---]		BIT.ROT.LSL init_temp2, ConstI{lg_input_b_dtype_bit}, init_temp2')
    rst.append(f'[Ns--D---]		BIT.ROT.LSL init_temp3, ConstI{lg_input_b_dtype_bit}, init_temp3')
    def calc_lms_mask(rst, idx):
      rst.append(f'[Nsw-D---]		INT.BYP.TE p0, init_temp[{idx}].s32, ConstI{32}.s32')
      rst.append(f'[Nws-D---]	P0	FOP.MOV clear_lms_mask[{idx}], ConstI0')
      rst.append(f'[Nsw-D---]	!P0	BIT.ROT.LSR clear_lms_mask[{idx}], init_temp[{idx}], clear_lms_mask[{idx}]')
    calc_lms_mask(rst, 0)
    calc_lms_mask(rst, 1)
    calc_lms_mask(rst, 2)
    calc_lms_mask(rst, 3)
  else:
    rst.append(f'[Nsw-D---]		INT.ADD init_temp0.s32, ty_ld_b.neg.s32, init_temp0.s32')
    rst.append(f'[Nw--D---]		INT.ADD init_temp1.s32, init_temp0.s32, ConstI{ldb_ty * 1}.neg.s32')
    rst.append(f'[N---D---]		INT.ADD init_temp2.s32, init_temp0.s32, ConstI{ldb_ty * 2}.neg.s32')
    rst.append(f'[Ns--D---]		INT.ADD init_temp3.s32, init_temp0.s32, ConstI{ldb_ty * 3}.neg.s32')
    def calc_lms_mask(rst, idx):
      rst.append(f'[Nws-D---]		INT.BYP.TLE p0, init_temp[{idx}].s32, ConstI0.s32')
      rst.append(f'[Nsw-D---]	P0	FOP.MOV clear_lms_mask[{idx}], ConstI0')
    calc_lms_mask(rst, 0)
    calc_lms_mask(rst, 1)
    calc_lms_mask(rst, 2)
    calc_lms_mask(rst, 3)

def k_mask_code(rst, mask_idx=0):
  rst.append(f'[Nws-D---]		INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
  rst.append(f'[Nsw-D---]		BIT.LUT.AND.TZ.OP p0, ConstI{nr_k_block-1}, nr_k')
  rst.append(f'[Nw--D---]		CTRL.BR.ANYP0T _, MASK_END{mask_idx}')
  mask_flag = ''
  if thread_per_block == 768:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, threadIdx_x.s32, ConstI512.s32')
      mask_flag='P0'
  rst.append(f'[Nw--D---]	{mask_flag}	INT.ADD sts_b_offset0.s32, lms_switch.neg.s32, sts_b_offset0.s32')
  rst.append(f'[N---D---]	{mask_flag}	INT.ADD sts_b_offset1.s32, lms_switch.neg.s32, sts_b_offset1.s32')
  rst.append(f'[N---D---]	{mask_flag}	INT.ADD sts_b_offset2.s32, lms_switch.neg.s32, sts_b_offset2.s32')
  rst.append(f'[Ns--D---]	{mask_flag}	INT.ADD sts_b_offset3.s32, lms_switch.neg.s32, sts_b_offset3.s32')
  rst.append(f'[Nw--Ds--]	{mask_flag}	LMA.RD.BST1 clear_lms_temp[0], LM[sts_b_offset0 *1 + {lm_a_base}].B128, 16')
  if nr_ldb > 1:
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.RD.BST1 clear_lms_temp[4], LM[sts_b_offset1 *1 + {lm_a_base}].B128, 16')
  if nr_ldb > 2:
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.RD.BST1 clear_lms_temp[8], LM[sts_b_offset2 *1 + {lm_a_base}].B128, 16')
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.RD.BST1 clear_lms_temp[12], LM[sts_b_offset3 *1 + {lm_a_base}].B128, 16')
  rst.append(f'[N---Dw--]		CTRL.NOP')
  for i in range(16):
    st_fence = 's' if i == 15 else '-'
    st_fence = 'w' if i == 0 else st_fence
    mask_reg_idx = i%4 if trans_b else i // 4
    rst.append(f'[N{st_fence}--D---]	{mask_flag}	BIT.LUT.AND clear_lms_temp[{i}],  clear_lms_mask[{mask_reg_idx}], clear_lms_temp[{i}]')
  rst.append(f'[Nw--Ds--]	{mask_flag}	LMA.WR.BST1 clear_lms_temp[0], LM[sts_b_offset0 *1 + {lm_a_base}].B128, 16')
  if nr_ldb > 1:
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.WR.BST1 clear_lms_temp[4], LM[sts_b_offset1 *1 + {lm_a_base}].B128, 16')
  if nr_ldb > 2:
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.WR.BST1 clear_lms_temp[8], LM[sts_b_offset2 *1 + {lm_a_base}].B128, 16')
    rst.append(f'[N---Ds--]	{mask_flag}	LMA.WR.BST1 clear_lms_temp[12], LM[sts_b_offset3 *1 + {lm_a_base}].B128, 16')
  rst.append(f'[N---Dw--]		CTRL.NOP')
  rst.append(f'[N---D---]		ASYNC.SYNC')
  rst.append(f'MASK_END{mask_idx}:')

def pre_update_blkid_for_persistence_no_batch_split_epi(rst):
  rst.append(f'[Ns--D---]		INT.ADD blockidx_xyz_tme.s32, blockidx_xyz_tme.s32, gridDim_x.s32')
  blk_swizz_label = 'PERSISTENCE_PRE_NEXT_INLINE_'
  blk_swizzle(rst, lable_suffix=blk_swizz_label, xyz_reg='blockidx_xyz_tme', forbid_scale_ptr_update=True)
  update_sts(rst, predict='')

def store_var_to_xxx(rst, offset, *args):
  cnt = 0
  for var in args:
    fence = 'w' if cnt == 0 else '-'
    fence = 's' if cnt == len(args) - 1 else fence
    rst.append(f'[N{fence}--D---]		FOP.MOV debug_xxx[{cnt+offset}], {var}')
    cnt += 1
def persistence_update_tme_blkid(rst, inline_mode=False):
  init_label = 'PERISTENCE_NEXT_INIT_START:' if not inline_mode else ''
  end_label = 'PERISTENCE_NEXT_INIT_END' if not inline_mode else 'PERISTENCE_NEXT_INIT_END_INLINE'
  blk_swizz_label = 'PERSISTENCE_NEXT_' if not inline_mode else 'PERSISTENCE_NEXT_INLINE_'
  init_tme_label = 'PERSIST' if not inline_mode else 'PERSIST_INLINE'
  rst.append(init_label)
  if not no_batch_split_epi and group_gemm_mode != 6:
    rst.append(f'[Ns--D---]		INT.ADD blockidx_xyz_tme.s32, blockidx_xyz_tme.s32, gridDim_x.s32')
  rst.append(f'[Nws-D---]		INT.BYP.TL p0, blockidx_xyz_tme.s32, total_tile.s32')
  if group_gemm_mode in (1, 4, 5, 6):
    rst.append(f'[N-s-D---]		INT.BYP.TL.AP p0, group_id_tme.s32, nr_group.s32')
  rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {end_label}')
  if not no_batch_split_epi:
    if group_gemm_mode == 6:
      pass
    elif group_gemm_mode == 0:
      rst.extend(fast_divmod('bidz_tme', 'blockidx_xy_tme', 'blockidx_xyz_tme', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      rst.extend(fast_divmod('split_k_id_tme', 'batch_id_tme', 'bidz_tme', 'fast_batch_ori', 'fast_batch_mul', 'fast_batch_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
    elif group_gemm_mode == 2:
      rst.extend(fast_divmod('group_id_tme', 'blockidx_xy_tme', 'blockidx_xyz_tme', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
    blk_swizzle(rst, lable_suffix=blk_swizz_label, xyz_reg='blockidx_xyz_tme' if no_batch_split_epi or group_gemm_mode in (1, 3, 4, 5, 6) else 'blockidx_xy_tme', tme_temp_update=True)
    if group_gemm_mode == 6:
      rst.append(f'[Nws-D---]		INT.BYP.TL p0, blockidx_xyz_tme.s32, total_tile.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {end_label}')
  init_tme(rst, persistence_init=True, suffix=init_tme_label, tme_temp_update=True)
  update_sts(rst)
  rst.append(f'{end_label}:')
  if not inline_mode:
    rst.append(f'[Nww-D---]		CTRL.BASR pc_temp')
  pass

def scale_ab_load_init(rst):

  if enable_load_interval:
    rst.append(f'[Ns--D---]     FOP.MOV scale_load_flag, ConstI0')
  if mx3_bscale_e8m0:
    rst.append(f'[N-s-D---]     FOP.MOV scale_b_load_offset, ConstI0')
  if a_quant_mode < 3:
    pass
  elif group_gemm_mode != 0 or no_batch_split_epi:
    if group_gemm_mode == 2 and (trans_a or fsl_a):
      rst.append(f'[Nws-D---]     FOP.MOV temp_s0, scale_k_group_base')
      rst.append(f'[Nws-D---]     INT.MUL scale_a_load_offset.s32, scale_a_m.s32, temp_s0.s32')
    else:
      rst.append(f'[Nws-D---]     FOP.MOV scale_a_load_offset, ConstI0')
  else:
    rst.append(f'[Nws-D---]     INT.MUL scale_a_load_offset.s32, batch_stride_scale_a.s32, batch_id.s32')
    if slice_k:
      if not trans_a and not fsl_a:
        rst.append(f'[Ns--D---]     BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, k_part_block')
        rst.append(f'[Nws-D---]     INT.MADD scale_a_load_offset.s32, temp_s0.s32, scale_a_load_offset, squad_idx_wait_flag.u8.e0')
      else:
        rst.append(f'[Ns--D---]     BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, k_part_block')
        rst.append(f'[Ns--D---]     INT.MUL temp_s0.s32, temp_s0.s32, squad_idx_wait_flag.u8.e0')
        rst.append(f'[Nws-D---]     INT.MADD scale_a_load_offset.s32, scale_a_m.s32, scale_a_load_offset, temp_s0.s32')

  if use_uncontig_scale_ptr:
    rst.append(f'[Ns--D---]     FOP.MOV.BST4 {input_a_scale_name}[0:3], {input_a_scale_src_name}[0:3]')
  if a_quant_mode == 3:
    # per-block
    if ph1_mx_scale_qt32_64:
      rst.append(f'[N---D---]     FOP.MOV.BST{nr_scale_a} scale_a_div[0:{nr_scale_a-1}], ConstI0')
      rst.append(f'[N--sD---]     FOP.MOV.BST{nr_scale_a} scale_a_val[0:{nr_scale_a-1}], ConstI0')
    elif ph1_mx_scale_qt128:
      if b_quant_mode == 4:
        rst.append(f'[N---D---]     FOP.MOV scale_a_div, ConstI0')
      rst.append(f'[N-s-D---]     FOP.MOV scale_a_val, ConstI0')

    # tile_m = bidy * nr_m_block
    # scale_a_m_idx = (tile_m + squad_m_idx * squad_m_block) >> lg_quant_tile
    if group_gemm_mode == 0:
      rst.append(f'[Ns--D---]     INT.MADD scale_a_m_idx.s32, ConstI{squad_m_block}.s32, tile_m.s32, squad_m_idx.s32')
      rst.append(f'[Nws-D---]     BIT.ROT.LSR scale_a_m_idx, ConstI{lg_quant_tile}, scale_a_m_idx')
    else:
      rst.append(f'[Ns--D---]     INT.MUL scale_a_m_idx.s32, ConstI{nr_m_block}.s32, inner_bidy.s32')
      rst.append(f'[Ns--D---]     INT.MADD scale_a_m_idx.s32, ConstI{squad_m_block}.s32, scale_a_m_idx.s32, squad_m_idx.s32')
      rst.append(f'[Nws-D---]     BIT.ROT.LSR scale_a_m_idx, ConstI{lg_quant_tile}, scale_a_m_idx')
      if not use_uncontig_scale_ptr:
        rst.append(f'[Nws-D---]     INT.ADD scale_a_m_idx.s32, scale_a_m_group_base.s32, scale_a_m_idx.s32')

    if ph1_mx_scale_qt32_64:
      if not trans_a and not fsl_a:
        rst.append(f'[Nsw-D---]     INT.MADD scale_a_load_offset.s32, scale_a_k.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
        rst.append(f'[N-swD---]     FOP.MOV scale_a_load_stride, scale_a_k')
        rst.append(f'[Nws-D-s-]     LSU.LD.2D scale_a_val[0:{nr_scale_a-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {nr_scale_a}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
      else:
        rst.append(f'[Nsw-D---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
        rst.append(f'[NwswD-s-]     LSU.LD.2D scale_a_val[0:{nr_scale_a-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {nr_scale_a}, 1, _, {input_a_scale_name}[0] <.128B>')
    else:
      if not trans_a and not fsl_a:
        rst.append(f'[Nsw-D---]     INT.MADD scale_a_load_offset.s32, scale_a_k.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
      else:
        rst.append(f'[Nsw-D---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
      rst.append(f'[Nws-D---]     INT.MUL scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
      rst.append(f'[Nws-D-s-]     LSU.LD.1D scale_a_val, {input_a_scale_name}[0:1], scale_a_load_offset, {blk_scale_dtype_size}, _, {input_a_scale_name}[0], BL_Y=1 <.128B>')

  elif a_quant_mode < 3:
    pass
  else:
    # per-group
    if ph1_mx_scale:
      if quant_tile == 32:
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_div[0:3], ConstI0')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val[0:3], ConstI0')
      rst.append(f'[N--sD---]     FOP.MOV.BST4 scale_a_val[4:7], ConstI0')
    # scale_a_m_idx = bidy * 256 + squad_m_idx * 128 + threadIdx_x % 128 / 8
    #               = tile_m + squad_m_idx * 128 + (tidx & 127) >> 3
    use_ldlms = scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and (not ph1_mx_scale)
    if not use_ldlms or mu_arch == MuArch.PH1S:
      if mu_arch == MuArch.PH1:
        rst.append(f'[Nsw-D---]     BIT.AND.LSR scale_a_m_idx, ConstI3, ConstI127, threadIdx_x')
      else:
        rst.append(f'[Nsw-D---]     BIT.AND.LSR scale_a_m_idx, ConstI2, ConstI127, threadIdx_x')
      rst.append(f'[Nws-D---]     INT.MADD scale_a_m_idx.s32, ConstI{squad_m_block}.s32, scale_a_m_idx.s32, squad_m_idx.s32')
    else:
      rst.append(f'[N-s-D---]     INT.MUL scale_a_m_idx.s32, ConstI{squad_m_block}.s32, squad_m_idx.s32')
    if not use_uncontig_scale_ptr:
      rst.append(f'[Nsw-D---]     INT.ADD scale_a_m_idx.s32, tile_m.s32, scale_a_m_idx.s32')
    else:
      rst.append(f'[Nsw-D---]     INT.MADD scale_a_m_idx.s32, ConstI{nr_m_block}.s32, scale_a_m_idx.s32, inner_bidy.s32')

    if not trans_a and not fsl_a:
      if ph1_mx_scale:
        rst.append(f'[Nws-D---]     INT.MADD scale_a_load_offset.s32, scale_a_k.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
        rst.append(f'[Nsw-D---]     BIT.ROT.LSL scale_a_load_stride, ConstI4, scale_a_k')
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[0:7], {input_a_scale_name}[0:1], scale_a_load_offset, 1, 8, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
      else:
        rst.append(f'[Nws-D---]     INT.MADD scale_a_load_offset.s32, scale_a_k.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
        rst.append(f'[Nsw-D---]     INT.MUL scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
        rst.append(f'[Nws-D---]     BIT.ROT.LSL scale_a_load_stride, ConstI{2+lg_sqmma_m_block}, scale_a_k')
        reg_idx = f'0:{reg_m_block-1}'
        if reg_m_block-1 == 0:
          reg_idx = f'0'
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[{reg_idx}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, {reg_m_block}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
    else:
      if fsl_a and group_gemm_mode in (4, ):
        rst.append(f'[N--sD---]     FOP.MOV temp_s0, scale_a_k')
        rst.append(f'[Nws-D---]     INT.MADD scale_a_m_idx.s32, mask_m_max.neg.s32, scale_a_m_idx.s32, group_id.s32')
        rst.append(f'[N--sD---]     INT.MUL temp_s0.s32, mask_m_max.s32, temp_s0.s32')
        rst.append(f'[Nws-D---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
        rst.append(f'[NswwD---]     INT.MADD scale_a_load_offset.s32, temp_s0.s32, scale_a_load_offset.s32, group_id.s32')
      else:
        rst.append(f'[Nws-D---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
      if (use_ldlms):
        if mu_arch == MuArch.PH1:
          # load 1 scale_a to smem per thread, smem have the same layout with gmem
          # smem_scale_a_load_offset = smem_scale_a_base + (threadIdx % 128) / 8 + 128 * squad_idx
          # smem_scale_a_st_offset = smem_scale_a_base + (threadIdx % 32 / 4) * 16 + warp_idx % 4 * 4 + threadIdx % 4 + 128 * squad_idx
          # reuse scale_a_m_idx
          # in group_mode 6, scale_a_load_offset += base_k / quant_tile * scale_a_m
          if group_gemm_mode == 6:
            rst.append(f'[N-s-D---]     BIT.ROT.LSL temp_group, ConstI{2}, base_k_idx')
            rst.append(f'[N-w-D---]     INT.MUL temp_group.s32, scale_a_m.s32, temp_group.s32')
          rst.append(f'[Nsw-D---]     BIT.AND.LSR scale_a_m_idx, ConstI{2}, ConstI{31}, threadIdx_x')
          rst.append(f'[Nws-D---]     INT.MUL scale_a_m_idx.s32, ConstI{16}.s32, scale_a_m_idx.s32')
          rst.append(f'[N--sD---]     BIT.AND.LSR smem_scale_a_st_offset, ConstI{5}, ConstI{127}, threadIdx_x')
          rst.append(f'[NswwD---]     INT.MADD scale_a_m_idx.s32, smem_scale_a_st_offset.s32, scale_a_m_idx.s32, ConstI{4}.s32')
          rst.append(f'[Nws-D---]     BIT.LUT.AND smem_scale_a_st_offset, ConstI{3}, threadIdx_x')
          rst.append(f'[Nsw-D---]     INT.ADD smem_scale_a_st_offset.s32, scale_a_m_idx.s32, smem_scale_a_st_offset.s32')
          rst.append(f'[Nw-sD---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, smem_scale_a_st_offset.s32')
          rst.append(f'[Nsw-D---]     BIT.AND.LSR smem_scale_a_load_offset, ConstI3, ConstI127, threadIdx_x')
          rst.append(f'[N-s-D---]     BIT.AND.LSL scale_a_m_idx, ConstI{lg_quant_tile}, ConstX000000FF, squad_idx_wait_flag')
          #debug_code(rst, 'temp_group', 1, use_blk_xyz=True, use_temp=True)
          if group_gemm_mode == 6:
            rst.append(f'[N--wD---]     INT.MADD scale_a_load_offset.s32, scale_a_load_offset.s32, temp_group.s32, ConstI{4}.s32')
          else:
            rst.append(f'[N--wD---]     INT.MUL scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{4}.s32')
          rst.append(f'[N-wsD---]     INT.ADD smem_scale_a_st_offset.s32, smem_scale_a_st_offset.s32, scale_a_m_idx.s32')
          rst.append(f'[Nws-D---]     INT.ADD smem_scale_a_load_offset.s32, smem_scale_a_load_offset.s32, scale_a_m_idx.s32')
          rst.append(f'[Ns-wD---]     INT.MADD smem_scale_a_st_offset.s32, smem_scale_a_st_offset.s32, ConstI{smem_scale_a_base}.s32, ConstI{4}.s32')
          rst.append(f'[NwwsDs--]     LSU.LDLMS.1D LM[smem_scale_a_st_offset], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')
        else:
          # PH1S
          # load 1 scale_a to smem per thread
          # 0-3 thread use scale in gmem 0,32,64,96 and in smem 0-3
          # dont calc smem_scale_a_st_offset
          # smem_scale_a_load_offset = smem_scale_a_base + (threadIdx % 128) / 4 + 128 * squad_idx
          # smem_scale_a_st_offset = smem_scale_a_base + tid
          # scale_a_load_offset = (tid % 4) * 32
          if group_gemm_mode == 6:
            rst.append(f'[N-s-D---]     BIT.ROT.LSL temp_group, ConstI{2}, base_k_idx')
            rst.append(f'[N-w-D---]     INT.MUL temp_group.s32, scale_a_m.s32, temp_group.s32')
          rst.append(f'[Nsw-D---]   BIT.AND.LSL scale_a_m_idx, ConstI5, ConstI3, threadIdx_x')
          rst.append(f'[Nws-D---]   INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, scale_a_m_idx.s32')
          rst.append(f'[Ns--D---]   BIT.AND.LSR smem_scale_a_load_offset, ConstI2, ConstI127, threadIdx_x')
          rst.append(f'[Ns--D---]   BIT.ROT.LSL smem_scale_a_load_offset, ConstI2, smem_scale_a_load_offset')
          rst.append(f'[Ns--D---]   INT.MADD scale_a_m_idx.s32, threadIdx_x.s32, ConstI{smem_scale_a_base}.s32, ConstI{4}.s32')
          if group_gemm_mode == 6:
            rst.append(f'[N-w-D---]     INT.MADD scale_a_load_offset.s32, scale_a_load_offset.s32, temp_group.s32, ConstI{4}.s32')
          else:
            rst.append(f'[N-w-D---]     INT.MUL scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{4}.s32')
          rst.append(f'[Ns--D---]   INT.MADD smem_scale_a_load_offset.s32, ConstI{128}.s32, smem_scale_a_load_offset.s32, squad_idx_wait_flag.u8.e0')
          rst.append(f'[NwwsDs--]   LSU.LDLMS.1D LM[scale_a_m_idx], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')
      else:
        if ph1_mx_scale:
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[0:7], {input_a_scale_name}[0:1], scale_a_load_offset, 1, 8, 16, _, {input_a_scale_name}[0] <.128B>')
        else:
          reg_idx = f'0:{reg_m_block-1}'
          if reg_m_block-1 == 0:
            reg_idx = f'0'
          rst.append(f'[Nsw-D---]     INT.MUL scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[{reg_idx}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, {reg_m_block}, {sqmma_m_block*4}, _, {input_a_scale_name}[0] <.128B>')
  if a_quant_mode < 3:
    pass
  elif not trans_a and not fsl_a:
    rst.append(f'[N-swD---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
    if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 3:
      rst.append(f'[N-s-D---]     INT.MUL scale_a_load_offset_2.s32, scale_a_load_stride.s32, ConstI{reg_m_block//2}.s32')
      rst.append(f'[N-s-D---]     INT.ADD scale_a_load_offset_2.s32, scale_a_load_offset_2.s32, scale_a_load_offset.s32')
  else:
    rst.append(f'[N-swD---]     INT.MADD scale_a_load_offset.s32, {scale_a_m_reg_name}.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
    if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 3:
      rst.append(f'[N-s-D---]     INT.ADD scale_a_load_offset_2.s32, ConstI{64*reg_m_block//2}.s32, scale_a_load_offset.s32')

  if group_gemm_mode in (1, 3, 4, 5):
    if not use_uncontig_scale_ptr:
      rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, batch_stride_scale_b.s32, group_id.s32')
    else:
      rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, batch_stride_scale_b.s32, ConstI0.s32')
  elif group_gemm_mode == 2 and (not trans_b or fsl_b):
    rst.append(f'[Nws-D---]     FOP.MOV temp_s0, scale_k_group_base')
    rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, scale_b_n.s32, temp_s0.s32')
  elif group_gemm_mode == 6:
    rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, batch_stride_scale_b.s32, ConstI0.s32')
  elif no_batch_split_epi:
    rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, batch_stride_scale_b.s32, ConstI0.s32')
  else:
    rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, batch_stride_scale_b.s32, batch_id.s32')
    if slice_k:
      if trans_b and not fsl_b:
        rst.append(f'[Ns--D---]     BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, k_part_block')
        rst.append(f'[Nws-D---]     INT.MADD scale_b_load_offset.s32, temp_s0.s32, scale_b_load_offset, squad_idx_wait_flag.u8.e0')
      else:
        rst.append(f'[Ns--D---]     BIT.ROT.LSR temp_s0, ConstI{lg_quant_tile}, k_part_block')
        rst.append(f'[Ns--D---]     INT.MUL temp_s0.s32, temp_s0.s32, squad_idx_wait_flag.u8.e0')
        rst.append(f'[Nws-D---]     INT.MADD scale_b_load_offset.s32, scale_b_n.s32, scale_b_load_offset, temp_s0.s32')

  if use_uncontig_scale_ptr:
    rst.append(f'[Nsw-D---]     FOP.MOV.BST4 {input_b_scale_name}[0:3], {input_b_scale_src_name}[0:3]')
  if b_quant_mode == 3 or b_quant_mode == 5:
    # per-block
    if ph1_mx_scale_qt32_64:
      if a_quant_mode == 4:
        rst.append(f'[N---D---]     FOP.MOV.BST{nr_scale_b} scale_b_div[0:{nr_scale_b-1}], ConstI0')
      rst.append(f'[N--sD---]     FOP.MOV.BST{nr_scale_b} scale_b_val[0:{nr_scale_b-1}], ConstI0')
      # tile_n = bidx * nr_n_block
      # scale_b_n_idx = (tile_n + squad_n_idx * squad_n_block) >> lg_quant_tile
      rst.append(f'[Ns--D---]     INT.MADD scale_b_n_idx.s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32')
      rst.append(f'[Nws-D---]     BIT.ROT.LSR scale_b_n_idx, ConstI{lg_quant_tile}, scale_b_n_idx')
      if not trans_b or fsl_b:
        rst.append(f'[Nsw-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
        rst.append(f'[NwswD-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, 1, {nr_scale_b}, 1, _, {input_b_scale_name}[0] <.128B>')
      else:
        rst.append(f'[Nsw-D---]     INT.MADD scale_b_load_offset.s32, scale_b_k.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
        rst.append(f'[N-s-D---]     FOP.MOV scale_b_load_stride, scale_b_k')
        rst.append(f'[NwswD-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, 1, {nr_scale_b}, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')

    else:
      # scale_b_n_idx = (bidx * 256 + squad_n_idx * squad_n_block) >> lg_quant_tile
      rst.append(f'[Ns--D---]     INT.MADD scale_b_n_idx.s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32')
      if ph1_mx_scale_qt128:
        if a_quant_mode == 4:
          rst.append(f'[N---D---]     FOP.MOV scale_b_div, ConstI0')
        rst.append(f'[N-s-D---]     FOP.MOV scale_b_val, ConstI0')
      if nr_n_block_unalign_quant:
        rst.append(f'[Nws-D---]     FOP.MOV temp_s1, scale_b_k')
        rst.append(f'[Nw--D---]     INT.ADD scale_b_load_offset1.s32, scale_b_n_idx.s32, ConstI{32}.s32')
        rst.append(f'[N---D---]     INT.ADD scale_b_load_offset2.s32, scale_b_n_idx.s32, ConstI{64}.s32')
        rst.append(f'[Ns--D---]     INT.ADD scale_b_load_offset3.s32, scale_b_n_idx.s32, ConstI{96}.s32')
      rst.append(f'[Nws-D---]     BIT.ROT.LSR scale_b_n_idx, ConstI{lg_quant_tile}, scale_b_n_idx')
      if nr_n_block_unalign_quant:
        rst.append(f'[Nw--D---]     BIT.ROT.LSR scale_b_load_offset1, ConstI{lg_quant_tile}, scale_b_load_offset1')
        rst.append(f'[N---D---]     BIT.ROT.LSR scale_b_load_offset2, ConstI{lg_quant_tile}, scale_b_load_offset2')
        rst.append(f'[Ns--D---]     BIT.ROT.LSR scale_b_load_offset3, ConstI{lg_quant_tile}, scale_b_load_offset3')
      if not trans_b or fsl_b:
        rst.append(f'[Nsw-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
      else:
        if nr_n_block_unalign_quant:
          rst.append(f'[Nw--D---]     INT.MADD scale_b_load_offset1.s32, scale_b_load_offset1.s32, scale_b_load_offset.s32, temp_s1.s32')
          rst.append(f'[N---D---]     INT.MADD scale_b_load_offset2.s32, scale_b_load_offset2.s32, scale_b_load_offset.s32, temp_s1.s32')
          rst.append(f'[Ns--D---]     INT.MADD scale_b_load_offset3.s32, scale_b_load_offset3.s32, scale_b_load_offset.s32, temp_s1.s32')
        rst.append(f'[Nsw-D---]     INT.MADD scale_b_load_offset.s32, scale_b_k.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
      rst.append(f'[Nws-D---]     INT.MUL scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      if nr_n_block_unalign_quant:
        rst.append(f'[N---D---]     INT.MUL scale_b_load_offset1.s32, scale_b_load_offset1.s32, ConstI{blk_scale_b_dtype_size}.s32')
        rst.append(f'[N---D---]     INT.MUL scale_b_load_offset2.s32, scale_b_load_offset2.s32, ConstI{blk_scale_b_dtype_size}.s32')
        rst.append(f'[Ns--D---]     INT.MUL scale_b_load_offset3.s32, scale_b_load_offset3.s32, ConstI{blk_scale_b_dtype_size}.s32')
        rst.append(f'[Nww-D-s-]     LSU.LD.1D scale_b_val0, {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[Nw--D-s-]     LSU.LD.1D scale_b_val1, {input_b_scale_name}[0:1], scale_b_load_offset1, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[Nw--D-s-]     LSU.LD.1D scale_b_val2, {input_b_scale_name}[0:1], scale_b_load_offset2, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[Nws-D-s-]     LSU.LD.1D scale_b_val3, {input_b_scale_name}[0:1], scale_b_load_offset3, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
      else:
        rst.append(f'[Nws-D-s-]     LSU.LD.1D scale_b_val, {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
  else:
    use_ldlms = scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and (not ph1_mx_scale)
    if use_ldlms:
      if not trans_b or fsl_b:
        smem_scale_b_st_offset = 'smem_scale_b_st_offset' if group_gemm_mode != 6 else 'temp_group'
        if mu_arch == MuArch.PH1S:
          smem_scale_b_st_offset = 'scale_a_m_idx'
        # each thread load 4 scale_b to smem, so each warp load 128 scale_b
        # scale_b_offset = tid_in_warp * 4 + squad_n_block * scale_b_n_idx + tile_n + scale_b_load_offset
        # smem_scale_b_st_offset = tid * 4
        # smem_scale_b_load_offset = squadidx * 128 * 4 + warp_idx_in_squad * 128 + tid % 8
        #                          = warp_idx * 128 + tid % 8
        # in gmode6, scale_b_load_offset += basek / quant_tile * scale_b_n
        if group_gemm_mode == 6:
          rst.append(f'[N-s-D---]     BIT.ROT.LSL temp_s0, ConstI{2}, base_k_idx')
          rst.append(f'[N-w-D---]     INT.MUL temp_s0.s32, scale_b_n.s32, temp_s0.s32')
        rst.append(f'[Nsw-D---]     BIT.LUT.AND smem_scale_b_load_offset, ConstI{7 if mu_arch == MuArch.PH1 else 3}, threadIdx_x')
        rst.append(f'[N-s-D---]     INT.MADD scale_b_n_idx.s32, ConstI{squad_n_block}.s32, tile_n.s32, squad_n_idx.s32')
        rst.append(f'[N-s-D---]     INT.ADD scale_b_n_idx.s32, scale_b_n_idx.s32, scale_b_load_offset.s32')
        rst.append(f'[N---D---]     INT.MADD {smem_scale_b_st_offset}.s32, threadIdx_x.s32, ConstI{smem_scale_b_base}.s32, ConstI{16}.s32')
        rst.append(f'[N-wsD---]     INT.MADD scale_b_load_offset.s32, tid_in_warp.s32, scale_b_n_idx.s32, ConstI{4}')
        rst.append(f'[Nw--D---]     INT.MADD smem_scale_b_load_offset.s32, ConstI{128}.s32, smem_scale_b_load_offset.s32, warp_idx.s32')
        #debug_code(rst, 'temp_group', 1, use_blk_xyz=True, use_temp=True)
        if group_gemm_mode == 6:
          rst.append(f'[Ns-wD---]     INT.MADD scale_b_load_offset.s32, scale_b_load_offset.s32, temp_s0.s32, ConstI{4}.s32')
        else:
          rst.append(f'[Ns-wD---]     INT.MUL scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{4}.s32')
        rst.append(f'[NwswDs--]     LSU.LDLMS.1D LM[{smem_scale_b_st_offset}], {input_b_scale_name}[0:1], scale_b_load_offset, 16, _, {input_b_scale_name}[0], BL_Y=1')
      else:
        assert False, "cant transb in 44"
    else:
      # per-group
      if ph1_mx_scale:
        if ph1_mx_scale_qt32_64:
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_div[0:3], ConstI0')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_div[4:7], ConstI0')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_div[8:11], ConstI0')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_div[12:15], ConstI0')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val[0:3], ConstI0')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val[4:7], ConstI0')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val[8:11], ConstI0')
        rst.append(f'[N--sD---]     FOP.MOV.BST4 scale_b_val[12:15], ConstI0')
      # scale_b_n_idx = bidx * 256 + squad_n_idx * 128 + threadIdx_x % 8
      #               = tile_n + squad_n_idx * 128 + tidx & 7
      if mu_arch == MuArch.PH1:
        rst.append(f'[Nsw-D---]     BIT.LUT.AND scale_b_n_idx, ConstI7, threadIdx_x')
      elif mu_arch == MuArch.PH1S:
        rst.append(f'[Nsw-D---]     BIT.LUT.AND scale_b_n_idx, ConstI3, threadIdx_x')
      rst.append(f'[Nws-D---]     INT.MADD scale_b_n_idx.s32, ConstI{squad_n_block}.s32, scale_b_n_idx.s32, squad_n_idx.s32')
      rst.append(f'[Nsw-D---]     INT.ADD scale_b_n_idx.s32, tile_n.s32, scale_b_n_idx.s32')
      if not trans_b or fsl_b:
        if ph1_mx_scale:
          rst.append(f'[Nws-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
          rst.append(f'[NwswD-s-]     LSU.LD.2D scale_b_val[0:15], {input_b_scale_name}[0:1], scale_b_load_offset, 1, 16, 8, _, {input_b_scale_name}[0] <.128B>')
        else:
          rst.append(f'[Nws-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
          rst.append(f'[Nsw-D---]     INT.MUL scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
          if mu_arch == MuArch.PH1S:
            rst.append(f'[Nws-D-s-]     LSU.LD.2D scale_b_val[0:31], {input_b_scale_name}[0:1], scale_b_load_offset, 4, 32, 16, _, {input_b_scale_name}[0] <.128B>')
          else:
            rst.append(f'[Nws-D-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, {nr_scale_b}, {scale_b_ld2d_stride_bytes}, _, {input_b_scale_name}[0] <.128B>')
      else:
        if ph1_mx_scale:
          rst.append(f'[Nws-D---]     INT.MADD scale_b_load_offset.s32, scale_b_k.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
          rst.append(f'[Ns--D---]     BIT.ROT.LSL scale_b_load_stride, ConstI3, scale_b_k')
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:15], {input_b_scale_name}[0:1], scale_b_load_offset, 1, 16, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')
        else:
          rst.append(f'[Nws-D---]     INT.MADD scale_b_load_offset.s32, scale_b_k.s32, scale_b_load_offset.s32, scale_b_n_idx.s32')
          rst.append(f'[Nsw-D---]     INT.MUL scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
          if mu_arch == MuArch.PH1S:
            rst.append(f'[Nws-D---]     BIT.ROT.LSL scale_b_load_stride, ConstI4, scale_b_k')
            rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:31], {input_b_scale_name}[0:1], scale_b_load_offset, 4, 32, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')
          else:
            rst.append(f'[Nws-D---]     BIT.ROT.LSL scale_b_load_stride, ConstI{scale_b_ld2d_stride_shift}, scale_b_k')
            rst.append(f'[Nww-D-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, {nr_scale_b}, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')

  if not trans_b or fsl_b:
    rst.append(f'[NswwD---]     INT.MADD scale_b_load_offset.s32, scale_b_n.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
  else:
    if nr_n_block_unalign_quant:
      rst.append(f'[NwwwD---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[N---D---]     INT.ADD scale_b_load_offset1.s32, scale_b_load_offset1.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[N---D---]     INT.ADD scale_b_load_offset2.s32, scale_b_load_offset2.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[Ns--D---]     INT.ADD scale_b_load_offset3.s32, scale_b_load_offset3.s32, ConstI{blk_scale_b_dtype_size}.s32')
    else:
      if a_quant_mode < 3 and b_quant_mode == 4:
        rst.append(f'[NswwD---]     INT.ADD scale_b_load_offset_next.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      else:
        rst.append(f'[NswwD---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
  if enable_load_interval:
    rst.append(f'[Nws-D---]     INT.ADD scale_load_flag.s32, ConstI1.s32, scale_load_flag.s32')
  if scale_dual_buffer:
    return
  rst.append(f'[Nw-wD-w-]     CTRL.NOP')
  if a_quant_mode == 3 and b_quant_mode == 3:
    if ph1_mx_scale_qt32 or ph1_mx_scale_qt64:
      rst.append(f'[Nw--D---]     FOP.MOV.BST{nr_scale_a} scale_a_val_curr[0:{nr_scale_a-1}], scale_a_val[0:{nr_scale_a-1}]')
      rst.append(f'[Ns-wD---]     FOP.MOV.BST{nr_scale_b} scale_b_val_curr[0:{nr_scale_b-1}], scale_b_val[0:{nr_scale_b-1}]')
    else:
      if ph1_mx_scale_qt128:
        rst.append(f'[Nws-D---]     INT.ADD scale_ab_next.u8, scale_a_val.u8, scale_b_val.u8')
        rst.append(f'[Nsw-D---]     INT.ADD scale_ab_next.u8, scale_ab_next.u8, ConstI127.neg.u8')
        rst.append(f'[Nws-D---]     FOP.MOV scale_div, scale_ab_next')
        rst.append(f'[Nsw-D---]     BIT.ROT.LSL scale_div, ConstI23, scale_div')
        rst.append(f'[N-s-D---]     FOP.MOV scale_ab_curr, scale_ab_next')
      else:
        rst.append(f'[Nww-D---]     FOP.MUL scale_ab_next, scale_a_val, {scale_b_scalar_src}')
        rst.append(f'[N---D---]     FOP.MOV scale_div, scale_ab_next')
        rst.append(f'[N-s-D---]     FOP.MOV scale_ab_curr, scale_ab_next')
  elif a_quant_mode < 3 and b_quant_mode == 5:
    load_scale_b_scalar_to_f32(rst, 'scale_ab_next', 'Nww-D---')
    scale_b_init_src = 'scale_ab_next' if bscale_load_suffix else 'scale_b_val'
    rst.append(f'[N---D---]     FOP.MOV scale_div, {scale_b_init_src}')
    rst.append(f'[N-s-D---]     FOP.MOV scale_ab_curr, {scale_b_init_src}')
  elif a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
    if mx3_bscale_e8m0:
      for i in range(nr_scale_b):
        rst.append(f'[Nws-D---]     FOP.MOV scale_div[{i}], ConstF1')
      for i in range(nr_scale_b):
        rst.append(f'[Nws-D---]     FOP.MOV scale_ab_curr[{i}], ConstF1')
    if not mx3_bscale_e8m0 and is_nsplit_4bit_mode:
      if bscale_load_suffix:
        for i in range(nr_scale_b):
          st_ndf = 's' if i == nr_scale_b - 1 else '-'
          rst.append(f'[N-{st_ndf}-D---]     FOP.MOV scale_ab_curr[{i}], scale_b_val[{i}]{bscale_load_suffix}')
      else:
        for chunk_start in range(0, nr_scale_b, 4):
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[{chunk_start}:{chunk_start+3}], scale_b_val[{chunk_start}:{chunk_start+3}]')
    elif not mx3_bscale_e8m0:
      load_scale_b_to_f32(rst, 'scale_ab_next')
      scale_b_init_src = 'scale_ab_next' if bscale_load_suffix else 'scale_b_val'
      for chunk_start in range(0, nr_scale_b, 4):
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[{chunk_start}:{chunk_start+3}], {scale_b_init_src}[{chunk_start}:{chunk_start+3}]')
      for chunk_start in range(0, nr_scale_b, 4):
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[{chunk_start}:{chunk_start+3}], {scale_b_init_src}[{chunk_start}:{chunk_start+3}]')
    rst.append(f'[Ns--D---]     FOP.MOV scale_b_load_offset, scale_b_load_offset_next')
  elif a_quant_mode == 4 and b_quant_mode == 3:
    if nr_n_block_unalign_quant:
      rst.append(f'[Nww-D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
      rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
    else:
      if ph1_mx_scale:
        assert reg_m_block == 8, "need to support reg_m_block"
        rst.append(f'[Nw--D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
        if ph1_mx_scale_qt32_64:
          rst.append(f'[Ns-wD---]     FOP.MOV.BST{nr_scale_b} scale_b_val_curr[0:{nr_scale_b-1}], scale_b_val[0:{nr_scale_b-1}]')
        else:
          rst.append(f'[Ns-wD---]     FOP.MOV scale_b_val_curr, scale_b_val')
      else:
        if reg_m_block == 8:
          rst.append(f'[Nww-D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_a_val[4:7], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[0:3], scale_ab_next[0:3]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[4:7], scale_ab_next[4:7]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
          rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
        elif reg_m_block == 16:
          rst.append(f'[Nww-D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_a_val[4:7], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[8:11], scale_a_val[8:11], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[12:15], scale_a_val[12:15], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[0:3], scale_ab_next[0:3]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[4:7], scale_ab_next[4:7]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[8:11], scale_ab_next[8:11]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[12:15], scale_ab_next[12:15]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[8:11], scale_ab_next[8:11]')
          rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_ab_curr[12:15], scale_ab_next[12:15]')
        elif reg_m_block <= 4:
          rst.append(f'[Nww-D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[0:3], scale_ab_next[0:3]')
          rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
        else:
          assert False, 'reg_m_block no support '
  elif a_quant_mode == 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
    if ph1_mx_scale:
      if ph1_mx_scale_qt32_64:
        rst.append(f'[Nw--D---]     FOP.MOV.BST{nr_scale_a} scale_a_val_curr[0:{nr_scale_a-1}], scale_a_val[0:{nr_scale_a-1}]')
      else:
        rst.append(f'[Nw--D---]     FOP.MOV scale_a_val_curr, scale_a_val')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[4:7], scale_b_val[4:7]')
      rst.append(f'[Nw--D---]     FOP.MOV.BST4 scale_b_val_curr[8:11], scale_b_val[8:11]')
      rst.append(f'[N--sD---]     FOP.MOV.BST4 scale_b_val_curr[12:15], scale_b_val[12:15]')
    else:
      rst.append(f'[Nww-D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_b_val[0:3], scale_a_val')
      rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_b_val[4:7], scale_a_val')
      rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[8:11], scale_b_val[8:11], scale_a_val')
      rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[12:15], scale_b_val[12:15], scale_a_val')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[0:3], scale_ab_next[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[4:7], scale_ab_next[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[8:11], scale_ab_next[8:11]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_div[12:15], scale_ab_next[12:15]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[8:11], scale_ab_next[8:11]')
      rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_ab_curr[12:15], scale_ab_next[12:15]')
  else:
    if ph1_mx_scale:
      rst.append(f'[Nw--D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[4:7], scale_b_val[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[8:11], scale_b_val[8:11]')
      rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_b_val_curr[12:15], scale_b_val[12:15]')
    else:
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
      if (mu_arch == MuArch.PH1): rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[4:7], scale_b_val[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[8:11], scale_b_val[8:11]')
      rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_b_val_curr[12:15], scale_b_val[12:15]')
      if (mu_arch == MuArch.PH1S):
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[16:19], scale_b_val[16:19]')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[20:23], scale_b_val[20:23]')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[24:27], scale_b_val[24:27]')
        rst.append(f'[Ns--D---]     FOP.MOV.BST4 scale_b_val_curr[28:31], scale_b_val[28:31]')


def scale_ab_load(rst, prefix):
  scale_load_end_label=f'{prefix}_SCALE_LOAD_END'
  is_init_scale_load = (prefix == "INIT")
  main_loop_mode = (prefix == "MAIN_LOOP")
  if a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
    rst.append(f'[N-s-D---]     FOP.MOV scale_b_load_offset, scale_b_load_offset_next')
  if scale_dual_buffer:
    if enable_load_interval:
      rst.append(f'[Ns--D---]     BIT.LUT.AND.TZ p0, ConstI{scale_load_interval-1}, scale_load_flag')
    elif is_init_scale_load:
      rst.append(f'{scale_load_end_label}:')
      return
  else:
    if is_init_scale_load:
      rst.append(f'[Nsw-D---]     INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
      rst.append(f'[Nww-D---]     CTRL.BR.ALLP0F _, {scale_load_end_label}')
    if enable_load_interval:
      rst.append(f'[Nsw-D---]     BIT.LUT.AND.TZ p0, ConstI{scale_load_interval-1}, scale_load_flag')
      if ((a_quant_mode == 3 and b_quant_mode == 3) or (a_quant_mode < 3 and b_quant_mode == 5)) and not ph1_mx_scale_qt32_64:
        rst.append(f'[Nws-D---] !P0 FOP.MOV scale_div, ConstF1')
      elif a_quant_mode == 4 and b_quant_mode == 3 and not ph1_mx_scale:
        if reg_m_block == 8:
          rst.append(f'[Nw--D---] !P0 FOP.MOV.BST4 scale_div[0:3], ConstF1')
          rst.append(f'[N-s-D---] !P0 FOP.MOV.BST4 scale_div[4:7], ConstF1')
        else:
          rst.append(f'[Nws-D---] !P0 FOP.MOV.BST4 scale_div[0:3], ConstF1')
      elif a_quant_mode == 3 and b_quant_mode == 4 and not ph1_mx_scale and mu_arch != MuArch.PH1S:
        rst.append(f'[Nw--D---] !P0 FOP.MOV.BST4 scale_div[0:3], ConstF1')
        rst.append(f'[N---D---] !P0 FOP.MOV.BST4 scale_div[4:7], ConstF1')
        rst.append(f'[N---D---] !P0 FOP.MOV.BST4 scale_div[8:11], ConstF1')
        rst.append(f'[N-s-D---] !P0 FOP.MOV.BST4 scale_div[12:15], ConstF1')

    if main_loop_mode and scale_load_interval == 1:
      pass
    else:
      if not is_init_scale_load:
        if enable_load_interval:
          rst.append(f'[Nsw-D---]     INT.BYP.TG.AP p0, remain_k.s32, ConstI0.s32')
        else:
          rst.append(f'[Nsw-D---]     INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
      if enable_load_interval or not is_init_scale_load:
        rst.append(f'[Nww-D---]     CTRL.BR.ALLP0F _, {scale_load_end_label}')

  if use_uncontig_scale_ptr:
    rst.append(f'[Ns-wD---]     FOP.MOV.BST4 {input_a_scale_name}[0:3], {input_a_scale_src_name}[0:3]')

  if a_quant_mode < 3:
    pass
  elif a_quant_mode == 3:
    if ph1_mx_scale_qt32_64:
      if not trans_a and not fsl_b:
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[0:{nr_scale_a-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {nr_scale_a}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
      else:
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[0:{nr_scale_a-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {nr_scale_a}, 1, _, {input_a_scale_name}[0] <.128B>')
    else:
      rst.append(f'[NwwsD-s-]     LSU.LD.1D scale_a_val, {input_a_scale_name}[0:1], scale_a_load_offset, {blk_scale_dtype_size}, _, {input_a_scale_name}[0], BL_Y=1 <.128B>')
  else:
    lsu_modi_fence = 's' if use_uncontig_scale_ptr or (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4) else '-'
    load_half_scale_a = scale_dual_buffer and b_quant_mode == 3
    if not trans_a and not fsl_a:
      if load_half_scale_a:
        if ph1_mx_scale:
          # TODO: w/ or w/o  <.128B>
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block//2-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {reg_m_block//2}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
        else:
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block//2-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, {reg_m_block//2}, scale_a_load_stride, _, {input_a_scale_name}[0]')
      else:
        if ph1_mx_scale:
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, {reg_m_block}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
        else:
          reg_idx = f'0:{reg_m_block-1}'
          if reg_m_block-1 == 0:
            reg_idx = f'0'
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[{reg_idx}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, {reg_m_block}, scale_a_load_stride, _, {input_a_scale_name}[0] <.128B>')
    else:
      if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4 and not ph1_mx_scale:  # use ldlms
        rst.append(f'[N--wD---]     INT.MADD scale_a_load_offset.s32, {scale_a_m_reg_name}.s32, scale_a_load_offset.s32, ConstI4.s32')
        rst.append(f'[N---D---]     INT.MADD scale_b_load_offset.s32, scale_b_n.s32, scale_b_load_offset.s32, ConstI4.s32')
        pass
      elif load_half_scale_a:
        if ph1_mx_scale:
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block//2-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, 4, 16, _, {input_a_scale_name}[0] <.128B>')
        else:
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block//2-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, 4, 64, _, {input_a_scale_name}[0] <.128B>')
      else:
        if ph1_mx_scale:
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[0:{reg_m_block-1}], {input_a_scale_name}[0:1], scale_a_load_offset, 1, 8, 16, _, {input_a_scale_name}[0] <.128B>')
        else:
          reg_idx = f'0:{reg_m_block-1}'
          if reg_m_block-1 == 0:
            reg_idx = f'0'
          rst.append(f'[Nww{lsu_modi_fence}D-s-]     LSU.LD.2D scale_a_val[{reg_idx}], {input_a_scale_name}[0:1], scale_a_load_offset, 4, {reg_m_block}, {sqmma_m_block*4}, _, {input_a_scale_name}[0] <.128B>')
        pass

  if use_uncontig_scale_ptr:
    rst.append(f'[Ns-wD---]     FOP.MOV.BST4 {input_b_scale_name}[0:3], {input_b_scale_src_name}[0:3]')
  if b_quant_mode == 3 or b_quant_mode == 5:
    if ph1_mx_scale_qt32 or ph1_mx_scale_qt64:
      assert nr_n_block_unalign_quant == False, "nr_n_block_unalign_quant is not supported with ph1_mx_scale"
      if not trans_b or fsl_b:
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, 1, {nr_scale_b}, 1, _, {input_b_scale_name}[0] <.128B>')
      else:
        rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, 1, {nr_scale_b}, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')
    else:
      if nr_n_block_unalign_quant:
        rst.append(f'[NwwwD-s-]     LSU.LD.1D scale_b_val,  {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[N---D-s-]     LSU.LD.1D scale_b_val1, {input_b_scale_name}[0:1], scale_b_load_offset1, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[N---D-s-]     LSU.LD.1D scale_b_val2, {input_b_scale_name}[0:1], scale_b_load_offset2, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        rst.append(f'[N--sD-s-]     LSU.LD.1D scale_b_val3, {input_b_scale_name}[0:1], scale_b_load_offset3, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
      else:
        rst.append(f'[NwwsD-s-]     LSU.LD.1D scale_b_val, {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
  else:
    if not scale_dual_buffer:    # b_quant_mode == 4
      if not trans_b or fsl_b:
        if ph1_mx_scale:
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:15], {input_b_scale_name}[0:1], scale_b_load_offset, 1, 16, 8, _, {input_b_scale_name}[0] <.128B>')
        else:
          if mu_arch == MuArch.PH1S:
            rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:31], {input_b_scale_name}[0:1], scale_b_load_offset, 4, 32, 16, _, {input_b_scale_name}[0] <.128B>')
          else:
            rst.append(f'[Nww-D-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, {nr_scale_b}, {scale_b_ld2d_stride_bytes}, _, {input_b_scale_name}[0] <.128B>')
      else:
        if ph1_mx_scale:
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:15], {input_b_scale_name}[0:1], scale_b_load_offset, 1, 16, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')
        else:
          if mu_arch == MuArch.PH1S:
            rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_b_val[0:31], {input_b_scale_name}[0:1], scale_b_load_offset, 4, 32, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')
          else:
            rst.append(f'[Nww-D-s-]     LSU.LD.2D scale_b_val[0:{nr_scale_b-1}], {input_b_scale_name}[0:1], scale_b_load_offset, {blk_scale_b_dtype_size}, {nr_scale_b}, scale_b_load_stride, _, {input_b_scale_name}[0] <.128B>')

  if a_quant_mode < 3:
    pass
  elif not trans_a and not fsl_a:
    rst.append(f'[N--wD---]     INT.ADD scale_a_load_offset.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')
  else:
    if not (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4):
      rst.append(f'[N--wD---]     INT.MADD scale_a_load_offset.s32, {scale_a_m_reg_name}.s32, scale_a_load_offset.s32, ConstI{blk_scale_dtype_size}.s32')

  #assert nr_n_block_unalign_quant == False, "nr_n_block_unalign_quant is not supported with ph1_mx_scale"
  if not trans_b or fsl_b:
    if not (scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4):
      if a_quant_mode < 3:
        rst.append(f'[N-swD---]     INT.MADD scale_b_load_offset.s32, scale_b_n.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      else:
        rst.append(f'[N-s-D---]     INT.MADD scale_b_load_offset.s32, scale_b_n.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
  else:
    if nr_n_block_unalign_quant:
      rst.append(f'[N-w-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[N---D---]     INT.ADD scale_b_load_offset1.s32, scale_b_load_offset1.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[N---D---]     INT.ADD scale_b_load_offset2.s32, scale_b_load_offset2.s32, ConstI{blk_scale_b_dtype_size}.s32')
      rst.append(f'[N-s-D---]     INT.ADD scale_b_load_offset3.s32, scale_b_load_offset3.s32, ConstI{blk_scale_b_dtype_size}.s32')
    else:
      if a_quant_mode < 3 and b_quant_mode == 4:
        rst.append(f'[N-s-D---]     INT.ADD scale_b_load_offset_next.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
      else:
        rst.append(f'[N-s-D---]     INT.ADD scale_b_load_offset.s32, scale_b_load_offset.s32, ConstI{blk_scale_b_dtype_size}.s32')
  # TODDO: ph1_mx_scale support need_prefetch?
  need_prefetch = scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 3 and not ph1_mx_scale
  if True and need_prefetch and prefix != "LAST_LOOP":
    if not trans_a and not fsl_a:
      rst.append(f'[N-w-D-s-]     LSU.PREFETCH.2D {input_a_scale_name}[0:1], scale_a_load_offset, {blk_scale_dtype_size}, {reg_m_block//2}, scale_a_load_stride, ROBUST_REG={input_a_scale_name}[0]')
      pass
    else:
      rst.append(f'[N-w-D-s-]     LSU.PREFETCH.2D {input_a_scale_name}[0:1], scale_a_load_offset, {blk_scale_dtype_size}, 8, 64, ROBUST_REG={input_a_scale_name}[0]')
      pass

  rst.append(f'{scale_load_end_label}:')

# for group-group-scale-cale for ph1s
def scale_ab_group_group_ph1s(rst, nr_b_val_reg, eps, m_regs, n_regs):

  nr_a_scale = m_regs if a_quant_mode == 4 else 1
  for i in range(0, nr_a_scale):
    st_ndf = 's' if i == nr_a_scale - 1 else '-'
    wt_ndf = 'w' if i == nr_a_scale - 1 else '-'
    rst.append(f'[N-{st_ndf}-D{wt_ndf}--]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_a_val[{i}], scale_a_val[{i}], ConstI{eps}')

  #rst.append(f'[N---Dw--]     CTRL.NOP')

  scale_b_val_idx = 0
  for m_idx in range(0, m_regs):
    if m_idx == 0 or a_quant_mode == 4:
      rst.append(f'[N-wsD---]     AF32.RCP scale_a_rcp, scale_a_val[{m_idx if a_quant_mode == 4 else 0}]')
      rst.append(f'[N-swD---]     FOP.MUL scale_a_div, scale_a_val_curr[{m_idx if a_quant_mode == 4 else 0}], scale_a_rcp')
    start_offset = m_idx * n_regs
    for idx in range(start_offset, start_offset + n_regs, 4):
      rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{idx}:{idx+3}], rst[{idx}:{idx+3}], scale_a_div')
      ndf = 's' if m_idx == m_regs-1 and idx == start_offset + n_regs - 4 else '-'
      rst.append(f'[N-{ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{scale_b_val_idx}], scale_b_val[{scale_b_val_idx}], ConstI{eps}')
      scale_b_val_idx += 1

  for n_idx in range(0, n_regs):
    rst.append(f'[N-wsD---]     AF32.RCP scale_b_rcp, scale_b_val[{n_idx}]')
    rst.append(f'[N-swD---]     FOP.MUL scale_b_div, scale_b_val_curr[{n_idx}], scale_b_rcp')
    start_offset = n_idx
    for idx in range(start_offset, start_offset + m_regs * n_regs, n_regs):
      rst.append(f'[N---D---]     FOP.MUL rst[{idx}], rst[{idx}], scale_b_div')

def scale_ab_group_group(rst, nr_b_val_reg, eps, n_regs):
  for i in range(0, 4):
    st_ndf = 's' if i == 3 else '-'
    rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_a_val[{i}], scale_a_val[{i}], ConstI{eps}')
  rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_a_rcp[0:3], scale_a_val[0:3]')

  for i in range(4, 8):
    st_ndf = 's' if i == 7 else '-'
    rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_a_val[{i}], scale_a_val[{i}], ConstI{eps}')
  rst.append(f'[Ns-wD---]     FOP.MUL.BST4 scale_a_div[0:3], scale_a_val_curr[0:3], scale_a_rcp[0:3]')
  rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_a_rcp[4:7], scale_a_val[4:7]')
  rst.append(f'[N---Dw--]     CTRL.NOP')

  for i in range(0, 16):
    ndf = 'w' if i == 0 else '-'
    ndf = 's' if i == 15 else '-'
    scale_a_div_idx = (i * 4) // n_regs
    if i < nr_c_regs//4:
      rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_div[{scale_a_div_idx}]')
    scale_b_val_idx = (i * 4) // 16 + 8
    if i % 4 == 3 and scale_b_val_idx < nr_b_val_reg:
      rst.append(f'[N-{ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{scale_b_val_idx}], scale_b_val[{scale_b_val_idx}], ConstI{eps}')
  rst.append(f'[Ns-wD---]     FOP.MUL.BST4 scale_a_div[4:7], scale_a_val_curr[4:7], scale_a_rcp[4:7]')
  if 11 < nr_b_val_reg:
    rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_b_rcp[8:11], scale_b_val[8:11]')
  for i in range(16, 32):
    ndf = 'w' if i == 16 else '-'
    ndf = 's' if i == 31 else ndf
    scale_a_div_idx = (i * 4) // n_regs
    if i < nr_c_regs//4:
      rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_div[{scale_a_div_idx}]')
    scale_b_val_idx = (i * 4) // 16 + 8
    if i % 4 == 3 and scale_b_val_idx < nr_b_val_reg:
      rst.append(f'[N{ndf}--D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{scale_b_val_idx}], scale_b_val[{scale_b_val_idx}], ConstI{eps}')
  if 11 < nr_b_val_reg:
    rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_b_div[8:11], scale_b_val_curr[8:11], scale_b_rcp[8:11]')
  if 15 < nr_b_val_reg:
    rst.append(f'[Nw-sD---]     AF32.RCP.BST4 scale_b_rcp[12:15], scale_b_val[12:15]')
  for i in range(2, 32, 4):
    ndf = 's' if i == 30 else '-'
    m_idx = (i - 2) // 4
    idx = m_idx * n_regs // 4 + 2
    if n_regs//4 > 2 and idx < nr_c_regs//4 and 11 < nr_b_val_reg:
      rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[8:11]')
    if i % 8 == 6 and (i//8) < nr_b_val_reg:
      rst.append(f'[N{ndf}--D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{i//8}], scale_b_val[{i//8}], ConstI{eps}')
  if 15 < nr_b_val_reg:
    rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_b_div[12:15], scale_b_val_curr[12:15], scale_b_rcp[12:15]')

  rst.append(f'[Nw-sD---]     AF32.RCP.BST4 scale_b_rcp[0:3], scale_b_val[0:3]')
  for i in range(3, 32, 4):
    ndf = 's' if i == 31 else '-'
    m_idx = (i - 3) // 4
    idx = m_idx * n_regs // 4 + 3
    if n_regs//4 > 3 and idx < nr_c_regs//4 and 11 < nr_b_val_reg:
      rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[12:15]')
    if i % 8 == 7 and (i//8+4) < nr_b_val_reg:
      rst.append(f'[N{ndf}--D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{i//8+4}], scale_b_val[{i//8+4}], ConstI{eps}')
  rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_b_div[0:3], scale_b_val_curr[0:3], scale_b_rcp[0:3]')
  if 7 < nr_b_val_reg:
    rst.append(f'[Nw-sD---]     AF32.RCP.BST4 scale_b_rcp[4:7], scale_b_val[4:7]')

  if nr_b_val_reg == 4:
    for mid in range(reg_m_block):
      for nid in range(0, reg_n_block, 2):
        idx = mid * n_regs + nid * 2
        ndf = 's' if mid == reg_m_block - 1 and nid == reg_n_block - 2 else '-'
        rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{idx}:{idx+3}], rst[{idx}:{idx+3}], scale_b_div[{nid//2}]')
  else:
    for i in range(0, 32, 4):
      m_idx = (i - 0) // 4
      idx = m_idx * n_regs // 4 + 0
      if n_regs//4 > 0 and idx < nr_c_regs//4:
        rst.append(f'[N---D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[0:3]')
    rst.append(f'[N-swD---]     FOP.MUL.BST4 scale_b_div[4:7], scale_b_val_curr[4:7], scale_b_rcp[4:7]')

    for i in range(1, 32, 4):
      ndf = 'w' if i == 1 else '-'
      m_idx = (i - 1) // 4
      idx = m_idx * n_regs // 4 + 1
      if n_regs//4 > 1 and idx < nr_c_regs//4:
        rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[4:7]')

def scale_ab_group_group_abval(rst, nr_b_val_reg, eps, n_regs, prefix, no_zero=False):
  ab_fast_lable = f'{prefix}_FAST_AB_END'
  if not no_zero:
    for i in range(0, 4):
      st_ndf = 's' if i == 3 else '-'
      rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_a_val[{i}], scale_a_val[{i}], ConstI{eps}')
  rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_a_rcp[0:3], scale_a_val[0:3]')

  if not no_zero:
    for i in range(4, 8):
      st_ndf = 's' if i == 7 else '-'
      rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_a_val[{i}], scale_a_val[{i}], ConstI{eps}')
  rst.append(f'[Ns-wD---]     FOP.MUL.BST4 scale_a_div[0:3], scale_a_val_curr[0:3], scale_a_rcp[0:3]')
  rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_a_rcp[4:7], scale_a_val[4:7]')
  rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_a_div[4:7], scale_a_val_curr[4:7], scale_a_rcp[4:7]')

  if not no_zero:
    for i in range(0, 4):
      st_ndf = 's' if i == 3 else '-'
      rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_b_val[{i}], scale_b_val[{i}], ConstI{eps}')
  rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_b_rcp[0:3], scale_b_val[0:3]')
  rst.append(f'[Ns-wD---]     FOP.MUL.BST4 scale_b_div[0:3], scale_b_val_curr[0:3], scale_b_rcp[0:3]')

  for mid in range(reg_m_block):
    for nid in range(0, nr_b_val_reg, 4):
      idx = mid * nr_b_val_reg + nid
      ndf = 's' if mid == reg_m_block - 1 and nid == 0 else '-'
      rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 scale_ab_val[{idx}:{idx+3}], scale_a_div[{mid}], scale_b_div[{nid}:{nid+3}]')
  rst.append(f'[N---Dw--]     CTRL.NOP')
  for mid in range(reg_m_block):
    for nid in range(0, reg_n_block, 2):
      idx = mid * n_regs + nid * 2
      ab_idx = mid * nr_b_val_reg + nid // (2 if mu_arch == MuArch.PH1 else 4)
      ndf = 's' if mid == reg_m_block - 1 and nid == reg_n_block - 2 else '-'
      rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{idx}:{idx+3}], rst[{idx}:{idx+3}], scale_ab_val[{ab_idx}]')


def scale_ab_mul(rst, prefix, first_tce=False, last_loop=False, dual_buffer_stage=0):
  import numpy as np
  eps = np.float32(1e-16).view('uint32')
  # assert tce_n_block == squad_n_block and tce_m_block == squad_m_block, "only support ph1 trivial accumulator layout"
  n_regs = tce_n_block // (8 if mu_arch == MuArch.PH1 else 4)
  m_regs = tce_m_block // (16 if mu_arch == MuArch.PH1 else 32)
  main_loop_mode = (prefix == "MAIN_LOOP")
  scale_calc_end_label=f'{prefix}_SCALE_CALC_END'
  if scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 3:
    assert scale_load_interval == 1
    is_first_mul = prefix=="INIT"
    rst.append(f'[N--wD-w-]     CTRL.NOP')
    if dual_buffer_stage==1:
      if prefix != 'LAST_LOOP':
        if not trans_a and not fsl_a:
          rst.append(f'[N-s-D---]     INT.ADD scale_a_load_offset_2.s32, scale_a_load_offset_2.s32, ConstI{4}.s32')
          rst.append(f'[Nsw-D-s-]     LSU.PREFETCH.2D {input_a_scale_name}[0:1], scale_a_load_offset_2, 4, {reg_m_block//2}, scale_a_load_stride, ROBUST_REG={input_a_scale_name}[0] <.L1>')
          pass
      rst.append(f'[N---D---]     FOP.MUL.BST{reg_m_block//2} scale_a_val[0:{reg_m_block//2-1}], scale_a_val[0:{reg_m_block//2-1}], scale_b_val')
      if prefix != 'LAST_LOOP':
        if not trans_a and not fsl_a:
          rst.append(f'[Ns--D---]     INT.ADD scale_a_load_offset_2.s32, scale_a_load_offset_2.s32, ConstI{4}.neg.s32')
        else:
          pass
    else:
      rst.append(f'[N---D---]     FOP.MUL.BST{reg_m_block//2} scale_a_val[{reg_m_block//2}:{reg_m_block-1}], scale_a_val[{reg_m_block//2}:{reg_m_block-1}], scale_b_val')
    rst.append(f'[N---Dw--]     CTRL.NOP')
    if (dual_buffer_stage == 1):
      for reg_index in range(0, nr_tce_regs, 4):
        nFence = 's' if reg_index == nr_tce_regs-4 else '-'
        if is_first_mul:
          rst.append(f'[N{nFence}--D---]		FOP.MUL.BST4 rst[{reg_index}:{reg_index+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_a_val[{reg_index//n_regs}]')
        else:
          rst.append(f'[N{nFence}--D---]		FOP.FMA.BST4 rst[{reg_index}:{reg_index+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_a_val[{reg_index//n_regs}], rst[{reg_index}:{reg_index+3}]')
      if not is_first_mul:
        if not trans_a and not fsl_a:
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[{reg_m_block//2}:{reg_m_block-1}], {input_a_scale_name}[0:1], scale_a_load_offset_2, 4, {reg_m_block//2}, scale_a_load_stride, _, {input_a_scale_name}[0]')
          rst.append(f'[N--wD---]     INT.ADD scale_a_load_offset_2.s32, scale_a_load_offset_2.s32, ConstI{blk_scale_dtype_size}.s32')
        else:
          rst.append(f'[NwwsD-s-]     LSU.LD.2D scale_a_val[{reg_m_block//2}:{reg_m_block-1}], {input_a_scale_name}[0:1], scale_a_load_offset_2, 4, 4, 64, _, {input_a_scale_name}[0]')
          rst.append(f'[N--wD---]     INT.ADD scale_a_load_offset_2.s32, ConstI{64*reg_m_block//2}.s32, scale_a_load_offset.s32')
    else:
      for reg_index in range(0, nr_tce_regs, 4):
        nFence = 's' if reg_index == nr_tce_regs-4 else '-'
        if is_first_mul:
          rst.append(f'[N{nFence}--D---]		FOP.MUL.BST4 rst[{reg_index+nr_tce_regs}:{reg_index+nr_tce_regs+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_a_val[{m_regs+reg_index//n_regs}]')
        else:
          rst.append(f'[N{nFence}--D---]		FOP.FMA.BST4 rst[{reg_index+nr_tce_regs}:{reg_index+nr_tce_regs+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_a_val[{m_regs+reg_index//n_regs}], rst[{reg_index+nr_tce_regs}:{reg_index+nr_tce_regs+3}]')
  elif scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4:
    assert scale_load_interval == 1
    is_first_mul = prefix=="INIT"
    if dual_buffer_stage == 1 and not mainloop_ldz:
      rst.append(f'[N--wDww-]     CTRL.NOP')
    else:
      rst.append(f'[N---Dw--]     CTRL.NOP')
    if dual_buffer_stage == 2 and prefix != 'LAST_LOOP' and mainloop_ldz:
      if not trans_b or fsl_b:
        Dfence = '-s-' if not mainloop_ldz else 's--'
        smem_scale_b_st_offset = 'smem_scale_b_st_offset' if group_gemm_mode != 6 else 'temp_group'
        if mu_arch == MuArch.PH1S:
          smem_scale_b_st_offset = 'scale_a_m_idx'
        if group_gemm_mode == 6 or mu_arch == MuArch.PH1S:
          rst.append(f'[Ns--D---]     INT.MADD {smem_scale_b_st_offset}.s32, threadIdx_x.s32, ConstI{smem_scale_b_base}.s32, ConstI{16}.s32')
        rst.append(f'[Nw-sD{Dfence}]     LSU.LDLMS.1D LM[{smem_scale_b_st_offset}], {input_b_scale_name}[0:1], scale_b_load_offset, 16, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
        #rst.append(f'[N-s-D{Dfence}]     LSU.LDLMS.1D LM[smem_scale_a_st_offset], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0]')
      else:
        assert False, "cant transb in 44"
    scaleb_calc_end_label=f'{prefix}_SCALEB_CALC_END_{dual_buffer_stage}'
    scalea_calc_end_label=f'{prefix}_SCALEA_CALC_END_{dual_buffer_stage}'
    if nr_m_block_unalign:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
    if dual_buffer_stage == 1:
      if mu_arch == MuArch.PH1:
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[0], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base}].U32, 32')
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[4], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 8*4*4}].U32, 32')
        rst.append(f'[N---D---]     LMA.RD.BST4 scale_a_val[0], LM[smem_scale_a_load_offset * 4 + {smem_scale_a_base}].U32, 64')
        rst.append(f'[N-s-Dw--]     LMA.RD.BST4 scale_a_val[4], LM[smem_scale_a_load_offset * 4 + {smem_scale_a_base + 16*4*4}].U32, 64')
      else:
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[0], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base}].U32, 16')
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[4], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 4*4*4}].U32, 16')
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[8], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 8*4*4}].U32, 16')
        rst.append(f'[N---Ds--]     LMA.RD.BST4 scale_b_val[12], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 12*4*4}].U32, 16')
        rst.append(f'[N-s-Dw--]     LMA.RD.BST4 scale_a_val[0], LM[smem_scale_a_load_offset * 4 + {smem_scale_a_base}].U32, 4')

    scale_nr_regs1 = nr_tce_regs // 2 if (not nr_m_block_unalign or tce_m1_block_sqmma == 64) else nr_tce_regs // 4
    for reg_index in range(0, scale_nr_regs1, 4):
      nFence = 's' if reg_index == scale_nr_regs1 - 4 and dual_buffer_stage == 1 and nr_m_block_unalign else '-'
      waitFence = 'w' if reg_index == 0 else '-'
      rst.append(f'[N{nFence}-{waitFence}D---]		FOP.MUL.BST4 scale_ab_buffer[{reg_index}:{reg_index+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_b_val[{reg_index%n_regs}:{reg_index%n_regs+3}]')
    if dual_buffer_stage == 1 and prefix != 'LAST_LOOP' and mainloop_ldz:
      Dfence = '-s-' if not mainloop_ldz else 's--'
      if mu_arch == MuArch.PH1S:
        rst.append(f'[N-s-D---]   INT.MADD scale_a_m_idx.s32, threadIdx_x.s32, ConstI{smem_scale_a_base}.s32, ConstI{4}.s32')
        rst.append(f'[N-s-D{Dfence}]     LSU.LDLMS.1D LM[scale_a_m_idx], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')
      else:
        rst.append(f'[N-w-D{Dfence}]     LSU.LDLMS.1D LM[smem_scale_a_st_offset], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')

    if nr_m_block_unalign:
      rst.append(f'[Nw--D---]   CTRL.BR.ALLP0F _, {scaleb_calc_end_label}')
    for reg_index in range(scale_nr_regs1, nr_tce_regs, 4):
      nFence = 's' if reg_index == nr_tce_regs - 4 and dual_buffer_stage == 1 else '-'
      waitFence = '-'
      rst.append(f'[N{nFence}-{waitFence}D---]		FOP.MUL.BST4 scale_ab_buffer[{reg_index}:{reg_index+3}], scale_ab_buffer[{reg_index}:{reg_index+3}], scale_b_val[{reg_index%n_regs}:{reg_index%n_regs+3}]')
    if nr_m_block_unalign:
      rst.append(f'{scaleb_calc_end_label}:')
    if dual_buffer_stage == 1:
      if not trans_b or fsl_b:
        if mu_arch == MuArch.PH1:
          rst.append(f'[Nww-D---]     LMA.RD.BST4 scale_b_val[0], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 8*8*4}].U32, 32')
          rst.append(f'[N--sD---]     LMA.RD.BST4 scale_b_val[4], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 8*12*4}].U32, 32')
        else:
          rst.append(f'[Nww-D---]     LMA.RD.BST4 scale_b_val[0], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 4*16*4}].U32, 16')
          rst.append(f'[N---D---]     LMA.RD.BST4 scale_b_val[4], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 4*20*4}].U32, 16')
          rst.append(f'[N---D---]     LMA.RD.BST4 scale_b_val[8], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 4*24*4}].U32, 16')
          rst.append(f'[N--sD---]     LMA.RD.BST4 scale_b_val[12], LM[smem_scale_b_load_offset * 4 + {smem_scale_b_base + 4*28*4}].U32, 16')
      else:
        assert False, "cant transb in 44"
        #TODO: support transb in 44
      if prefix != 'LAST_LOOP' and not mainloop_ldz:
        Dfence = '-s-' if not mainloop_ldz else 's--'
        if mu_arch == MuArch.PH1S:
          rst.append(f'[N-s-D---]   INT.MADD scale_a_m_idx.s32, threadIdx_x.s32, ConstI{smem_scale_a_base}.s32, ConstI{4}.s32')
          rst.append(f'[N-s-D{Dfence}]     LSU.LDLMS.1D LM[scale_a_m_idx], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')
        else:
          rst.append(f'[N-w-D{Dfence}]     LSU.LDLMS.1D LM[smem_scale_a_st_offset], {input_a_scale_name}[0:1], scale_a_load_offset, 4, _, {input_a_scale_name}[0], BL_Y=1')
    scale_nr_m_regs1 = m_regs // 2 if (not nr_m_block_unalign or tce_m1_block_sqmma == 64) else m_regs // 4

    for reg_index_m in range(scale_nr_m_regs1):
      for reg_index_n in range(0, n_regs, 4):
        reg_index_rst = reg_index_m * n_regs * 2 + reg_index_n
        if dual_buffer_stage == 2:
          reg_index_rst += n_regs
        reg_index_buffer = reg_index_m * n_regs + reg_index_n
        nsetFence = 's' if reg_index_buffer == scale_nr_regs1 - 4 and nr_m_block_unalign else '-'
        nwaitFence = 'w' if reg_index_buffer == 0 else '-'
        if is_first_mul:
          rst.append(f'[N{nsetFence}{nwaitFence}-D---]		FOP.MUL.BST4 rst[{reg_index_rst}:{reg_index_rst+3}], scale_ab_buffer[{reg_index_buffer}:{reg_index_buffer+3}], scale_a_val[{reg_index_m}]')
        else:
          rst.append(f'[N{nsetFence}{nwaitFence}-D---]		FOP.FMA.BST4 rst[{reg_index_rst}:{reg_index_rst+3}], scale_ab_buffer[{reg_index_buffer}:{reg_index_buffer+3}], scale_a_val[{reg_index_m}], rst[{reg_index_rst}:{reg_index_rst+3}]')
    if nr_m_block_unalign:
      rst.append(f'[Nw--D---]   CTRL.BR.ALLP0F _, {scalea_calc_end_label}')
    for reg_index_m in range(scale_nr_m_regs1, m_regs):
      for reg_index_n in range(0, n_regs, 4):
        reg_index_rst = reg_index_m * n_regs * 2 + reg_index_n
        if dual_buffer_stage == 2:
          reg_index_rst += n_regs
        reg_index_buffer = reg_index_m * n_regs + reg_index_n
        nsetFence = 's' if reg_index_buffer == nr_tce_regs - 4 else '-'
        nwaitFence = '-'
        if is_first_mul:
          rst.append(f'[N{nsetFence}{nwaitFence}-D---]		FOP.MUL.BST4 rst[{reg_index_rst}:{reg_index_rst+3}], scale_ab_buffer[{reg_index_buffer}:{reg_index_buffer+3}], scale_a_val[{reg_index_m}]')
        else:
          rst.append(f'[N{nsetFence}{nwaitFence}-D---]		FOP.FMA.BST4 rst[{reg_index_rst}:{reg_index_rst+3}], scale_ab_buffer[{reg_index_buffer}:{reg_index_buffer+3}], scale_a_val[{reg_index_m}], rst[{reg_index_rst}:{reg_index_rst+3}]')
    if nr_m_block_unalign:
      rst.append(f'{scalea_calc_end_label}:')
      if dual_buffer_stage == 2:
        rst.append(f'[N---D---]    CTRL.NOP')
    if dual_buffer_stage == 1 and prefix != 'LAST_LOOP' and not mainloop_ldz:
      if not trans_b or fsl_b:
        Dfence = '-s-' if not mainloop_ldz else 's--'
        smem_scale_b_st_offset = 'smem_scale_b_st_offset' if group_gemm_mode != 6 else 'temp_group'
        if mu_arch == MuArch.PH1S:
          smem_scale_b_st_offset = 'scale_a_m_idx'
        if group_gemm_mode == 6 or mu_arch == MuArch.PH1S:
          rst.append(f'[Ns--D---]     INT.MADD {smem_scale_b_st_offset}.s32, threadIdx_x.s32, ConstI{smem_scale_b_base}.s32, ConstI{16}.s32')
        rst.append(f'[Nw-sD{Dfence}]     LSU.LDLMS.1D LM[{smem_scale_b_st_offset}], {input_b_scale_name}[0:1], scale_b_load_offset, 16, _, {input_b_scale_name}[0], BL_Y=1 <.128B>')
      else:
        assert False, "cant transb in 44"
  elif (not ph1_mx_scale and (a_quant_mode != 4 or b_quant_mode != 4) and not nr_n_block_unalign_quant and not ph1s_mx_scale and not ([a_quant_mode, b_quant_mode] == [3, 4] and mu_arch == MuArch.PH1S)) or ((ph1_mx_scale_qt128 and [a_quant_mode, b_quant_mode] == [3, 3])):
    scale_reg = 'scale_ab_curr' if last_loop else 'scale_div'
    scale_compare_label_begin=f'{prefix}_SCALE_COMPARE_0_BEGIN'
    scale_compare_label_end=f'{prefix}_SCALE_COMPARE_0_END'
    if not last_loop:
      rst.append(f'[Nww-D-w-]     CTRL.NOP')
      if first_tce and a_quant_mode == 4 and b_quant_mode == 3:
        nr_scale_m_init = 16 if reg_m_block == 16 else 8 if reg_m_block == 8 else 4
        for chunk_start in range(0, nr_scale_m_init, 4):
          fence = 'Ns--D---' if chunk_start == nr_scale_m_init - 4 else 'N---D---'
          rst.append(f'[{fence}]     FOP.MOV.BST4 scale_div[{chunk_start}:{chunk_start+3}], scale_ab_curr[{chunk_start}:{chunk_start+3}]')
      if main_loop_mode and scale_load_interval == 1:
        pass
      else:
        if scale_load_interval != 1:
          rst.append(f'[Ns--D---]     BIT.LUT.AND.TZ p0, ConstI{scale_load_interval-1}, scale_load_flag')
          if not main_loop_mode:
            rst.append(f'[Nws-D---]     INT.BYP.TG.AP p0, remain_k.s32, ConstI0.s32')
        else:
          if not main_loop_mode:
            rst.append(f'[Nws-D---]     INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
        rst.append(f'[Nsw-D---]     INT.ADD scale_load_flag.s32, ConstI1.s32, scale_load_flag.s32')
        rst.append(f'[Nww-D---]     CTRL.BR.ALLP0F _, {scale_calc_end_label}')
      if a_quant_mode == 3 and b_quant_mode == 3:
        if ph1_mx_scale_qt128:
          rst.append(f'[Nws-D---]     INT.ADD scale_ab_next.u8, scale_a_val.u8, scale_b_val.u8')
          rst.append(f'[Nsw-D---]     INT.ADD scale_ab_next.u8, scale_ab_next.u8, ConstI127.neg.u8')
          rst.append(f'[Nws-D---]     INT.ADD scale_div.u8, scale_ab_curr.u8, scale_ab_next.neg.u8')
          rst.append(f'[Nsw-D---]     INT.ADD scale_div.u8, scale_div.u8, ConstI127.u8')
          rst.append(f'[Nws-D---]     BIT.ROT.LSL scale_div, ConstI23, scale_div')
        else:
          rst.append(f'[Nww-D---]     FOP.MUL scale_ab_next, scale_a_val, {scale_b_scalar_src}')
          rst.append(f'[N-s-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next, scale_ab_next, ConstI{eps}')
          rst.append(f'[Nsw-D---]     AF32.RCP scale_ab_rcp, scale_ab_next')
          rst.append(f'[Nws-D---]     FOP.MUL scale_div, scale_ab_curr, scale_ab_rcp')
      elif a_quant_mode < 3 and b_quant_mode == 5:
        load_scale_b_scalar_to_f32(rst, 'scale_ab_next', 'Nww-D---')
        rst.append(f'[N-s-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next, scale_ab_next, ConstI{eps}')
        rst.append(f'[Nsw-D---]     AF32.RCP scale_ab_rcp, scale_ab_next')
        rst.append(f'[Nws-D---]     FOP.MUL scale_div, scale_ab_curr, scale_ab_rcp')
      elif a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
        if mx3_bscale_e8m0:
          for i in range(nr_scale_b):
            rst.append(f'[Nws-D---]     FOP.MOV scale_div[{i}], ConstF1')
        if not mx3_bscale_e8m0:
          if bscale_load_suffix:
            if nr_scale_b == 8:
              for i in range(0, 4):
                wt_ndf = 'w' if i == 0 else '-'
                st_ndf = 's' if i == 3 else '-'
                rst.append(f'[N{wt_ndf}{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_b_val[{i}]{bscale_load_suffix}, ConstI{eps}')
              rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_ab_rcp[0:3], scale_ab_next[0:3]')
              for i in range(4, 8):
                st_ndf = 's' if i == 7 else '-'
                rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_b_val[{i}]{bscale_load_suffix}, ConstI{eps}')
              rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_div[0:3], scale_ab_curr[0:3], scale_ab_rcp[0:3]')
              rst.append(f'[NwwsD---]     AF32.RCP.BST4 scale_ab_rcp[4:7], scale_ab_next[4:7]')
              rst.append(f'[N-swD---]     FOP.MUL.BST4 scale_div[4:7], scale_ab_curr[4:7], scale_ab_rcp[4:7]')
            else:
              for chunk_start in range(0, nr_scale_b, 4):
                for i in range(chunk_start, chunk_start + 4):
                  wt_ndf = 'w' if i == 0 else '-'
                  st_ndf = 's' if i == chunk_start + 3 else '-'
                  rst.append(f'[N{wt_ndf}{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_b_val[{i}]{bscale_load_suffix}, ConstI{eps}')
                rcp_prefix = 'N-wsD---' if chunk_start == 0 else 'NwwsD---'
                rst.append(f'[{rcp_prefix}]     AF32.RCP.BST4 scale_ab_rcp[{chunk_start}:{chunk_start+3}], scale_ab_next[{chunk_start}:{chunk_start+3}]')
                div_prefix = 'N--wD---' if chunk_start == 0 else 'N-swD---'
                rst.append(f'[{div_prefix}]     FOP.MUL.BST4 scale_div[{chunk_start}:{chunk_start+3}], scale_ab_curr[{chunk_start}:{chunk_start+3}], scale_ab_rcp[{chunk_start}:{chunk_start+3}]')
          else:
            load_scale_b_to_f32(rst, 'scale_ab_next', wait_first=True)
            for chunk_start in range(0, nr_scale_b, 4):
              for i in range(chunk_start, chunk_start + 4):
                st_ndf = 's' if i == chunk_start + 3 else '-'
                rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
              rcp_prefix = 'N-wsD---' if chunk_start == 0 else 'NwwsD---'
              rst.append(f'[{rcp_prefix}]     AF32.RCP.BST4 scale_ab_rcp[{chunk_start}:{chunk_start+3}], scale_ab_next[{chunk_start}:{chunk_start+3}]')
              div_prefix = 'N--wD---' if chunk_start == 0 else 'N-swD---'
              rst.append(f'[{div_prefix}]     FOP.MUL.BST4 scale_div[{chunk_start}:{chunk_start+3}], scale_ab_curr[{chunk_start}:{chunk_start+3}], scale_ab_rcp[{chunk_start}:{chunk_start+3}]')
      elif a_quant_mode == 4 and b_quant_mode == 3:
        if reg_m_block == 8:
          rst.append(f'[Nw--D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
          rst.append(f'[N-s-D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_a_val[4:7], {scale_b_scalar_src}')
        elif reg_m_block == 16:
          rst.append(f'[Nw--D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_a_val[4:7], {scale_b_scalar_src}')
          rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[8:11], scale_a_val[8:11], {scale_b_scalar_src}')
          rst.append(f'[N-s-D---]     FOP.MUL.BST4 scale_ab_next[12:15], scale_a_val[12:15], {scale_b_scalar_src}')
        else:
          rst.append(f'[Nws-D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_a_val[0:3], {scale_b_scalar_src}')
        nr_scale_m = 16 if reg_m_block == 16 else 8 if reg_m_block == 8 else 4
        for chunk_start in range(0, nr_scale_m, 4):
          for i in range(chunk_start, chunk_start + 4):
            st_ndf = 's' if i == chunk_start + 3 else '-'
            rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
          rcp_prefix = 'N-wsD---' if chunk_start == 0 else 'NwwsD---'
          rst.append(f'[{rcp_prefix}]     AF32.RCP.BST4 scale_ab_rcp[{chunk_start}:{chunk_start+3}], scale_ab_next[{chunk_start}:{chunk_start+3}]')
          div_prefix = 'N--wD---' if chunk_start == 0 else 'N-swD---'
          rst.append(f'[{div_prefix}]     FOP.MUL.BST4 scale_div[{chunk_start}:{chunk_start+3}], scale_ab_curr[{chunk_start}:{chunk_start+3}], scale_ab_rcp[{chunk_start}:{chunk_start+3}]')
      elif a_quant_mode == 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
        rst.append(f'[Nw--D---]     FOP.MUL.BST4 scale_ab_next[0:3], scale_b_val[0:3], scale_a_val')
        rst.append(f'[N-s-D---]     FOP.MUL.BST4 scale_ab_next[4:7], scale_b_val[4:7], scale_a_val')
        for i in range(0, 4):
          wt_ndf = 'w' if i == 0 else '-'
          st_ndf = 's' if i == 3 else '-'
          rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
        rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_ab_rcp[0:3], scale_ab_next[0:3]')
        for i in range(4, 8):
          st_ndf = 's' if i == 7 else '-'
          rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
        rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_div[0:3], scale_ab_curr[0:3], scale_ab_rcp[0:3]')
        rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_ab_rcp[4:7], scale_ab_next[4:7]')
        rst.append(f'[N---D---]     FOP.MUL.BST4 scale_ab_next[8:11], scale_b_val[8:11], scale_a_val')
        rst.append(f'[N-s-D---]     FOP.MUL.BST4 scale_ab_next[12:15], scale_b_val[12:15], scale_a_val')
        for i in range(8, 12):
          wt_ndf = 'w' if i == 8 else '-'
          st_ndf = 's' if i == 11 else '-'
          rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
        rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_div[4:7], scale_ab_curr[4:7], scale_ab_rcp[4:7]')
        rst.append(f'[N-wsD---]     AF32.RCP.BST4 scale_ab_rcp[8:11], scale_ab_next[8:11]')
        for i in range(12, 16):
          st_ndf = 's' if i == 15 else '-'
          rst.append(f'[N-{st_ndf}-D---]     FOP.CMP_MOVC.MAX_INF.XOR_TST scale_ab_next[{i}], scale_ab_next[{i}], ConstI{eps}')
        rst.append(f'[N--wD---]     FOP.MUL.BST4 scale_div[8:11], scale_ab_curr[8:11], scale_ab_rcp[8:11]')
        rst.append(f'[Nsw-D---]     AF32.RCP.BST4 scale_ab_rcp[12:15], scale_ab_next[12:15]')
        rst.append(f'[Nws-D---]     FOP.MUL.BST4 scale_div[12:15], scale_ab_curr[12:15], scale_ab_rcp[12:15]')

    if first_tce:
      rst.append(f'{scale_calc_end_label}:')

    if last_loop and ph1_mx_scale_qt128:
      rst.append(f'[Ns--D---]     BIT.ROT.LSL scale_ab_curr, ConstI23, scale_ab_curr')
    rst.append(f'[Nww-Dw--]     CTRL.NOP')

    scale_m_regs = reg_m_block if n_split and ((a_quant_mode == 4 and b_quant_mode == 3) or (a_quant_mode < 3 and b_quant_mode == 4)) else m_regs
    for m_idx in range(scale_m_regs):
      for n_idx in range(n_regs//4):
        i = m_idx * n_regs//4 + n_idx
        ndf = 'w' if i == 0 else '-'
        ndf = 's' if i == scale_m_regs * n_regs // 4 - 1 else ndf
        sdf = 's' if i == scale_m_regs * n_regs // 4 - 1 else '-'
        # a: per-block, b: per-block
        if a_quant_mode == 3 and b_quant_mode == 3:
          rst.append(f'[N---D{sdf}--]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], {scale_reg}')
        elif a_quant_mode < 3 and b_quant_mode == 5:
          rst.append(f'[N---D{sdf}--]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], {scale_reg}')
        # a: epilogue-scaled/per-channel, b: per-group
        elif a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
          rst.append(f'[N---D{sdf}--]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], {scale_reg}[{n_idx*4}:{n_idx*4+3}]')
        # a: per-group, b: per-block
        elif a_quant_mode == 4 and b_quant_mode == 3:
          rst.append(f'[N---D{sdf}--]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], {scale_reg}[{m_idx}]')
        # a: per-block, b: per-group
        elif a_quant_mode == 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
          rst.append(f'[N---D{sdf}--]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], {scale_reg}[{n_idx*4}:{n_idx*4+3}]')
    if not first_tce:
      rst.append(f'{scale_calc_end_label}:')

    if a_quant_mode == 3 and b_quant_mode == 3:
      rst.append(f'[N-w-D---]     FOP.MOV scale_ab_curr, scale_ab_next')
    elif a_quant_mode < 3 and b_quant_mode == 5:
      rst.append(f'[N-w-D---]     FOP.MOV scale_ab_curr, scale_ab_next')
    elif a_quant_mode < 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
      for chunk_start in range(0, nr_scale_b, 4):
        chunk_ndf = 'w' if chunk_start == 0 else '-'
        chunk_ndf = 's' if chunk_start == nr_scale_b - 4 else chunk_ndf
        rst.append(f'[N-{chunk_ndf}-D---]     FOP.MOV.BST4 scale_ab_curr[{chunk_start}:{chunk_start+3}], scale_ab_next[{chunk_start}:{chunk_start+3}]')
    elif a_quant_mode == 4 and b_quant_mode == 3:
      rst.append(f'[N-w-D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
      if reg_m_block == 8:
        rst.append(f'[N-s-D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
      elif reg_m_block == 16:
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[8:11], scale_ab_next[8:11]')
        rst.append(f'[N-s-D---]     FOP.MOV.BST4 scale_ab_curr[12:15], scale_ab_next[12:15]')
    elif a_quant_mode == 3 and b_quant_mode == 4 and mu_arch != MuArch.PH1S:
      rst.append(f'[N-w-D---]     FOP.MOV.BST4 scale_ab_curr[0:3], scale_ab_next[0:3]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[4:7], scale_ab_next[4:7]')
      rst.append(f'[N---D---]     FOP.MOV.BST4 scale_ab_curr[8:11], scale_ab_next[8:11]')
      rst.append(f'[N-s-D---]     FOP.MOV.BST4 scale_ab_curr[12:15], scale_ab_next[12:15]')

  else:
    nr_b_val_reg = 4 if b_quant_mode == 3 and nr_n_block_unalign_quant else reg_n_block * 2
    # a: per-group, b: per-group
    # or
    # ph1_mx_scale
    one_scale_calc_label_prefix = f'FIRST_ONE_SCALE_CALC' if first_tce else f'{prefix}_ONE_SCALE_CALC'
    if not last_loop:
      rst.append(f'[Nww-D-w-]     CTRL.NOP')
    if first_tce:
      rst.append(f'[Nsw-D---]     INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
      rst.append(f'[Nw--D---]     CTRL.BR.ALLP0F _, {one_scale_calc_label_prefix}_BEGIN')
    if not last_loop:
      if enable_load_interval:
        rst.append(f'[Ns--D---]     BIT.LUT.AND.TZ p0, ConstI{scale_load_interval-1}, scale_load_flag')
        rst.append(f'[Nws-D---]     INT.ADD scale_load_flag.s32, ConstI1.s32, scale_load_flag.s32')
        rst.append(f'[N-w-D---]     CTRL.BR.ALLP0F _, {one_scale_calc_label_prefix}_END')

      if ph1_mx_scale:
        if True:
          rst.append(f'[Ns--D---]     BIT.LUT.AND.TZ p0, ConstI{scale_load_interval-1}, scale_load_flag')
          rst.append(f'[Nws-D---]     INT.ADD scale_load_flag.s32, ConstI1.s32, scale_load_flag.s32')
          rst.append(f'[N-w-D---]     CTRL.BR.ALLP0F _, {one_scale_calc_label_prefix}_END')
        if a_quant_mode == 3 and b_quant_mode == 3: # a: per-block, b: per-block
          for i in range(0, nr_scale_a):
            rst.append(f'[N---D---]     INT.ADD scale_a_div[{i}].u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_val_curr[{i}].u8, scale_b_val[{i}].neg.u8')
          for i in range(0, nr_scale_a):
            ndf = 'w' if i == 0 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_a):
            ndf = 'w' if i == 0 else '-'
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_div[{i}], ConstI23, scale_a_div[{i}]')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_div[{i}], ConstI23, scale_b_div[{i}]')

          bst_len = 128 // quant_tile
          for i in range(0, nr_scale_a):
            for j in range(0, nr_scale_b // bst_len):
              idx = i * nr_scale_b // bst_len + j
              ndf = 'w' if idx == 0 else '-'
              ndf = 's' if idx == nr_scale_prod // bst_len - 1 else ndf
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST{bst_len} scale_ab_temp[{idx*bst_len}:{idx*bst_len+bst_len-1}], scale_a_div[{i}], scale_b_div[{j*bst_len}:{j*bst_len+bst_len-1}]')
          rst.append(f'[N---Dw--]     CTRL.NOP')

          for m_idx in range(m_regs):
            for n_idx in range(n_regs//4):
              i = m_idx * n_regs//4 + n_idx
              ndf = 'w' if i == 0 else '-'
              ndf = 's' if i == m_regs * n_regs // 4 - 1 else ndf
              scale_reg_idx = (m_idx // (m_regs // nr_scale_a)) * nr_scale_b + n_idx // (n_regs // 4 // nr_scale_b)
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{scale_reg_idx}]')

        elif a_quant_mode == 4 and b_quant_mode == 3: # a: per-group, b: per-block
          for i in range(0, nr_scale_a // 2):
            rst.append(f'[N---D---]     INT.ADD scale_a_div[{i}].u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_val_curr[{i}].u8, scale_b_val[{i}].neg.u8')
          for i in range(0, nr_scale_a // 2):
            ndf = 'w' if i == 0 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_a // 2):
            ndf = 'w' if i == 0 else '-'
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_div[{i}], ConstI23, scale_a_div[{i}]')
          for i in range(0, nr_scale_b):
            ndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_div[{i}], ConstI23, scale_b_div[{i}]')
          if ph1_mx_scale_qt128:
            for i in range(0, nr_scale_a // 8):
              for j in range(0, nr_scale_b):
                ndf = 'w' if i == 0 and j == 0 else '-'
                ndf = 's' if i == nr_scale_a // 8 - 1 and j == nr_scale_b - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{i*4}:{i*4+3}], scale_a_div[{i*4}:{i*4+3}], scale_b_div[{j}]')
          elif ph1_mx_scale_qt64:
            for i in range(0, nr_scale_b):
              for j in range(0, nr_scale_a // 8):
                idx = i * nr_scale_a // 8 + j
                ndf = 'w' if i == 0 and j == 0 else '-'
                ndf = 's' if i == nr_scale_b - 1 and j == nr_scale_a // 8 - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_div[{j*4}:{j*4+3}], scale_b_div[{i}]')
          else:
            for i in range(0, nr_scale_a // 2):
              for j in range(0, nr_scale_b // 4):
                idx = i * nr_scale_b // 4 + j
                ndf = 'w' if idx == 0 else '-'
                ndf = 's' if i == nr_scale_a // 2 - 1 and j == nr_scale_b // 4 - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_div[{i}], scale_b_div[{j*4}:{j*4+3}]')
          rst.append(f'[N---Dw--]     CTRL.NOP')

          scale_ab_calc_instr_list = []
          for i in range(nr_scale_a // 2, nr_scale_a):
            scale_a_div_reg = f'scale_a_div[{i-(nr_scale_a//2)}]' if ph1_mx_scale_qt32 else f'scale_a_div[{i}]'
            ndf = 's' if i == nr_scale_a - 1 else '-'
            ndf = 'w' if ph1_mx_scale_qt32 and i == nr_scale_a // 2 else ndf
            scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     INT.ADD {scale_a_div_reg}.u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(nr_scale_a // 2, nr_scale_a):
            scale_a_div_reg = f'scale_a_div[{i-(nr_scale_a//2)}]' if ph1_mx_scale_qt32 else f'scale_a_div[{i}]'
            ndf = 'w' if i == nr_scale_a // 2 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     INT.ADD {scale_a_div_reg}.u8, {scale_a_div_reg}.u8, ConstI127.u8')
          for i in range(nr_scale_a // 2, nr_scale_a):
            scale_a_div_reg = f'scale_a_div[{i-(nr_scale_a//2)}]' if ph1_mx_scale_qt32 else f'scale_a_div[{i}]'
            ndf = 'w' if i == nr_scale_a // 2 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL {scale_a_div_reg}, ConstI23, {scale_a_div_reg}')

          if ph1_mx_scale_qt128:
            for i in range(nr_scale_a // 8, nr_scale_a // 4):
              for j in range(0, nr_scale_b):
                ndf = 'w' if i == nr_scale_a // 8 and j == 0 else '-'
                ndf = 's' if i == nr_scale_a // 4 - 1 and j == nr_scale_b - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{i*4}:{i*4+3}], scale_a_div[{i*4}:{i*4+3}], scale_b_div[{j}]')
          elif ph1_mx_scale_qt64:
            for i in range(0, nr_scale_b):
              for j in range(nr_scale_a // 8, nr_scale_a // 4):
                idx = i * nr_scale_a // 8 + j + 1
                ndf = 'w' if i == 0 and j == nr_scale_a // 8 else '-'
                ndf = 's' if i == nr_scale_b - 1 and j == nr_scale_a // 4 - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_div[{j*4}:{j*4+3}], scale_b_div[{i}]')
          else:
            for i in range(nr_scale_a // 2, nr_scale_a):
              for j in range(0, nr_scale_b // 4):
                scale_a_div_reg = f'scale_a_div[{i-(nr_scale_a//2)}]' if ph1_mx_scale_qt32 else f'scale_a_div[{i}]'
                idx = i * nr_scale_b // 4 + j
                ndf = 'w' if i == nr_scale_a // 2 and j == 0 else '-'
                ndf = 's' if idx == nr_scale_prod // 4 - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], {scale_a_div_reg}, scale_b_div[{j*4}:{j*4+3}]')

          instr_count = 0
          for m_idx in range(0, m_regs // 2):
            for n_idx in range(n_regs // 4):
              i = m_idx * n_regs // 4 + n_idx
              if (i * 4) % 8 == 0 and i != 0 and instr_count < len(scale_ab_calc_instr_list):
                rst.append(scale_ab_calc_instr_list[instr_count])
                instr_count += 1
                if instr_count < len(scale_ab_calc_instr_list):
                  rst.append(scale_ab_calc_instr_list[instr_count])
                  instr_count += 1
              wndf = 'w' if i == 0 else '-'
              if ph1_mx_scale_qt128:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{m_idx}]')
              elif ph1_mx_scale_qt64:
                idx = m_idx // 4 * 8 + m_idx % 4 + n_idx // 2 * 4
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{idx}]')
              else:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{i}]')

          if instr_count < len(scale_ab_calc_instr_list):
            rst.extend(scale_ab_calc_instr_list[instr_count:])

          instr_count = 0
          for m_idx in range(m_regs // 2, m_regs):
            for n_idx in range(n_regs // 4):
              i = m_idx * n_regs // 4 + n_idx
              wndf = 'w' if m_idx == m_regs // 2 and n_idx == 0 else '-'
              if ph1_mx_scale_qt128:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{m_idx}]')
              elif ph1_mx_scale_qt64:
                idx = m_idx // 4 * 8 + m_idx % 4 + n_idx // 2 * 4
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{idx}]')
              else:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{i}]')

        elif a_quant_mode == 3 and b_quant_mode == 4:
          for i in range(0, nr_scale_a):
            ndf = 's' if i == nr_scale_a - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(0, nr_scale_a):
            ndf = 'w' if i == 0 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_a):
            ndf = 'w' if i == 0 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_div[{i}], ConstI23, scale_a_div[{i}]')

          rst.append(f'[N---Dw--]     CTRL.NOP')
          scale_b_div_list = []
          for b_idx in range(0, nr_scale_b // 4):
            for i in range(b_idx*4, b_idx*4 + 4):
              ndf = 's' if i == b_idx * 4 + 3 else '-'
              scale_b_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_val_curr[{i}].u8, scale_b_val[{i}].neg.u8')
            for i in range(b_idx*4, b_idx*4 + 4):
              ndf = 'w' if i == b_idx * 4 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_div[{i}].u8, ConstI127.u8')
            for i in range(b_idx*4, b_idx*4 + 4):
              ndf = 'w' if i == b_idx * 4 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_div_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_div[{i}], ConstI23, scale_b_div[{i}]')

          instr_count = 0
          for m_idx in range(m_regs):
            for n_idx in range(n_regs // 4):
              i = m_idx * n_regs // 4 + n_idx
              ndf = 'w' if i == 0 else '-'
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_div[{m_idx//(m_regs//nr_scale_a)}]')
              if n_idx % 2 == 1 and instr_count < len(scale_b_div_list):
                rst.extend(scale_b_div_list[instr_count:instr_count+2])
                instr_count += 2

          for i in range(0, 32, 4):
            ndf = 'w' if i == 0 else '-'
            m_idx = i // 4
            idx = m_idx * n_regs // 4
            if n_regs//4 > 0 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[0:3]')
            if m_idx % 2 == 0 and instr_count < len(scale_b_div_list):
              rst.extend(scale_b_div_list[instr_count:instr_count+2])
              instr_count += 2

          for i in range(1, 32, 4):
            ndf = 'w' if i == 1 else '-'
            m_idx = (i - 1) // 4
            idx = m_idx * n_regs // 4 + 1
            if m_idx % 2 == 0 and instr_count < len(scale_b_div_list):
              rst.extend(scale_b_div_list[instr_count:instr_count+2])
              instr_count += 2
            if n_regs//4 > 1 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[4:7]')

          for i in range(2, 32, 4):
            ndf = 'w' if i == 2 else '-'
            m_idx = (i - 2) // 4
            idx = m_idx * n_regs // 4 + 2
            if m_idx % 2 == 0 and instr_count < len(scale_b_div_list):
              rst.extend(scale_b_div_list[instr_count:instr_count+2])
              instr_count += 2
            if n_regs//4 > 2 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[8:11]')

          for i in range(3, 32, 4):
            ndf = 'w' if i == 3 else '-'
            m_idx = (i - 3) // 4
            idx = m_idx * n_regs // 4 + 3
            if n_regs//4 > 3 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[12:15]')

        else:
          for i in range(0, nr_scale_a // 2):
            ndf = 's' if i == nr_scale_a // 2 - 1 else '-'
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(0, nr_scale_a // 2):
            ndf = 'w' if i == 0 else '-'
            ndf = 's' if i == nr_scale_a // 2 - 1 else ndf
            rst.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_div[{i}].u8, ConstI127.u8')
          for i in range(0, nr_scale_a // 2):
            ndf = 'w' if i == 0 else '-'
            ndf = 's' if i == nr_scale_a // 2 - 1 else ndf
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_div[{i}], ConstI23, scale_a_div[{i}]')
          rst.append(f'[N---Dw--]     CTRL.NOP')

          scale_a_div_list = []
          for i in range(nr_scale_a // 2, nr_scale_a):
            ndf = 's' if i == nr_scale_a - 1 else '-'
            scale_a_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_val_curr[{i}].u8, scale_a_val[{i}].neg.u8')
          for i in range(nr_scale_a // 2, nr_scale_a):
            ndf = 'w' if i == nr_scale_a // 2 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            scale_a_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_a_div[{i}].u8, scale_a_div[{i}].u8, ConstI127.u8')
          for i in range(nr_scale_a // 2, nr_scale_a):
            ndf = 'w' if i == nr_scale_a // 2 else '-'
            ndf = 's' if i == nr_scale_a - 1 else ndf
            scale_a_div_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_div[{i}], ConstI23, scale_a_div[{i}]')

          scale_b_div_list = []
          for b_idx in [2, 3, 0, 1]:
            for i in range(b_idx * 4, b_idx * 4 + 4):
              ndf = 's' if i == b_idx * 4 + 3 else '-'
              scale_b_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_val_curr[{i}].u8, scale_b_val[{i}].neg.u8')
            for i in range(b_idx * 4, b_idx * 4 + 4):
              ndf = 'w' if i == b_idx * 4 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_div_list.append(f'[N{ndf}--D---]     INT.ADD scale_b_div[{i}].u8, scale_b_div[{i}].u8, ConstI127.u8')
            for i in range(b_idx * 4, b_idx * 4 + 4):
              ndf = 'w' if i == b_idx * 4 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_div_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_div[{i}], ConstI23, scale_b_div[{i}]')

          instr_a_count = 0
          for i in range(0, 16):
            ndf = 'w' if i == 0 else '-'
            scale_a_div_idx = (i * 4) // n_regs
            if i < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_div[{scale_a_div_idx}]')
            if i % 2 == 1 and instr_a_count < len(scale_a_div_list):
              rst.extend(scale_a_div_list[instr_a_count:instr_a_count+2])
              instr_a_count += 2

          instr_b_count = 0
          insert_count = 0
          for i in range(16, 32):
            ndf = 'w' if i == 16 else '-'
            ndf = 's' if i == 31 else ndf
            scale_a_div_idx = (i * 4) // n_regs
            if i % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.extend(scale_b_div_list[instr_b_count:instr_b_count+3])
              instr_b_count += 3
              insert_count += 1
            if i < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_div[{scale_a_div_idx}]')

          insert_count = 0
          for i in range(2, 32, 4):
            ndf = 'w' if i == 2 else '-'
            m_idx = (i - 2) // 4
            idx = m_idx * n_regs // 4 + 2
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.extend(scale_b_div_list[instr_b_count:instr_b_count+3])
              instr_b_count += 3
              insert_count += 1
            if n_regs//4 > 2 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[8:11]')

          insert_count = 0
          for i in range(3, 32, 4):
            ndf = 'w' if i == 3 else '-'
            m_idx = (i - 3) // 4
            idx = m_idx * n_regs // 4 + 3
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.extend(scale_b_div_list[instr_b_count:instr_b_count+3])
              instr_b_count += 3
              insert_count += 1
            if n_regs//4 > 3 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[12:15]')

          insert_count = 0
          for i in range(0, 32, 4):
            ndf = 'w' if i == 0 else '-'
            m_idx = (i - 0) // 4
            idx = m_idx * n_regs // 4 + 0
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.extend(scale_b_div_list[instr_b_count:instr_b_count+3])
              instr_b_count += 3
              insert_count += 1
            if n_regs//4 > 0 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[0:3]')

          for i in range(1, 32, 4):
            ndf = 'w' if i == 1 else '-'
            ndf = 's' if i == 29 else ndf
            m_idx = (i - 1) // 4
            idx = m_idx * n_regs // 4 + 1
            if n_regs//4 > 1 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_div[4:7]')

      else:
        if nr_b_val_reg == 4:
          scale_ab_group_group_abval(rst, nr_b_val_reg, eps, n_regs, prefix=prefix)
        else:
          if mu_arch == MuArch.PH1S:
            scale_ab_group_group_ph1s(rst, nr_b_val_reg, eps, m_regs, n_regs)
          else:
            scale_ab_group_group(rst, nr_b_val_reg, eps, n_regs)

    if first_tce or last_loop:
      if first_tce:
        rst.append(f'[Nww-D---]     CTRL.BR.ALWAYS {one_scale_calc_label_prefix}_END')
      rst.append(f'{one_scale_calc_label_prefix}_BEGIN:')
      if ph1_mx_scale:
        if [a_quant_mode, b_quant_mode] == [3, 3]:
          for i in range(nr_scale_a):
            rst.append(f'[N---D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')
          for i in range(nr_scale_b):
            sndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{sndf}--D---]     BIT.ROT.LSL scale_b_val_curr[{i}], ConstI23, scale_b_val_curr[{i}]')
          bst_len = 128 // quant_tile
          for i in range(nr_scale_a):
            for j in range(nr_scale_b // bst_len):
              idx = i * nr_scale_b // bst_len + j
              ndf = 'w' if idx == 0 else '-'
              ndf = 's' if idx == nr_scale_prod - 1 else ndf
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST{bst_len} scale_ab_temp[{idx*bst_len}:{idx*bst_len+bst_len-1}], scale_a_val_curr[{i}], scale_b_val_curr[{j*bst_len}:{j*bst_len+bst_len-1}]')

          rst.append(f'[Nww-Dw--]     CTRL.NOP')
          for m_idx in range(m_regs):
            for n_idx in range(n_regs//4):
              i = m_idx * n_regs//4 + n_idx
              ndf = 'w' if i == 0 else '-'
              ndf = 's' if i == m_regs * n_regs // 4 - 1 else ndf
              sdf = 's' if i == m_regs * n_regs // 4 - 1 else '-'
              scale_reg_idx = (m_idx // (m_regs // nr_scale_a)) * nr_scale_b + n_idx // (n_regs // 4 // nr_scale_b)
              rst.append(f'[N{sdf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{scale_reg_idx}]')

        elif [a_quant_mode, b_quant_mode] == [4, 3]:
          for i in range(nr_scale_a // 2):
            rst.append(f'[N---D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')
          for i in range(nr_scale_b):
            sndf = 's' if i == nr_scale_b - 1 else '-'
            rst.append(f'[N{sndf}--D---]     BIT.ROT.LSL scale_b_val_curr[{i}], ConstI23, scale_b_val_curr[{i}]')
          if ph1_mx_scale_qt128:
            for i in range(nr_scale_a // 8):
              for j in range(nr_scale_b):
                ndf = 'w' if i == 0 and j == 0 else '-'
                ndf = 's' if i == nr_scale_a // 8 - 1 and j == nr_scale_b - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{i*4}:{i*4+3}], scale_a_val_curr[{i*4}:{i*4+3}], scale_b_val_curr[{j}]')
          elif ph1_mx_scale_qt64:
            for i in range(0, nr_scale_b):
              for j in range(0, nr_scale_a // 8):
                idx = i * nr_scale_a // 8 + j
                ndf = 'w' if i == 0 and j == 0 else '-'
                ndf = 's' if i == nr_scale_b - 1 and j == nr_scale_a // 8 - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_val_curr[{j*4}:{j*4+3}], scale_b_val_curr[{i}]')
          else:
            for i in range(nr_scale_a // 2):
              for j in range(nr_scale_b // 4):
                idx = i * nr_scale_b // 4 + j
                ndf = 'w' if idx == 0 else '-'
                ndf = 's' if idx == nr_scale_prod // 2 - 1 else ndf
                rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_val_curr[{i}], scale_b_val_curr[{j*4}:{j*4+3}]')

          rst.append(f'[Nww-Dw--]     CTRL.NOP')
          scale_ab_calc_instr_list = []
          for i in range(nr_scale_a // 2, nr_scale_a):
            ndf = 's' if i == nr_scale_a - 1 else '-'
            scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')
          if ph1_mx_scale_qt128:
            for i in range(nr_scale_a // 8, nr_scale_a // 4):
              for j in range(nr_scale_b):
                ndf = 'w' if i == nr_scale_a // 8 and j == 0 else '-'
                ndf = 's' if i == nr_scale_a // 4 - 1 and j == nr_scale_b - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{i*4}:{i*4+3}], scale_a_val_curr[{i*4}:{i*4+3}], scale_b_val_curr[{j}]')
          elif ph1_mx_scale_qt64:
            for i in range(0, nr_scale_b):
              for j in range(nr_scale_a // 8, nr_scale_a // 4):
                idx = i * nr_scale_a // 8 + j + 1
                ndf = 'w' if i == 0 and j == nr_scale_a // 8 else '-'
                ndf = 's' if i == nr_scale_b - 1 and j == nr_scale_a // 4 - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_val_curr[{j*4}:{j*4+3}], scale_b_val_curr[{i}]')
          else:
            for i in range(nr_scale_a // 2, nr_scale_a):
              for j in range(nr_scale_b // 4):
                idx = i * nr_scale_b // 4 + j
                ndf = 'w' if i == nr_scale_a // 2 and j == 0 else '-'
                ndf = 's' if idx == nr_scale_prod // 2 - 1 else ndf
                scale_ab_calc_instr_list.append(f'[N{ndf}--D---]     FOP.MUL.BST4 scale_ab_temp[{idx*4}:{idx*4+3}], scale_a_val_curr[{i}], scale_b_val_curr[{j*4}:{j*4+3}]')

          instr_count = 0
          for m_idx in range(0, m_regs // 2):
            for n_idx in range(n_regs // 4):
              i = m_idx * n_regs // 4 + n_idx
              if (i * 4) % 8 == 0 and i != 0 and instr_count < len(scale_ab_calc_instr_list):
                rst.append(scale_ab_calc_instr_list[instr_count])
                instr_count += 1
                if instr_count < len(scale_ab_calc_instr_list):
                  rst.append(scale_ab_calc_instr_list[instr_count])
                  instr_count += 1
              wndf = 'w' if i == 0 else '-'
              if ph1_mx_scale_qt128:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{m_idx}]')
              elif ph1_mx_scale_qt64:
                idx = m_idx // 4 * 8 + m_idx % 4 + n_idx // 2 * 4
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{idx}]')
              else:
                rst.append(f'[N{wndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{i}]')
          if instr_count < len(scale_ab_calc_instr_list):
            rst.extend(scale_ab_calc_instr_list[instr_count:])
          for m_idx in range(m_regs // 2, m_regs):
              for n_idx in range(n_regs // 4):
                i = m_idx * n_regs // 4 + n_idx
                wndf = 'w' if m_idx == m_regs // 2 and n_idx == 0 else '-'
                sndf = 's' if i == m_regs * n_regs // 4 - 1 and last_loop else '-'
                if ph1_mx_scale_qt128:
                  rst.append(f'[N{wndf}{sndf}-D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{m_idx}]')
                elif ph1_mx_scale_qt64:
                  idx = m_idx // 4 * 8 + m_idx % 4 + n_idx // 2 * 4
                  rst.append(f'[N{wndf}{sndf}-D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{idx}]')
                else:
                  rst.append(f'[N{wndf}{sndf}-D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_ab_temp[{i}]')

        elif [a_quant_mode, b_quant_mode] == [3, 4]:
          for i in range(0, nr_scale_a):
            ndf = 's' if i == nr_scale_a - 1 else '-'
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')

          rst.append(f'[N---Dw--]     CTRL.NOP')
          scale_b_curr_list = []
          for b_idx in range(0, nr_scale_b // 4):
            for i in range(b_idx * 4, b_idx * 4 + 4):
              ndf = 'w' if i == 0 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_curr_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_val_curr[{i}], ConstI23, scale_b_val_curr[{i}]')

          instr_count = 0
          for m_idx in range(m_regs):
            for n_idx in range(n_regs // 4):
              i = m_idx * n_regs // 4 + n_idx
              ndf = 'w' if i == 0 else '-'
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_val_curr[{m_idx//(m_regs//nr_scale_a)}]')
              if n_idx % 2 == 1 and instr_count < len(scale_b_curr_list):
                rst.extend(scale_b_curr_list[instr_count:instr_count+2])
                instr_count += 2

          for i in range(0, 32, 4):
            ndf = 'w' if i == 0 else '-'
            m_idx = i // 4
            idx = m_idx * n_regs // 4
            if n_regs//4 > 0 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[0:3]')
            if m_idx % 2 == 0 and instr_count < len(scale_b_curr_list):
              rst.extend(scale_b_curr_list[instr_count:instr_count+2])
              instr_count += 2

          for i in range(1, 32, 4):
            ndf = 'w' if i == 1 else '-'
            m_idx = (i - 1) // 4
            idx = m_idx * n_regs // 4 + 1
            if m_idx % 2 == 0 and instr_count < len(scale_b_curr_list):
              rst.extend(scale_b_curr_list[instr_count:instr_count+2])
              instr_count += 2
            if n_regs//4 > 1 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[4:7]')

          for i in range(2, 32, 4):
            ndf = 'w' if i == 2 else '-'
            m_idx = (i - 2) // 4
            idx = m_idx * n_regs // 4 + 2
            if m_idx % 2 == 0 and instr_count < len(scale_b_curr_list):
              rst.extend(scale_b_curr_list[instr_count:instr_count+2])
              instr_count += 2
            if n_regs//4 > 2 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[8:11]')

          for i in range(3, 32, 4):
            ndf = 'w' if i == 3 else '-'
            m_idx = (i - 3) // 4
            idx = m_idx * n_regs // 4 + 3
            sndf = 's' if i == 31 and last_loop else ndf
            if n_regs//4 > 3 and idx < nr_c_regs//4:
              rst.append(f'[N{sndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[12:15]')

        else:
          for i in range(0, nr_scale_a // 2):
            ndf = 'w' if i == 0 else '-'
            ndf = 's' if i == nr_scale_a // 2 - 1 else ndf
            rst.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')
          rst.append(f'[N---Dw--]     CTRL.NOP')

          scale_a_div_list = []
          for i in range(nr_scale_a // 2, nr_scale_a):
            ndf = 's' if i == nr_scale_a - 1 else ndf
            scale_a_div_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_a_val_curr[{i}], ConstI23, scale_a_val_curr[{i}]')

          scale_b_div_list = []
          for b_idx in [2, 3, 0, 1]:
            for i in range(b_idx * 4, b_idx * 4 + 4):
              ndf = 'w' if i == b_idx * 4 else '-'
              ndf = 's' if i == b_idx * 4 + 3 else ndf
              scale_b_div_list.append(f'[N{ndf}--D---]     BIT.ROT.LSL scale_b_val_curr[{i}], ConstI23, scale_b_val_curr[{i}]')

          instr_a_count = 0
          for i in range(0, 16):
            ndf = 'w' if i == 0 else '-'
            scale_a_div_idx = (i * 4) // n_regs
            if i < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_val_curr[{scale_a_div_idx}]')
            if i % 2 == 1 and instr_a_count < len(scale_a_div_list):
              rst.append(scale_a_div_list[instr_a_count])
              instr_a_count += 1

          instr_b_count = 0
          insert_count = 0
          for i in range(16, 32):
            ndf = 'w' if i == 16 else '-'
            scale_a_div_idx = (i * 4) // n_regs
            if i % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.append(scale_b_div_list[instr_b_count])
              instr_b_count += 1
              insert_count += 1
            if i < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_val_curr[{scale_a_div_idx}]')

          insert_count = 0
          for i in range(2, 32, 4):
            ndf = 'w' if i == 2 else '-'
            m_idx = (i - 2) // 4
            idx = m_idx * n_regs // 4 + 2
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.append(scale_b_div_list[instr_b_count])
              instr_b_count += 1
              insert_count += 1
            if n_regs//4 > 2 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[8:11]')

          insert_count = 0
          for i in range(3, 32, 4):
            ndf = 'w' if i == 3 else '-'
            m_idx = (i - 3) // 4
            idx = m_idx * n_regs // 4 + 3
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.append(scale_b_div_list[instr_b_count])
              instr_b_count += 1
              insert_count += 1
            if n_regs//4 > 3 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[12:15]')

          insert_count = 0
          for i in range(0, 32, 4):
            ndf = 'w' if i == 0 else '-'
            m_idx = (i - 0) // 4
            idx = m_idx * n_regs // 4 + 0
            if m_idx % 2 == 0 and instr_b_count < len(scale_b_div_list) and insert_count < 4:
              rst.append(scale_b_div_list[instr_b_count])
              instr_b_count += 1
              insert_count += 1
            if n_regs//4 > 0 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[0:3]')

          for i in range(1, 32, 4):
            ndf = 'w' if i == 1 else '-'
            ndf = 's' if i == 29 else ndf
            m_idx = (i - 1) // 4
            idx = m_idx * n_regs // 4 + 1
            if n_regs//4 > 1 and idx < nr_c_regs//4:
              rst.append(f'[N{ndf}--D---]     FOP.MUL.BST4 rst[{4*idx}:{4*idx+3}], rst[{4*idx}:{4*idx+3}], scale_b_val_curr[4:7]')
      else:
        rst.append(f'[Nww-Dw--]     CTRL.NOP')

        if nr_b_val_reg == 4:
          for mid in range(reg_m_block):
            for nid in range(0, nr_b_val_reg, 4):
              idx = mid * nr_b_val_reg + nid
              ndf = 's' if mid == reg_m_block - 1 and nid == 0 else '-'
              rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 scale_ab_val[{idx}:{idx+3}], scale_a_val_curr[{mid}], scale_b_val_curr[{nid}:{nid+3}]')
          for mid in range(reg_m_block):
            for nid in range(0, reg_n_block, 2):
              idx = mid * n_regs + nid * 2
              ab_idx = mid * nr_b_val_reg + nid // (2 if mu_arch == MuArch.PH1 else 4)
              ndf = 's' if mid == reg_m_block - 1 and nid == reg_n_block - 2 else '-'
              rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{idx}:{idx+3}], rst[{idx}:{idx+3}], scale_ab_val[{ab_idx}]')
        else:
          for m_idx in range(m_regs):
            for n_idx in range(n_regs//4):
              i = m_idx * n_regs//4 + n_idx
              ndf = 's' if i == m_regs * n_regs//4 - 1 else '-'
              rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_a_val_curr[{0 if a_quant_mode == 3 else m_idx}]')

          for m_idx in range(m_regs):
            for n_idx in range(n_regs//4):
              i = m_idx * n_regs//4 + n_idx
              ndf = 'w' if i == 0 else '-'
              ndf = 's' if i == m_regs * n_regs // 4 - 1 and last_loop else ndf
              rst.append(f'[N-{ndf}-D---]     FOP.MUL.BST4 rst[{i*4}:{i*4+3}], rst[{i*4}:{i*4+3}], scale_b_val_curr[{n_idx*4}:{n_idx*4+3}]')


    if not last_loop:
      rst.append(f'{one_scale_calc_label_prefix}_END:')
      if ph1_mx_scale:
        if quant_tile == 128 and [a_quant_mode, b_quant_mode] == [3, 3]:
          rst.append(f'[N---D---]     FOP.MOV scale_ab_curr, scale_ab_next')
        else:
          if a_quant_mode == 3:
            if ph1_mx_scale_qt32_64:
              rst.append(f'[N---D---]     FOP.MOV.BST{nr_scale_a} scale_a_val_curr[0:{nr_scale_a-1}], scale_a_val[0:{nr_scale_a-1}]')
            else:
              rst.append(f'[N---D---]     FOP.MOV scale_a_val_curr, scale_a_val')
          else:
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
          if b_quant_mode == 3:
            if ph1_mx_scale_qt32_64:
              rst.append(f'[N-s-D---]     FOP.MOV.BST{nr_scale_b} scale_b_val_curr[0:{nr_scale_b-1}], scale_b_val[0:{nr_scale_b-1}]')
            else:
              rst.append(f'[N-s-D---]     FOP.MOV.BST{nr_scale_b} scale_b_val_curr, scale_b_val')
          else:
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[4:7], scale_b_val[4:7]')
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[8:11], scale_b_val[8:11]')
            rst.append(f'[N-s-D---]     FOP.MOV.BST4 scale_b_val_curr[12:15], scale_b_val[12:15]')
      else:
        rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[0:3], scale_a_val[0:3]')
        if reg_m_block == 8:
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_a_val_curr[4:7], scale_a_val[4:7]')
        ndf = 's' if nr_b_val_reg == 4 else '-'
        rst.append(f'[N-{ndf}-D---]     FOP.MOV.BST4 scale_b_val_curr[0:3], scale_b_val[0:3]')
        if nr_b_val_reg > 4:
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[4:7], scale_b_val[4:7]')
          rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[8:11], scale_b_val[8:11]')
          nwaitfence = 's' if mu_arch == MuArch.PH1 else '-'
          rst.append(f'[N-{nwaitfence}-D---]     FOP.MOV.BST4 scale_b_val_curr[12:15], scale_b_val[12:15]')
          if mu_arch == MuArch.PH1S:
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[16:19], scale_b_val[16:19]')
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[20:23], scale_b_val[20:23]')
            rst.append(f'[N---D---]     FOP.MOV.BST4 scale_b_val_curr[24:27], scale_b_val[24:27]')
            rst.append(f'[N-s-D---]     FOP.MOV.BST4 scale_b_val_curr[28:31], scale_b_val[28:31]')


# res = ((S0 / S1 * A0B0 + A1B1) * S1 / S2 + A2B2) * S2
def tme_load(rst, prefix='', inline_tme_blk_update=False):
  tme_end_label=f'{prefix}_TME_LOAD_END'
  fast_persistence_update_blkid_inline_label = f'{prefix}_PERISTENCE_NEXT_UPDATE_BLK_ID_INLINE'
  if tme_split:
    tme_b_label=f'{prefix}_TME_LOAD_B'
    tme_inc_label=f'{prefix}_TME_LOAD_INC'

    rst.append(f'[Nsw-D---]		INT.BYP.TNE p0, iconst_nr_buffer_bar_base_flag.u8.e2, ConstI{0}.s32')
    rst.append(f'[N-s-D---]		INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, squad_idx_wait_flag.u8.e2, tme_buffer_id.s32')
    rst.append(f'[Ns--D---]		INT.BYP.TL.AP p0, tile_k_idx.s32, {nr_k_tme_reg_name}.s32')

    if group_gemm_mode in (1, 4, 5, ):
      rst.append(f'[Ns--D---]		INT.BYP.TL.AP p0, group_id_tme.s32, nr_group.s32')
    if fast_persist_blk_update:
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {fast_persistence_update_blkid_inline_label}')
    else:
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {tme_end_label}')

    rst.append(f'[Ns--D---]		INT.BYP.TG p0, iconst_nr_buffer_bar_base_flag.u8.e2, ConstI{nr_tme_a}.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {tme_b_label}')
    if nr_m_block_unalign and nr_m_squad > 1:
      rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
      rst.append(f'[Nsw-D---]	P0	ASYNC.ADD_TRANS temp_s0, ConstS{tile_a_size}')
      rst.append(f'[Nsw-D---]	!P0	ASYNC.ADD_TRANS temp_s0, ConstS{tile_a1_size}')
      rst.append(f'[N---Dw--]		CTRL.NOP')
      rst.append(f'[NwswD---]	P0	TME.LD.3D sts_x_idx, {a_desc_reg_name}[0], tile_x_idxs[0], tile_a_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
      rst.append(f'[Nw-sD---]	!P0	TME.LD.3D sts_x_idx, {a_desc_reg_name}[0], tile_x_idxs[0], tile_x1_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
    else:
      rst.append(f'[Ns--D---]		ASYNC.ADD_TRANS temp_s0, ConstS{tile_a_size}')
      rst.append(f'[N---Dw--]		CTRL.NOP')
      rst.append(f'[Nw-sD---]		TME.LD.3D sts_x_idx, {a_desc_reg_name}[0], tile_x_idxs[0], tile_a_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
    rst.append(f'[Ns--D---]		ASYNC.ARRIVE phase_id, temp_s0')

    rst.append(f'[N-s-D---]		INT.ADD.TL.TRB tme_buffer_id.s32, ConstI1.s32, tme_buffer_id.s32, ConstI0.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E0')
    if not fast_persist_blk_update:
      # TODO: check original cond: if not update_all_blk_id and not fast_persist_blk_update:
      rst.append(f'[Ns--D---]		INT.ADD tile_k_idx.s32, ConstI{nr_k_block}.s32, tile_k_idx.s32')
    rst.append(f'[N--wD---]		INT.ADD tile_x_idxs[{a_k_idx}].s32, ConstI{a_k_idx_stride}.s32, tile_x_idxs[{a_k_idx}].s32')
    rst.append(f'[N---D---]		CTRL.BR.ALWAYS _, {tme_inc_label}')

    rst.append(f'{tme_b_label}:')
    if nr_n_block_unalign and nr_n_squad > 1:
      rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_n_idx.s32, ConstI{nr_n_squad-1}.s32')
      rst.append(f'[Nsw-D---]	P0	ASYNC.ADD_TRANS temp_s0, ConstS{tile_b_size}')
      rst.append(f'[Nsw-D---]	!P0	ASYNC.ADD_TRANS temp_s0, ConstS{tile_b1_size}')
      rst.append(f'[N---Dw--]		CTRL.NOP')
      rst.append(f'[NwswD---]	P0	TME.LD.3D sts_x_idx, {b_desc_reg_name}[0], tile_x_idxs[0], tile_b_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
      rst.append(f'[Nw-sD---]	!P0	TME.LD.3D sts_x_idx, {b_desc_reg_name}[0], tile_x_idxs[0], tile_x1_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
    else:
      rst.append(f'[Ns--D---]		ASYNC.ADD_TRANS temp_s0, ConstS{tile_b_size}')
      rst.append(f'[N---Dw--]		CTRL.NOP')
      rst.append(f'[Nw-sD---]		TME.LD.3D sts_x_idx, {b_desc_reg_name}[0], tile_x_idxs[0], tile_b_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
    rst.append(f'[Ns--D---]		ASYNC.ARRIVE phase_id, temp_s0')

    rst.append(f'[N-s-D---]		INT.ADD.TL.TRB tme_buffer_id.s32, ConstI1.s32, tme_buffer_id.s32, ConstI0.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E0')
    if not fast_persist_blk_update:
      rst.append(f'[N---D---]		INT.ADD tile_k_idx.s32, ConstI{nr_k_block}.s32, tile_k_idx.s32')
    rst.append(f'[Ns-wD---]		INT.ADD tile_x_idxs[{b_k_idx}].s32, ConstI{b_k_idx_stride}.s32, tile_x_idxs[{b_k_idx}].s32')
    rst.append(f'{tme_inc_label}:')

    update_sts(rst)

    if fast_persist_blk_update:
      rst.append(f'{fast_persistence_update_blkid_inline_label}:')
      rst.append(f'[Ns--D---]		INT.ADD tile_k_idx.s32, ConstI{nr_k_block}.s32, tile_k_idx.s32')

    if persistence_mode and not update_all_blk_id:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, tile_k_idx.s32, {nr_k_tme_reg_name}.s32')
      if inline_tme_blk_update:
        rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, PERISTENCE_NEXT_INIT_END_INLINE')
        persistence_update_tme_blkid(rst, inline_mode=True)
        rst.append('[N---D---]		CTRL.NOP')
      else:
        rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F pc_temp, PERISTENCE_NEXT_INIT_START')

  else:
    assert tme_warp_used_a == tme_warp_used_b, "tme_warp_used_a eq tme_warp_used_b is required currently for non tme split"
    rst.append(f'[Nsw-D---]		INT.BYP.TL p0, warp_idx.s32, ConstI{tme_warp_used_a}.s32')
    rst.append(f'[N-s-D---]		INT.ADD temp_s0.s32, ConstI{buffer_bar_base}.s32, tme_buffer_id.s32')
    rst.append(f'[N-w-D---]		INT.MADD temp_s0.s32, ConstI{nr_buffer_bar // slice_k_factor}.s32, temp_s0.s32, squad_idx_wait_flag.u8.e0')
    rst.append(f'[Ns--D---]		INT.BYP.TL.AP p0, tile_a_idxs[{a_k_idx}].s32, {nr_k_tme_reg_name}.s32')
    if group_gemm_mode in (1, 4, 5, ):
      rst.append(f'[Ns--D---]		INT.BYP.TL.AP p0, group_id_tme.s32, nr_group.s32')
    if thread_per_block > 128 and not slice_k:
      rst.append(f'[N---D---]		ASYNC.SYNC')
    rst.append(f'[NwwwD---]		CTRL.BR.ALLP0F _, {tme_end_label}')
    rst.append(f'[Ns--D---]		ASYNC.ADD_TRANS temp_s0, ConstS{tile_size}')
    rst.append(f'[Nw--D-s-]		TME.LD.3D sts_a_idx, a_desc_addr[0], tile_a_idxs[0], tile_a_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
    rst.append(f'[N-w-D-s-]		TME.LD.3D sts_b_idx, b_desc_addr[0], tile_b_idxs[0], tile_b_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
    if nr_tme_b >= 2:
      rst.append(f'[N---D-w-]		CTRL.NOP')
      rst.append(f'[N---D---]		INT.ADD tile_b_idxs[{b_n_idx}].s32, ConstI{b_idx_stride}.s32, tile_b_idxs[{b_n_idx}].s32')
      rst.append(f'[Ns--D---]		INT.ADD sts_b_idx.s32, sts_b_idx.s32, ConstI{b_sts_stride}.s32')
      rst.append(f'[Nww-D-s-]		TME.LD.3D sts_b_idx, b_desc_addr[0], tile_b_idxs[0], tile_b_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
    if nr_tme_b > 2:
      rst.append(f'[N---D-w-]		CTRL.NOP')
      rst.append(f'[N---D---]		INT.ADD tile_b_idxs[{b_n_idx}].s32, ConstI{b_idx_stride}.s32, tile_b_idxs[{b_n_idx}].s32')
      rst.append(f'[Ns--D---]		INT.ADD sts_b_idx.s32, sts_b_idx.s32, ConstI{b_sts_stride}.s32')
      rst.append(f'[Nww-D-s-]		TME.LD.3D sts_b_idx, b_desc_addr[0], tile_b_idxs[0], tile_b_dims[0], temp_s0 {tme_conv_param} <{tme_preload}.{tme_load_sg_b}_{tme_load_ss_b}_{tme_load_sl_b}> {tme_b_l2_policy} {tme_load_persist_b}')
    if nr_tme_a >= 2:
      rst.append(f'[N---D-w-]		CTRL.NOP')
      rst.append(f'[N---D---]		INT.ADD tile_a_idxs[{a_m_idx}].s32, ConstI{a_idx_stride}.s32, tile_a_idxs[{a_m_idx}].s32')
      rst.append(f'[Ns--D---]		INT.ADD sts_a_idx.s32, sts_a_idx.s32, ConstI{a_sts_stride}.s32')
      rst.append(f'[Nww-D-s-]		TME.LD.3D sts_a_idx, a_desc_addr[0], tile_a_idxs[0], tile_a_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
    if nr_tme_a > 2:
      rst.append(f'[N---D-w-]		CTRL.NOP')
      rst.append(f'[N---D---]		INT.ADD tile_a_idxs[{a_m_idx}].s32, ConstI{a_idx_stride}.s32, tile_a_idxs[{a_m_idx}].s32')
      rst.append(f'[Ns--D---]		INT.ADD sts_a_idx.s32, sts_a_idx.s32, ConstI{a_sts_stride}.s32')
      rst.append(f'[Nw--D-s-]		TME.LD.3D sts_a_idx, a_desc_addr[0], tile_a_idxs[0], tile_a_dims[0], temp_s0 <{tme_preload}.{tme_load_sg_a}_{tme_load_ss_a}_{tme_load_sl_a}> {tme_a_l2_policy} {tme_load_persist_a}')
    rst.append(f'[N---D-w-]		CTRL.NOP')
    rst.append(f'[Ns--D---]		ASYNC.ARRIVE phase_id, temp_s0')
    if nr_tme_a >= 2:
      rst.append(f'[N---D---]		INT.ADD tile_a_idxs[{a_m_idx}].s32, ConstI{a_idx_stride*(nr_tme_a-1)}.neg.s32, tile_a_idxs[{a_m_idx}].s32')
      rst.append(f'[N---D---]		INT.ADD sts_a_idx.s32, sts_a_idx.s32, ConstI{a_sts_stride*(nr_tme_a-1)}.neg.s32')
    if nr_tme_b >= 2:
      rst.append(f'[N---D---]		INT.ADD tile_b_idxs[{b_n_idx}].s32, ConstI{b_idx_stride*(nr_tme_b-1)}.neg.s32, tile_b_idxs[{b_n_idx}].s32')
      rst.append(f'[Ns--D---]		INT.ADD sts_b_idx.s32, sts_b_idx.s32, ConstI{b_sts_stride*(nr_tme_b-1)}.neg.s32')
    rst.append(f'[Nw--D---]		INT.ADD tile_a_idxs[{a_k_idx}].s32, ConstI{a_k_idx_stride}.s32, tile_a_idxs[{a_k_idx}].s32')
    rst.append(f'[Ns--D---]		INT.ADD tile_b_idxs[{b_k_idx}].s32, ConstI{b_k_idx_stride}.s32, tile_b_idxs[{b_k_idx}].s32')
    rst.append(f'[Nsw-D---]		INT.ADD.TL.TRB tme_buffer_id.s32, ConstI1.s32, tme_buffer_id.s32, ConstI0.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E0')
    update_sts(rst)
    if persistence_mode:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, tile_a_idxs[{a_k_idx}].s32, {nr_k_tme_reg_name}.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F pc_temp, PERISTENCE_NEXT_INIT_START')

  rst.append(f'{tme_end_label}:')
  if update_all_blk_id:
    rst.append(f'[Ns--D---]		INT.BYP.TL p0, tile_k_idx.s32, {nr_k_tme_reg_name}.s32')
    if inline_tme_blk_update:
      rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, PERISTENCE_NEXT_INIT_END_INLINE')
      persistence_update_tme_blkid(rst, inline_mode=True)
      rst.append('[N---D---]		CTRL.NOP')
    else:
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F pc_temp, PERISTENCE_NEXT_INIT_START')

def w4a8_cvt_code_less_reg(rst, prefix):
  w4a8_end_label = f'LABEL_CVT48_END_{prefix}'
  cvt_active_threads = nr_n_squad * (nr_squad_threads if n_split else squad_n_block)
  if thread_per_block > 128 and cvt_active_threads < thread_per_block:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, threadIdx_x.s32, ConstI{cvt_active_threads}.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {w4a8_end_label}')

  def mx3_issue_bscale_for_cvt_dfence(chunk):
    assert group_gemm_mode in (1, 3, 4, 5), "mx_scale 3 bscale conversion currently supports group-m modes"
    assert not use_uncontig_scale_ptr, "mx_scale 3 true per-group B scale requires contiguous group storage"
    if chunk == 0:
      rst.append(f'[Nws-D---]\t\tFOP.MOV scale_b_load_offset, scale_b_load_offset_next')
      rst.append(f'[NwwsD-s-]\t\tLSU.LD.2D scale_ab_curr[0:3], input_b_scale[0:1], scale_b_load_offset, 1, 4, scale_b_load_stride, _, input_b_scale[0] <.128B>')

  def mx3_wait_bscale_for_cvt_dfence(chunk):
    if chunk == 0:
      rst.append(f'[N---D-w-]\t\tCTRL.NOP')

  def fp4_to_fp8_scaled_two_group_staged_current_note(chunk):
    p_regs = [f'sts_reg[{i}]' for i in range(8)]
    x_regs = [
        'lds_temp[0]', 'lds_temp[1]', 'lds_temp[2]', 'lds_temp[3]',
        'scale_b_val[11]', 'scale_b_val[12]', 'scale_b_val[13]', 'scale_b_val[14]',
    ]
    base_regs = [
        'lds_reg[4]', 'lds_reg[5]', 'lds_reg[6]', 'lds_reg[7]',
        'scale_b_val[7]', 'scale_b_val[8]', 'scale_b_val[9]', 'scale_b_val[10]',
    ]
    flag_regs = [
        'lds_temp[4]', 'lds_temp[5]', 'lds_temp[6]', 'lds_temp[7]',
        'scale_b_val[3]', 'scale_b_val[4]', 'scale_b_val[5]', 'scale_b_val[6]',
    ]
    scale_regs = ['internal_u64[0]'] * 4 + ['internal_u64[1]'] * 4
    for local_i in range(8):
      fence = '[Nw--D---]' if local_i == 0 else ('[Ns--D---]' if local_i == 7 else '[N---D---]')
      rst.append(f"{fence}\t\tBIT {x_regs[local_i]}, ConstI2, ConstX30303030, {p_regs[local_i]}, ConstI0, MSK_MLB_OP=BYP, MSK_MLB_B=S1E0, LUT_F=S2, LUT_PROG={hex(lop4_lut('(F | SH) & MSK'))}, SH_OP=LSL, SH_C=S0E0, SH_E=S2E0, ROT=LSR")
    for local_i in range(8):
      fence = '[Nw--D---]' if local_i == 0 else '[N---D---]'
      rst.append(f"{fence}\t\tBIT {base_regs[local_i]}, {x_regs[local_i]}, ConstI1, {p_regs[local_i]}, slot_temp[1], MSK_MLB_OP=BYP, MSK_MLB_B=S3E0, LUT_F=S2, LUT_PROG={hex(lop4_lut('MSK & ((~S0 & F) | (S0 & SH))'))}, SH_OP=LSL, SH_C=S1E0, SH_E=S2E0")
    for local_i in range(8):
      fence = '[Ns--D---]' if local_i == 7 else '[N---D---]'
      rst.append(f"{fence}\t\tBIT {flag_regs[local_i]}, {x_regs[local_i]}, ConstI2, {p_regs[local_i]}, slot_temp[2], MSK_MLB_OP=BYP, MSK_MLB_B=S3E0, LUT_F=S2, LUT_PROG={hex(lop4_lut('(S0 | SH) & MSK'))}, SH_OP=LSL, SH_C=S1E0, SH_E=S2E0")
    # Keep the independent BIT stages between scale LSU issue and its D1 wait.
    mx3_wait_bscale_for_cvt_dfence(chunk)
    rst.append(f'[N---D---]\t\tINT.ADD scale_b_val[2].s32, scale_ab_curr[{chunk * 2}].s32, ConstI121.s32.neg')
    rst.append(f'[N-s-D---]\t\tINT.ADD scale_b_val[15].s32, scale_ab_curr[{chunk * 2 + 1}].s32, ConstI121.s32.neg')
    rst.append(f'[N-w-D---]\t\tBIT.LUT.AND scale_b_val[2], ConstI255, scale_b_val[2]')
    rst.append(f'[N-s-D---]\t\tBIT.LUT.AND scale_b_val[15], ConstI255, scale_b_val[15]')
    # Drain the AND tail before the adjacent PH1 FOP pair.  A FOP pair must not
    # wait and set the same NDF chain within one dual-issue group.
    rst.append(f'[N-w-D---]\t\tCTRL.NOP')
    rst.append(f'[N---D---]\t\tFOP.MOV internal_u64[0], scale_b_val[2]')
    rst.append(f'[N-s-D---]\t\tFOP.MOV internal_u64[1], scale_b_val[15]')
    for local_i in range(8):
      fence = '[Nww-D---]' if local_i == 0 else ('[Ns--D---]' if local_i == 7 else '[N---D---]')
      rst.append(f"{fence}\t\tINT.MADD {p_regs[local_i]}.u32, {flag_regs[local_i]}.u32, {base_regs[local_i]}.u32, {scale_regs[local_i]}.u32")

  def fp4_to_fp8_regs_nsplit_expanded(st_base, chunk=0):
    assert mx3_bscale_e8m0, "fp8 x fp4 n_split requires mx_scale 3"
    mx3_issue_bscale_for_cvt_dfence(chunk)

    rst.append(f"[Nw--D---]\t\tBIT sts_reg[0], lds_reg[0], lds_reg[0], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[1], lds_temp[0], lds_temp[0], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[2], lds_reg[1], lds_reg[1], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[3], lds_temp[1], lds_temp[1], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[4], lds_reg[2], lds_reg[2], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[5], lds_temp[2], lds_temp[2], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[N---D---]\t\tBIT sts_reg[6], lds_reg[3], lds_reg[3], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")
    rst.append(f"[Ns--D---]\t\tBIT sts_reg[7], lds_temp[3], lds_temp[3], ConstI0, ConstI0, LUT_PROG={hex(lop4_lut('SH'))}, SH_OP=SHFL, SH_C=S0E0, SH_E=S0E0")

    fp4_to_fp8_scaled_two_group_staged_current_note(chunk)
    rst.append(f'[Nw--D---]\t\tLMA.WR.BST1 sts_reg[0], LM[sts_offset0 *1 + {st_base}].B128, 1024')
    rst.append(f'[N--wDs--]\t\tLMA.WR.BST1 sts_reg[4], LM[sts_offset1 *1 + {st_base}].B128, 1024')

  def cvt_one_chunk(ld_base, st_base, wait_prev_write=False):
    rst.append(f'[N-s-D---]\t\tLMA.RD.BST2 lds_reg[0], LM[lds_offset *1 + {ld_base}].U64, 1024')
    rst.append(f'[N-w-D---]\t\tFOP.MOV lds_temp[0].F16_E0, lds_reg[0].F16_E1')
    rst.append(f'[N---D---]\t\tFOP.MOV lds_temp[1].F16_E0, lds_reg[1].F16_E1')
    rst.append(f'[N---D---]\t\tFOP.MOV lds_temp[2].F16_E0, lds_reg[2].F16_E1')
    rst.append(f'[Ns--D---]\t\tFOP.MOV lds_temp[3].F16_E0, lds_reg[3].F16_E1')
    if wait_prev_write:
      rst.append(f'[N---Dw--]\t\tCTRL.NOP')
    if is_fp8_fp4_mode:
      fp4_to_fp8_regs_nsplit_expanded(st_base, chunk)
    else:
      rst.append(f'[N-w-D---]\t\tCVT.RTE.DENORM sts_reg[0].f16, lds_reg[0].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[2].f16, lds_reg[1].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[4].f16, lds_reg[2].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[6].f16, lds_reg[3].s4, 4')
      rst.append(f'[Nw--D---]\t\tCVT.RTE.DENORM sts_reg[8].f16, lds_temp[0].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[10].f16, lds_temp[1].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[12].f16, lds_temp[2].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[14].f16, lds_temp[3].s4, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[0].e4m3, sts_reg[0].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[2].e4m3, sts_reg[2].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[4].e4m3, sts_reg[4].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[6].e4m3, sts_reg[6].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[1].e4m3, sts_reg[8].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[3].e4m3, sts_reg[10].f16, 4')
      rst.append(f'[N---D---]\t\tCVT.RTE.DENORM sts_reg[5].e4m3, sts_reg[12].f16, 4')
      rst.append(f'[Ns--D---]\t\tCVT.RTE.DENORM sts_reg[7].e4m3, sts_reg[14].f16, 4')
      rst.append(f'[Nw--Ds--]\t\tLMA.WR.BST1 sts_reg[0], LM[sts_offset0 *1 + {st_base}].B128, 1024')
      rst.append(f'[N---Ds--]\t\tLMA.WR.BST1 sts_reg[4], LM[sts_offset1 *1 + {st_base}].B128, 1024')

  if is_fp8_fp4_mode:
    rst.append(f"[Nw--D---]\t\tFOP.MOV slot_temp[1], ConstX9C9C9C9C")
    rst.append(f"[N---D---]\t\tFOP.MOV slot_temp[2], ConstX08080808")
    rst.append(f"[N---D---]\t\tFOP.MOV slot_temp[3], ConstX04040404")
    rst.append(f"[N---D---]\t\tFOP.MOV sts_reg[13], sts_x_warp_offset")
    rst.append(f"[N---D---]\t\tFOP.MOV sts_reg[14], internal_u64[0]")
    rst.append(f"[N---D---]\t\tFOP.MOV sts_reg[15], internal_u64[1]")
    rst.append(f"[N---D---]\t\tFOP.MOV sts_x_warp_offset, ConstXC8C8C8C8")

  assert squad_n_block % 32 == 0, 'w4a8 less-reg cvt assumes 32 B rows per conversion chunk'
  nr_cvt_chunks = squad_n_block // 32
  for chunk in range(nr_cvt_chunks):
    if is_nsplit_4bit_mode:
      rst.append(f'; FP4_MXSCALE_CVT_CHUNK_{chunk}_BEGIN')
    cvt_one_chunk(lm_b_base + chunk * 2048, lm_b_w4a8_base + chunk * 4096, wait_prev_write=(chunk > 0))

  if is_fp8_fp4_mode:
    rst.append(f"[N{fc()}-D---]\t\tFOP.MOV sts_x_warp_offset, sts_reg[13]")
    rst.append(f"[N{fc()}-D---]\t\tFOP.MOV internal_u64[0], sts_reg[14]")
    rst.append(f"[N{fc()}-D---]\t\tFOP.MOV internal_u64[1], sts_reg[15]")

  rst.append(f'{w4a8_end_label}:')

def w4a8_cvt_code(rst, prefix):
  if is_w4a8_mode:
    w4a8_end_label = f'LABEL_CVT48_END_{prefix}'
    if less_reg_w4a8_cvt and use_compact_4bit_cvt:
      w4a8_cvt_code_less_reg(rst, prefix)
      return
    cvt_active_threads = nr_n_squad * (nr_squad_threads if n_split else squad_n_block)
    if thread_per_block > 128 and cvt_active_threads < thread_per_block:
      rst.append(f'[Ns--D---]		INT.BYP.TL p0, threadIdx_x.s32, ConstI{cvt_active_threads}.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {w4a8_end_label}')
    rst.append(f'[N-s-D---]		LMA.RD.BST2 lds_reg[0], LM[lds_offset *1 + {lm_b_base}].U64, 1024')
    rst.append(f'[N--sD---]		LMA.RD.BST2 lds_reg[4], LM[lds_offset *1 + {lm_b_base+2048}].U64, 1024')

    rst.append(f'[N-w-D---]		FOP.MOV sts_reg[16].F16_E0, lds_reg[0].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV sts_reg[17].F16_E0, lds_reg[1].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV sts_reg[18].F16_E0, lds_reg[2].F16_E1')
    rst.append(f'[Ns--D---]		FOP.MOV sts_reg[19].F16_E0, lds_reg[3].F16_E1')
    rst.append(f'[N-w-D---]		CVT.RTE.DENORM sts_reg[24].f16, lds_reg[0].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[26].f16, lds_reg[1].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[28].f16, lds_reg[2].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[30].f16, lds_reg[3].s4, 4')
    rst.append(f'[Nw--D---]		CVT.RTE.DENORM sts_reg[8].f16, sts_reg[16].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[10].f16, sts_reg[17].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[12].f16, sts_reg[18].s4, 4')
    rst.append(f'[Ns--D---]		CVT.RTE.DENORM sts_reg[14].f16, sts_reg[19].s4, 4')
    rst.append(f'[N-s-D---]		LMA.RD.BST2 lds_reg[8], LM[lds_offset *1 + {lm_b_base+4*1024}].U64, 1024')


    # rst.append(f'[Ns--D---]		FOP.MOV sts_reg[16].F16_E0, ConstI{0x76543210}.F16_E1')
    # rst.append(f'[Nws-D---]		CVT.RTE.DENORM sts_reg[8].f16, sts_reg[16].s4, 4')
    # debug_code(rst, 'sts_reg[8:11]', 4)

    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[0].e4m3, sts_reg[24].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[2].e4m3, sts_reg[26].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[4].e4m3, sts_reg[28].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[6].e4m3, sts_reg[30].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[1].e4m3, sts_reg[8].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[3].e4m3, sts_reg[10].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[5].e4m3, sts_reg[12].f16, 4')
    rst.append(f'[Ns--D---]		CVT.RTE.DENORM sts_reg[7].e4m3, sts_reg[14].f16, 4')
    rst.append(f'[Nw--Ds--]		LMA.WR.BST1 sts_reg[0], LM[sts_offset0 *1 + {lm_b_w4a8_base}].B128, 1024')
    rst.append(f'[N---Ds--]		LMA.WR.BST1 sts_reg[4], LM[sts_offset1 *1 + {lm_b_w4a8_base}].B128, 1024')
    # debug_code(rst, 'sts_reg[0]', 4)
    # debug_code(rst, 'sts_reg[8]', 4)
    # debug_code(rst, 'sts_reg[16]',4)
    # debug_code(rst, 'lds_reg[0]', 4)
    rst.append(f'[N--wD---]		FOP.MOV sts_reg[20].F16_E0, lds_reg[4].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV sts_reg[21].F16_E0, lds_reg[5].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV sts_reg[22].F16_E0, lds_reg[6].F16_E1')
    rst.append(f'[Ns-wD---]		FOP.MOV sts_reg[23].F16_E0, lds_reg[7].F16_E1')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[24].f16, lds_reg[4].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[26].f16, lds_reg[5].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[28].f16, lds_reg[6].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[30].f16, lds_reg[7].s4, 4')
    rst.append(f'[N--sD---]		LMA.RD.BST2 lds_reg[12], LM[lds_offset *1 + {lm_b_base+4*1024+2048}].U64, 1024')
    rst.append(f'[Nw--D---]		CVT.RTE.DENORM lds_temp[0].f16, sts_reg[20].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[2].f16, sts_reg[21].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[4].f16, sts_reg[22].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[6].f16, sts_reg[23].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[8].e4m3, sts_reg[24].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[10].e4m3, sts_reg[26].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[12].e4m3, sts_reg[28].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[14].e4m3, sts_reg[30].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[9].e4m3, lds_temp[0].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[11].e4m3, lds_temp[2].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[13].e4m3, lds_temp[4].f16, 4')
    rst.append(f'[Ns--D---]		CVT.RTE.DENORM sts_reg[15].e4m3, lds_temp[6].f16, 4')

    rst.append(f'[Nw--Ds--]		LMA.WR.BST1 sts_reg[8], LM[sts_offset0 *1 + {lm_b_w4a8_base+4096}].B128, 1024')
    rst.append(f'[N---Ds--]		LMA.WR.BST1 sts_reg[12], LM[sts_offset1 *1 + {lm_b_w4a8_base+4096}].B128, 1024')
    #
    rst.append(f'[Nww-D---]		FOP.MOV lds_temp[0].F16_E0, lds_reg[8].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV lds_temp[1].F16_E0, lds_reg[9].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV lds_temp[2].F16_E0, lds_reg[10].F16_E1')
    rst.append(f'[Ns--D---]		FOP.MOV lds_temp[3].F16_E0, lds_reg[11].F16_E1')
    rst.append(f'[N-w-D---]		CVT.RTE.DENORM sts_reg[24].f16, lds_reg[8].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[26].f16, lds_reg[9].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[28].f16, lds_reg[10].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[30].f16, lds_reg[11].s4, 4')
    rst.append(f'[Nw--D---]		CVT.RTE.DENORM lds_temp[4].f16, lds_temp[0].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[6].f16, lds_temp[1].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[8].f16, lds_temp[2].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[10].f16, lds_temp[3].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[16].e4m3, sts_reg[24].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[18].e4m3, sts_reg[26].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[20].e4m3, sts_reg[28].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[22].e4m3, sts_reg[30].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[17].e4m3, lds_temp[4].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[19].e4m3, lds_temp[6].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[21].e4m3, lds_temp[8].f16, 4')
    rst.append(f'[Ns--D---]		CVT.RTE.DENORM sts_reg[23].e4m3, lds_temp[10].f16, 4')
    rst.append(f'[Nw--Ds--]		LMA.WR.BST1 sts_reg[16], LM[sts_offset0 *1 + {lm_b_w4a8_base+4096*2}].B128, 1024')
    rst.append(f'[N---Ds--]		LMA.WR.BST1 sts_reg[20], LM[sts_offset1 *1 + {lm_b_w4a8_base+4096*2}].B128, 1024')

    rst.append(f'[N--wD---]		FOP.MOV lds_temp[12].F16_E0, lds_reg[12].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV lds_temp[13].F16_E0, lds_reg[13].F16_E1')
    rst.append(f'[N---D---]		FOP.MOV lds_temp[14].F16_E0, lds_reg[14].F16_E1')
    rst.append(f'[Ns--D---]		FOP.MOV lds_temp[15].F16_E0, lds_reg[15].F16_E1')
    rst.append(f'[N--wD---]		CVT.RTE.DENORM sts_reg[24].f16, lds_reg[12].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[26].f16, lds_reg[13].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[28].f16, lds_reg[14].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[30].f16, lds_reg[15].s4, 4')
    rst.append(f'[Nw--D---]		CVT.RTE.DENORM lds_temp[0].f16, lds_temp[12].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[2].f16, lds_temp[13].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[4].f16, lds_temp[14].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM lds_temp[6].f16, lds_temp[15].s4, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[24].e4m3, sts_reg[24].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[26].e4m3, sts_reg[26].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[28].e4m3, sts_reg[28].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[30].e4m3, sts_reg[30].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[25].e4m3, lds_temp[0].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[27].e4m3, lds_temp[2].f16, 4')
    rst.append(f'[N---D---]		CVT.RTE.DENORM sts_reg[29].e4m3, lds_temp[4].f16, 4')
    rst.append(f'[Ns--D---]		CVT.RTE.DENORM sts_reg[31].e4m3, lds_temp[6].f16, 4')
    rst.append(f'[Nw--Ds--]		LMA.WR.BST1 sts_reg[24], LM[sts_offset0 *1 + {lm_b_w4a8_base+4096*3}].B128, 1024')
    rst.append(f'[N---Ds--]		LMA.WR.BST1 sts_reg[28], LM[sts_offset1 *1 + {lm_b_w4a8_base+4096*3}].B128, 1024')

    rst.append(f'{w4a8_end_label}:')


def clear_k_regs_code(rst, prefix=''):
  if not enable_k_group_clear:
    return
  # clear_remain_k = group_nr_k % 128
  # skip_loop = clear_remain_k // 16
  # remain_loop = 8 - skip_loop
  # start_k = skip_loop * 16
  # for tid in range(512):
  #     squad_id = tid // 128
  #     tid_in_squad = tid % 128
  #     if squad_id not in (0, 2):
  #         continue
  #     k_id = tid_in_squad // 8 + start_k
  #     m_id = tid_in_squad % 8 * 16 + squad_id_m * 128
  #     if k_id >= clear_remain_k:
  #         x[k_id, m_id:m_id+16] = 0
  #     k_id += 16
  #     remain_loop -= 1
  #     while remain_loop > 0:
  #         x[k_id, m_id:m_id+16] = 0
  #         k_id += 16
  #         remain_loop -= 1
  loop_label = f'{prefix}_CLEAR_K_LOOP'
  end_label = f'{prefix}_CLEAR_K_END'
  yyy, sft = TCE.get_tce_swizzle_functor(trans_a, a_dtype)
  clear_rows = 128 // a_dtype.bits
  nr_m_regs = 128 // clear_rows
  if True:
    rst.append(f'[Nws-D---]		INT.BYP.TGE p0, remain_k.s32, ConstI{0}.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {end_label}')
    #debug_code(rst, 'remain_k', 1, use_blk_xyz=True, use_temp=True)

    rst.append(f'[Nws-D---]		INT.BYP.TE p0, squad_n_idx.s32, ConstI0.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {end_label}')

  rst.append(f'[Ns--D---]		INT.ADD clear_remain_k.s32, ConstI{nr_k_block}.s32, remain_k.s32')
  rst.append(f'[Nws-D---]		BIT.ROT.LSR skip_loop, ConstI{int(math.log2(clear_rows))}, clear_remain_k')
  rst.append(f'[N-w-D---]		INT.ADD remain_loop.s32, ConstI{8}.s32, skip_loop.neg.s32')
  rst.append(f'[Nsw-D---]		BIT.ROT.LSL start_k, ConstI{int(math.log2(clear_rows))}, skip_loop')
  rst.append(f'[N---D---]		BIT.AND.LSL clear_m_idx, ConstI{4}, ConstI{nr_m_regs-1}, threadIdx_x')
  rst.append(f'[N-s-D---]		BIT.AND.LSR clear_k_idx, ConstI{int(math.log2(nr_m_regs))}, ConstI{128-1}, threadIdx_x')
  rst.append(f'[Nsw-D---]		INT.ADD clear_k_idx.s32, start_k.s32, clear_k_idx.s32')
  #debug_code(rst, 'clear_k_idx', 1, use_blk_xyz=True, use_temp=True)
  rst.append(f'[Nws-D---]		INT.MADD clear_sts_offset.s32, ConstI{128 * a_dtype.bits // 8}.s32, clear_m_idx.s32, clear_k_idx.s32')
  rst.append(f'[Nsw-D---]		INT.MADD clear_sts_offset.s32, ConstI{128*128}.s32, clear_sts_offset.s32, squad_m_idx.s32')
  rst.append(f'[Nws-D---]		INT.MADD clear_sts_offset.s32, ConstI{ab_buffer_size}.s32, clear_sts_offset.s32, tce_buffer_id.s32')
  clear_swizzle_temp_name = 'clear_sts_offset_use' if compact_k_group_clear else 'clear_swizzle_temp'
  swizzle_functor(rst, 'clear_sts_offset_use', f'ConstI{yyy}', f'ConstI{sft}', clear_swizzle_temp_name, [f'[N{fc()}-D---]', f'[N{fc()}-D---]'], lms_addr_in='clear_sts_offset')
  rst.append(f'[Nsw-D---]		INT.BYP.TGE p0, clear_k_idx.s32, clear_remain_k.s32')

  # debug_code(rst, 'clear_remain_k', 1, use_blk_xyz=True, use_temp=True)
  rst.append(f'[{"Nws-" if compact_k_group_clear else "N-s-"}D---]		FOP.MOV.BST4 clear_zero_reg[0:3], ConstI0')
  rst.append(f'[Nsw-D---]	P0	LMA.WR.BST1 clear_zero_reg[0], LM[clear_sts_offset_use*1 + {lm_a_base}].B128, 16')
  if True:
    clear_done_label = f'{prefix}_CLEAR_K_RESTORE' if compact_k_group_clear else end_label
    rst.append(f'[Nws-D---]		INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ALLP0F _, {clear_done_label}')
    rst.append(f'{loop_label}:')
    rst.append(f'[Nws-D---]		INT.ADD clear_sts_offset.s32, ConstI{clear_rows*128*a_dtype.bits//8}.s32, clear_sts_offset.s32')
    swizzle_functor(rst, 'clear_sts_offset_use', f'ConstI{yyy}', f'ConstI{sft}', clear_swizzle_temp_name, [f'[Nsw-D---]', f'[Nws-D---]'], lms_addr_in='clear_sts_offset')
    rst.append(f'[Ns--D---]		INT.ADD remain_loop.s32, remain_loop.s32, ConstI1.neg.s32')
    rst.append(f'[N-s-D---]		LMA.WR.BST1 clear_zero_reg[0], LM[clear_sts_offset_use*1 + {lm_a_base}].B128, 16')
    rst.append(f'[Ns--D---]		INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {loop_label}')
    if compact_k_group_clear:
      rst.append(f'{prefix}_CLEAR_K_RESTORE:')
      rst.append(f'[Nww-D---]		CTRL.NOP')
      rst.append(f'[Nsw-D---]		BIT.LUT.AND remain_k, ConstI{nr_k_block - 1}, group_nr_k')
      rst.append(f'[Nws-D---]		INT.ADD remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32')
      output_offset_calc(rst, squad_m_block, squad_n_block, sqmma_m_block, sqmma_n_block, output_pack_elem, input_c_dtype_size, is_output_offset_trans)
      if mainloop_ldz:
        rst.append(f'[N-s-D---]		FOP.MOV output_temp, ldz')
        rst.append(f'[Nws-D---]		INT.MUL output_temp.s32, ConstI{sqmma_m_block * input_c_dtype_size}.s32, output_temp.s32')
        rst.append(f'[N-s-D---]		INT.ADD output_temp.s32, ConstI{(sqmma_n_block // 2) * input_c_dtype_size * reg_n_block * 2}.neg.s32, output_temp.s32')
      rst.append(f'[Nww-D---]		CTRL.NOP')
    rst.append(f'{end_label}:')

def mxs_reg_merge(rst):
  if ph1s_mx_scale:
    rst.append(f'[N---Dww-]		CTRL.NOP')
    if a_quant_mode == 3 and b_quant_mode == 3:
      if a_mxs_nr_ld == 1 and b_mxs_nr_ld == 1:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_b_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
      elif a_mxs_nr_ld == 2 and b_mxs_nr_ld == 2:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_0')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_3, ConstI{0xff}, mxs_b_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_3, mxs_tce_3, ConstI16, mxs_tce_3')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_3, mxs_tce_3, ConstI8, mxs_tce_3')
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_a_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
      elif a_mxs_nr_ld == 1 and b_mxs_nr_ld == 2:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_b_0')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
      else: # 2:1
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_a_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
    elif a_quant_mode == 3 and b_quant_mode == 4:
      if a_mxs_nr_ld == 1:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
        rst.append(f'[Ns--D---]		FOP.MOV mxs_tce_[{a_mxs_nr_ld}], mxs_b_[0]')
      elif a_mxs_nr_ld == 2:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_0, ConstI{0xff}, mxs_a_0')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_a_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI16, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_0, mxs_tce_0, ConstI8, mxs_tce_0')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
        rst.append(f'[Ns--D---]		FOP.MOV.BST{b_mxs_nr_ld} mxs_tce_[{a_mxs_nr_ld}:{a_mxs_nr_ld+b_mxs_nr_ld-1}], mxs_b_[0:{b_mxs_nr_ld-1}]')
    elif a_quant_mode == 4 and b_quant_mode == 3:
      if a_mxs_nr_ld == 1 and b_mxs_nr_ld == 1:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_b_0')
        rst.append(f'[Ns--D---]		FOP.MOV mxs_tce_0, mxs_a_0')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
      elif a_mxs_nr_ld == 2 and b_mxs_nr_ld == 2:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_0')
        rst.append(f'[N--sD---]		FOP.MOV.BST2 mxs_tce_[0:1], mxs_a_[0:1]')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_3, ConstI{0xff}, mxs_b_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_3, mxs_tce_3, ConstI16, mxs_tce_3')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_3, mxs_tce_3, ConstI8, mxs_tce_3')
      elif a_mxs_nr_ld == 1 and b_mxs_nr_ld == 2:
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_1, ConstI{0xff}, mxs_b_0')
        rst.append(f'[N--sD---]		FOP.MOV mxs_tce_[0], mxs_a_[0]')
        rst.append(f'[Ns--D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_1')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI16, mxs_tce_1')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_1, mxs_tce_1, ConstI8, mxs_tce_1')
        rst.append(f'[Ns--D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
      else: # 2:1
        rst.append(f'[N-s-D---]		BIT.LUT.AND mxs_tce_2, ConstI{0xff}, mxs_b_0')
        rst.append(f'[N--sD---]		FOP.MOV.BST2 mxs_tce_[0:1], mxs_a_[0:1]')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI16, mxs_tce_2')
        rst.append(f'[N-s-D---]		BIT.LSL.OR mxs_tce_2, mxs_tce_2, ConstI8, mxs_tce_2')
    else:
      if a_mxs_nr_ld > 1:
        rst.append(f'[N---D---]		FOP.MOV.BST{a_mxs_nr_ld} mxs_tce_[0:{a_mxs_nr_ld-1}], mxs_a_[0:{a_mxs_nr_ld-1}]')
      else:
        rst.append(f'[N---D---]		FOP.MOV mxs_tce_[0], mxs_a_[0]')
      if b_mxs_nr_ld > 1:
        rst.append(f'[Ns--D---]		FOP.MOV.BST{b_mxs_nr_ld} mxs_tce_[{a_mxs_nr_ld}:{a_mxs_nr_ld+b_mxs_nr_ld-1}], mxs_b_[0:{b_mxs_nr_ld-1}]')
      else:
        rst.append(f'[Ns--D---]		FOP.MOV mxs_tce_[{a_mxs_nr_ld}], mxs_b_[0]')


def tce_sqmma_code(rst, first_tce=False, prefix="", dual_buffer_stage=0):
  need_wait = (not scale_dual_buffer) or dual_buffer_stage == 1
  tceNfence = mainloop_ldz and scale_dual_buffer and a_quant_mode == 4 and b_quant_mode == 4

  if ph1s_mx_scale:
    mxs_reg_merge(rst)

  if need_wait:
    if tme_split:
      if mu_arch == MuArch.PH1S:
        if group_gemm_mode == 6:
          if mx_scale > 1:
            clear_k_regs_code(rst, prefix=prefix)
            rst.append(f'[N-s-D---]		BIT.LUT.AND.TNZ p0, ConstI1, warp_idx')
            rst.append(f'[NswwD---]	P0	INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, squad_idx_wait_flag.u8.e1, tce_buffer_id.s32')
            rst.append(f'[Nww-D---]	P0	ASYNC.WAIT temp_s0, buffer_phase_id')
          else:
            rst.append(f'[NwswD---]		INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, ConstI{buffer_bar_base}.s32, tce_buffer_id.s32')
            rst.append(f'[Ns--D---]		INT.MADD temp_s1.s32, ConstI{nr_tme_a_b}.s32, ConstI{buffer_bar_base+nr_tme_a}.s32, tce_buffer_id.s32')
            rst.append(f'[N-s-D---]		INT.ADD temp_s0.s32, squad_m_idx.s32, temp_s0.s32')
            rst.append(f'[Ns--D---]		INT.ADD temp_s1.s32, squad_n_idx.s32, temp_s1.s32')
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s0, buffer_phase_id')
            clear_k_regs_code(rst, prefix=prefix)
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s1, buffer_phase_id')
        elif not is_w4a8_mode and not n_split:
          rst.append(f'[N-s-D---]		BIT.LUT.AND.TNZ p0, ConstI1, warp_idx')
          rst.append(f'[NswwD---]	P0	INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, squad_idx_wait_flag.u8.e1, tce_buffer_id.s32')
          rst.append(f'[Nww-D---]	P0	ASYNC.WAIT temp_s0, buffer_phase_id')
      else:
        if not is_w4a8_mode and not group_gemm_mode == 6 and not n_split:
          rst.append(f'[N-s-D---]		BIT.LUT.AND.TNZ p0, ConstI1, warp_idx')
          rst.append(f'[NswwD---]	P0	INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, squad_idx_wait_flag.u8.e1, tce_buffer_id.s32')
          rst.append(f'[N-s-D---]	P0	FOP.MOV phase_id, buffer_phase_id')
          rst.append(f'[Nsw-D---]	P0	ASYNC.WAIT temp_s0, phase_id')
        else:
          rst.append(f'[Nw-wD---]		INT.MADD temp_s0.s32, ConstI{nr_tme_a_b}.s32, ConstI{buffer_bar_base}.s32, tce_buffer_id.s32')
          rst.append(f'[Ns--D---]		INT.MADD temp_s1.s32, ConstI{nr_tme_a_b}.s32, ConstI{buffer_bar_base+nr_tme_a}.s32, tce_buffer_id.s32')
          if is_w4a8_mode:
            rst.append(f'[N---D---]		INT.MADD lds_offset.s32, ConstI{ab_buffer_size}.s32, lds_offset_base.s32, tce_buffer_id.s32')
            rst.append(f'[N---D---]		INT.MADD sts_offset0.s32, ConstI{ab_buffer_size}.s32, sts_offset_base0.s32, tce_buffer_id.s32')
            rst.append(f'[N---D---]		INT.MADD sts_offset1.s32, ConstI{ab_buffer_size}.s32, sts_offset_base1.s32, tce_buffer_id.s32')
          rst.append(f'[Nw--D---]		INT.ADD temp_s0.s32, squad_m_idx.s32, temp_s0.s32')
          rst.append(f'[Ns--D---]		INT.ADD temp_s1.s32, squad_n_idx.s32, temp_s1.s32')
          rst.append(f'[N-s-D---]		FOP.MOV phase_id, buffer_phase_id')
          if is_w4a8_mode:
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s1, phase_id')
            w4a8_cvt_code(rst, prefix=prefix)
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s0, phase_id')
          else:
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s0, phase_id')
            if group_gemm_mode == 6:
              clear_k_regs_code(rst, prefix=prefix)
            rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s1, phase_id')
    else:
      rst.append(f'[Ns-wD---]		INT.ADD temp_s0.s32, ConstI{buffer_bar_base}.s32, tce_buffer_id.s32')
      rst.append(f'[Ns--D---]		INT.MADD temp_s0.s32, ConstI{nr_buffer_bar // slice_k_factor}.s32, temp_s0.s32, squad_idx_wait_flag.u8.e0')

      rst.append(f'[N-s-D---]		FOP.MOV phase_id, buffer_phase_id')
      rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s0, phase_id')

    if use_chain_mode:
      if mu_arch == MuArch.PH1S:
        rst.append(f'[Nsw-D---]		  ASYNC.WAIT chain_bar_id, chain_phase_id')
      else:
        rst.append(f'[Ns-wD---]	  	INT.ADD temp_s0.s32, squad_idx_wait_flag.u8.e0, ConstI{chain_bar_base}.s32')
        rst.append(f'[N-s-D---]	  	FOP.MOV phase_id, chain_phase_id')
        rst.append(f'[Nsw-D---]	  	ASYNC.WAIT temp_s0, phase_id')

    if not (mainloop_ldz and scale_dual_buffer) or mx_scale == 0:
      rst.append(f'[N---Dw--]		CTRL.NOP')
  tce_c_reg = lambda x:'_' if first_tce else f'rst{x}{reg_layout}.{compute_suffix}'
  conv_param = 'mxs_tce_0' if ph1s_mx_scale else '_'


  if scale_dual_buffer:
    step_a = 'x0y0'
    if dual_buffer_stage == 2:
      step_a = 'x0y1' if (not trans_a and b_quant_mode == 3) or (trans_b and b_quant_mode == 4) else 'x1y0'
    fence = 'Nw-sDS--' if tceNfence else 'Nw--Ds-S'
    sqmma2_label = f'{prefix}_SQMMA2_{dual_buffer_stage}' if prefix!=None else f'_SQMMA2_{dual_buffer_stage}'
    sqmma_end_label = f'{prefix}_SQMMA_END_{dual_buffer_stage}' if prefix!=None else f'_SQMMA_END_{dual_buffer_stage}'
    if dual_buffer_stage == 1:
      if nr_m_block_unalign and nr_m_squad > 1:
        rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
        if b_quant_mode == 3:
          rst.append(f'[Nw--Ds-S]	P0	TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'[Nw--Ds-S]	!P0	TCE.SQMMA.M{tce_m1_block_sqmma}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
        else:
          rst.append(f'[Nw--D---]  CTRL.BR.ALLP0F _, {sqmma2_label}')
          rst.append(f'[{fence}]	TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'[Nw--D---]  CTRL.BR.ALWAYS _, {sqmma_end_label}')
          rst.append(f'{sqmma2_label}:')
          rst.append(f'[{fence}]	TCE.SQMMA.M{tce_m1_block_sqmma}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'{sqmma_end_label}:')
      else:
        if b_quant_mode == 3:
          rst.append(f'[Nw--Ds-S]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
        else:
          rst.append(f'[{fence}]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
      rst.append(f'[Ns--D---]		INT.ADD.TL.TRB temp_s1.s32, squad_idx_wait_flag.u8.e0, ConstI2.s32, ConstI1.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E1')
      if use_chain_mode:
        Dfence = 'w--' if tceNfence else '--w'
        rst.append(f'[N---D{Dfence}]		CTRL.NOP')
        if mu_arch == MuArch.PH1S:
          rst.append(f'[Nws-D---]		ASYNC.ARRIVE _, temp_s1')
        else:
          rst.append(f'[Nws-D---]		ASYNC.ARRIVE phase_id, temp_s1')
        rst.append(f'[N-s-D---]		BIT.LUT.XOR chain_phase_id, chain_phase_id, ConstI{1}')
    else:
      if use_chain_mode:
        if mu_arch == MuArch.PH1S:
          rst.append(f'[Nsw-D---]   ASYNC.WAIT chain_bar_id, chain_phase_id')
        else:
          rst.append(f'[N-s-D---]		FOP.MOV  phase_id, chain_phase_id')
          rst.append(f'[Nsw-D---]		ASYNC.WAIT temp_s0, phase_id')
      if nr_m_block_unalign and nr_m_squad > 1:
        rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
        if b_quant_mode == 3:
          rst.append(f'[Nw--Ds-S]	P0	TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'[Nw--Ds-S]	!P0	TCE.SQMMA.M{tce_m1_block_sqmma}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
        else:
          rst.append(f'[Nw--D---]  CTRL.BR.ALLP0F _, {sqmma2_label}')
          rst.append(f'[{fence}]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'[Nw--D---]  CTRL.BR.ALWAYS _, {sqmma_end_label}')
          rst.append(f'{sqmma2_label}:')
          rst.append(f'[{fence}]		TCE.SQMMA.M{tce_m1_block_sqmma}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
          rst.append(f'{sqmma_end_label}:')
      else:
        if b_quant_mode == 3:
          rst.append(f'[Nw--Ds-S]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.{step_a}.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, _, _')
        else:
          rst.append(f'[{fence}]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} scale_ab_buffer{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.{step_a}.{b_suffix}.{suffix_tce_b}, _, _')
  elif tce_reg_m_inst == 2 and tce_reg_n_inst == 2:
    rst.append(f'[Nw--DS--]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
    rst.append(f'[N---Dw--]		CTRL.NOP')
    rst.append(f'[N---DS--]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{tce_reg_n_offset}{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y1.{b_suffix}.{suffix_tce_b}, {tce_c_reg(tce_reg_n_offset)}, _, {conv_param}')
    rst.append(f'[N---Dw--]		CTRL.NOP')
    rst.append(f'[N---DS--]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{tce_reg_m_offset}{reg_layout}.{compute_suffix}, tce_a_desc.x0y1.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(tce_reg_m_offset)}, _, {conv_param}')
    rst.append(f'[N---Dw--]		CTRL.NOP')
    rst.append(f'[N---Ds-S]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{tce_reg_m_offset+tce_reg_n_offset}{reg_layout}.{compute_suffix}, tce_a_desc.x0y1.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y1.{b_suffix}.{suffix_tce_b}, {tce_c_reg(tce_reg_m_offset+tce_reg_n_offset)}, _, {conv_param}')
  elif tce_reg_m_inst == 1 and tce_reg_n_inst == 2:
    rst.append(f'[Nw--DS--]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
    rst.append(f'[N---Dw--]		CTRL.NOP')
    rst.append(f'[N---Ds-S]		TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{tce_reg_n_offset}{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y1.{b_suffix}.{suffix_tce_b}, {tce_c_reg(tce_reg_n_offset)}, _, {conv_param}')
  elif tce_reg_m_inst == 2 and tce_reg_n_inst == 1:
    rst.append(f'[Nw--DS--]\t\tTCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
    rst.append(f'[N---Dw--]\t\tCTRL.NOP')
    rst.append(f'[N---Ds-S]\t\tTCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{tce_reg_m_offset}{reg_layout}.{compute_suffix}, tce_a_desc.x0y1.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(tce_reg_m_offset)}, _, {conv_param}')
  else:
    assert tce_reg_m_inst == 1 and tce_reg_n_inst == 1
    if nr_n_block_unalign and nr_n_squad > 1:
      rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_n_idx.s32, ConstI{nr_n_squad-1}.s32')
      rst.append(f'[Nw--Ds-S]	P0	TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
      rst.append(f'[Nw--Ds-S]	!P0	TCE.SQMMA.M{tce_m_block}N{tce_n1_block_sqmma}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
    elif nr_m_block_unalign and nr_m_squad > 1:
      rst.append(f'[Nsw-D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
      rst.append(f'[Nw--Ds-S]	P0	TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
      rst.append(f'[Nw--Ds-S]	!P0	TCE.SQMMA.M{tce_m1_block_sqmma}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
    else:
      rst.append(f'[Nw--Ds-S]	   TCE.SQMMA.M{tce_m_block}N{tce_n_block}K{nr_k_block} rst{reg_layout}.{compute_suffix}, tce_a_desc.x0y0.{a_suffix}.{suffix_tce_a}, tce_b_desc.x0y0.{b_suffix}.{suffix_tce_b}, {tce_c_reg(0)}, _, {conv_param}')
  need_arrive = (not scale_dual_buffer) or dual_buffer_stage == 2
  if need_arrive:
    if use_chain_mode:
      if mu_arch == MuArch.PH1S:
        rst.append(f'[N---D--w]		CTRL.NOP')
        rst.append(f'[Nsw-D---]		ASYNC.ARRIVE _, chain_arrive_bar_id')
      else:
        rst.append(f'[Ns--D---]		INT.ADD.TL.TRB temp_s0.s32, squad_idx_wait_flag.u8.e0, ConstI{chain_bar_base+1}.s32, ConstI{chain_bar_base}.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E1')
        Dfence = 'w--' if tceNfence else '--w'
        rst.append(f'[N---D{Dfence}]		CTRL.NOP')
        rst.append(f'[Nsw-D---]		ASYNC.ARRIVE phase_id, temp_s0')
    else:
      rst.append(f'[N---D--w]		CTRL.NOP')

  if ph1s_mx_scale:
    if mxs_ld_opt:
      rst.append(f'[N---D---]		INT.ADD s_mxs_scale_k_idx_pre.s32, ConstI{delta_mxs_k_pre}.s32, s_mxs_scale_k_idx_pre.s32')
      rst.append(f'[N-s-D---]		INT.ADD s_mxs_scale_k_idx.s32, ConstI{delta_mxs_k}.s32, s_mxs_scale_k_idx.s32')
    else:
      rst.append(f'[N-s-D---]		INT.ADD s_mxs_scale_k_idx.s32, ConstI{nr_k_block}.s32, s_mxs_scale_k_idx.s32')
    ab_mxs_ld(rst)


def one_loop_code(rst, zero_c=False, loop_name=None, loadz_in_mainloop=None, store_in_mainloop=None):
  first_tce = zero_c
  if loop_name != None:
    rst.append(f'{loop_name}:')
  if (block_group_quant_mode_ph1 or block_group_quant_mode_ph1s) and not mx3_bscale_e8m0:
    scale_ab_load(rst, "INIT") if loop_name == None else scale_ab_load(rst, loop_name)
  if scale_dual_buffer:
    tce_sqmma_code(rst, first_tce=True, dual_buffer_stage=1, prefix=loop_name)
    scale_ab_mul(rst, first_tce=True, prefix="INIT" if loop_name == None else loop_name, dual_buffer_stage=1)
    tce_sqmma_code(rst, first_tce=True, dual_buffer_stage=2, prefix=loop_name)
  else:
    tce_sqmma_code(rst, first_tce=first_tce, prefix=loop_name)
  if not scale_dual_buffer and (block_group_quant_mode_ph1 or block_group_quant_mode_ph1s) and not mx3_bscale_e8m0 and nr_n_block_unalign:
    scale_ab_mul(rst, first_tce=first_tce, prefix="INIT") if loop_name == None else scale_ab_mul(rst, first_tce=first_tce, prefix=loop_name)
  if loadz_in_mainloop is not None:
    loadz_in_mainloop(rst)
  if store_in_mainloop is not None:
    store_in_mainloop(rst)

  rst.append(f'[N-s-D---]		INT.ADD.TL.TRB tce_buffer_id.s32, ConstI1.s32, tce_buffer_id.s32, ConstI0.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E0, TST_PWEN=1')
  if use_chain_mode:
    rst.append(f'[N---D---]		BIT.LUT.XOR chain_phase_id, chain_phase_id, ConstI1')
  rst.append(f'[Nws-D---]	!P0	BIT.LUT.XOR buffer_phase_id, buffer_phase_id, ConstI1')
  rst.append(f'[Nw-wD---]		INT.MADD tce_a_desc.s32, ConstI{ab_buffer_size}.s32, tce_a_desc_base.s32, tce_buffer_id.s32')
  rst.append(f'[N---D---]		INT.MADD tce_b_desc.s32, ConstI{ab_buffer_size}.s32, tce_b_desc_base.s32, tce_buffer_id.s32')

  tme_prefix = '' if loop_name == None else loop_name
  tme_load(rst, prefix=tme_prefix, inline_tme_blk_update=loop_name != None)
  if scale_dual_buffer:
    scale_ab_mul(rst, first_tce=first_tce, prefix="INIT" if loop_name == None else loop_name, dual_buffer_stage=2)
    pass
  elif (block_group_quant_mode_ph1 or block_group_quant_mode_ph1s) and not mx3_bscale_e8m0 and not nr_n_block_unalign:
    scale_ab_mul(rst, first_tce=first_tce, prefix="INIT") if loop_name == None else scale_ab_mul(rst, first_tce=first_tce, prefix=loop_name)
    pass

  if loop_name != None:
    rst.append(f'[Nws-D---]		INT.ADD.TG.PW remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32, ConstI0.s32, ConstI0.s32.RHS_E0')
    if mx3_bscale_e8m0:
      rst.append(f'[N---D---]		INT.ADD scale_b_load_offset_next.s32, scale_b_load_offset_next.s32, ConstI{nr_k_block // 32}.s32')
    rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, {loop_name}')

def gen_load_vec(nr_m_squad, nr_n_squad):
    nr_tme_a = nr_m_squad
    nr_tme_b = nr_n_squad
    nr_squad = nr_m_squad * nr_n_squad
    count_down = [nr_tme_b] * nr_tme_a + [nr_tme_a] * nr_tme_b
    vec = []
    for i in range(nr_squad):
        squad_id = i
        mid = squad_id // nr_n_squad
        nid = squad_id % nr_n_squad
        nid_count_idx = nid+nr_tme_a
        count_down[mid] -= 1
        count_down[nid_count_idx] -= 1
        if count_down[mid] == 0:
            vec.append(mid+1)
        else:
            vec.append(0)
        if count_down[nid_count_idx] == 0:
            vec.append(nid_count_idx+1)
        else:
            vec.append(0)
    return vec

def init_tme_bar_wait(rst):
  rst.append(f'[Nws-D---]		BIT.LUT.AND.TZ p0, ConstI2, warp_idx')
  rst.append(f'[N---D---]		INT.ADD temp_s0.s32, squad_m_idx.s32, ConstI{buffer_bar_base}.s32')
  rst.append(f'[Ns--D---]		INT.ADD temp_s1.s32, squad_n_idx.s32, ConstI{buffer_bar_base+nr_tme_a}.s32')
  rst.append(f'[Nsw-D---]	P0	INT.ADD.0B0010 squad_idx_wait_flag.u8, temp_s0.U8.E0, ConstI0.U8.E0, squad_idx_wait_flag.U8.BYP0, C0')
  rst.append(f'[Nsw-D---]	!P0	INT.ADD.0B0010 squad_idx_wait_flag.u8, temp_s1.U8.E0, ConstI0.U8.E0, squad_idx_wait_flag.U8.BYP0, C0')
  rst.append(f'[Nsw-D---]		INT.ADD.0B0100 squad_idx_wait_flag.u8, ConstI{buffer_bar_base-1}.u32, iconst_nr_buffer_bar_base_flag.u8.e2, squad_idx_wait_flag.U8.BYP0, C0')


rst = []
if not skip_gen_kernel:

  load_swizzle_line_sz_a = 256
  load_swizzle_sector_sz_a = TCE.swizzle_pattern_get(trans_a, a_dtype)
  load_swizzle_stride_a = 256

  load_swizzle_line_sz_b = 256
  load_swizzle_sector_sz_b = TCE.swizzle_pattern_get(not trans_b, b_dtype)
  load_swizzle_stride_b = 256
  tce_load_sg_a = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_a}B']
  tce_load_sg_b = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_b}B']
  tme_load_sg_a = f'SG_{load_swizzle_sector_sz_a}B'
  tme_load_ss_a = f'SS_{load_swizzle_stride_a}B'
  tme_load_sl_a = f'SL_{load_swizzle_line_sz_a}B'
  tme_load_sg_b = f'SG_{load_swizzle_sector_sz_b}B'
  if is_w4a8_mode:
    tme_load_sg_b = f'SG_NONE'
  tme_load_ss_b = f'SS_{load_swizzle_stride_b}B'
  tme_load_sl_b = f'SL_{load_swizzle_line_sz_b}B'

  tme_n_block = nr_n_block * min(b_dtype.bits, 8) // 8 if online_reorder or not trans_b else nr_n_block
  tme_m_block = nr_m_block * min(a_dtype.bits, 8) // 8 if trans_a else nr_m_block
  ### NOTE: use shmem sync fence for TCE sync all warps
  rst.append(f'[N---D---]		CTRL.SETIPFMODE 3')
  rst.append(f'[N---D---]		BIT.ROT.LSR squad_idx_wait_flag, ConstI7, threadIdx_x')
  rst.append(f'[N---D---]		BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
  rst.append(f'[Ns--D---]		BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')
  if slice_k:
    # slice_k currently only supports expansion from a single squad
    rst.append(f'[Ns--D---]		BIT.LUT.AND warp_idx, ConstI3, warp_idx')
  rst.append(f'[N---D---]		FOP.MOV buffer_phase_id, ConstI0')
  if use_chain_mode:
    rst.append(f'[N---D---]		FOP.MOV chain_phase_id, ConstI0')
  if group_gemm_mode == 6:
    rst.append(f'[N---D---]   FOP.MOV group_id, ConstI0')
    rst.append(f'[N---D---]   FOP.MOV base_k_idx, ConstI0')
    rst.append(f'[N---D---]   FOP.MOV base_k_idx_tme, ConstI0')
    group_id_tme_init_fence = '-' if mu_arch == MuArch.PH1 else 's'
    rst.append(f'[N{group_id_tme_init_fence}--D---]   FOP.MOV group_id_tme, ConstI0')
  if group_gemm_mode in (1, 4, 5):
    rst.append(f'[N---D---]		FOP.MOV group_id, ConstI0')
    rst.append(f'[N---D---]		FOP.MOV group_id_tme, ConstI0')
    rst.append(f'[N---D---]		FOP.MOV current_m_block_cumsum, ConstI0')
    if ph1s_mxs_mgroup_gemm and a_quant_mode == 3:
      rst.append(f'[N---D---]		FOP.MOV scale_a_m_block_cum, ConstI0')
  if group_gemm_mode == 1:
    rst.append(f'[N---D---]		FOP.MOV base_m_idx, ConstI0')
    rst.append(f'[N---D---]		FOP.MOV base_m_idx_tme, ConstI0')
  elif group_gemm_mode == 3:
    rst.append(f'[N---D---]		FOP.MOV group_id, ConstI0')
  rst.append(f'[N---D---]		FOP.MOV iconst_nr_buffer_bar_base_flag, ConstI{(buffer_bar_base << 8) + nr_buffer}')
  if store_in_nxt_loop:
    rst.append(f'[N---D---]		FOP.MOV temp_store_cnt, ConstI999')
  rst.append(f'[N---D---]		FOP.MOV tme_buffer_id, ConstI0')
  rst.append(f'[Ns--D---]		FOP.MOV tce_buffer_id, ConstI0')
  fc = AutoNFence('sw')
  if persistence_mode:
    ## NOTE: do not support splitk now
    rst.append(f'[N---D--o]		LMA.RD.BST1 blockidx_xy, LM[0*1+blockIdx_x].U32, 4')
    if no_batch_split_epi or group_gemm_mode in (1, 3, 4, 5):
      rst.append(f'[Ns--D---]		FOP.MOV blockidx_xyz_tme, blockidx_xy')
    else:
      rst.append(f'[N---D---]		FOP.MOV blockidx_xyz, blockidx_xy')
      rst.append(f'[Ns--D---]		FOP.MOV blockidx_xyz_tme, blockidx_xy')
      if group_gemm_mode == 6:
        pass
      elif group_gemm_mode == 2:
        rst.extend(fast_divmod('group_id', 'blockidx_xy', 'blockidx_xyz', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
      else:
        rst.extend(fast_divmod('bidz', 'blockidx_xy', 'blockidx_xyz', 'fast_xytile_ori', 'fast_xytile_mul', 'fast_xytile_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
        rst.extend(fast_divmod('split_k_id', 'batch_id', 'bidz', 'fast_batch_ori', 'fast_batch_mul', 'fast_batch_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
  else:
    rst.append(f'[N---D--s]		LMA.RD.BST1 bidx, LM[0*1+blockIdx_x].U32, 4')
    rst.append(f'[N---D--s]		LMA.RD.BST1 bidy, LM[0*1+blockIdx_y].U32, 4')
    if group_gemm_mode in (1, 3, 4, 5):
      rst.append(f'[N---D--w]		CTRL.NOP')
    elif group_gemm_mode in (2,) or (group_gemm_mode == 6 and not persistence_mode):
      rst.append(f'[Nw--D--o]		LMA.RD.BST1 group_id, LM[0*1+blockIdx_z].U32, 4')
    else:
      rst.append(f'[N---D--o]		LMA.RD.BST1 bidz, LM[0*1+blockIdx_z].U32, 4')
    if not (no_batch_split_epi or group_gemm_mode != 0):
      rst.extend(fast_divmod('split_k_id', 'batch_id', 'bidz', 'fast_batch_ori', 'fast_batch_mul', 'fast_batch_sft', fc, arch=MuArch.PH1, asm_mode=asm_mode, temp_div='temp_s'))
    rst.append(f'[Ns--D---]		INT.MADD blockidx_xy.s32, gridDim_x.s32, bidx.s32, bidy.s32')
  blk_swizzle(rst, xyz_reg='blockidx_xyz' if group_gemm_mode == 6 else 'blockidx_xy', bench_blk_swizzle=bench_blk_swizzle)
  rst.append(';early end code')
  if group_gemm_mode in (1, 4, 5):
    rst.append(f'[NwwsD---]		INT.BYP.TGE p0, group_id.s32, nr_group.s32')
    rst.append(f'[Nww-D---]		FOP.MOV group_id_tme, group_id')
    if group_gemm_mode == 1:
      rst.append(f'[N---D---]   FOP.MOV base_m_idx_tme, base_m_idx')
    rst.append(f'[N-s-D---]		FOP.MOV current_m_block_cumsum_tme, current_m_block_cumsum')
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T _, GLOBAL_CODE_END_FINAL')
  if group_gemm_mode == 6:
    rst.append(f'[Nsw-D---]		INT.BYP.TGE p0, group_id.s32, nr_group.s32')
    rst.append(f'[Nws-D---]		FOP.MOV group_id_tme, group_id')
    #rst.append(f'[Ns--D---]		FOP.MOV base_k_idx_tme, base_k_idx')
    rst.append(f'[NwwwD---]		CTRL.BR.ANYP0T _, GLOBAL_CODE_END_FINAL')


  # debug_code(rst, 'a_rst', 4, use_temp=True)
  if dead_loop >= 0:
    rst.append(f'[Ns--D---]		FOP.MOV dead_loop_cnt, ConstI{dead_loop}')
    rst.append(f'DEAD_LOOP_START:')
  if tme_load_early:
    # warp0 only load A, warp 2 only load B, warp1/warp3 enable for tf32
    # tme_load_flag used to store buffer bar id, zero for no load,
    # magic low bit for A, high bit for B
    rst.append(f'[Ns--D---]		BIT.AND.LSR temp_s0, ConstI1, ConstI15, warp_idx')
    rst.append(f'[Ns--D---]		INT.MUL temp_s0.s32, ConstI4.s32, temp_s0.s32')
    if nr_squad > 4:
      magic_vec = gen_load_vec(nr_m_squad, nr_n_squad)
      magic_num = get_map_magic_u(magic_vec[:8], num_bit=4)
      magic_num2 = get_map_magic_u(magic_vec[8:], num_bit=4)
      rst.append(f'[Ns--D---]		BIT.ROT.LSR.TZ p0, ConstI4, warp_idx')
      rst.append(f'[Ns--D---]		INT.BYP.PRB temp_s1.s32, ConstI{magic_num}.s32, ConstI{magic_num2}[0].s32.BYP0, p0')
      if tme_warp_used_a == 1 and tme_warp_used_b == 1:
        rst.append(f'[Nws-D---]                BIT.LUT.AND.TNZ p0, ConstI1, warp_idx')
      elif tme_warp_used_a == 1:
        # mask warp 1/5/9/13
        rst.append(f'[Nws-D---]                BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI1, warp_idx')
      elif tme_warp_used_b == 1:
        # mask warp 3/7/11/15
        rst.append(f'[Nws-D---]                BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI3, warp_idx')
      rst.append(f'[Ns--D---]		BIT.ROT.LSR temp_s0, temp_s0, temp_s1')
      rst.append(f'[Ns--D---]		BIT.LUT.AND temp_s0, temp_s0, ConstI{0xf}')
      rst.append(f'[Ns--D---] INT.ADD.0B0100 iconst_nr_buffer_bar_base_flag.u8, temp_s0.U8.E0, ConstI0.U8.E0, iconst_nr_buffer_bar_base_flag.U8.BYP0, C0')
    else:
      magic_vec = gen_load_vec(nr_m_squad, nr_n_squad)
      magic_num = get_map_magic_u(magic_vec[:8], num_bit=4)
      if tme_warp_used_a == 1 and tme_warp_used_b == 1:
        rst.append(f'[N-s-D---]                BIT.LUT.AND.TNZ p0, ConstI1, warp_idx')
      elif tme_warp_used_a == 1:
        # mask warp 1/5/9/13
        rst.append(f'[N-s-D---]                BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI1, warp_idx')
      elif tme_warp_used_b == 1:
        # mask warp 3/7/11/15
        rst.append(f'[N-s-D---]                BIT.LUT.AND.XOR.TZ p0, ConstI3, ConstI3, warp_idx')
      rst.append(f'[Ns--D---]		BIT.ROT.LSR temp_s0, temp_s0, ConstI{magic_num}')
      rst.append(f'[Ns--D---]		BIT.LUT.AND temp_s0, temp_s0, ConstI{0xf}')
      rst.append(f'[Ns--D---] INT.ADD.0B0100 iconst_nr_buffer_bar_base_flag.u8, temp_s0.U8.E0, ConstI0.U8.E0, iconst_nr_buffer_bar_base_flag.U8.BYP0, C0')
    if tme_warp_used_a == 1 or tme_warp_used_b == 1:
      rst.append(f'[Nsw-D---]	P0	BIT.LUT.AND iconst_nr_buffer_bar_base_flag, iconst_nr_buffer_bar_base_flag, ConstI{0xff00ffff}')

    # debug_code(rst, 'tme_load_flag', 1, use_temp=True)
  init_tme(rst, suffix='0')
  update_sts(rst)
  # debug_code(rst, 'tile_x_idxs', 3, use_blk_xyz=True, use_temp=True)
  # debug_code(rst, 'a_rst', 4, use_blk_xyz=True)
  # debug_code(rst, 'sts_x_idx', 1, use_temp=True)
  # debug_code(rst, 'batch_id', 1)
  # fill_shmem(rst, 'tile_a_idxs[0]', 2)
  rst.append(f'[Nws-D---]		INT.BYP.TE p0, ConstI0.s32, threadIdx_x.s32')
  for bar_id in range(1, buffer_bar_base+nr_buffer_bar):
    fence = 'ww' if bar_id == 1 else '--'
    fence = 's-' if bar_id == buffer_bar_base+nr_buffer_bar - 1 else fence
    if bar_id < buffer_bar_base:
      rst.append(f'[N{fence}-D---]	P0	ASYNC.INIT_ARRIVAL {bar_id}, 4, 0')
    else:
      if ((bar_id - buffer_bar_base) % nr_tme_a_b < nr_tme_a):
        rst.append(f'[N{fence}-D---]   P0      ASYNC.INIT_ARRIVAL {bar_id}, {tme_warp_used_a}, 0')
      else:
        rst.append(f'[N{fence}-D---]   P0      ASYNC.INIT_ARRIVAL {bar_id}, {tme_warp_used_b}, 0')
  ## NOTE: this sync for all warp read blockidx, make sure async bar is ready
  rst.append(f'[Ns--D---]		ASYNC.SYNC')

  if nr_n_squad == 1:
    if slice_k:
      rst.append(f'[Nw--D---]		FOP.MOV squad_m_idx, ConstI0')
      rst.append(f'[Ns--D---]		FOP.MOV squad_n_idx, ConstI0')
    else:
      rst.append(f'[Nw--D---]		FOP.MOV squad_m_idx, squad_idx_wait_flag')
      rst.append(f'[Ns--D---]		FOP.MOV squad_n_idx, ConstI0')
  else:
    nr_n_squad_fast = get_fast_divmod_args(nr_n_squad)
    rst.extend(fast_divmod('squad_m_idx', 'squad_n_idx', 'squad_idx_wait_flag', f'ConstI{nr_n_squad}', f'ConstI{nr_n_squad_fast[0]}', f'ConstI{nr_n_squad_fast[1]}', fc, arch=MuArch.PH1, asm_mode=asm_mode, divisor_no_one=True, temp_div='temp_s'))

  if merge_tme_wait:
    init_tme_bar_wait(rst)

  for i in range(nr_preload_buffer):
    tme_load(rst, prefix=f'LABEL_TMEPRE_{i}')


  if use_chain_mode:
    rst.append(f'[Nws-D---]		INT.BYP.TE p0, squad_idx_wait_flag.u8.e0, ConstI0.s32')
    rst.append(f'[Ns--D---]		INT.ADD temp_s0.s32, squad_idx_wait_flag.u8.e0, ConstI1.s32')
    rst.append(f'[Nsw-D---]	P0	ASYNC.ARRIVE phase_id, temp_s0')

  if ph1s_mx_scale > 0:
    if ph1s_mxs_mgroup_gemm:
      ab_mxs_ld_baseoffset_calc(rst)
      ab_mxs_ld(rst)
    else:
      rst.append(f'[N---D---]	    INT.MUL s_mxs_a_stride.s32, scale_a_m.s32, ConstI{a_mxs_ld_k_stride}.s32')
      rst.append(f'[Ns--D---]	    INT.MUL s_mxs_b_stride.s32, scale_b_n.s32, ConstI{b_mxs_ld_k_stride}.s32')
      ab_mxs_ld_baseoffset_calc(rst)
      ab_mxs_ld(rst)


  if mu_arch == MuArch.PH1S:
    rst.append(f'[Nww-D---]		INT.ADD.TL.TRB chain_arrive_bar_id.s32, squad_idx_wait_flag.u8.e0, ConstI2.s32, ConstI1.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E1')
    rst.append(f'[Nsw-D---]		INT.ADD chain_bar_id.s32, squad_idx_wait_flag.u8.e0, ConstI{chain_bar_base}.s32')


  output_offset_calc(rst, squad_m_block, squad_n_block, sqmma_m_block, sqmma_n_block, output_pack_elem, input_c_dtype_size, is_output_offset_trans)


  tce_a_init = TCE.tce_lms_desc(lm_a_base, lda_block*a_dtype.bits//8, tce_load_sg_a, arch=mu_arch)
  if ph1s_mx_scale and mx_scale == 2:
    tce_b_init = TCE.tce_lms_desc(lm_b_base, ldb_block*b_dtype.bits//8, tce_load_sg_b, arch=mu_arch, nvf4=TCE.NVF4SharedScale.NVF4)
  else:
    tce_b_init = TCE.tce_lms_desc(lm_b_base, ldb_block*b_dtype.bits//8, tce_load_sg_b, arch=mu_arch)

  if is_w4a8_mode:
    tce_b_init = TCE.tce_lms_desc(lm_b_w4a8_base, ldb_block, tce_load_sg_b, arch=mu_arch)
    # lds_n = tid_in_squad % w4a8_thread_per_row
    # lds_k = tid_in_squad // w4a8_thread_per_row
    # lds_offset = lds_k * w4a8_nr_row_bytes + lds_n * w4a8_lds_byte
    # sts_offset = lds_k * w4a8_nr_row_bytes * 2 + lds_n * w4a8_lds_byte * 2
    # sts_offset = swizzle(sts_offset)
    yyy, sft = TCE.get_tce_swizzle_functor(False, Dtype.fp8_e4m3)

    rst.append(f'[Ns--D---]		BIT.LUT.AND init_tid_in_squad, ConstI127, threadIdx_x')
    rst.append(f'[Nw--D---]		BIT.LUT.AND init_lds_n, ConstI{w4a8_thread_per_row-1}, init_tid_in_squad')
    rst.append(f'[Ns--D---]		BIT.ROT.LSR init_lds_k, ConstI{lg_w4a8_thread_per_row}, init_tid_in_squad')
    rst.append(f'[Nw--D---]		INT.MUL lds_offset_base.s32, ConstI{w4a8_nr_row_bytes}.s32, init_lds_k.s32')
    rst.append(f'[Ns--D---]		INT.MUL init_temp0.s32, ConstI{w4a8_lds_byte}.s32, init_lds_n.s32')
    rst.append(f'[Nws-D---]		INT.ADD lds_offset_base.s32, init_temp0.s32, lds_offset_base.s32')

    rst.append(f'[Nsw-D---]		INT.MUL sts_offset_base0.s32, lds_offset_base.s32, ConstI2.s32')
    rst.append(f'[Nws-D---]		INT.ADD sts_offset_base1.s32, ConstI2048.s32, sts_offset_base0.s32')
    if nr_n_squad > 1:
      rst.append(f'[Nww-D---]		INT.MADD lds_offset_base.s32, ConstI{nr_k_block*squad_n_block//2}.s32, lds_offset_base.s32, squad_n_idx.s32')
      rst.append(f'[N---D---]		INT.MADD sts_offset_base0.s32, ConstI{nr_k_block*squad_n_block}.s32, sts_offset_base0.s32, squad_n_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD sts_offset_base1.s32, ConstI{nr_k_block*squad_n_block}.s32, sts_offset_base1.s32, squad_n_idx.s32')

    swizzle_functor(rst, 'sts_offset_base0', f'ConstI{yyy}', f'ConstI{sft}', 'init_temp[0]', [f'[N{fc()}-D---]', f'[N{fc()}-D---]'])
    swizzle_functor(rst, 'sts_offset_base1', f'ConstI{yyy}', f'ConstI{sft}', 'init_temp[0]', [f'[N{fc()}-D---]', f'[N{fc()}-D---]'])
    # debug_code(rst, 'sts_offset0', 2, use_blk_xyz=True)

  rst.append('PERSISTENCE_LOOP:')
  if is_nsplit_4bit_mode:
    # Wait for the previous tile's epilogue LSU reads before R22-R31 are
    # reused as the 4-bit-B conversion offsets for the next persistent tile.
    rst.append('[N---Dw--]\t\tCTRL.NOP')
  if is_nsplit_4bit_mode and persistence_mode:
    # Persistence re-init: init_tid_in_squad / init_lds_* / lds_offset_base /
    # sts_offset_base{0,1} are the fp4->fp8 conversion LM read/write offsets.
    # They were computed once in the prologue, but their registers (R22-31) alias
    # the epilogue output-store scratch, so tile0's store clobbers them and the
    # reused CTA converts tile1's B at stale offsets. Recompute from threadIdx_x.
    rst.append(f'[Ns--D---]		BIT.LUT.AND init_tid_in_squad, ConstI127, threadIdx_x')
    rst.append(f'[Nw--D---]		BIT.LUT.AND init_lds_n, ConstI{w4a8_thread_per_row-1}, init_tid_in_squad')
    rst.append(f'[Ns--D---]		BIT.ROT.LSR init_lds_k, ConstI{lg_w4a8_thread_per_row}, init_tid_in_squad')
    rst.append(f'[Nw--D---]		INT.MUL lds_offset_base.s32, ConstI{w4a8_nr_row_bytes}.s32, init_lds_k.s32')
    rst.append(f'[Ns--D---]		INT.MUL init_temp0.s32, ConstI{w4a8_lds_byte}.s32, init_lds_n.s32')
    rst.append(f'[Nws-D---]		INT.ADD lds_offset_base.s32, init_temp0.s32, lds_offset_base.s32')
    rst.append(f'[Nsw-D---]		INT.MUL sts_offset_base0.s32, lds_offset_base.s32, ConstI2.s32')
    rst.append(f'[Nws-D---]		INT.ADD sts_offset_base1.s32, ConstI2048.s32, sts_offset_base0.s32')
    if nr_n_squad > 1:
      rst.append(f'[Nww-D---]		INT.MADD lds_offset_base.s32, ConstI{nr_k_block*squad_n_block//2}.s32, lds_offset_base.s32, squad_n_idx.s32')
      rst.append(f'[N---D---]		INT.MADD sts_offset_base0.s32, ConstI{nr_k_block*squad_n_block}.s32, sts_offset_base0.s32, squad_n_idx.s32')
      rst.append(f'[Ns--D---]		INT.MADD sts_offset_base1.s32, ConstI{nr_k_block*squad_n_block}.s32, sts_offset_base1.s32, squad_n_idx.s32')
    swizzle_functor(rst, 'sts_offset_base0', f'ConstI{yyy}', f'ConstI{sft}', 'init_temp[0]', [f'[N{fc()}-D---]', f'[N{fc()}-D---]'])
    swizzle_functor(rst, 'sts_offset_base1', f'ConstI{yyy}', f'ConstI{sft}', 'init_temp[0]', [f'[N{fc()}-D---]', f'[N{fc()}-D---]'])
  if mx3_bscale_e8m0:
    assert group_gemm_mode in (1, 3, 4, 5), "mx_scale 3 bscale conversion currently supports group-m modes"
    rst.append(f'[Nws-D---]\t\tINT.MUL scale_b_load_offset_next.s32, batch_stride_scale_b.s32, group_id.s32')
    rst.append(f'[Nws-D---]\t\tBIT.LUT.AND init_lds_n, ConstI7, init_tid_in_squad')
    rst.append(f'[Ns--D---]\t\tBIT.ROT.LSR init_lds_k, ConstI3, init_tid_in_squad')
    rst.append(f'[Nws-D---]\t\tINT.MADD scale_b_n_idx.s32, ConstI{squad_n_block}.s32, init_lds_k.s32, squad_n_idx.s32')
    rst.append(f'[Nsw-D---]\t\tINT.ADD scale_b_n_idx.s32, scale_b_n_idx.s32, mx3_saved_tile_n.s32')
    rst.append(f'[Nsw-D---]\t\tINT.MADD scale_b_load_offset_next.s32, scale_b_k.s32, scale_b_load_offset_next.s32, scale_b_n_idx.s32')
    rst.append(f'[Ns--D---]\t\tBIT.ROT.LSR scale_b_load_stride, ConstI1, init_lds_n')
    rst.append(f'[Nws-D---]\t\tINT.ADD scale_b_load_offset_next.s32, scale_b_load_offset_next.s32, scale_b_load_stride.s32')
    # Wait NDF1 before overwriting R162, set NDF0 for the new BIT result,
    # then drain it immediately so the later LSU reads a completed stride.
    rst.append(f'[Nsw-D---]\t\tBIT.ROT.LSL scale_b_load_stride, ConstI4, scale_b_k')
    rst.append(f'[Nw--D---]\t\tCTRL.NOP')

  if (block_group_quant_mode_ph1 or block_group_quant_mode_ph1s) and not mx3_bscale_e8m0:
    scale_ab_load_init(rst)
  if trans_a and nr_m_block_unalign:
    tce_a1_init = TCE.tce_lms_desc(lm_a_base, tce_m1_block*a_dtype.bits//8, tce_load_sg_a, arch=mu_arch)
    rst.append(f'[Nws-D---]		INT.BYP.TL p0, squad_m_idx.s32, ConstI{nr_m_squad-1}.s32')
    rst.append(f'[Nsw-D---]	P0	INT.MADD tce_a_desc_base.s32, ConstI{squad_m_block * nr_k_block * a_dtype.bits // 8}.s32, ConstI{tce_a_init}.s32, squad_m_idx.s32')
    rst.append(f'[Nsw-D---]	!P0	INT.MADD tce_a_desc_base.s32, ConstI{squad_m_block * nr_k_block * a_dtype.bits // 8}.s32, ConstI{tce_a1_init}.s32, squad_m_idx.s32')
  else:
    rst.append(f'[Nsw-D---]		INT.MADD tce_a_desc_base.s32, ConstI{slice_k_factor * squad_m_block * nr_k_block * a_dtype.bits // 8}.s32, ConstI{tce_a_init}.s32, squad_m_idx.s32')
    if slice_k:
      rst.append(f'[Nw--D---]		INT.MADD tce_a_desc_base.s32, ConstI{shmem_a_size_wo_slicek}.s32, tce_a_desc_base.s32, squad_idx_wait_flag.u8.e0')
  if not trans_b and nr_n_block_unalign:
    tce_b1_init = TCE.tce_lms_desc(lm_b_base, tce_n1_block*b_dtype.bits//8, tce_load_sg_b, arch=mu_arch)
    rst.append(f'[Nws-D---]		INT.BYP.TL p0, squad_n_idx.s32, ConstI{nr_n_squad-1}.s32')
    rst.append(f'[Nsw-D---]	P0	INT.MADD tce_b_desc_base.s32, ConstI{tce_b_desc_stride}.s32, ConstI{tce_b_init}.s32, squad_n_idx.s32')
    rst.append(f'[Nsw-D---]	!P0	INT.MADD tce_b_desc_base.s32, ConstI{tce_b_desc_stride}.s32, ConstI{tce_b1_init}.s32, squad_n_idx.s32')
  else:
    rst.append(f'[Ns--D---]		INT.MADD tce_b_desc_base.s32, ConstI{slice_k_factor * tce_b_desc_stride}.s32, ConstI{tce_b_init}.s32, squad_n_idx.s32')
    if slice_k:
      rst.append(f'[Ns--D---]		INT.MADD tce_b_desc_base.s32, ConstI{shmem_b_size_wo_slicek}.s32, tce_b_desc_base.s32, squad_idx_wait_flag.u8.e0')

  rst.append(f'[Nw--D---]		INT.MADD tce_a_desc.s32, ConstI{ab_buffer_size}.s32, tce_a_desc_base.s32, tce_buffer_id.s32')
  rst.append(f'[Ns--D---]		INT.MADD tce_b_desc.s32, ConstI{ab_buffer_size}.s32, tce_b_desc_base.s32, tce_buffer_id.s32')

  if preloadz:
    nid_config_bst = reg_n_block * 2 // output_pack_elem
    max_nid_config_bst = 16
    nid_config_bst_slice = min(max_nid_config_bst, nid_config_bst)
    load_beta_code(rst, reg_m_block, reg_n_block, nr_k_block, squad_m_block, squad_n_block, sqmma_m_block, sqmma_n_block, output_pack_elem, c_dtype, input_c_dtype_size, nid_config_bst, nid_config_bst_slice,  conv_mode=False, mu_arch=mu_arch, preload=True, nr_m_block=nr_m_block, nr_m_block_unalign=nr_m_block_unalign, scale_dual_buffer=scale_dual_buffer)

  loadz_in_mainloop = None
  init_ldz_code = []
  if mainloop_ldz:
    nid_config_bst = reg_n_block * 2 // output_pack_elem
    max_nid_config_bst = 16
    nid_config_bst_slice = min(max_nid_config_bst, nid_config_bst)
    loadz_in_mainloop = load_beta_code(init_ldz_code, reg_m_block, reg_n_block, nr_k_block, squad_m_block, squad_n_block, sqmma_m_block, sqmma_n_block, output_pack_elem, c_dtype, input_c_dtype_size, nid_config_bst, nid_config_bst_slice,  conv_mode=False,  mu_arch=mu_arch, mainloop_load=True, no_batch_split_epi=no_batch_split_epi, gmm_mode=group_gemm_mode, nr_m_block=nr_m_block, nr_m_block_unalign=nr_m_block_unalign, scale_dual_buffer=scale_dual_buffer)
    pass


  # debug_code(rst, 'base_m_idx', 1, use_blk_xyz=True)
  # debug_code(rst, 'split_k_id', 1, use_blk_xyz=True, use_temp=True, condition=3)
  one_loop_code(rst, zero_c=True) #有一个优化，第一次循环不用dualbuffer，还能剩下寄存器清零的指令

  rst.extend(init_ldz_code)
  if persistence_mode and no_batch_split_epi:
    pre_update_blkid_for_persistence_no_batch_split_epi(rst)
  # debug_code(rst, 'tme_buffer_id', 1, use_blk_xyz=True, use_temp=True)
  rst.append(f'[Nws-D---]		INT.BYP.TG p0, remain_k.s32, ConstI0.s32')
  rst.append(f'[N-w-D---]		CTRL.BR.ALLP0F _, END_LOOP')

  rst.append(f'[Nws-D---]		INT.ADD.TG.PW remain_k.s32, remain_k.s32, ConstI{nr_k_block}.neg.s32, ConstI0.s32, ConstI0.s32.RHS_E0')
  if mx3_bscale_e8m0:
    rst.append(f'[N---D---]		INT.ADD scale_b_load_offset_next.s32, scale_b_load_offset_next.s32, ConstI{nr_k_block // 32}.s32')
  rst.append(f'[N-w-D---]		CTRL.BR.ALLP0F _, LAST_LOOP')

  mainloop_store_func = None
  if store_in_nxt_loop:
    mainloop_store_func = store_in_next_mainloop(rst, output_pack_elem, c_dtype, reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block, nid_offset_list, dma_offset_stride, conv_mode=False, arch=mu_arch, store_in_main_loop=True, debug_code=debug_code, nr_store_reg=loop_store_reg, group_gemm_mode=group_gemm_mode)
    pass
  one_loop_code(rst, zero_c=False, loop_name='MAIN_LOOP', loadz_in_mainloop=loadz_in_mainloop, store_in_mainloop=mainloop_store_func)

  rst.append(f'LAST_LOOP:')
  if store_in_nxt_loop:
    mainloop_store_func(rst, fix_next_store=True)
    rst.append(f'[N---D-w-]		CTRL.NOP')
    pass

  if scale_dual_buffer:
    scale_ab_load(rst, "LAST_LOOP")
    tce_sqmma_code(rst, first_tce=True, prefix="LAST_LOOP", dual_buffer_stage=1)
    scale_ab_mul(rst, first_tce=True, prefix="LAST_LOOP", dual_buffer_stage=1)
    tce_sqmma_code(rst, first_tce=True, prefix="LAST_LOOP", dual_buffer_stage=2)
  else:
    tce_sqmma_code(rst, prefix="LAST_LOOP")
  if persistence_mode:
    tme_load(rst, prefix=f'persistence_preload')
    rst.append(f'[Ns--D---]		INT.ADD.TL.TRB tce_buffer_id.s32, ConstI1.s32, tce_buffer_id.s32, ConstI0.s32.BYP0, iconst_nr_buffer_bar_base_flag.u8.RHS_E0, TST_PWEN=1')
    if use_chain_mode:
      rst.append(f'[N-s-D---]		BIT.LUT.XOR chain_phase_id, chain_phase_id, ConstI1')
    rst.append(f'[Ns--D---]	!P0	BIT.LUT.XOR buffer_phase_id, buffer_phase_id, ConstI1')
  if scale_dual_buffer:
    scale_ab_mul(rst, first_tce=True, prefix="LAST_LOOP", dual_buffer_stage=2)
  if (block_group_quant_mode_ph1 or block_group_quant_mode_ph1s) and not mx3_bscale_e8m0 and not scale_dual_buffer:
    scale_ab_mul(rst, last_loop=True, prefix='LAST_LOOP')
  ## NOTE: ADD LOAD TO LAST LOOP WHTEN PERSISTENCE ENABLE
  rst.append(f'END_LOOP:')

  if mx_scale > 0:
    rst.append(f'[N---D-w-]		CTRL.NOP')

  # debug_code(rst, 'rst', 4, use_blk_xyz=True, use_temp=False, condition=3)
  if dead_loop >= 0:
    rst.append(f'[NwwwDw-w]		CTRL.NOP')
    rst.append(f'[NwwwD---]		ASYNC.SYNC')
    rst.append(f'[N---D---]		FOP.MOV tme_buffer_id, ConstI1')
    rst.append(f'[Ns--D---]		FOP.MOV tce_buffer_id, ConstI1')
    if dead_loop == 0:
      rst.append(f'[Nww-D---]		CTRL.BR.ALWAYS _, DEAD_LOOP_START')
    else:
      rst.append(f'[Ns--D---]		INT.ADD dead_loop_cnt.s32, dead_loop_cnt.s32, ConstI1.neg.s32')
      rst.append(f'[Nws-D---]		INT.BYP.TG p0, dead_loop_cnt.s32, ConstI0.s32')
      rst.append(f'[Nww-D---]		CTRL.BR.ANYP0T _, DEAD_LOOP_START')

  if mainloop_ldz:
    loadz_in_mainloop(rst, tail_mode=True)
  persistence_func = persistence_helper if persistence_mode else None
  batch_reg_name = 'group_id' if group_gemm_mode in (2, 5, 6) else 'batch_id'
  epilog_bscale_dtype = Dtype.float if mx3_bscale_e8m0 else bscale_dtype
  epilog_use_bscale1 = mx3_bscale_e8m0
  epilog_bscale_group_offset = mx3_bscale_e8m0 and group_gemm_mode in (1, 3, 4)
  if mx3_bscale_e8m0:
    rst.append(f'[Ns--D---]\t\tFOP.MOV tile_n, mx3_saved_tile_n')
  if fast_per_channel:
    @CallingCounter
    def inline_lsu_end_func(rst, call_cnt=0):
      prefix=f'INLINE_GLOBAL_END{call_cnt}'
      global_code_end(rst, persistence_func=persistence_func, prefix=prefix, use_wgc_bar=True, arch=mu_arch, with_start_label=False)
    fast_per_channel_code(rst, output_pack_elem, c_dtype, reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block, nid_offset_list, dma_offset_stride, conv_mode=False, offline_reorder=offline_reorder, no_batch_split_epi=no_batch_split_epi, inline_code_end=inline_lsu_end_func, lsu_store_mutex=lsu_store_mutex, store_in_nxt_loop=store_in_nxt_loop, debug_code=debug_code, group_gemm_mode=group_gemm_mode, nr_n_block=nr_n_block, nr_m_block=nr_m_block, thread_per_block=thread_per_block, nr_n_squad=nr_n_squad, nr_n_block_unalign=nr_n_block_unalign, nr_m_block_unalign=nr_m_block_unalign, bscale_dtype=epilog_bscale_dtype, use_compact_scale_regs=is_fp8_int4_mode, lsu_robust_store=lsu_robust_store, is_output_offset_trans=is_output_offset_trans, squad_n_block=squad_n_block, b_quant_mode=b_quant_mode, use_bscale1=epilog_use_bscale1, bscale_group_offset=epilog_bscale_group_offset)
  else:
    atomic_bst_len = 4 if mu_arch == MuArch.PH1S and stable_splitk else 1
    splitk_dtype = Dtype.from_ctype('float')
    epilog_gemm(rst, tme_store_mutex, split_k_wgrps, split_k_mgrps, splitk_dtype, thread_per_block, shmem_tme_wb, smem_size, False, ab_buffer_size, 0, False, mu_arch,
      reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block, squad_m_block, squad_n_block, c_dtype, input_bias_dtype_size,
      input_bias_dtype, lg_output_pack_elem, need_cvt2float, output_pack_elem, compute_suffix, dma_offset_stride, nid_offset_list,
      asm_mode=asm_mode, offline_reorder=offline_reorder, stable_splitk=stable_splitk, with_amax=True, with_beta=not mainloop_ldz,
      calc_output_offset=False, no_batch_split_epi=no_batch_split_epi, no_ascale=(a_quant_mode in [3, 4]), no_bscale=(b_quant_mode in [3, 4] and not mx3_bscale_e8m0),
      batch_reg_name=batch_reg_name, with_act_mode=True, gmm_mode=group_gemm_mode, bscale_dtype=epilog_bscale_dtype, slice_k=slice_k, slicek_smem_base=lm_a_base, slice_k_factor=slice_k_factor, b_quant_mode=b_quant_mode, atomic_bst_len=atomic_bst_len, tme_splitk=False, mx_scale=mx_scale, use_bscale1=epilog_use_bscale1, bscale_group_offset=epilog_bscale_group_offset)

    if is_tme_store:
      output_by_tme(rst, tme_store_mutex, c_dtype, thread_per_block, shmem_tme_wb, smem_size, reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block, output_pack_elem, squad_m_block, squad_n_block, online_reorder, ab_buffer_size=ab_buffer_size, debug_code=debug_code, tme_shmem_base=tme_wb_base, offline_reorder=offline_reorder, mu_arch=mu_arch, nid_offset_list=nid_offset_list, persistence_mode=persistence_mode, slice_k=slice_k)
    else:
      @CallingCounter
      def inline_lsu_end_func(rst, call_cnt=0):
        prefix=f'INLINE_GLOBAL_END{call_cnt}'
        global_code_end(rst, persistence_func=persistence_func, prefix=prefix, use_wgc_bar=True, arch=mu_arch, with_start_label=False)
      output_by_reg(rst, output_pack_elem, c_dtype, reg_m_block, reg_n_block, sqmma_m_block, sqmma_n_block, nid_offset_list, dma_offset_stride, conv_mode=False, arch=mu_arch, offline_reorder=offline_reorder, no_batch_split_epi=no_batch_split_epi, inline_code_end=inline_lsu_end_func, lsu_store_mutex=lsu_store_mutex, store_in_nxt_loop=store_in_nxt_loop, debug_code=debug_code, group_gemm_mode=group_gemm_mode, nr_n_block=nr_n_block, nr_m_block=nr_m_block, thread_per_block=thread_per_block, nr_n_squad=nr_n_squad, nr_n_block_unalign=nr_n_block_unalign, nr_m_block_unalign=nr_m_block_unalign, lsu_robust_store=lsu_robust_store, is_output_offset_trans=is_output_offset_trans, squad_n_block=squad_n_block, nr_store_reg=loop_store_reg, quant_output=quant_output, reuse_output_offset_regs=n_split)

  if persistence_mode:
    persistence_update_tme_blkid(rst)


  global_code_end(rst, persistence_func=persistence_func, use_wgc_bar=True, arch=mu_arch)
  # print('\n'.join(rst))
  # assert False

code = '\n'.join(rst)
</CODE>
