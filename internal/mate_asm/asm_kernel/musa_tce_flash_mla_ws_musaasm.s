<CODE>
from asm_common import assert_predefine_val, init_val, AutoInternal, AutoNFence, AutoStep, UniDict, Dtype, TCE, TME, is_power_2, format_slice, dtype_suffix, s64_mul, MuArch, fast_divmod, uint32_divmod, u64_add
from asm_epilog import epilog_gemm, output_by_tme, output_by_reg, global_code_end
from asm_render import AsmMode

if True:
  io_dtype_str=init_val('io_dtype', 'half')
  __render_force_has_cluster_barrier__ = True
  io_dtype=Dtype.from_ctype(io_dtype_str)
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
  nr_squad_order_warp = 128 // warp_size
  nr_squad = thread_per_block // squad_size
  nr_m_block = init_val('tile_m', 128)
  nr_n_block = init_val('tile_n', 64)
  nr_k_block = init_val('tile_k', 64)
  nr_hdim_block = init_val('tile_hdim', 512)
  nr_rope_dim_block = init_val('tile_rope_dim', 64)
  with_causal=init_val('with_causal', False)
  is_varlen=init_val('is_varlen', False)
  is_varlen_q=init_val('is_varlen_q', False)
  causal_name = '_causal' if with_causal else ''
  with_softmax = True
  LD_Key_COL = True
  LD_Key_ROW = True
  LD_Key_PREFETCH = True
  S01_ORDER = False
  tme_prefetch_ld_key_nc = True
  tme_ld_key_nc = True
  tme_ld_v_nc = True

  tme_prefetch_load_persist_key = ',INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_PERSIST' if tme_prefetch_ld_key_nc else ''
  tme_load_persist_key = ',INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_PERSIST' if tme_ld_key_nc else ''
  tme_load_persist_v = ',INNER_PERSISTENCE=CACHE_NORMAL, OUTER_PERSISTENCE=CACHE_ONCE' if tme_ld_v_nc else ''

  with_bn_mask = True
  reg_n_block = 8

  neginf_float = 'FF800000'
  posinf_float = '7F800000'
  max_float = 999999
  log2e=math.log2(math.exp(1))
  only_main_loop=True

  # MMA1 P = NT(Q, K)
  # 切 M
  # HEADDIM 576 LOOP K 9
  # 64x64x64 64x64x64
  # RegMBxRegNB 4x4
  mma1_squad_m_block = nr_m_block // 2
  mma1_squad_n_block = nr_n_block
  mma1_squad_k_block = nr_k_block
  mma1_reg_m_block = mma1_squad_m_block // 16
  mma1_reg_n_block = mma1_squad_n_block // 16

  lg_mma1_squad_n_block = int(math.log2(mma1_squad_n_block))

  # MMA2 O = NN(P, V)
  # 切 M
  # HEADDIM 512 LOOP N 8
  # 64x64x64 64x64x64
  # RegMBxRegNB 4x4
  mma2_squad_m_block = nr_m_block // 2
  mma2_squad_n_block = nr_n_block
  mma2_squad_k_block = nr_n_block
  mma2_reg_m_block = mma2_squad_m_block // 16
  mma2_reg_n_block = mma2_squad_n_block // 16


  reg_s_layout = f'[{mma1_reg_m_block}:{mma1_reg_n_block*2}][{mma1_reg_n_block*2}:1]'
  reg_o_layout = f'[{mma2_reg_m_block}:{mma2_reg_n_block*2}][{mma2_reg_n_block*2}:1]'

  compute_suffix = 'S32' if io_dtype == Dtype.int8 else 'F32'

  size_of_reg = 4
  # tme_preload = 3 # 3 means 256Byte
  tme_preload = '.128B'

  # 144KB Q
  shmem_q_size = nr_m_block * (nr_hdim_block + nr_rope_dim_block) * io_dtype.bits // 8
  # 16KB P
  shmem_p_size = nr_m_block * nr_n_block * io_dtype.bits // 8
  half_shmem_p_size = shmem_p_size // 2
  # 32KB KV buffer
  shmem_kv_buffer_size = nr_n_block * nr_k_block * io_dtype.bits // 8
  nr_kv_stage = 4
  shmem_kv_total_size = nr_kv_stage * shmem_kv_buffer_size

  lm_kv_buffer0_base = 0
  lm_kv_buffer1_base = lm_kv_buffer0_base + shmem_kv_buffer_size
  lm_kv_buffer2_base = lm_kv_buffer1_base + shmem_kv_buffer_size
  lm_kv_buffer3_base = lm_kv_buffer2_base + shmem_kv_buffer_size

  lm_p_base = lm_kv_buffer3_base + shmem_kv_buffer_size
  lm_key4_base = lm_p_base
  # alpha reuse p[half_shmem_p_size]
  lm_alpha_base = lm_p_base + half_shmem_p_size

  lm_q_base = lm_p_base + shmem_p_size
  lm_q_rope_base = lm_q_base + nr_m_block * nr_hdim_block * io_dtype.bits // 8
  lm_alpha_last_base = lm_q_base
  lm_lse_rcp_last_base = lm_q_rope_base

  assert nr_k_block in (64 // input_dtype_size, 128 // input_dtype_size), f'nr_k_block({nr_k_block}) check failed'

  suffix_tce_mma1_a = 'ROW'
  suffix_tce_mma1_b = 'COL'

  suffix_tce_mma2_a = 'ROW'
  suffix_tce_mma2_b = 'ROW'

  smem_size = (shmem_q_size + shmem_p_size + shmem_kv_total_size)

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

  ws_name = '_ws'
  size_of_int=4
  varlen_q_name = '_varlen_q' if is_varlen_q else ''
</CODE>

<KERNEL_NAME>
`io_dtype.prefix`tce_flash_mla_`thread_per_block`_`nr_m_block`x`nr_n_block`x`nr_hdim_block``ws_name``causal_name``varlen_q_name`
</KERNEL_NAME>
<PARAMS>
o_ptr, void*
lse_ptr, void*
oaccum_ptr, void*
lseaccum_ptr, void*
q_desc_addr, struct_S64A64
q_rope_desc_addr, struct_S64A64
key_desc_addr, struct_S64A64
v_desc_addr, struct_S64A64
kv_cache_ptr, void*
block_table_ptr, int*
cache_seqlens_ptr, int*
abs_indices_ptr, int*
indices_in_kvcache_ptr, int*
tile_scheduler_metadata_ptr, int*
num_splits_ptr, int*
seqlens_q_ptr, int*
scale, float
rln2_scale, float
nr_log2e, float
batch, int
nheads, int
kv_heads, int
q_seq_per_hk, int
seqlen_q, int
total_q, int
seqlen_kv, int
headdim_qk, int
headdim_v, int
head_group_div, int
head_group_mul, uint
head_group_sft, uint
batch_stride_block_table, int
batch_stride_out, int
seq_stride_out, int
seq_stride_lse, int
head_stride_out, int
batch_stride_lse, int  # nhead * seq_q
head_stride_lse, int # seq_q
tile_size_q, int
tile_size_q_rope, int
tile_size_key, int
tile_size_v, int
tile_q_dims, many_int5x
tile_q_rope_dims, many_int5x
tile_key_dims, many_int5x
tile_v_dims, many_int5x
</PARAMS>


<SMEM>
A`smem_size`
</SMEM>


<REGS>

<CODE>
rst = []
Squad01 = True
Squad23 = True
common = True

if common:
  rst.append('0-8  : warp_idx, squad_idx, tid_in_warp, blkm_id, head_kv_id, part_id, tile_m, remain_loop, role_idx')
  # TODO:(yunqiao.jiang) : update batch id now part_id
  # rst.append('5-5  : batch_id')
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # reg_n_idx_base = (tid_in_warp % 8)
  rst.append('9-10 : reg_m_idx_base, reg_n_idx_base')
  rst.append('20-21 : cache_seqlens_offset, actual_seqlen_k')
  rst.append('a: 7-10 : tile_scheduler_metadata<0-3>')
  # rst.append('22-25 : tile_scheduler_metadata<0-3>')
  # rst.append('22-25   : begin_idx, sched_begin_block_idx, end_idx, sched_end_block_idx')
  # rst.append('a:7: begin_n_split_idx')
  # rst.append('a:11: begin_n_split_idx')
  rst.append('a: 7-11 : begin_idx, sched_begin_block_idx, end_idx, sched_end_block_idx, begin_n_split_idx')
  rst.append('a: 7-11 : batch_id, start_block_idx, unused_name1, unused_name2, n_split_idx')
  rst.append('a: 11   : split_idx')
  rst.append('a: 11   : tile_scheduler_offset')
  #rst.append('22-23 : is_no_split, tile_scheduler_offset')
  rst.append('22 : is_no_split')
  rst.append('24 : causal_mask_count')
  rst.append('22-23 : tmp1, oaccum_ptr_offset')
  rst.append('23    : end_block_idx')
  rst.append('25-26 : actual_seqlen_q<0-1>')
  # rst.append('24-25: softmax_ptr<0-1>')

  rst.append('96-98 : output_m, output_offset_base, output_temp')
  rst.append('s:10-13 : output_s_ptr<0-1>, output_s_offset<0-1>')
  rst.append('99-102 : output_offset<0-3>')
  rst.append('104-111 : o_n0_ptr<0-1>, o_n1_ptr<0-1>, o_n2_ptr<0-1>, o_n3_ptr<0-1>')
  rst.append('104-111 : o_n4_ptr<0-1>, o_n5_ptr<0-1>, o_n6_ptr<0-1>, o_n7_ptr<0-1>')
  if True:
    # debug_use
    rst.append('9-10 : debug_temp0, debug_temp1')
    rst.append('11-11 : debug_offset')
    rst.append('s:13-14 : debug_sl<0-1>')


  # persistence hold ldg_key_offset<0-1>, ldg_v_offset<0-1>, sts_key_offset0.
  rst.append('s:0-0 : phase_id')
  rst.append('s:1-1 : temp_s')
  # 30 sts_alpha_offset
  rst.append('30-30: sts_alpha_offset')

  rst.append('i:4-7: temp_i<0-1>, internal_u64<0-1>')
  # rst.append('112-239: rst_o<0-127>')


if Squad01:
  rst.append('0-2 : warp_idx_in_s01, squad_idx_in_s01, tid_in_s01')
  # core use slot
  rst.append('s:2-2 : s01_order_phase')
  rst.append('s:3-3 : s01_order_a_bar')
  rst.append('s:4-4 : s01_order_w_bar')
  rst.append('s:5-5 : s01_zero_init')
  rst.append('s:6-9 : tce_q_desc, tce_q_rope_desc, tce_key4_desc, tce_key_desc')
  rst.append('s:10-11 : s01_tce_p_desc, s01_tce_v_desc')
  rst.append('s:12-15 : s01_phase_id, s01_loop_phase_id, s01_loop_bar_id, s01_bar_phase_id')

  # 9-10 temp
  rst.append('11-14 : temp0, temp1, temp2, xor_temp')
  rst.append('15-16 : sts_p_offset0, sts_p_offset1')
  rst.append('17-18 : sts_p_offset2, sts_p_offset3')

  # debug
  # rst.append('43-43 : sts_kv_offset')

  # Squad01 phase_id
  rst.append('a:1-1 : s01_bar2_phase_id')
  rst.append('a:2-2 : s01_bar4_phase_id')
  rst.append('a:3-3 : s01_bar6_phase_id')
  rst.append('a:4-4 : s01_bar8_phase_id')
  rst.append('a:5-5 : s01_bar10_phase_id')
  rst.append('a:6-6 : s01_bar12_phase_id')

  # internal
  rst.append('i:0-3: max_i_m<0-3>')
  rst.append('i:0-3: sum_i_m<0-3>')

  rst.append('26-29: max_m<0-3>')
  rst.append('26-29: sum_m<0-3>')
  # 30
  rst.append('31-34: max_t_m<0-3>')
  rst.append('31-34: sum_t_m<0-3>')

  rst.append('35-38: old_max_m<0-3>')
  # bank3
  rst.append('39-42: alpha_m<0-3>')
  rst.append('i:4-7: alpha_i_m<0-3>')

  # 43
  rst.append('43-43: bn_mask_count')

  rst.append('44-47: lse_m<0-3>')

  rst.append('26-29: lse_m_rcp<0-3>')
  rst.append('i:0-3: lse_i_m_rcp<0-3>')

  rst.append('48-79: rst_s<0-31>')
  rst.append('80-83 : lse_offset<0-3>')
  rst.append('80-111: rst_p<0-31>')
  rst.append('96-111: fill_v_oob_reg<0-15>')
  rst.append('112-239: rst_o_n0<0-31>, rst_o_n1<0-31>, rst_o_n2<0-31>, rst_o_n3<0-31>')

if Squad23:
  rst.append('0-2 : warp_idx_in_s23, squad_idx_in_s23, tid_in_s23')
  ### core use slot
  rst.append('s:1-5 : tile_q_idxs<0-4>')
  rst.append('s:6-10 : tile_kv_idxs<0-4>')
  rst.append('s:11-12 : s23_tce_p_desc, s23_tce_v_desc')
  rst.append('s:14-15 : sts_kv_idx, s23_bar_phase_id')
  rst.append('s:13-13 : sts_q_idx')
  rst.append('s:13-13 : s23_zero_init')


  rst.append('13-16 : v_cur_page_id, cur_page_id, next_page_id, bt_page_offset')
  rst.append('17-20 : bt_ptr<0-1>, temp_64<0-1>')


  ### common use
  ### rst.append('26-29: lse_m_rcp<0-3>')
  ### rst.append('i:0-3: lse_i_m_rcp<0-3>')
  ### rst.append('30-30: sts_alpha_offset')
  ### rst.append('39-42: alpha_m<0-3>')
  ### rst.append('i:4-7: alpha_i_m<0-3>')
  ### Squad23 phase_id
  rst.append('a:1-1 : s23_bar1_phase_id')
  rst.append('a:2-2 : s23_bar3_phase_id')
  rst.append('a:3-3 : s23_bar5_phase_id')
  rst.append('a:4-4 : s23_bar7_phase_id')
  rst.append('a:5-5 : s23_bar9_phase_id')
  rst.append('a:6-6 : s23_bar11_phase_id')
  rst.append('112-239: rst_o_n4<0-31>, rst_o_n5<0-31>, rst_o_n6<0-31>, rst_o_n7<0-31>')

  rst.append('112-239: rst_o<0-127>')
  # output use slot
  code = '\n'.join(rst)
</CODE>

</REGS>


; init stage
<CODE>
load_swizzle_line_sz= 256
load_swizzle_stride = 256

trans_q = False
trans_key = True
trans_v = False
load_swizzle_sector_sz_q = TCE.swizzle_pattern_get(trans_q, io_dtype)
load_swizzle_sector_sz_key = TCE.swizzle_pattern_get(not trans_key, io_dtype)
load_swizzle_sector_sz_v = TCE.swizzle_pattern_get(not trans_v, io_dtype)

tme_load_sg_q = f'SG_{load_swizzle_sector_sz_q}B'
tme_load_sg_key = f'SG_{load_swizzle_sector_sz_key}B'
tme_load_sg_v = f'SG_{load_swizzle_sector_sz_v}B'
tme_load_ss = f'SS_{load_swizzle_stride}B'
tme_load_sl = f'SL_{load_swizzle_line_sz}B'


tce_load_sg_q = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_q}B']
tce_load_sg_key = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_key}B']
tce_load_sg_p = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_q}B']
tce_load_sg_v = TCE.SwizzlePattern[f'SG_{load_swizzle_sector_sz_v}B']

lg2_nr_n_block = int(math.log2(nr_n_block))  # 6
lg2_nr_m_block = int(math.log2(nr_m_block))
first_tce_s_reg = '_'
tce_s_reg = f'rst_s{reg_s_layout}.{compute_suffix}'

tce_o_reg = f'rst_o{reg_o_layout}.{compute_suffix}'

def code_end(rst):
  rst.append(f'[N---Ds--]		TME.DESC_IV')
  rst.append(f'[Nww-D--s]    LSU.BARRIER.CONTEXT')
  rst.append(f'[Nww-Dwww]    CTRL.NOP')
  rst.append(f'[N-wsD---]    ASYNC.SYNC')
  rst.append(f'[N--wD---]    CTRL.END')

def update_softmax_max(rst):
  rst.append(f'[N-s-D---]    FOP.MOV.BST4 max_m[0:3], max_i_m[0:3]')
  for row_idx in range(mma1_reg_m_block):
    rst.append(f'[N-wsD---]    INT.BYP.TE p0, max_m[{row_idx}].u32, ConstX{neginf_float}.u32')
    rst.append(f'[N--wD---] P0 FOP.MOV max_i_m[{row_idx}], ConstF0')
    rst.append(f'[N---D---]    FOP.ADD alpha_m[{row_idx}], old_max_m[{row_idx}], max_i_m[{row_idx}].neg')
    rst.append(f'[N---D---] P0 FOP.MOV alpha_m[{row_idx}], ConstF0')
    rst.append(f'[N-s-D---]    FOP.MOV old_max_m[{row_idx}], max_m[{row_idx}]')

def reduce_max(rst):
  rst.append('; SOFTMAX REDUCE MAX')
  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_t_m[0:2], rst_s[{reg_idx}:{reg_idx+2}], rst_s[{reg_idx+5}:{reg_idx+7}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_t_m[3], rst_s[{reg_idx+3}], rst_s[{reg_idx+4}]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t_m[0:1], max_t_m[0:1], max_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m[{mid}], max_t_m[0], max_t_m[1]')

  rst.append(f'[N---D---]    FOP.SWPX.BST4 max_i_m[0:3], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_i_m[0:3], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.SWPY.BST4 max_i_m[0:3], max_m[0:3]')
  rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_i_m[0:3], max_m[0:3]')

  for mid in range(mma1_reg_m_block):
    fence_s = 's' if mid == mma1_reg_m_block-1 else '-'
    fence = 'w' if mid == 0 else fence_s
    rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY max_t_m{mid}, max_m{mid}, 4, 31')
  rst.append(f'[N--wD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_t_m[0:3], max_m[0:3]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 max_m[0:3], rln2_scale, max_m[0:3]')
  rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_i_m[0:3], max_m[0:3], old_max_m[0:3]')
  update_softmax_max(rst)
  rst.append(f'[N-wsD---]    AF32.EXP2.BST4 alpha_m[0], alpha_m[0]')
  # sub max
  # rst_p = rst_s * rln2_scale - max
  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    cvt_fence = '--s' if mid == 1 else '---'
    cvt_fence = '-s-' if mid == 3 else cvt_fence
    wait_fence = 'w' if mid == 0 else '-'
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[{reg_idx}:{reg_idx+3}], rln2_scale, rst_s[{reg_idx}:{reg_idx+3}], max_i_m{mid}.neg')
    rst.append(f'[N{cvt_fence}D---]    FOP.FMA.BST4 rst_p[{reg_idx+4}:{reg_idx+7}], rln2_scale, rst_s[{reg_idx+4}:{reg_idx+7}], max_i_m{mid}.neg')

def copy_s2p(rst):
  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    cvt_fence = '--s' if mid == 1 else '---'
    cvt_fence = '-s-' if mid == 3 else cvt_fence
    wait_fence = 'w' if mid == 0 else '-'
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_p[{reg_idx}:{reg_idx+3}], scale, rst_s[{reg_idx}:{reg_idx+3}]')
    rst.append(f'[N{cvt_fence}D---]    FOP.MUL.BST4 rst_p[{reg_idx+4}:{reg_idx+7}], scale, rst_s[{reg_idx+4}:{reg_idx+7}]')

def softmax_exp2(rst):
  rst.append('; LAST_LOOP SOFTMAX EXP2')
  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    wait_fence = '--w' if mid == 0 else '---'
    wait_fence = '-w-' if mid == 2 else wait_fence
    cvt_fence = 's--' if mid == 1 else '---'
    cvt_fence = '--s' if mid == 3 else cvt_fence
    rst.append(f'[N{wait_fence}D---]    AF32.EXP2.BST4 rst_p[{reg_idx}], rst_p[{reg_idx}]')
    rst.append(f'[N{cvt_fence}D---]    AF32.EXP2.BST4 rst_p[{reg_idx+4}], rst_p[{reg_idx+4}]')

    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[{reg_idx}:{reg_idx+3}], rst_o_n0[{reg_idx}:{reg_idx+3}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[{reg_idx+4}:{reg_idx+7}], rst_o_n0[{reg_idx+4}:{reg_idx+7}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[{reg_idx}:{reg_idx+3}], rst_o_n1[{reg_idx}:{reg_idx+3}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[{reg_idx+4}:{reg_idx+7}], rst_o_n1[{reg_idx+4}:{reg_idx+7}], alpha_i_m[{mid}]')

  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[{reg_idx}:{reg_idx+3}], rst_o_n2[{reg_idx}:{reg_idx+3}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[{reg_idx+4}:{reg_idx+7}], rst_o_n2[{reg_idx+4}:{reg_idx+7}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[{reg_idx}:{reg_idx+3}], rst_o_n3[{reg_idx}:{reg_idx+3}], alpha_i_m[{mid}]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[{reg_idx+4}:{reg_idx+7}], rst_o_n3[{reg_idx+4}:{reg_idx+7}], alpha_i_m[{mid}]')

def reduce_sum(rst):
  rst.append('; SOFTMAX REDUCE SUM')
  for mid in range(mma1_reg_m_block):
    reg_idx = mid * mma1_reg_n_block * 2
    wait_fence = 'w--' if mid == 0 else '---'
    wait_fence = '--w' if mid == 2 else wait_fence
    rst.append(f'[N{wait_fence}D---]    FOP.ADD.BST3 sum_t_m[0:2], rst_p[{reg_idx}:{reg_idx+2}], rst_p[{reg_idx+5}:{reg_idx+7}]')
    rst.append(f'[N---D---]    FOP.ADD.BST1 sum_t_m[3], rst_p[{reg_idx+3}], rst_p[{reg_idx+4}]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t_m[0:1], sum_t_m[0:1], sum_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_m[{mid}], sum_t_m[0], sum_t_m[1]')

  rst.append(f'[N---D---]    FOP.SWPX.BST4 sum_i_m[0:3], sum_m[0:3]')
  rst.append(f'[N---D---]    FOP.ADD.BST4 sum_m[0:3], sum_i_m[0:3], sum_m[0:3]')
  rst.append(f'[N---D---]    FOP.SWPY.BST4 sum_i_m[0:3], sum_m[0:3]')
  rst.append(f'[N--sD---]    FOP.ADD.BST4 sum_m[0:3], sum_i_m[0:3], sum_m[0:3]')

  for mid in range(mma1_reg_m_block):
    fence_s = 's' if mid == mma1_reg_m_block-1 else '-'
    fence = 'w' if mid == 0 else fence_s
    rst.append(f'[N--{fence}D---]    SHUFFLE.BFLY sum_t_m{mid}, sum_m{mid}, 4, 31')
  rst.append(f'[N--wD---]    FOP.ADD.BST4 sum_m[0:3], sum_t_m[0:3], sum_m[0:3]')
  rst.append(f'[N--sD---]    FOP.FMA.BST4 lse_m[0:3], lse_m[0:3], alpha_m[0:3], sum_m[0:3]')

def cvt_p(rst):
  rst.append('; SOFTMAX CVT')
  for mid in range(mma1_reg_m_block):
    cvt_reg_idx = mid * mma1_reg_n_block
    reg_idx = mid * mma1_reg_n_block * 2
    wait_fence = '--w' if mid == 0 else '---'
    cvt_fence = '--s' if mid == 3 else '---'
    #TODO: DEBUG CVT P, p==1, p==s
    # rst.append(f'[N{wait_fence}D---]    FOP.MUL.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, rst_p[{reg_idx}:{reg_idx+3}], ConstF1')
    # rst.append(f'[N{cvt_fence}D---]    FOP.MUL.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, rst_p[{reg_idx+4}:{reg_idx+7}], ConstF1')

    rst.append(f'[N{wait_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, rst_p[{reg_idx}:{reg_idx+3}]')
    rst.append(f'[N{cvt_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, rst_p[{reg_idx+4}:{reg_idx+7}]')

    # rst.append(f'[N{wait_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, ConstF1')
    # rst.append(f'[N{cvt_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, ConstF1')

  rst.append('; STORE P')
  if False:
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_p_offset0*1 + {lm_p_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_p_offset1*1 + {lm_p_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_p_offset0*1 + {lm_p_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[12], LM[sts_p_offset1*1 + {lm_p_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
  else:
    rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_p_offset0*1].B128, {8*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_p_offset1*1].B128, {8*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_p_offset2*1].B128, {8*input_dtype_size}')
    rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[12], LM[sts_p_offset3*1].B128, {8*input_dtype_size}')



def squad01_block(rst, block_name=None):
  rst.append(f'S01_BLOCK:')
  rst.append(f'[Ns--D---]    BIT.LUT.AND tid_in_s01, ConstI255, threadIdx_x')
  rst.append(f'[Nw--D---]    BIT.ROT.LSR warp_idx_in_s01, ConstI5, tid_in_s01')
  rst.append(f'[N-s-D---]    BIT.ROT.LSR squad_idx_in_s01, ConstI7, tid_in_s01')
  ### INIT S01 PHASE ID
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar2_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar4_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar6_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar8_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar10_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s01_bar12_phase_id, ConstI0')
  rst.append(f'[N-s-D---]    FOP.MOV s01_order_phase, ConstI0')

  # const int start_block_idx = batch_idx == begin_idx ? sched_begin_block_idx : 0;
  ## start_block_idx+1 < end_block_idx
  ## cur_block_idx
  ## next_block_idx
  # No need to move below as they are the same regs.
  # rst.append(f'[N---D---]    FOP.MOV start_block_idx, sched_begin_block_idx')
  # rst.append(f'[N---D---]    FOP.MOV n_split_idx, begin_n_split_idx')
  # rst.append(f'[N---D---]    FOP.MOV batch_id, begin_idx')
  # rst.append(f'[N-s-D---]    BIT.ROT.LSR end_block_idx, ConstI{lg2_nr_n_block}, actual_seqlen_k')
  rst.append('S01_LOOP_START:')

  if is_varlen_q:
    rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
    rst.append(f'[Nws-D-o-]    LSU.LD.1D actual_seqlen_q[0:1], seqlens_q_ptr, actual_seqlen_q[0], 8')
    rst.append(f'[Nsw-D---]    INT.ADD actual_seqlen_q[0].s32, actual_seqlen_q[0].neg.s32, actual_seqlen_q[1].s32')
    rst.append(f'[Nws-D---]    INT.BYP.TGE p0, blkm_id, actual_seqlen_q[0]')
    # rst.append(f'[Nsw-D---]    INT.BYP.TGE p0, blkm_id, ConstI1')
    rst.append(f'[NwwwDwww]    CTRL.BR.ALLP0T S01_LOOP_COND')
  # s01_order_w_bar S0 -> 20, S1 -> 21
  rst.append(f'[Nsw-D---]    INT.ADD s01_order_w_bar.s32, squad_idx_in_s01.s32, ConstI{20}.s32')
  # s01_order_a_bar S0 -> 21, S1 -> 20
  rst.append(f'[Nsw-D---]    INT.ADD s01_order_a_bar.s32, squad_idx_in_s01.neg.s32, ConstI{21}.s32')
  if False:
    for i in range(4):
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[0:3], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[4:7], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[8:11], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[12:15], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[16:19], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[20:23], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[24:27], ConstF0')
      rst.append(f'[N---D---]    FOP.MOV.BST4 rst_o_n{i}[28:31], ConstF0')

  # s01_zero_init
  rst.append(f'[N---D---]    FOP.MOV s01_zero_init, ConstI0')
  # m_idx * nr_k_block(64)
  rst.append(f'[Nws-D---]    INT.MUL temp2.s32, ConstI{nr_k_block}.s32, reg_m_idx_base.s32')
  rst.append(f'[Nsw-D---]    BIT.AND.LSL temp1, ConstI3, ConstI7, tid_in_warp')
  rst.append(f'[Nws-D---]    INT.ADD temp2.s32, temp2.s32, temp1.s32')
  rst.append(f'[Nws-D---]    BIT.ROT.LSL temp2,  ConstI{lg_input_dtype_size}, temp2')
  rst.append(f'[Nsw-D---]    INT.MADD temp2.s32, ConstI{mma1_squad_m_block * nr_k_block * input_dtype_size}.s32, temp2.s32, squad_idx_in_s01.s32')
  ## STS
  # sg16 xor_code ((warp_id % 4 * 2 + tid_in_warp // 16) * 16) ^ ((mid % 2) * 128)
  if False:
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp0, ConstI1, ConstI3, warp_idx_in_s01')
    rst.append(f'[N-s-D---]    BIT.ROT.LSR temp1, ConstI4, tid_in_warp')
    rst.append(f'[Nsw-D---]    INT.ADD temp0.s32, temp1.s32, temp0.s32')
    rst.append(f'[Nws-D---]    BIT.ROT.LSL xor_temp, ConstI4, temp0')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset0, xor_temp, temp2')
    rst.append(f'[Nws-D---]    BIT.LUT.XOR sts_p_offset1, ConstI{128}, sts_p_offset0')
  else:
    # sts_p_offset
    rst.append(f'[Nws-D---]    INT.ADD sts_p_offset0.s32, ConstI{lm_p_base}.s32, temp2.s32')
    rst.append(f'[Nsw-D---]    INT.ADD sts_p_offset1.s32, ConstI{16*64*2*1}.s32, sts_p_offset0.s32')
    rst.append(f'[N---D---]    INT.ADD sts_p_offset2.s32, ConstI{16*64*2*2}.s32, sts_p_offset0.s32')
    rst.append(f'[Nsw-D---]    INT.ADD sts_p_offset3.s32, ConstI{16*64*2*3}.s32, sts_p_offset0.s32')
    rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset0')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset0, xor_temp, sts_p_offset0')
    rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset1')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset1, xor_temp, sts_p_offset1')
    rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset2')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset2, xor_temp, sts_p_offset2')
    rst.append(f'[Nws-D---]    BIT.AND.LSR xor_temp, ConstI{4}, ConstI{3840}, sts_p_offset3')
    rst.append(f'[Nsw-D---]    BIT.LUT.XOR sts_p_offset3, xor_temp, sts_p_offset3')

  # sg32 xor_code ((warp_id % 4 * 2 + tid_in_warp // 16) * 32)
  rst.append(f'[Nsw-D---]    BIT.ROT.LSL xor_temp, ConstI5, temp0')
  # rst.append(f'[Nws-D---]    BIT.LUT.XOR sts_kv_offset, xor_temp, temp2')

  ## STS alpha/lse
  # sts_alpha_offset
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # sts_alpha_offset == (squad_id * 64) + reg_m_idx_base * 4
  # sts_alpha_offset * sizeof(float)
  rst.append(f'[Nws-D---]    BIT.ROT.LSL  temp0, ConstI4, reg_m_idx_base')
  rst.append(f'[Nsw-D---]    INT.MADD sts_alpha_offset.s32, ConstI{64 * 4}.s32, temp0.s32, squad_idx_in_s01.s32')

  rst.append(f'[Nw--D---]    FOP.MOV tce_q_desc, ConstI{TCE.tce_lms_desc(lm_q_base, nr_k_block*io_dtype.bits//8, tce_load_sg_q)}')
  rst.append(f'[N---D---]    FOP.MOV tce_q_rope_desc, ConstI{TCE.tce_lms_desc(lm_q_rope_base, nr_k_block*io_dtype.bits//8, tce_load_sg_q)}')
  rst.append(f'[N---D---]    FOP.MOV tce_key4_desc, ConstI{TCE.tce_lms_desc(lm_key4_base, nr_k_block*io_dtype.bits//8, tce_load_sg_key)}')
  rst.append(f'[N---D---]    FOP.MOV tce_key_desc, ConstI{TCE.tce_lms_desc(lm_kv_buffer0_base, nr_k_block*io_dtype.bits//8, tce_load_sg_key)}')

  rst.append(f'[N-s-D---]    FOP.MOV s01_tce_p_desc, ConstI{TCE.tce_lms_desc(lm_p_base, nr_k_block*io_dtype.bits//8, tce_load_sg_p)}')
  rst.append(f'[N--sD---]    FOP.MOV s01_tce_v_desc, ConstI{TCE.tce_lms_desc(lm_kv_buffer0_base, nr_k_block*io_dtype.bits//8, tce_load_sg_v)}')
  rst.append(f'[N-w-D---]    INT.MADD tce_q_desc.s32, ConstI{mma1_squad_m_block * mma1_squad_k_block * io_dtype.bits // 8}.s32, tce_q_desc.s32, squad_idx_in_s01.s32')
  rst.append(f'[N---D---]    INT.MADD tce_q_rope_desc.s32, ConstI{mma1_squad_m_block * mma1_squad_k_block * io_dtype.bits // 8}.s32, tce_q_rope_desc.s32, squad_idx_in_s01.s32')
  rst.append(f'[N--sD---]    INT.MADD s01_tce_p_desc.s32, ConstI{mma2_squad_m_block * mma2_squad_k_block * io_dtype.bits // 8}.s32, s01_tce_p_desc.s32, squad_idx_in_s01.s32')
  rst.append(f'[N---D---]    FOP.MOV.BST4 lse_m[0:3], ConstF0')
  rst.append(f'[N-s-D---]    FOP.MOV.BST4 old_max_m[0:3], ConstX{neginf_float}')

  if not LD_Key_COL:
    rst.append('; KEY COL 1')
    for mid in range(mma1_reg_m_block):
      cvt_reg_idx = mid * mma1_reg_n_block
      reg_idx = mid * mma1_reg_n_block * 2
      wait_fence = '--w' if mid == 0 else '---'
      cvt_fence = '--s' if mid == 3 else '---'
      rst.append(f'[N{wait_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, ConstF1')
      rst.append(f'[N{cvt_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, ConstF1')

    # rst.append('; STORE key')
    # rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_kv_offset*1 + {lm_kv_buffer0_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_kv_offset*1 + {lm_kv_buffer0_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_kv_offset*1 + {lm_kv_buffer0_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[12], LM[sts_kv_offset*1 + {lm_kv_buffer0_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')

    # rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_kv_offset*1 + {lm_kv_buffer1_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_kv_offset*1 + {lm_kv_buffer1_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_kv_offset*1 + {lm_kv_buffer1_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[12], LM[sts_kv_offset*1 + {lm_kv_buffer1_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')

    # rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_kv_offset*1 + {lm_kv_buffer2_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_kv_offset*1 + {lm_kv_buffer2_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_kv_offset*1 + {lm_kv_buffer2_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[12], LM[sts_kv_offset*1 + {lm_kv_buffer2_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')

    # rst.append(f'[N--wD--s]    LMA.WR.BST1 rst_p[0], LM[sts_kv_offset*1 + {lm_kv_buffer3_base + 0 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[4], LM[sts_kv_offset*1 + {lm_kv_buffer3_base + 1 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--s]    LMA.WR.BST1 rst_p[8], LM[sts_kv_offset*1 + {lm_kv_buffer3_base + 2 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')
    # rst.append(f'[N---D--o]    LMA.WR.BST1 rst_p[12], LM[sts_kv_offset*1 + {lm_kv_buffer3_base + 3 * 16 * nr_k_block * input_dtype_size}].B128, {16*input_dtype_size}')


    rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 10')
    ### WAIT 10
    cur_w_tce_bar_id = 10
    rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
    rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
    # flip
    rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  #### QK GEMM First Iter

  if S01_ORDER:
    ### s1 arrive
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, squad_idx_in_s01.s32, ConstI1.s32')
    rst.append(f'[N-w-D---] P0 ASYNC.ARRIVE phase_id, s01_order_a_bar')


  # TCE K0 BUF 0
  rst.append('; TCE K0 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {first_tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[Nw--D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # TCE K1 BUF 1
  rst.append('; TCE K1 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N---DSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y2.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  # wait TCE K0 and arrive 1 to ld K5 buf0
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 1')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # TCE K2 BUF 2
  rst.append('; TCE K2 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y4.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y2.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  # wait TCE K1 and arrive 3 to ld K6 buf1
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 3')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')


  # TCE K3 BUF 3
  rst.append('; TCE K3 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[Nw--DSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y6.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y3.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # wait TCE K2 and arrive 5 to ld K7 buf2
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 5')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')


  # TCE K4 BUF P
  rst.append('; TCE K4 BUF P')
  ### WAIT 10
  cur_w_tce_bar_id = 10
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y8.{input_suffix}.{suffix_tce_mma1_a}, tce_key4_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # wait TCE K3 and arrive 7 to ld K8 buf3
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 7')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # TCE K5 BUF 0
  rst.append('; TCE K5 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y10.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  # flip
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')


  # TCE K6 BUF 1
  rst.append('; TCE K6 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y12.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # arrive 1
  # if mainloop ld next Key0 buf0
  # if lastloop ld V0 buf0
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 1')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')


  # TCE K7 BUF 2
  rst.append('; TCE K7 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y14.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y2.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # arrive 3
  # if mainloop ld next Key1 buf1
  # if lastloop ld V1 buf1
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 3')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # TCE K8 BUF 3
  rst.append('; TCE K8 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N---DS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_rope_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y3.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  # arrive 5
  # if mainloop ld next Key2 buf2
  # if lastloop ld V2 buf2
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 5')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[N---D--w]    CTRL.NOP')

  # arrive 7 ld V3 buf3
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 7')

  if with_bn_mask:

    # rst.append(f'[N---D---]    BIT.AND bn_mask_count, ConstI{63}, actual_seqlen_k')
    # rst.append(f'[Nsw-D---]    INT.BYP.TE p0, bn_mask_count.s32, ConstI{0}.s32')
    # rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_prologue')

    # rst.append(f'[Nsw-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI{1}.s32')
    # rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_prologue')

    rst.append(f'[N-swD---]    INT.MADD bn_mask_count, ConstI{64}.s32, actual_seqlen_k.s32, start_block_idx.neg.s32')

    rst.append(f'[Nsw-D---]    INT.BYP.TGE p0, bn_mask_count.s32, ConstI{64}.s32')
    rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_prologue')

    rst.append(f'[N-s-D---]    INT.MADD bn_mask_count, reg_n_idx_base.neg.s32, bn_mask_count.s32, ConstI{8}.s32')
    for n_idx in range(reg_n_block):
      # TODO fence optimization
      rst.append(f'[N-wsD---]    INT.BYP.TGE p0, ConstI{n_idx}.s32, bn_mask_count.s32')
      rst.append(f'[N--wD---] P0 FOP.MOV rst_s[{n_idx+0}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV rst_s[{n_idx+8}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV rst_s[{n_idx+16}], ConstX{neginf_float}')
      rst.append(f'[N--sD---] P0 FOP.MOV rst_s[{n_idx+24}], ConstX{neginf_float}')

    rst.append(f'BB0_no_mov_rst_s_bn_mask_prologue:')
    rst.append(f'[N--wD---]    INT.ADD bn_mask_count, ConstI{64}.neg.s32, bn_mask_count.s32')

  if with_causal:
    pass

    # TODO fence optimization
    rst.append(f'[N-s-D---]    INT.ADD causal_mask_count.s32, blkm_id.s32, actual_seqlen_k.s32')
    if is_varlen_q:
      rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
      rst.append(f'[Nws-D-o-]    LSU.LD.1D actual_seqlen_q[0:1], seqlens_q_ptr, actual_seqlen_q[0], 8')
      rst.append(f'[Nsw-D---]    INT.ADD actual_seqlen_q[0].s32, actual_seqlen_q[0].neg.s32, actual_seqlen_q[1].s32')
      rst.append(f'[Nsw-D---]    INT.ADD causal_mask_count.s32, causal_mask_count.s32, actual_seqlen_q[0].neg.s32')
    else:
      rst.append(f'[Nsw-D---]    INT.ADD causal_mask_count.s32, causal_mask_count.s32, seqlen_q.neg.s32')
    rst.append(f'[Nws-D---]    INT.ADD causal_mask_count.s32, causal_mask_count.s32, ConstI{1}.s32')
    rst.append(f'[Nsw-D---]    INT.MADD causal_mask_count.s32, ConstI{64}.s32, causal_mask_count.s32, start_block_idx.neg.s32')

    # adhoc optimization assume seqq is great greater seqkv
    rst.append(f'[Nws-D---]    INT.BYP.TG p0, causal_mask_count.s32, ConstI{64}.s32')
    rst.append(f'[N-w-D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_causal_mask_prologue')
    rst.append(f'[N-s-D---]    INT.MADD causal_mask_count.s32, ConstI{8}.s32, causal_mask_count.s32, reg_n_idx_base.neg.s32')

    for n_idx in range(reg_n_block):
      rst.append(f'[N-wsD---]    INT.BYP.TG p0, causal_mask_count.s32, ConstI{n_idx}.s32')
      rst.append(f'[N--wD---] !P0 FOP.MOV rst_s[{n_idx+0}], ConstX{neginf_float}')
      rst.append(f'[N---D---] !P0 FOP.MOV rst_s[{n_idx+8}], ConstX{neginf_float}')
      rst.append(f'[N---D---] !P0 FOP.MOV rst_s[{n_idx+16}], ConstX{neginf_float}')
      rst.append(f'[N--sD---] !P0 FOP.MOV rst_s[{n_idx+24}], ConstX{neginf_float}')

    rst.append(f'BB0_no_mov_rst_s_causal_mask_prologue:')
    rst.append(f'[N--wD---]    INT.ADD causal_mask_count.s32, causal_mask_count.s32, ConstI{64}.neg.s32')

  if with_softmax:
    reduce_max(rst)
  else:
    pass
    copy_s2p(rst)

  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F S01_LAST_LOOP')
  ###################################################### S01 MAIN_LOOP ######################################################
  rst.append('S01_MAIN_LOOP:')
  # MAINLOOP TCE K0 BUF 0
  rst.append('; MAINLOOP TCE K0 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {first_tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N-wwD---]    AF32.EXP2.BST4 rst_p[0], rst_p[0]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_p[4], rst_p[4]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_p[8], rst_p[8]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_p[12], rst_p[12]')
    rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[0:3], rst_o_n0[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[4:7], rst_o_n0[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[8:11], rst_o_n0[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[12:15], rst_o_n0[12:15], alpha_i_m[1]')
    rst.append(f'[Nw--D---]    FOP.ADD.BST3 sum_t_m[0:2], rst_p[0:2], rst_p[5:7]')
    rst.append(f'[N---D---]    FOP.ADD.BST1 sum_t_m[3], rst_p[3], rst_p[4]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t_m[0:1], sum_t_m[0:1], sum_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_m[0], sum_t_m[0], sum_t_m[1]')
    rst.append(f'[N-w-D---]    FOP.ADD.BST3 sum_t_m[0:2], rst_p[8:10], rst_p[13:15]')
    rst.append(f'[N---D---]    FOP.ADD.BST1 sum_t_m[3], rst_p[11], rst_p[12]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t_m[0:1], sum_t_m[0:1], sum_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_m[1], sum_t_m[0], sum_t_m[1]')


  # MAINLOOP TCE K1 BUF 1
  rst.append('; MAINLOOP TCE K1 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N---DSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y2.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  ## WAIT TCE AND LMA
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D--w]    CTRL.NOP')
  if with_softmax:
    rst.append(f'[Nsw-D---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_s01')
    rst.append(f'[Nw-wDs--] P0 LMA.WR.BST1 alpha_m[0], LM[sts_alpha_offset*1 + {lm_alpha_base}].B128, 32')

  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 1')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_p[16], rst_p[16]')
    rst.append(f'[Ns--D---]    AF32.EXP2.BST4 rst_p[20], rst_p[20]')
    rst.append(f'[N---D---]    AF32.EXP2.BST4 rst_p[24], rst_p[24]')
    rst.append(f'[N-s-D---]    AF32.EXP2.BST4 rst_p[28], rst_p[28]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[16:19], rst_o_n0[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[20:23], rst_o_n0[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[24:27], rst_o_n0[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n0[28:31], rst_o_n0[28:31], alpha_i_m[3]')
    rst.append(f'[Nw--D---]    FOP.ADD.BST3 sum_t_m[0:2], rst_p[16:18], rst_p[21:23]')
    rst.append(f'[N---D---]    FOP.ADD.BST1 sum_t_m[3], rst_p[19], rst_p[20]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t_m[0:1], sum_t_m[0:1], sum_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_m[2], sum_t_m[0], sum_t_m[1]')
    rst.append(f'[N-w-D---]    FOP.ADD.BST3 sum_t_m[0:2], rst_p[24:26], rst_p[29:31]')
    rst.append(f'[N---D---]    FOP.ADD.BST1 sum_t_m[3], rst_p[27], rst_p[28]')
    rst.append(f'[N---D---]    FOP.ADD.BST2 sum_t_m[0:1], sum_t_m[0:1], sum_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.ADD sum_m[3], sum_t_m[0], sum_t_m[1]')


  # MAINLOOP TCE K2 BUF 2
  rst.append('; MAINLOOP TCE K2 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[Nw--DS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y4.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y2.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')

  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 3')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[0:3], rst_o_n1[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[4:7], rst_o_n1[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[8:11], rst_o_n1[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[12:15], rst_o_n1[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[16:19], rst_o_n1[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[20:23], rst_o_n1[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[24:27], rst_o_n1[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n1[28:31], rst_o_n1[28:31], alpha_i_m[3]')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[0:3], rst_o_n2[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[4:7], rst_o_n2[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[8:11], rst_o_n2[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[12:15], rst_o_n2[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[16:19], rst_o_n2[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[20:23], rst_o_n2[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[24:27], rst_o_n2[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n2[28:31], rst_o_n2[28:31], alpha_i_m[3]')

  # MAINLOOP TCE K3 BUF 3
  rst.append('; MAINLOOP TCE K3 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  rst.append(f'[Ns--D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[Nw--DSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y6.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y3.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D--w]    CTRL.NOP')
  # wait TCE K2 and arrive 5 to ld K7 buf2
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 5')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[0:3], rst_o_n3[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[4:7], rst_o_n3[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[8:11], rst_o_n3[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[12:15], rst_o_n3[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[16:19], rst_o_n3[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[20:23], rst_o_n3[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[24:27], rst_o_n3[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n3[28:31], rst_o_n3[28:31], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.SWPX.BST4 sum_i_m[0:3], sum_m[0:3]')
    rst.append(f'[N---D---]    FOP.ADD.BST4 sum_m[0:3], sum_i_m[0:3], sum_m[0:3]')
    rst.append(f'[N---D---]    FOP.SWPY.BST4 sum_i_m[0:3], sum_m[0:3]')
    rst.append(f'[N--sD---]    FOP.ADD.BST4 sum_m[0:3], sum_i_m[0:3], sum_m[0:3]')

  # MAINLOOP TCE K4 BUF P
  rst.append('; MAINLOOP TCE K4 BUF P')
  ### WAIT 10
  cur_w_tce_bar_id = 10
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y8.{input_suffix}.{suffix_tce_mma1_a}, tce_key4_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  # wait TCE K3 and arrive 7 to ld K8 buf3
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 7')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N--wD---]    SHUFFLE.BFLY sum_t_m0, sum_m0, 4, 31')
    rst.append(f'[N---D---]    SHUFFLE.BFLY sum_t_m1, sum_m1, 4, 31')
    rst.append(f'[N---D---]    SHUFFLE.BFLY sum_t_m2, sum_m2, 4, 31')
    rst.append(f'[N--sD---]    SHUFFLE.BFLY sum_t_m3, sum_m3, 4, 31')


  # MAINLOOP TCE K5 BUF 0
  rst.append('; MAINLOOP TCE K5 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y10.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y0.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[Ns--D---]    ASYNC.ARRIVE phase_id, {12}')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N--wD---]    FOP.ADD.BST4 sum_m[0:3], sum_t_m[0:3], sum_m[0:3]')
    rst.append(f'[N--sD---]    FOP.FMA.BST4 lse_m[0:3], lse_m[0:3], alpha_m[0:3], sum_m[0:3]')

  rst.append(f'; MAINLOOP SOFTMAX CVT')
  for mid in range(mma1_reg_m_block):
    cvt_reg_idx = mid * mma1_reg_n_block
    reg_idx = mid * mma1_reg_n_block * 2
    wait_fence = '--w' if mid == 0 else '---'
    cvt_fence = '--s' if mid == 3 else '---'
    #TODO: DEBUG CVT P, p==1, p==s
    # rst.append(f'[N{wait_fence}D---]    FOP.MUL.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, rst_p[{reg_idx}:{reg_idx+3}], ConstF1')
    # rst.append(f'[N{cvt_fence}D---]    FOP.MUL.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, rst_p[{reg_idx+4}:{reg_idx+7}], ConstF1')

    rst.append(f'[N{wait_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, rst_p[{reg_idx}:{reg_idx+3}]')
    rst.append(f'[N{cvt_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, rst_p[{reg_idx+4}:{reg_idx+7}]')

    # rst.append(f'[N{wait_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx}:{cvt_reg_idx+1}]{fma_suffix_lo}, ConstF1')
    # rst.append(f'[N{cvt_fence}D---]    FOP.MOV.BST4 rst_p[{cvt_reg_idx+2}:{cvt_reg_idx+3}]{fma_suffix_lo}, ConstF1')

  ### S01 WAIT 12 FOR LMA
  cur_w_tme_bar_id = 12
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tme_bar_id}_phase_id')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s01_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tme_bar_id}_phase_id')


  if True:
    rst.append(f'; MAINLOOP STORE P')
    rst.append(f'[N--wDs--]    LMA.WR.BST1 rst_p[0], LM[sts_p_offset0*1].B128, 16')
    rst.append(f'[N---Ds--]    LMA.WR.BST1 rst_p[4], LM[sts_p_offset1*1].B128, 16')
    rst.append(f'[N---Ds--]    LMA.WR.BST1 rst_p[8], LM[sts_p_offset2*1].B128, 16')
    rst.append(f'[N---Ds--]    LMA.WR.BST1 rst_p[12], LM[sts_p_offset3*1].B128, 16')
  # MAINLOOP TCE K6 BUF 1
  rst.append('; MAINLOOP TCE K6 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y12.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y1.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 1')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')



  # MAINLOOP TCE K7 BUF 2
  rst.append('; MAINLOOP TCE K7 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_desc.x0y14.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y2.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 3')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # MAINLOOP TCE K8 BUF 3
  rst.append('; MAINLOOP TCE K8 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N---DS-s]    TCE.SQMMA.M64N64K64 rst_s{reg_s_layout}.{compute_suffix}, tce_q_rope_desc.x0y0.{input_suffix}.{suffix_tce_mma1_a}, tce_key_desc.x0y3.{input_suffix}.{suffix_tce_mma1_b}, {tce_s_reg}, _')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D-w-]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 5')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # MAINLOOP TCE V0 BUF 0
  rst.append('; MAINLOOP TCE V0 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  buf_idx = 0
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n0{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n0{reg_s_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')
  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N--sD---]    ASYNC.ARRIVE phase_id, 7')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_bn_mask:
    # rst.append(f'[Ns--D---]    INT.MADD bn_mask_count, ConstI{64}.s32, actual_seqlen_k.s32, start_block_idx.neg.s32')

    rst.append(f'[Nw-sD---]    INT.BYP.TGE p0, bn_mask_count.s32, ConstI{64}.s32')
    rst.append(f'[N--wD---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_mainloop')

    # rst.append(f'[Ns--D---]    BIT.AND bn_mask_count, ConstI{63}, actual_seqlen_k')
    # rst.append(f'[Nws-D---]    INT.BYP.TE p0, bn_mask_count.s32, ConstI{0}.s32')
    # rst.append(f'[N-w-D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_mainloop')
    # rst.append(f'[Ns--D---]    INT.BYP.TG p0, remain_loop.s32, ConstI{1}.s32')
    # rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_bn_mask_mainloop')

    rst.append(f'[N-s-D---]    INT.MADD bn_mask_count, reg_n_idx_base.neg.s32, bn_mask_count.s32, ConstI{8}.s32')
    for n_idx in range(reg_n_block):
      # TODO fence optimization
      rst.append(f'[N-wsD---]    INT.BYP.TGE p0, ConstI{n_idx}.s32, bn_mask_count.s32')
      rst.append(f'[N--wD---] P0 FOP.MOV rst_s[{n_idx+0}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV rst_s[{n_idx+8}], ConstX{neginf_float}')
      rst.append(f'[N---D---] P0 FOP.MOV rst_s[{n_idx+16}], ConstX{neginf_float}')
      rst.append(f'[N--sD---] P0 FOP.MOV rst_s[{n_idx+24}], ConstX{neginf_float}')

    rst.append(f'BB0_no_mov_rst_s_bn_mask_mainloop:')
    rst.append(f'[N-swD---]    INT.ADD bn_mask_count, ConstI{64}.neg.s32, bn_mask_count.s32')

  if with_causal:
    # TODO fence optimization

    rst.append(f'[Ns--D---]    INT.BYP.TG p0, causal_mask_count.s32, ConstI{64}.s32')
    rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T BB0_no_mov_rst_s_causal_mask_mainloop')

    rst.append(f'[N-s-D---]    INT.MADD causal_mask_count.s32, ConstI{8}.s32, causal_mask_count.s32, reg_n_idx_base.neg.s32')
    for n_idx in range(reg_n_block):
      rst.append(f'[N-wsD---]    INT.BYP.TG p0, causal_mask_count.s32, ConstI{n_idx}.s32')
      rst.append(f'[N--wD---] !P0 FOP.MOV rst_s[{n_idx+0}], ConstX{neginf_float}')
      rst.append(f'[N---D---] !P0 FOP.MOV rst_s[{n_idx+8}], ConstX{neginf_float}')
      rst.append(f'[N---D---] !P0 FOP.MOV rst_s[{n_idx+16}], ConstX{neginf_float}')
      rst.append(f'[N--sD---] !P0 FOP.MOV rst_s[{n_idx+24}], ConstX{neginf_float}')

    rst.append(f'BB0_no_mov_rst_s_causal_mask_mainloop:')
    rst.append(f'[Ns-wD---]    INT.ADD causal_mask_count.s32, causal_mask_count.s32, ConstI{64}.neg.s32')


  if with_softmax:
    rst.append(f'; MAINLOOP SOFTMAX REDUCE MAX')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_t_m[0:2], rst_s[0:2], rst_s[5:7]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_t_m[3], rst_s[3], rst_s[4]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t_m[0:1], max_t_m[0:1], max_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m[0], max_t_m[0], max_t_m[1]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_t_m[0:2], rst_s[8:10], rst_s[13:15]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_t_m[3], rst_s[11], rst_s[12]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t_m[0:1], max_t_m[0:1], max_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m[1], max_t_m[0], max_t_m[1]')
  if with_softmax:
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_t_m[0:2], rst_s[16:18], rst_s[21:23]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_t_m[3], rst_s[19], rst_s[20]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t_m[0:1], max_t_m[0:1], max_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m[2], max_t_m[0], max_t_m[1]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST3 max_t_m[0:2], rst_s[24:26], rst_s[29:31]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST1 max_t_m[3], rst_s[27], rst_s[28]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST2 max_t_m[0:1], max_t_m[0:1], max_t_m[2:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST max_m[3], max_t_m[0], max_t_m[1]')

  # MAINLOOP TCE V1 BUF 1
  rst.append('; MAINLOOP TCE V1 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  buf_idx = 1
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n1{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n1{reg_s_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  rst.append(f'[N---D-w-]    CTRL.NOP')
  # load V4 buf0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 1')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.SWPX.BST4 max_i_m[0:3], max_m[0:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_i_m[0:3], max_m[0:3]')
    rst.append(f'[N---D---]    FOP.SWPY.BST4 max_i_m[0:3], max_m[0:3]')
    rst.append(f'[N--sD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_i_m[0:3], max_m[0:3]')
    rst.append(f'[N--wD---]    SHUFFLE.BFLY max_t_m0, max_m0, 4, 31')
    rst.append(f'[N---D---]    SHUFFLE.BFLY max_t_m1, max_m1, 4, 31')
    rst.append(f'[N---D---]    SHUFFLE.BFLY max_t_m2, max_m2, 4, 31')
    rst.append(f'[N--sD---]    SHUFFLE.BFLY max_t_m3, max_m3, 4, 31')
    rst.append(f'[N--wD---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_m[0:3], max_t_m[0:3], max_m[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 max_m[0:3], rln2_scale, max_m[0:3]')
    rst.append(f'[N---D---]    FOP.CMP_MOVC.MAX_INF.XOR_TST.BST4 max_i_m[0:3], max_m[0:3], old_max_m[0:3]')

  if with_softmax:
    update_softmax_max(rst)
    rst.append(f'[N-w-Ds--]    AF32.EXP2.BST4 alpha_m[0], alpha_m[0]')
  # MAINLOOP TCE V2 BUF 2
  rst.append('; MAINLOOP TCE V2 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  buf_idx = 2
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n2{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n2{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  rst.append(f'[N---D--w]    CTRL.NOP')
  # load V5 buf1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 3')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[0:3], rln2_scale, rst_s[0:3], max_i_m0.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[4:7], rln2_scale, rst_s[4:7], max_i_m0.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[8:11], rln2_scale, rst_s[8:11], max_i_m1.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[12:15], rln2_scale, rst_s[12:15], max_i_m1.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[16:19], rln2_scale, rst_s[16:19], max_i_m2.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[20:23], rln2_scale, rst_s[20:23], max_i_m2.neg')
    rst.append(f'[N---D---]    FOP.FMA.BST4 rst_p[24:27], rln2_scale, rst_s[24:27], max_i_m3.neg')
    rst.append(f'[N--sD---]    FOP.FMA.BST4 rst_p[28:31], rln2_scale, rst_s[28:31], max_i_m3.neg')
  else:
    copy_s2p(rst)

  # MAINLOOP TCE V3 BUF 3
  rst.append('; MAINLOOP TCE V3 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  buf_idx = 3
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  if S01_ORDER:
    rst.append(f'[Ns--D---]    ASYNC.WAIT s01_order_w_bar, s01_order_phase')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n3{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n3{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')
  if S01_ORDER:
    rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, s01_order_a_bar')
    # flip s01_order_phase
    rst.append(f'[Nw--D---]    BIT.LUT.XOR s01_order_phase, ConstI1, s01_order_phase')

  rst.append(f'[N---D-w-]    CTRL.NOP')
  # load V6 buf2
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 5')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  rst.append(f'[N---D--w]    CTRL.NOP')
  # load V7 buf3
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 7')


  # s01_zero_init update
  rst.append(f'[Nsw-D---]    FOP.MOV s01_zero_init, ConstI1')
  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T S01_MAIN_LOOP')
  ###################################################### S01 LAST_LOOP ######################################################
  rst.append('S01_LAST_LOOP:')

  ## SOFTMAX

  if with_softmax:
    rst.append(f'[Nsw-D---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_s01')
    rst.append(f'[Nw-wDs--] P0 LMA.WR.BST1 alpha_m[0], LM[sts_alpha_offset*1 + {lm_alpha_last_base}].B128, 32')
    rst.append(f'[N---Dw--]    CTRL.NOP')

  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 9')
  if with_softmax:
    rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
    softmax_exp2(rst)
    reduce_sum(rst)

  cur_w_tce_bar_id = 10
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  cvt_p(rst)

  rst.append(f'[N---D--w]    CTRL.NOP')
  # TCE V0 BUF 0
  rst.append('; TCE V0 BUF 0')
  ### WAIT 2
  cur_w_tce_bar_id = 2
  buf_idx = 0
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n0{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n0{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')



  # TCE V1 BUF 1
  rst.append('; TCE V1 BUF 1')
  ### WAIT 4
  cur_w_tce_bar_id = 4
  buf_idx = 1
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n1{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n1{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw-w]    CTRL.NOP')


  # load V4 buf0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 1')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # TCE V2 BUF 2
  rst.append('; TCE V2 BUF 2')
  ### WAIT 6
  cur_w_tce_bar_id = 6
  buf_idx = 2
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n2{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n2{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  # load V5 buf1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 3')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')


  # TCE V3 BUF 3
  rst.append('; TCE V3 BUF 3')
  ### WAIT 8
  cur_w_tce_bar_id = 8
  buf_idx = 3
  rst.append(f'[NswwD---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')

  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n3{reg_s_layout}.{compute_suffix}, s01_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s01_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n3{reg_o_layout}.{compute_suffix}, s01_zero_init')
  rst.append(f'[N---Dw-w]    CTRL.NOP')

  # load V6 buf2
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 5')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  rst.append(f'[N---D-w-]    CTRL.NOP')
  # load V7 buf3
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 7')

  rst.append(f'[N-wsD---]    FOP.MOV.BST4 lse_m_rcp[0:3], lse_m[0:3]')
  for row_idx in range(mma1_reg_m_block):
    rst.append(f'[N-swD---]    INT.BYP.TE p0, lse_m[{row_idx}].u32, ConstI0.u32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m_rcp[{row_idx}], ConstF1')
    rst.append(f'[N--sD---]    FOP.MOV lse_m_rcp[{row_idx}], lse_m_rcp[{row_idx}]')
  rst.append(f'[N--wD---]    CTRL.NOP')
  rst.append(f'[N--sD---]    AF32.RCP.BST4 lse_m_rcp[0], lse_m_rcp[0]')
  for row_idx in range(mma1_reg_m_block):
    rst.append(f'[N-swD---]    INT.BYP.TE p0, lse_m[{row_idx}].u32, ConstI0.u32')
    rst.append(f'[N-w-D---] P0 FOP.MOV lse_m_rcp[{row_idx}], ConstF0')
    rst.append(f'[N--sD---]    FOP.MOV lse_m_rcp[{row_idx}], lse_m_rcp[{row_idx}]')

  cur_w_tce_bar_id = 10
  rst.append(f'[Nsw-D---]    FOP.MOV s01_bar_phase_id, s01_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s01_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s01_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s01_bar{cur_w_tce_bar_id}_phase_id')

  # LMA lse rcp use
  if with_softmax:
    rst.append(f'[Nsw-D---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_s01')
    rst.append(f'[NwwwD--s] P0 LMA.WR.BST1 lse_m_rcp[0], LM[sts_alpha_offset*1 + {lm_lse_rcp_last_base}].B128, 32')
    rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 9')

  rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], lse_m_rcp[0:3]')

  rst.append(f'[N--sD---]    AF32.LOG2.BST4 lse_m[0], lse_m[0]')
  rst.append(f'[N--wD---]    FOP.ADD.BST4 lse_m[0:3], lse_m[0:3], old_max_m[0:3]')
  rst.append(f'[N---D---]    FOP.MUL.BST4 lse_m[0:3], lse_m[0:3], nr_log2e')

  # S01 SPLIT STORE O
  # M = seqlen*nheads
  rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI{mma2_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx_in_s01.s32')
  rst.append(f'[Nws-D---]    INT.ADD output_m.s32, output_m.s32, tile_m.s32')

  if False:
    rst.append(f'[Nsw-D---]    BIT.AND.LSL temp1, ConstI3, ConstI7, tid_in_warp')
    rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, head_stride_out.s32, temp1.s32, output_m.s32')

  else:
    rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, head_stride_out.s32, reg_n_idx_base.s32, output_m.s32')

  rst.append(f'[N--sD---]    FOP.MOV output_temp, head_stride_out')

  # is_no_split = num_splits_ptr[batch_idx + 1] - num_splits_ptr[batch_idx]) == 1
  rst.append(f'[Nsw-Do--]    LSU.LD.2D o_n0_ptr, num_splits_ptr[0:1], cache_seqlens_offset, 8, 1, _, _, _')
  rst.append(f'[Nws-D---]    INT.ADD is_no_split.s32, o_n0_ptr[0].s32.neg, o_n0_ptr[1].s32')
  rst.append(f'[Nsw-D---]    INT.BYP.TE p0, ConstI{1}, is_no_split')
  rst.append(f'[Nws-D---]    FOP.MOV is_no_split, ConstI{0}')
  rst.append(f'[Nsw-D---] P0 FOP.MOV is_no_split, ConstI{1}')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, is_no_split, ConstI{1}')

  rst.append(f'[N-w-D---]    CTRL.BR.ALLP0T S01_STORE')  # If no split, go to direct store.
  if True:  # if split, add offsets to base address.
    rst.append('S01_SPLIT_STORE:')
    rst.append(f'[Ns--D---]    FOP.MOV.BST2 output_s_ptr[0:1], oaccum_ptr[0:1]')
    # rst.append(f'[N-s-D---]    FOP.MOV.BST2 softmax_ptr[0:1], lseaccum_ptr[0:1]')
    # Calculate split_idx
    rst.append(f'[N-s-D---]    INT.MUL tmp1.s32, ConstI{4}.s32, batch_id.s32')
    #rst.append('[NwwwD---]    CTRL.BR.ALWAYS DEBUG')
    rst.append(f'[Nsw-Do--]    LSU.LD.1D tmp1, num_splits_ptr, tmp1, 4')
    rst.append(f'[Nws-D---]    INT.ADD split_idx.s32, n_split_idx.s32, tmp1.s32')

    rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_compute_dtype_size}, output_offset_base')
    rst.append(f'[Ns-wD---]    INT.MUL output_temp.s32, ConstI{16 * compute_dtype_size}.s32, output_temp.s32')
    rst.append(f'[Nww-D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, batch_stride_out.s32, split_idx.s32')
    # rst.append(f'[Nsw-D---]    FOP.MOV.BST2 temp_i[0:1], ConstI0')
    s64_mul(rst, 'output_s_offset', 'temp_i', f'ConstI{compute_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)

    rst.append(f'[Nsw-D---]    INT.ADD output_s_ptr.s64, output_s_offset.s64, output_s_ptr.s64')
    rst.append(f'[Nw--D---]    INT.ADD o_n0_ptr.s64, ConstI{0 *mma2_squad_n_block * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[N---D---]    INT.ADD o_n1_ptr.s64, ConstI{1 *mma2_squad_n_block * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[N---D---]    INT.ADD o_n2_ptr.s64, ConstI{2 *mma2_squad_n_block * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[Ns--D---]    INT.ADD o_n3_ptr.s64, ConstI{3 *mma2_squad_n_block * compute_dtype_size}.s32, output_s_ptr.s64')
  if True:
    for n_part_id in range(4):
      for mid in range(mma2_reg_m_block):
        for nid in range(mma2_reg_n_block):
          wait_fence = 'w' if mid == 0 and nid == 0 else '-'
          fence = 's' if nid == mma2_reg_n_block-1 else '-'
          reg_idx = mid * mma2_reg_n_block * 2 + nid * 2
          lsu_reg_idx = mid * mma2_reg_n_block * 2
          rst.append(f'[N--{wait_fence}D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx}], rst_o_n{n_part_id}[{reg_idx}], lse_i_m_rcp{mid}')
          rst.append(f'[N{fence}--D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx + 1}], rst_o_n{n_part_id}[{reg_idx + 1}], lse_i_m_rcp{mid}')
          # rst.append(f'[N--{wait_fence}D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx}], ConstF1')
          # rst.append(f'[N{fence}--D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx + 1}], ConstF1')
        rst.append(f'[Nw--Ds--]    LSU.ST.2D.L2 rst_o_n{n_part_id}[{lsu_reg_idx}], o_n{n_part_id}_ptr, output_offset{mid}, {compute_dtype_size}, 8, 32')
    rst.append(f'[N-wsD---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_warp')
    rst.append(f'[N-wsD---]    INT.MADD temp_i[0].s32, ConstI{mma2_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx_in_s01.s32')
    rst.append(f'[N-swD---]    INT.MADD temp_i[0].s32, batch_stride_lse.s32, temp_i[0].s32, split_idx.s32')
    rst.append(f'[N-swD---]    INT.ADD temp_i[0].s32, temp_i[0].s32, tile_m.s32')
    rst.append(f'[N-wsD---]    BIT.ROT.LSL lse_offset0, ConstI{lg_compute_dtype_size}, temp_i[0]')
    rst.append(f'[N-swD---]    INT.ADD lse_offset1.s32, ConstI{1*16*compute_dtype_size}.s32, lse_offset0.s32')
    rst.append(f'[N---D---]    INT.ADD lse_offset2.s32, ConstI{2*16*compute_dtype_size}.s32, lse_offset0.s32')
    rst.append(f'[N-wsD---]    INT.ADD lse_offset3.s32, ConstI{3*16*compute_dtype_size}.s32, lse_offset0.s32')
    rst.append(f'[N-wwDs--] P0 LSU.ST.2D.L2 lse_m0, lseaccum_ptr[0:1], lse_offset0, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Ds--] P0 LSU.ST.2D.L2 lse_m1, lseaccum_ptr[0:1], lse_offset1, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Ds--] P0 LSU.ST.2D.L2 lse_m2, lseaccum_ptr[0:1], lse_offset2, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Do--] P0 LSU.ST.2D.L2 lse_m3, lseaccum_ptr[0:1], lse_offset3, {compute_dtype_size}, 1,  _')

  #rst.append(f'[N---Dw--] CTRL.NOP')
  rst.append(f'[N-w-D---]    CTRL.BR.ALWAYS S01_LOOP_COND')

  rst.append('S01_STORE:')
  rst.append(f'[Ns--D---]    FOP.MOV.BST2 output_s_ptr[0:1], o_ptr[0:1]')
  # rst.append(f'[N-s-D---]    FOP.MOV.BST2 softmax_ptr[0:1], lse_ptr[0:1]')
  if not with_softmax:
    rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], ConstF1')

  rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_input_dtype_size}, output_offset_base')
  rst.append(f'[Ns-wD---]    INT.MUL output_temp.s32, ConstI{16 * input_dtype_size}.s32, output_temp.s32')
  rst.append(f'[Nww-D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')
  if is_varlen_q:
    rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
    rst.append(f'[Nws-Do--]    LSU.LD.1D actual_seqlen_q[0], seqlens_q_ptr, actual_seqlen_q[0], 4')
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, seq_stride_out.s32, actual_seqlen_q[0].s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, batch_stride_out.s32, batch_id.s32')
  s64_mul(rst, 'output_s_offset', 'temp_i', f'ConstI{input_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)

  rst.append(f'[Nsw-D---]    INT.ADD output_s_ptr.s64, output_s_offset.s64, output_s_ptr.s64')
  rst.append(f'[Nw--D---]    INT.ADD o_n0_ptr.s64, ConstI{0 *mma2_squad_n_block * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[N---D---]    INT.ADD o_n1_ptr.s64, ConstI{1 *mma2_squad_n_block * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[N---D---]    INT.ADD o_n2_ptr.s64, ConstI{2 *mma2_squad_n_block * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[Ns--D---]    INT.ADD o_n3_ptr.s64, ConstI{3 *mma2_squad_n_block * input_dtype_size}.s32, output_s_ptr.s64')
  if True:
    for n_part_id in range(4):
      for mid in range(mma2_reg_m_block):
        for nid in range(mma2_reg_n_block):
          wait_fence = 'w' if mid == 0 and nid == 0 else '-'
          fence = 's' if nid == mma2_reg_n_block-1 else '-'
          reg_idx = mid * mma2_reg_n_block * 2 + nid * 2
          lsu_reg_idx = mid * mma2_reg_n_block * 2
          rst.append(f'[N--{wait_fence}D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx}]{fma_suffix_lo}, rst_o_n{n_part_id}[{reg_idx}], lse_i_m_rcp{mid}')
          rst.append(f'[N{fence}--D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx + 1}]{fma_suffix_lo}, rst_o_n{n_part_id}[{reg_idx + 1}], lse_i_m_rcp{mid}')
          # rst.append(f'[N--{wait_fence}D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx}]{fma_suffix_lo}, ConstF1')
          # rst.append(f'[N{fence}--D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx + 1}]{fma_suffix_lo}, ConstF1')
        rst.append(f'[Nw--Ds--]    LSU.ST.2D.L2 rst_o_n{n_part_id}[{lsu_reg_idx}], o_n{n_part_id}_ptr, output_offset{mid}, {input_dtype_size}, 8, 16')

    for row_idx in range(mma1_reg_m_block):
      rst.append(f'[N-wsD---]    INT.BYP.TE p0, lse_m[{row_idx}].u32, ConstX{neginf_float}.u32')
      rst.append(f'[N--wD---] P0 FOP.MOV lse_m[{row_idx}], ConstX{posinf_float}')
      rst.append(f'[N-s-D---]    FOP.MOV lse_m[{row_idx}], lse_m[{row_idx}]')

    rst.append(f'[N-wsD---]    BIT.LUT.AND.TZ p0, ConstI7, tid_in_warp')
    if is_varlen_q:
      rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
      rst.append(f'[Nws-Do--]    LSU.LD.1D actual_seqlen_q[0], seqlens_q_ptr, actual_seqlen_q[0], 4')
      rst.append(f'[N-wsD---]    INT.MADD temp_i[0].s32, ConstI{mma2_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx_in_s01.s32')
      rst.append(f'[N-wsD---]    INT.MADD temp_i[0].s32, total_q.s32, blkm_id.s32, temp_i[0].s32')
      rst.append(f'[N-swD---]    INT.ADD temp_i[0].s32, temp_i[0].s32, actual_seqlen_q[0].s32')
      rst.append(f'[N-wsD---]    BIT.ROT.LSL lse_offset0, ConstI{lg_compute_dtype_size}, temp_i[0]')
      rst.append(f'[N-swD---]    FOP.MOV temp_i[0], total_q')
      rst.append(f'[N-swD---]    INT.MADD lse_offset1.s32, ConstI{1*16*compute_dtype_size}.s32, lse_offset0.s32, temp_i[0].s32')
      rst.append(f'[N---D---]    INT.MADD lse_offset2.s32, ConstI{2*16*compute_dtype_size}.s32, lse_offset0.s32, temp_i[0].s32')
      rst.append(f'[N-wsD---]    INT.MADD lse_offset3.s32, ConstI{3*16*compute_dtype_size}.s32, lse_offset0.s32, temp_i[0].s32')
    else:
      rst.append(f'[N-wsD---]    INT.MADD temp_i[0].s32, ConstI{mma2_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx_in_s01.s32')
      rst.append(f'[N-swD---]    INT.MADD temp_i[0].s32, batch_stride_lse.s32, temp_i[0].s32, batch_id.s32')
      rst.append(f'[N-swD---]    INT.ADD temp_i[0].s32, temp_i[0].s32, tile_m.s32')
      rst.append(f'[N-wsD---]    BIT.ROT.LSL lse_offset0, ConstI{lg_compute_dtype_size}, temp_i[0]')
      rst.append(f'[N-swD---]    INT.ADD lse_offset1.s32, ConstI{1*16*compute_dtype_size}.s32, lse_offset0.s32')
      rst.append(f'[N---D---]    INT.ADD lse_offset2.s32, ConstI{2*16*compute_dtype_size}.s32, lse_offset0.s32')
      rst.append(f'[N-wsD---]    INT.ADD lse_offset3.s32, ConstI{3*16*compute_dtype_size}.s32, lse_offset0.s32')
    rst.append(f'[N-wwDs--] P0 LSU.ST.2D.L2 lse_m0, lse_ptr[0:1], lse_offset0, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Ds--] P0 LSU.ST.2D.L2 lse_m1, lse_ptr[0:1], lse_offset1, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Ds--] P0 LSU.ST.2D.L2 lse_m2, lse_ptr[0:1], lse_offset2, {compute_dtype_size}, 1,  _')
    rst.append(f'[N---Do--] P0 LSU.ST.2D.L2 lse_m3, lse_ptr[0:1], lse_offset3, {compute_dtype_size}, 1,  _')

  # for (int batch_idx = begin_idx; batch_idx <= end_idx; ++batch_idx)
  rst.append('S01_LOOP_COND:')
  rst.append(f'[N-s-D---]    INT.ADD batch_id.s32, ConstI{1}.s32, batch_id.s32')
  rst.append(f'[Nsw-D---]    INT.BYP.TG p0, batch_id, end_idx') # if batch_idx == end_idx
  rst.append(f'[NwwwD---]		CTRL.BR.ALLP0T GLOBAL_END')

  rst.append(f'[Ns--D---]    INT.BYP.TE p0, batch_id, end_idx') # if batch_idx == end_idx
  # Get seqlen_k
  rst.append(f'[Nws-D---]    INT.MUL cache_seqlens_offset.s32, ConstI{size_of_int}.s32, batch_id.s32')
  rst.append(f'[N-wsD--o]    LSU.LD.2D actual_seqlen_k, cache_seqlens_ptr[0:1], cache_seqlens_offset, 4, 1, _, _, _')
  # get ceil_div(seqlen_k, get<1>(TilesShape{}))
  rst.append(f'[N-swD---]    INT.ADD temp_s.s32, ConstI{nr_n_block-1}.s32, actual_seqlen_k.s32')
  rst.append(f'[N-wsD---]    BIT.ROT.LSR tmp1, ConstI{lg2_nr_n_block}, temp_s')
  # determine end_block_idx = batch_idx == end_idx ? sched_end_block_idx : ceil_div(seqlen_k, get<1>(TileShape{}));
  rst.append(f'[N--wD---]    FOP.MOV end_block_idx, tmp1')
  rst.append(f'[Nw-sD---] P0 FOP.MOV end_block_idx, sched_end_block_idx')
  # rst.append(f'[Ns-wD---]    INT.BYP.MOVC.PRB end_block_idx.s32, sched_end_block_idx.s32, tmp1.s32.BYP0, p0')
  rst.append(f'[Ns--D---]    FOP.MOV start_block_idx, ConstI{0}')
  rst.append(f'[N-s-D---]    FOP.MOV n_split_idx, ConstI{0}')
  # Update remain_loop
  rst.append(f'[NwswD---]    INT.ADD remain_loop.s32, end_block_idx.s32, start_block_idx.neg.s32')

  rst.append(f'[Nws-D---]    INT.BYP.TLE p0, batch_id, end_idx') # if batch_idx <= end_idx

  rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T S01_LOOP_START')
  #### S01



def squad23_block(rst, block_name=None):
  rst.append(f'S23_BLOCK:')
  rst.append(f'[Ns--D---]    BIT.LUT.AND tid_in_s23, ConstI255, threadIdx_x')
  rst.append(f'[Nw--D---]    BIT.ROT.LSR warp_idx_in_s23, ConstI5, tid_in_s23')
  rst.append(f'[N-s-D---]    BIT.ROT.LSR squad_idx_in_s23, ConstI7, tid_in_s23')
  ### INIT S23 PHASE ID
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s23_bar1_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s23_bar3_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s23_bar5_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s23_bar7_phase_id, ConstI0')
  rst.append(f'[N---D---]    FOP.MOV s23_bar9_phase_id, ConstI0')
  rst.append(f'[N-s-D---]    FOP.MOV s23_bar11_phase_id, ConstI0')

  ### LOAD BLOCK TABLE PAGE ID
  # TODO:(yunqiao.jiang): now use part_id == batch_id， todo use begin_idx

  # const int start_block_idx = batch_idx == begin_idx ? sched_begin_block_idx : 0;
  ## start_block_idx+1 < end_block_idx
  ## cur_block_idx
  ## next_block_idx
  # No need to move below as they are the same regs.
  # rst.append(f'[N---D---]    FOP.MOV start_block_idx, sched_begin_block_idx')
  # rst.append(f'[N---D---]    FOP.MOV n_split_idx, begin_n_split_idx')
  # rst.append(f'[N---D---]    FOP.MOV batch_id, begin_idx')
  # rst.append(f'[N-s-D---]    BIT.ROT.LSR end_block_idx, ConstI{lg2_nr_n_block}, actual_seqlen_k')
  rst.append('S23_LOOP_START:')
  # is_no_split = num_splits_ptr[batch_idx + 1] - num_splits_ptr[batch_idx]) == 1
  # rst.append(f'[N-s-D---]    INT.MUL output_m.s32, ConstI{4}.s32, batch_id.s32')
  rst.append(f'[N--sD---]    FOP.MOV sts_q_idx, ConstI{lm_q_base}')
  rst.append(f'[Ns-wDo--]    LSU.LD.2D o_n0_ptr[0:1], num_splits_ptr, cache_seqlens_offset, 8, 1, _, _, _')
  rst.append(f'[Nws-D---]    INT.ADD is_no_split.s32, o_n0_ptr[0].s32.neg, o_n0_ptr[1].s32')
  rst.append(f'[Nsw-D---]    INT.BYP.TE p0, is_no_split, ConstI{1}')
  rst.append(f'[Nws-D---]    FOP.MOV is_no_split, ConstI{0}')
  rst.append(f'[N-w-D---] P0 FOP.MOV is_no_split, ConstI{1}')

  # int* block_table_ptr = params.block_table + batch_idx*params.block_table_batch_stride;	// (/) : (1)
  # bt_page_offset = sched_begin_block_idx * sizeof(int)
  rst.append(f'[Ns--D---]    FOP.MOV.BST2 bt_ptr[0:1], block_table_ptr[0:1]')
  rst.append(f'[Nws-D---]    INT.MUL temp_64.s64, batch_stride_block_table.s32, batch_id.s32')
  s64_mul(rst, 'temp_i', 'temp_64', f'ConstI{size_of_int}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)
  rst.append(f'[Nsw-D---]    INT.ADD bt_ptr.s64, bt_ptr.s64, temp_i.s64')

  rst.append(f'[Nsw-D---]    INT.MUL bt_page_offset.s32, ConstI{size_of_int}.s32, start_block_idx.s32')
  rst.append(f'[Nws-D--s]    LSU.LD.2D cur_page_id[0], bt_ptr[0:1], bt_page_offset, 4, 1, _, _, _')

  rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---]    INT.ADD bt_page_offset.s32, bt_page_offset.s32, ConstI{size_of_int}.s32')
  rst.append(f'[Nws-D--s] P0 LSU.LD.2D next_page_id[0], bt_ptr[0:1], bt_page_offset, 4, 1, _, _, _')

  rst.append(f'[Nw--D---]    FOP.MOV.BST4 tile_q_idxs[0:3], ConstI0')

  if is_varlen_q:
    rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
    rst.append(f'[Nws-Do--]    LSU.LD.1D actual_seqlen_q[0:1], seqlens_q_ptr, actual_seqlen_q[0], 8')
    rst.append(f'[Nsw-D---]    INT.ADD tile_q_idxs[2].s32, actual_seqlen_q[0].s32, blkm_id.s32')
    rst.append(f'[Nws-D---]    INT.ADD actual_seqlen_q[0].s32, actual_seqlen_q[0].neg.s32, actual_seqlen_q[1].s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TGE p0, blkm_id, actual_seqlen_q[0]')
    rst.append(f'[NwwwDwww]    CTRL.BR.ALLP0T S23_LOOP_COND')
  else:
    rst.append(f'[N---D---]    FOP.MOV tile_q_idxs[2], blkm_id')
    rst.append(f'[Ns--D---]    FOP.MOV tile_q_idxs[4], batch_id')

  ### LOAD Q BAR2
  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 2, tile_size_q')
  if is_varlen_q:
    rst.append(f'[Nws-D---] P0 TME.LD.4D sts_q_idx, q_desc_addr[0], tile_q_idxs[0], tile_q_dims[0], 2, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss}_{tme_load_sl}>, INNER_PERSISTENCE=CACHE_NONE, OUTER_PERSISTENCE=CACHE_NONE')
  else:
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_q_idx, q_desc_addr[0], tile_q_idxs[0], tile_q_dims[0], 2, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss}_{tme_load_sl}>, INNER_PERSISTENCE=CACHE_NONE, OUTER_PERSISTENCE=CACHE_NONE')
  # rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 1')

# {tme_load_persist_key}
  ## STS alpha/lse
  # sts_alpha_offset
  # reg_m_idx_base = (tid_in_warp // 8 + warp_idx % 4 * 4)
  # sts_alpha_offset == (squad_id * 64) + reg_m_idx_base * 4
  # sts_alpha_offset * sizeof(float)
  rst.append(f'[Nws-D---]    BIT.ROT.LSL  temp0, ConstI4, reg_m_idx_base')
  rst.append(f'[Nsw-D---]    INT.MADD sts_alpha_offset.s32, ConstI{64 * 4}.s32, temp0.s32, squad_idx_in_s23.s32')

  if False:
    ### WAIT 1
    cur_w_tme_bar_id = 1
    cur_ld_bar_id = 2
    ld_buf_base = lm_kv_buffer0_base
    rst.append(f'[Ns--D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')

    rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
    # flip bar1_phase_id
    rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### LOAD Q Rope BAR2
  rst.append(f'[N-s-D---]    FOP.MOV sts_q_idx, ConstI{lm_q_rope_base}')
  rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS 2, tile_size_q_rope')
  if is_varlen_q:
    rst.append(f'[Nws-D---] P0 TME.LD.4D sts_q_idx, q_rope_desc_addr[0], tile_q_idxs[0], tile_q_rope_dims[0], 2, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss}_{tme_load_sl}>, INNER_PERSISTENCE=CACHE_NONE, OUTER_PERSISTENCE=CACHE_NONE')
  else:
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_q_idx, q_rope_desc_addr[0], tile_q_idxs[0], tile_q_rope_dims[0], 2, <{tme_preload}.{tme_load_sg_q}_{tme_load_ss}_{tme_load_sl}>, INNER_PERSISTENCE=CACHE_NONE, OUTER_PERSISTENCE=CACHE_NONE')


  rst.append(f'[N---D--w]    CTRL.NOP')
  rst.append(f'[N-w-D---]    FOP.MOV.BST4 tile_kv_idxs[0:3], ConstI0')
  # rst.append(f'[N---D---]    FOP.MOV cur_page_id, ConstI1')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_buffer0_base}')

  rst.append(f'[Nsw-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  cur_ld_bar_id = 2
  # TME LD K0 BUF 0
  rst.append('; TME LD K0 BUF 0')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{0}')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_buffer0_base}')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')


  rst.append(f'[Nsw-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  cur_ld_bar_id = 4
  # TME LD K1 BUF 1
  rst.append('; TME LD K1 BUF 1')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{64}')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_buffer1_base}')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  cur_ld_bar_id = 6
  # TME LD K2 BUF 2
  rst.append('; TME LD K2 BUF 2')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{128}')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_buffer2_base}')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  cur_ld_bar_id = 8
  # TME LD K3 BUF 3
  rst.append('; TME LD K3 BUF 3')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{192}')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{lm_kv_buffer3_base}')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # LD K4 BUF P
  # TME LD K4 BUF P
  rst.append('; TME LD K4 BUF P')
  rst.append(f'[N-w-D---]    FOP.MOV sts_kv_idx, ConstI{lm_key4_base}')
  rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
  cur_ld_bar_id = 10
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  ### ARRIVE 10 to S01 TCE K4
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')
  ### ARRIVE 11
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 11')

  ### S23 TCE desc
  rst.append(f'[N---D---]    FOP.MOV s23_zero_init, ConstI0')
  rst.append(f'[N-s-D---]    FOP.MOV s23_tce_p_desc, ConstI{TCE.tce_lms_desc(lm_p_base, nr_k_block*io_dtype.bits//8, tce_load_sg_p)}')
  rst.append(f'[N--sD---]    FOP.MOV s23_tce_v_desc, ConstI{TCE.tce_lms_desc(lm_kv_buffer0_base, nr_k_block*io_dtype.bits//8, tce_load_sg_v)}')
  rst.append(f'[Nsw-D---]    INT.MADD s23_tce_p_desc.s32, ConstI{mma2_squad_m_block * mma2_squad_k_block * io_dtype.bits // 8}.s32, s23_tce_p_desc.s32, squad_idx_in_s23.s32')


  ### WAIT 1
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  # TME LD K5 BUF 0
  rst.append('; TME LD K5 BUF 0')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
    # rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}>')
  ### ARRIVE 2 to S01 TCE K5
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### WAIT 3
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base
  # TME LD K6 BUF 1
  rst.append('; TME LD K6 BUF 1')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
    # rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}>')
  ### ARRIVE 4 to S01 TCE K6
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### WAIT 5
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  # TME LD K7 BUF 2
  rst.append('; TME LD K7 BUF 2')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
    # rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}>')
  ### ARRIVE 6 to S01 TCE K7
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### WAIT 7
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  # TME LD K8 BUF 3
  rst.append('; TME LD K8 BUF 3')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{512}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
    # rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}>')
  ### ARRIVE 8 to S01 TCE K8
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append(f'[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ALLP0F S23_LAST_LOOP_LOAD_V')
  if False:
    # TME Prefetch LD Key4
    rst.append('; MAINLOOP TME Prefetch LD Key4')
    rst.append(f'[Nsw-D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

    # TME Prefetch LD Key5
    rst.append('; MAINLOOP TME Prefetch LD Key5')


    rst.append(f'[Nsw-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

    # TME Prefetch LD Key6
    rst.append('; MAINLOOP TME Prefetch LD Key7')
    rst.append(f'[Nsw-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

    # TME Prefetch LD Key7
    rst.append('; MAINLOOP TME Prefetch LD Key7')
    rst.append(f'[Nsw-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')


    # TME Prefetch LD Key8
    rst.append('; MAINLOOP TME Prefetch LD Key8')
    rst.append(f'[Nsw-D---]    FOP.MOV tile_kv_idxs[0], ConstI{512}')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')


  # TME LD Next K0 BUF 0
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  ld_k_offset = 0
  rst.append('; TME LD Next K0 BUF 0')
  # TODO:(yunqiao.jiang) update K BLOCK ID, Now use contig ID
  ## rst.append(f'[Nws-D---]    INT.ADD tile_kv_idxs[4].s32, tile_kv_idxs[4].s32, ConstI1.s32')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  # TME LD Next K1 BUF 1
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base
  ld_k_offset = 64
  rst.append('; TME LD Next K1 BUF 1')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  ## rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # TME LD Next K2 BUF 2
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  ld_k_offset = 128
  rst.append('; TME LD Next K2 BUF 2')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  ## rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # TME LD Next K3 BUF 3
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  ld_k_offset = 192
  rst.append('; TME LD Next K3 BUF 3')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  ## rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  rst.append(f'[NwwwD---]    CTRL.BR.ALWAYS S23_MAIN_LOOP')

  rst.append('S23_LAST_LOOP_LOAD_V:')
  ### LASTLOOP LOAD V WAIT 1
  rst.append('; LASTLOOP TME LD V0 BUF 0')
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{0}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')


  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### LASTLOOP LOAD V WAIT 3
  rst.append('; LASTLOOP TME LD V1 BUF 1')
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base
  # TME LD V1 BUF 1
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{64}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 4 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  ### LASTLOOP LOAD V WAIT 5
  rst.append('; LASTLOOP TME LD V2 BUF 2')
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  # TME LD V2 BUF 2
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{128}')

  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 6 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip bar5_phase_id
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')



  ### LASTLOOP LOAD V WAIT 7
  rst.append('; LASTLOOP TME LD V3 BUF 3')
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  # TME LD V3 BUF 3
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{192}')

  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 8 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip bar5_phase_id
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  rst.append(f'[NwwwD---]    CTRL.BR.ALWAYS S23_LAST_LOOP')

  ###################################################### S23 MAIN_LOOP ######################################################
  rst.append('S23_MAIN_LOOP:')

  # MAINLOOP TME LD K4 BUF P
  ### SYNC S23 to load P
  rst.append('; MAINLOOP TME LD K4 BUF P')
  ### WAIT 11
  cur_w_tme_bar_id = 11
  cur_ld_bar_id = 10
  # LD K4 BUF P
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
  rst.append(f'[N---D---]    FOP.MOV sts_kv_idx, ConstI{lm_key4_base}')
  rst.append(f'[Nws-D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Nsw-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  ### ARRIVE 10 to S01 TCE K4
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # MAINLOOP TME LD K5 BUF 0
  rst.append('; MAINLOOP TME LD K5 BUF 0')
  ### WAIT 1
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  ## rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')

  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  ### ARRIVE 2 to S01 TCE K5
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # MAINLOOP TME LD K6 BUF 1
  rst.append('; MAINLOOP TME LD K6 BUF 1')
  ### WAIT 3
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  ### ARRIVE 4 to S01 TCE K6
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')
  if with_softmax:
    ### MAINLOOP WAIT 3 -> LMA.RD alpha
    rst.append(f'[N--wD--s]    LMA.RD.BST1 alpha_m[0], LM[sts_alpha_offset*1 + {lm_alpha_base}].B128, 32')


  # MAINLOOP TME LD K7 BUF 2
  rst.append('; MAINLOOP TME LD K7 BUF 2')
  ### WAIT 5
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  ### ARRIVE 6 to S01 TCE K7
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  rst.append(f'[N---D--w]    CTRL.NOP')
  if with_softmax:
    rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[0:3], rst_o_n4[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[4:7], rst_o_n4[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[8:11], rst_o_n4[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[12:15], rst_o_n4[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[16:19], rst_o_n4[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[20:23], rst_o_n4[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[24:27], rst_o_n4[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[28:31], rst_o_n4[28:31], alpha_i_m[3]')

  # MAINLOOP TME LD K8 BUF 3
  rst.append('; MAINLOOP TME LD K8 BUF 3')
  ### WAIT 7
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{512}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_COL:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')

  ### ARRIVE 8 to S01 TCE K8
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[0:3], rst_o_n5[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[4:7], rst_o_n5[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[8:11], rst_o_n5[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[12:15], rst_o_n5[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[16:19], rst_o_n5[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[20:23], rst_o_n5[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[24:27], rst_o_n5[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[28:31], rst_o_n5[28:31], alpha_i_m[3]')

  # MAINLOOP TME LD V0 BUF 0
  rst.append('; MAINLOOP TME LD V0 BUF 0')
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  # rst.append(f'[Nws-D---]    INT.ADD tile_kv_idxs[4].s32, tile_kv_idxs[4].s32, ConstI1.neg.s32')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{0}')
  rst.append(f'[N---D---]    FOP.MOV v_cur_page_id, cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[N---D---]    FOP.MOV cur_page_id, next_page_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')
  # TODO:(yunqiao.jiang): load next_page_id
  rst.append(f'[Nws-D---]    INT.BYP.TG p0, remain_loop.s32, ConstI1.s32')
  rst.append(f'[Nsw-D---]    INT.ADD bt_page_offset.s32, bt_page_offset.s32, ConstI{size_of_int}.s32')
  rst.append(f'[Nws-D--s] P0 LSU.LD.2D next_page_id[0], bt_ptr[0:1], bt_page_offset, 4, 1, _, _, _')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 2 to S01 TCE V0
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_PREFETCH:
    # MAINLOOP TME LD Prefetch Key0
    rst.append('; MAINLOOP TME Prefetch LD Key BUF 0')
    rst.append(f'[N-w-D--w]    FOP.MOV tile_kv_idxs[0], ConstI{0}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[0:3], rst_o_n6[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[4:7], rst_o_n6[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[8:11], rst_o_n6[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[12:15], rst_o_n6[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[16:19], rst_o_n6[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[20:23], rst_o_n6[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[24:27], rst_o_n6[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[28:31], rst_o_n6[28:31], alpha_i_m[3]')

  # MAINLOOP TME LD V1 BUF 1
  rst.append('; MAINLOOP TME LD V1 BUF 1')
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base

  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{64}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 4 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_PREFETCH:
    # MAINLOOP TME LD Prefetch Key1
    rst.append('; MAINLOOP TME Prefetch LD Key BUF 1')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{64}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[0:3], rst_o_n7[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[4:7], rst_o_n7[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[8:11], rst_o_n7[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[12:15], rst_o_n7[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[16:19], rst_o_n7[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[20:23], rst_o_n7[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[24:27], rst_o_n7[24:27], alpha_i_m[3]')
    rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_o_n7[28:31], rst_o_n7[28:31], alpha_i_m[3]')

  ### MAINLOOP LOAD V2 BUF 2
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  rst.append('; MAINLOOP TME LD V2 BUF 2')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{128}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 6 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_PREFETCH:
    # MAINLOOP TME LD Prefetch Key2
    rst.append('; MAINLOOP TME Prefetch LD Key BUF 2')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{128}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  ### MAINLOOP LOAD V3 BUF 3
  rst.append('; MAINLOOP TME LD V3 BUF 3')
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{192}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 8 to S01 TCE V1
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key3
    rst.append('; MAINLOOP TME Prefetch LD Key 3')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{192}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')


  ### MAINLOOP LOAD V4 BUF 0
  rst.append('; MAINLOOP TME LD V4 BUF 0')
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 1
  ld_buf_base = lm_kv_buffer0_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  # NOTE flip before ARRIVE
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 1 to S23 TCE V4
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key4
    rst.append('; MAINLOOP TME Prefetch LD Key4')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  ### MAINLOOP LOAD V5 BUF 1
  rst.append('; MAINLOOP TME LD V5 BUF 1')
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 3
  ld_buf_base = lm_kv_buffer1_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key5
    rst.append('; MAINLOOP TME Prefetch LD Key5')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  ### MAINLOOP LOAD V6 BUF 2
  rst.append('; MAINLOOP TME LD V6 BUF 2')
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 5
  ld_buf_base = lm_kv_buffer2_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v} ')

  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key6
    rst.append('; MAINLOOP TME Prefetch LD Key6')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')

  # TODO:(yunqiao.jiang) check TME LOAD V7 AND TCE V4 pos
  ### MAINLOOP LOAD V7 BUF 3
  rst.append('; MAINLOOP TME LD V7 BUF 3')
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 7
  ld_buf_base = lm_kv_buffer3_base
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')
  rst.append(f'[N---D---]    FOP.MOV tile_kv_idxs[4], v_cur_page_id')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')


  ### WAIT 11 ASYNC S23
  rst.append('; MAINLOOP ASYNC S23')
  cur_w_tce_bar_id = 11
  rst.append(f'[Nsw-D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[N-s-D---]    ASYNC.ARRIVE phase_id, {cur_w_tce_bar_id}')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key7
    rst.append('; MAINLOOP TME Prefetch LD Key7')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')


  ### wait lsu ld next page id
  rst.append('; MAINLOOP WAIT LSU.LD NEXT PAGE ID')
  rst.append(f'[N---D--w]    CTRL.NOP')

  if LD_Key_PREFETCH:
    # MAINLOOP TME Prefetch LD Key8
    rst.append('; MAINLOOP TME Prefetch LD Key8')
    rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{512}')
    rst.append(f'[Ns--D---]    FOP.MOV tile_kv_idxs[4], next_page_id')
    if LD_Key_COL:
      rst.append(f'[Nws-D---] P0 TME.LD.5D _, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], _, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_prefetch_load_persist_key}')


  cur_w_tce_bar_id = 11
  rst.append(f'[Nw-sD---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append('; MAINLOOP ASYNC S23')

  # MAINLOOP TCE V4 BUF 0
  rst.append('; MAINLOOP TCE V4 BUF 0')
  ### WAIT 1
  cur_w_tce_bar_id = 1
  buf_idx = 0
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')

  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n4{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n4{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')

  # MAINLOOP TCE V5 BUF 1
  rst.append('; MAINLOOP TCE V5 BUF 1')
  ### WAIT 3
  cur_w_tce_bar_id = 3
  buf_idx = 1
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')

  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n5{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n5{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dww-]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')


  # TODO:(yunqiao.jiang) update K BLOCK ID if remainloop > 1 load next
  ## rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[4], PAGE_ID')
  rst.append('; MAINLOOP TME LD Next K0 or V0 BUF 0')
  # TME LD Next K0 BUF 0
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 2
  ld_buf_base = lm_kv_buffer0_base
  ld_k_offset = 0
  ## NOTE: ARRIVE HERE
  rst.append(f'[Ns--D---]    ASYNC.ARRIVE phase_id, {cur_w_tme_bar_id}')
  # TODO:(yunqiao.jiang) update K BLOCK ID, Now use contig ID

  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  if LD_Key_COL:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    # rst.append(f'[Nws-D---]    FOP.ADD tile_kv_idxs[4], tile_kv_idxs[4], ConstI2')
    rst.append(f'[Nws-D---] P0 FOP.MOV tile_kv_idxs[4], next_page_id')
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  if LD_Key_ROW:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    # rst.append(f'[Nws-D---] P0 INT.ADD tile_kv_idxs[4].s32, tile_kv_idxs[4].s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 FOP.MOV tile_kv_idxs[4], cur_page_id')
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # MAINLOOP TCE V6 BUF 2
  rst.append('; MAINLOOP TCE V6 BUF 2')
  ### WAIT 5
  cur_w_tce_bar_id = 5
  buf_idx = 2
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')

  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n6{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n6{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dw-w]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')


  # MAINLOOP TME LD Next K1 BUF 1

  rst.append('; MAINLOOP TME LD Next K1 or V1 BUF 1')
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 4
  ld_buf_base = lm_kv_buffer1_base
  ld_k_offset = 64

  ## NOTE: ARRIVE HERE
  rst.append(f'[Ns--D---]    ASYNC.ARRIVE phase_id, {cur_w_tme_bar_id}')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  if LD_Key_COL:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  if LD_Key_ROW:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')


  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  # MAINLOOP TCE V7 BUF 3
  rst.append('; MAINLOOP TCE V7 BUF 3')
  ### WAIT 7
  cur_w_tce_bar_id = 7
  buf_idx = 3
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')

  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n7{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n7{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dww-]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')

  ### ARRIVE 2 WAIT TCE V7 and  S01 TCE V0
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, 2')
  rst.append('; MAINLOOP TME LD Next K2 BUF 2')

  # MAINLOOP TME LD Next K2 BUF 2
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 6
  ld_buf_base = lm_kv_buffer2_base
  ld_k_offset = 128

  ## NOTE: ARRIVE HERE
  rst.append(f'[Ns--D---]    ASYNC.ARRIVE phase_id, {cur_w_tme_bar_id}')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  if LD_Key_COL:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  if LD_Key_ROW:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')


  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  # MAINLOOP TME LD Next K3 BUF 3
  rst.append('; MAINLOOP TME LD Next K3 BUF 3')
  rst.append(f'[N---D--w]    CTRL.NOP')

  ### ARRIVE 4 WAIT TCE V7 dfence and S01 LMA alpha
  rst.append(f'[N-w-D---]    ASYNC.ARRIVE phase_id, 4')
  rst.append('; MAINLOOP TME LD Next K2 BUF 2')

  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 8
  ld_buf_base = lm_kv_buffer3_base
  ld_k_offset = 192

  ## NOTE: ARRIVE HERE
  rst.append(f'[Ns--D---]    ASYNC.ARRIVE phase_id, {cur_w_tme_bar_id}')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{ld_k_offset}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  if LD_Key_COL:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TG.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, key_desc_addr[0], tile_kv_idxs[0], tile_key_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_key}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_key}')
  if LD_Key_ROW:
    rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
    rst.append(f'[Nsw-D---]    INT.BYP.TE.AP p0, remain_loop.s32, ConstI1.s32')
    rst.append(f'[Nws-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nsw-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {6}')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {8}')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {11}')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append('[Ns--D---]    FOP.MOV s23_zero_init, ConstI1')
  rst.append('[Nws-D---]    INT.ADD remain_loop.s32, ConstI1.neg.s32, remain_loop.s32')
  rst.append('[NwswD---]    INT.BYP.TG p0, remain_loop.s32, ConstI0.s32')
  rst.append('[NwwwD---]    CTRL.BR.ANYP0T S23_MAIN_LOOP')


  ###################################################### S23 LAST_LOOP ######################################################
  # LAST LOOP LOAD V
  rst.append('S23_LAST_LOOP:')

  ### WAIT 9
  cur_w_tce_bar_id = 9
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # flip
  rst.append(f'[Nws-D--w]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')
  if with_softmax:
    rst.append(f'[N--wD--s]    LMA.RD.BST1 alpha_m[0], LM[sts_alpha_offset*1 + {lm_alpha_last_base}].B128, 32')

  ### WAIT S23 11
  cur_w_tme_bar_id = 11
  rst.append(f'[Nsw-D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')


  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 10')

  ### LOAD V4 WAIT 1
  cur_w_tme_bar_id = 1
  cur_ld_bar_id = 1
  ld_buf_base = lm_kv_buffer0_base
  # TME LD V4 BUF 0
  rst.append('; TME LD V4 BUF 0')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{256}')
  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    INT.BYP.TE p0, warp_idx_in_s23.s32, ConstI0.s32')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')
  ### ARRIVE 1 to S23 TCE V4
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  # flip bar1_phase_id
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  ### WAIT LMA.RD alpha
  rst.append(f'[N---D--w]    CTRL.NOP')
  if with_softmax:
    rst.append(f'[N---D---]    FOP.MOV.BST4 alpha_i_m[0:3], alpha_m[0:3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[0:3], rst_o_n4[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[4:7], rst_o_n4[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[8:11], rst_o_n4[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[12:15], rst_o_n4[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[16:19], rst_o_n4[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[20:23], rst_o_n4[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[24:27], rst_o_n4[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n4[28:31], rst_o_n4[28:31], alpha_i_m[3]')

  ### LOAD V5 WAIT 3
  cur_w_tme_bar_id = 3
  cur_ld_bar_id = 3
  ld_buf_base = lm_kv_buffer1_base
  # TME LD V5 BUF 1
  rst.append('; TME LD V5 BUF 1')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{320}')

  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[0:3], rst_o_n5[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[4:7], rst_o_n5[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[8:11], rst_o_n5[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[12:15], rst_o_n5[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[16:19], rst_o_n5[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[20:23], rst_o_n5[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[24:27], rst_o_n5[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n5[28:31], rst_o_n5[28:31], alpha_i_m[3]')

  ### LOAD V6 WAIT 5
  cur_w_tme_bar_id = 5
  cur_ld_bar_id = 5
  ld_buf_base = lm_kv_buffer2_base
  # TME LD V6 BUF 2
  rst.append('; TME LD V6 BUF 2')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{384}')

  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')


  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[0:3], rst_o_n6[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[4:7], rst_o_n6[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[8:11], rst_o_n6[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[12:15], rst_o_n6[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[16:19], rst_o_n6[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[20:23], rst_o_n6[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[24:27], rst_o_n6[24:27], alpha_i_m[3]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n6[28:31], rst_o_n6[28:31], alpha_i_m[3]')

  ### LOAD V7 WAIT 7
  cur_w_tme_bar_id = 7
  cur_ld_bar_id = 7
  ld_buf_base = lm_kv_buffer3_base
  # TME LD V7 BUF 3
  rst.append('; TME LD V7 BUF 3')
  rst.append(f'[N-w-D---]    FOP.MOV tile_kv_idxs[0], ConstI{448}')

  rst.append(f'[N---D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tme_bar_id}_phase_id')
  rst.append(f'[Ns--D---]    FOP.MOV sts_kv_idx, ConstI{ld_buf_base}')

  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tme_bar_id}, s23_bar_phase_id')

  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tme_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tme_bar_id}_phase_id')
  if LD_Key_ROW:
    rst.append(f'[Nsw-D---] P0 ASYNC.ADD_TRANS {cur_ld_bar_id}, tile_size_key')
    rst.append(f'[Nws-D---] P0 TME.LD.5D sts_kv_idx, v_desc_addr[0], tile_kv_idxs[0], tile_v_dims[0], {cur_ld_bar_id}, <{tme_preload}.{tme_load_sg_v}_{tme_load_ss}_{tme_load_sl}> {tme_load_persist_v}')

  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, {cur_ld_bar_id}')

  if with_softmax:
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[0:3], rst_o_n7[0:3], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[4:7], rst_o_n7[4:7], alpha_i_m[0]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[8:11], rst_o_n7[8:11], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[12:15], rst_o_n7[12:15], alpha_i_m[1]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[16:19], rst_o_n7[16:19], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[20:23], rst_o_n7[20:23], alpha_i_m[2]')
    rst.append(f'[N---D---]    FOP.MUL.BST4 rst_o_n7[24:27], rst_o_n7[24:27], alpha_i_m[3]')
    rst.append(f'[N--sD---]    FOP.MUL.BST4 rst_o_n7[28:31], rst_o_n7[28:31], alpha_i_m[3]')

  if True:
    ### WAIT 11 ASYNC S23
    rst.append('; ASYNC S23')
    cur_w_tce_bar_id = 11
    rst.append(f'[Nsw-D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
    rst.append(f'[N-s-D---]    ASYNC.ARRIVE phase_id, {cur_w_tce_bar_id}')
    rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
    # flip
    rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')
    rst.append('; ASYNC S23')

  ### WAIT 1
  cur_w_tce_bar_id = 1
  buf_idx = 0
  rst.append(f'[Nsw-D---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # TCE V4 BUF 0
  rst.append('; TCE V4 BUF 0')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n4{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n4{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dw--]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')


  ### WAIT 3
  cur_w_tce_bar_id = 3
  buf_idx = 1
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # TCE V5 BUF 1
  rst.append('; TCE V5 BUF 1')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n5{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n5{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dww-]    CTRL.NOP')
  rst.append(f'[N---D---]    ASYNC.ARRIVE phase_id, 10')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')

  ### WAIT 5
  cur_w_tce_bar_id = 5
  buf_idx = 2
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # TCE V6 BUF 2
  rst.append('; TCE V6 BUF 2')
  rst.append(f'[N--wDSs-]    TCE.SQMMA.M64N64K64 rst_o_n6{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n6{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dw-w]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')

  ### WAIT 7
  cur_w_tce_bar_id = 7
  buf_idx = 3
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # TCE V7 BUF 3
  rst.append('; TCE V7 BUF 3')
  rst.append(f'[N--wDS-s]    TCE.SQMMA.M64N64K64 rst_o_n7{reg_s_layout}.{compute_suffix}, s23_tce_p_desc.x0y0.{input_suffix}.{suffix_tce_mma2_a}, s23_tce_v_desc.x0y{buf_idx}.{input_suffix}.{suffix_tce_mma2_b}, rst_o_n7{reg_s_layout}.{compute_suffix}, s23_zero_init')
  rst.append(f'[N---Dww-]    CTRL.NOP')

  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')


  ### WAIT 9
  cur_w_tce_bar_id = 9
  rst.append(f'[NswwD---]    FOP.MOV s23_bar_phase_id, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[Nws-D---]    ASYNC.WAIT {cur_w_tce_bar_id}, s23_bar_phase_id')
  # flip
  rst.append(f'[Nws-D---]    BIT.LUT.XOR s23_bar{cur_w_tce_bar_id}_phase_id, ConstI1, s23_bar{cur_w_tce_bar_id}_phase_id')
  rst.append(f'[NwwwD--s]    LMA.RD.BST1 lse_m_rcp[0], LM[sts_alpha_offset*1 + {lm_lse_rcp_last_base}].B128, 32')
  rst.append(f'[N---D-ww]    CTRL.NOP')

  # S23 SPLIT STORE O
  # M = seqlen*nheads
  rst.append(f'[Nws-D---]    INT.MADD output_m.s32, ConstI{mma2_squad_m_block}.s32, reg_m_idx_base.s32, squad_idx_in_s23.s32')
  rst.append(f'[Nws-D---]    INT.ADD output_m.s32, output_m.s32, tile_m.s32')
  rst.append(f'[Nsw-D---]    INT.MADD output_offset_base.s32, head_stride_out.s32, reg_n_idx_base.s32, output_m.s32')
  rst.append(f'[N--sD---]    FOP.MOV output_temp, head_stride_out')
  # rst.append(f'[N-s-D---] P0 FOP.MOV.BST2 softmax_ptr[0:1], lse_ptr[0:1]')
  # rst.append(f'[N-s-D---]!P0 FOP.MOV.BST2 softmax_ptr[0:1], lseaccum_ptr[0:1]')
  rst.append(f'[Ns--D---]    INT.BYP.TE p0, is_no_split, ConstI1')

  rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T S23_STORE')  # If no split, go to direct store.
  if True:  # if split, add offsets to base address.
    rst.append('S23_SPLIT_STORE:')
    if not with_softmax:
      rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], ConstF1')
    else:
      rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], lse_m_rcp[0:3]')

    rst.append(f'[Nsw-D---]    FOP.MOV.BST2 output_s_ptr[0:1], oaccum_ptr[0:1]')
    # Calculate split_idx
    rst.append(f'[N-s-D---]    INT.MUL tmp1.s32, ConstI{4}.s32, batch_id.s32')
    #rst.append('[NwwwD---]    CTRL.BR.ALWAYS DEBUG')
    rst.append(f'[Nsw-Do--]    LSU.LD.1D tmp1, num_splits_ptr, tmp1, 4')
    rst.append(f'[Nws-D---]    INT.ADD split_idx.s32, n_split_idx.s32, tmp1.s32')

    rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_compute_dtype_size}, output_offset_base')
    rst.append(f'[Ns-wD---]    INT.MUL output_temp.s32, ConstI{16 * compute_dtype_size}.s32, output_temp.s32')
    rst.append(f'[Nww-D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, batch_stride_out.s32, split_idx.s32')
    # rst.append(f'[Nsw-D---]    FOP.MOV.BST2 temp_i[0:1], ConstI0')
    s64_mul(rst, 'output_s_offset', 'temp_i', f'ConstI{compute_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)


    rst.append(f'[Nsw-D---]    INT.ADD output_s_ptr.s64, output_s_offset.s64, output_s_ptr.s64')
    rst.append(f'[Nw--D---]    INT.ADD o_n4_ptr.s64, ConstI{(256 + 0 * mma2_squad_n_block) * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[N---D---]    INT.ADD o_n5_ptr.s64, ConstI{(256 + 1 * mma2_squad_n_block) * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[N---D---]    INT.ADD o_n6_ptr.s64, ConstI{(256 + 2 * mma2_squad_n_block) * compute_dtype_size}.s32, output_s_ptr.s64')
    rst.append(f'[Ns--D---]    INT.ADD o_n7_ptr.s64, ConstI{(256 + 3 * mma2_squad_n_block) * compute_dtype_size}.s32, output_s_ptr.s64')
  if True:
    for n_part_id in range(4, 8):
      for mid in range(mma2_reg_m_block):
        for nid in range(mma2_reg_n_block):
          wait_fence = 'w' if mid == 0 and nid == 0 else '-'
          fence = 's' if nid == mma2_reg_n_block-1 else '-'
          reg_idx = mid * mma2_reg_n_block * 2 + nid * 2
          lsu_reg_idx = mid * mma2_reg_n_block * 2
          rst.append(f'[N--{wait_fence}D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx}], rst_o_n{n_part_id}[{reg_idx}], lse_i_m_rcp{mid}')
          rst.append(f'[N{fence}--D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx + 1}], rst_o_n{n_part_id}[{reg_idx + 1}], lse_i_m_rcp{mid}')
          # rst.append(f'[N--{wait_fence}D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx}], ConstF1')
          # rst.append(f'[N{fence}--D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx + 1}], ConstF1')
        rst.append(f'[Nws-Ds--]    LSU.ST.2D.L2 rst_o_n{n_part_id}[{lsu_reg_idx}], o_n{n_part_id}_ptr, output_offset{mid}, {compute_dtype_size}, 8, 32')
    rst.append(f'[N-w-D---]    CTRL.BR.ALWAYS S23_LOOP_COND')

  rst.append('S23_STORE:')
  rst.append(f'[Ns--D---]    FOP.MOV.BST2 output_s_ptr[0:1], o_ptr[0:1]')
  # TODO:(yunqiao.jiang) stable check fail
  if not with_softmax:
    rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], ConstF1')
  else:
    rst.append(f'[N--sD---]    FOP.MOV.BST4 lse_i_m_rcp[0:3], lse_m_rcp[0:3]')

  rst.append(f'[Nws-D---]    BIT.ROT.LSL output_offset_base, ConstI{lg_input_dtype_size}, output_offset_base')
  rst.append(f'[Ns-wD---]    INT.MUL output_temp.s32, ConstI{16 * input_dtype_size}.s32, output_temp.s32')
  rst.append(f'[Nww-D---]    INT.MADD output_offset[0].s32, ConstI0.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[1].s32, ConstI1.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[N---D---]    INT.MADD output_offset[2].s32, ConstI2.s32, output_offset_base.s32, output_temp.s32')
  rst.append(f'[Ns--D---]    INT.MADD output_offset[3].s32, ConstI3.s32, output_offset_base.s32, output_temp.s32')
  if is_varlen_q:
    rst.append(f'[Nsw-D---]    INT.MUL actual_seqlen_q[0].s32, ConstI{4}.s32, batch_id.s32')
    rst.append(f'[Nws-Do--]    LSU.LD.1D actual_seqlen_q[0], seqlens_q_ptr, actual_seqlen_q[0], 4')
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, seq_stride_out.s32, actual_seqlen_q[0].s32')
  else:
    rst.append(f'[Nsw-D---]    INT.MUL temp_i.s64, batch_stride_out.s32, batch_id.s32')
  s64_mul(rst, 'output_s_offset', 'temp_i', f'ConstI{input_dtype_size}',['[Nws-D---]','[Nsw-D---]','[Nsw-D---]'], src1_64bit=False)

  rst.append(f'[Nsw-D---]    INT.ADD output_s_ptr.s64, output_s_offset.s64, output_s_ptr.s64')
  rst.append(f'[Nw--D---]    INT.ADD o_n4_ptr.s64, ConstI{(256 + 0 * mma2_squad_n_block) * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[N---D---]    INT.ADD o_n5_ptr.s64, ConstI{(256 + 1 * mma2_squad_n_block) * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[N---D---]    INT.ADD o_n6_ptr.s64, ConstI{(256 + 2 * mma2_squad_n_block) * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[Ns--D---]    INT.ADD o_n7_ptr.s64, ConstI{(256 + 3 * mma2_squad_n_block) * input_dtype_size}.s32, output_s_ptr.s64')
  rst.append(f'[Ns--D---]    INT.BYP.TE p0, is_no_split, ConstI{1}')

  if True:
    for n_part_id in range(4, 8):
      for mid in range(mma2_reg_m_block):
        for nid in range(mma2_reg_n_block):
          wait_fence = 'w' if mid == 0 and nid == 0 else '-'
          fence = 's' if nid == mma2_reg_n_block-1 else '-'
          reg_idx = mid * mma2_reg_n_block * 2 + nid * 2
          lsu_reg_idx = mid * mma2_reg_n_block * 2
          rst.append(f'[N--{wait_fence}D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx}]{fma_suffix_lo}, rst_o_n{n_part_id}[{reg_idx}], lse_i_m_rcp{mid}')
          rst.append(f'[N{fence}--D---]    FOP.MUL rst_o_n{n_part_id}[{reg_idx + 1}]{fma_suffix_lo}, rst_o_n{n_part_id}[{reg_idx + 1}], lse_i_m_rcp{mid}')
          # rst.append(f'[N--{wait_fence}D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx}]{fma_suffix_lo}, ConstF1')
          # rst.append(f'[N{fence}--D---]    FOP.MOV rst_o_n{n_part_id}[{reg_idx + 1}]{fma_suffix_lo}, ConstF1')
        rst.append(f'[Nw--Ds--]    LSU.ST.2D.L2 rst_o_n{n_part_id}[{lsu_reg_idx}], o_n{n_part_id}_ptr, output_offset{mid}, {input_dtype_size}, 8, 16')

  # for (int batch_idx = begin_idx; batch_idx <= end_idx; ++batch_idx)
  # if not iter0, move 0 to start_block_idx, n_split_idx
  # if final iter, move sched_end_block_idx to end_block_idx
  rst.append('S23_LOOP_COND:')
  rst.append(f'[N-s-Dw--]    INT.ADD batch_id.s32, ConstI{1}.s32, batch_id.s32')
  rst.append(f'[Nsw-D---]    INT.BYP.TG p0, batch_id, end_idx') # if batch_idx == end_idx
  rst.append(f'[NwwwD---]		CTRL.BR.ALLP0T GLOBAL_END')

  rst.append(f'[Nsw-D---]    INT.BYP.TE p0, batch_id, end_idx') # if batch_idx == end_idx
  # Get seqlen_k
  rst.append(f'[Nws-D---]    INT.MUL cache_seqlens_offset.s32, ConstI{size_of_int}.s32, batch_id.s32')
  rst.append(f'[N-wsD--o]    LSU.LD.2D actual_seqlen_k, cache_seqlens_ptr[0:1], cache_seqlens_offset, 4, 1, _, _, _')
  # get ceil_div(seqlen_k, get<1>(TilesShape{}))
  rst.append(f'[N-swD---]    INT.ADD temp_s.s32, ConstI{nr_n_block-1}.s32, actual_seqlen_k.s32')
  rst.append(f'[N-wsD---]    BIT.ROT.LSR tmp1, ConstI{lg2_nr_n_block}, temp_s')
  # determine end_block_idx = batch_idx == end_idx ? sched_end_block_idx : ceil_div(seqlen_k, get<1>(TileShape{}));
  rst.append(f'[N--wD---]    FOP.MOV end_block_idx, tmp1')
  rst.append(f'[Nw-sD---] P0 FOP.MOV end_block_idx, sched_end_block_idx')
  # rst.append(f'[Ns-wD---]    INT.BYP.MOVC.PRB end_block_idx.s32, sched_end_block_idx.s32, tmp1.s32.BYP0, p0')
  rst.append(f'[Ns--D---]    FOP.MOV start_block_idx, ConstI{0}')
  rst.append(f'[N-s-D---]    FOP.MOV n_split_idx, ConstI{0}')
  # Update remain_loop
  rst.append(f'[NwswD---]    INT.ADD remain_loop.s32, end_block_idx.s32, start_block_idx.neg.s32')

  # temp solution
  rst.append(f'[Nws-D---]    INT.BYP.TLE p0, batch_id, end_idx') # if batch_idx <= end_idx
  rst.append(f'[Nww-D---]    CTRL.BR.ALLP0T S23_LOOP_START')
  #### S23

  rst.append(f'[NwwwD---]		CTRL.BR.ALWAYS GLOBAL_END')

rst = []

if True:
  ### NOTE: use shmem sync fence for TCE sync all warps
  rst.append(f'[N---D---]    CTRL.SETIPFMODE 3')
  rst.append(f'[N---D--s]    LMA.RD.BST1 blkm_id, LM[0*1+blockIdx_x].U32, 4')
  rst.append(f'[N---D--s]    LMA.RD.BST1 head_kv_id, LM[0*1+blockIdx_y].U32, 4')
  rst.append(f'[N---D--o]    LMA.RD.BST1 part_id, LM[0*1+blockIdx_z].U32, 4')

  rst.append(f'[N-s-D---]    INT.BYP.TE p0, ConstI0.s32, threadIdx_x.s32')
  # bar 1 3 track mainloop
  rst.append(f'[Nsw-D---] P0 ASYNC.INIT_ARRIVAL 1, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 2, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 3, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 4, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 5, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 6, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 7, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 8, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 9, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 10, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 11, {nr_consumer_warp}, 0')
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 12, {nr_consumer_warp}, 0')
  # S01 order
  rst.append(f'[N---D---] P0 ASYNC.INIT_ARRIVAL 20, {nr_squad_order_warp}, 0')
  rst.append(f'[Nsw-D---] P0 ASYNC.INIT_ARRIVAL 21, {nr_squad_order_warp}, 0')
  rst.append(f'[Nws-D---]    ASYNC.SYNC')
  rst.append(f'[N---D---]    BIT.ROT.LSR role_idx, ConstI8, threadIdx_x')
  rst.append(f'[N---D---]    BIT.ROT.LSR squad_idx, ConstI7, threadIdx_x')
  rst.append(f'[Nsw-D---]    BIT.LUT.AND tid_in_warp, ConstI31, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR warp_idx, ConstI5, threadIdx_x')
  rst.append(f'[Nws-D---]    BIT.ROT.LSR temp0, ConstI3, tid_in_warp')
  rst.append(f'[Nsw-D---]    BIT.AND.LSL temp1, ConstI2, ConstI3, warp_idx')
  rst.append(f'[Nws-D---]    INT.ADD reg_m_idx_base.s32, temp0.s32, temp1.s32')
  rst.append(f'[Nsw-D---]    BIT.LUT.AND reg_n_idx_base, ConstI7, tid_in_warp')
  rst.append(f'[N---D---]    INT.MUL tile_m.s32, ConstI{nr_m_block}.s32, blkm_id.s32')

  # Preprocess: get metadata
  # tile_scheduler load and batch_id
  #   int *tile_scheduler_metadata_ptr = params.tile_scheduler_metadata_ptr + partition_idx * TileSchedulerMetaDataSize;
  #   int4 tile_scheduler_metadata = *(reinterpret_cast<int4 *>(tile_scheduler_metadata_ptr));
  #   int begin_idx = tile_scheduler_metadata.x;
  #   int sched_begin_block_idx = tile_scheduler_metadata.y;
  #   int end_idx = tile_scheduler_metadata.z;
  #   int sched_end_block_idx = tile_scheduler_metadata.w;
  #   if (begin_idx >= params.b) return;
  #   int begin_n_split_idx = *(tile_scheduler_metadata_ptr + 4);
  rst.append('LOAD_METADATA:')
  rst.append(f'[Nws-D---]    INT.MUL tile_scheduler_offset.s32, ConstI{8*size_of_int}.s32, part_id.s32')
  rst.append(f'[N-wsDo--]    LSU.LD.2D tile_scheduler_metadata[0:3], tile_scheduler_metadata_ptr[0:1], tile_scheduler_offset, 16, 1, _, _, _')
  rst.append(f'[Ns-wD---]    INT.BYP.TLE p0, batch, begin_idx')
  rst.append(f'[Nw--D---]    CTRL.BR.ALLP0T GLOBAL_END')
  rst.append(f'[N-wsD---]    INT.ADD tile_scheduler_offset.s32, ConstI{16}.s32, tile_scheduler_offset.s32')
  rst.append(f'[N-swDo--]    LSU.LD.2D begin_n_split_idx, tile_scheduler_metadata_ptr[0:1], tile_scheduler_offset, 4, 1, _, _, _')
  # batch_id is begin_id
  rst.append(f'[Nws-D---]    INT.MUL cache_seqlens_offset.s32, ConstI{size_of_int}.s32, batch_id.s32')
  rst.append(f'[N-wsD--o]    LSU.LD.2D actual_seqlen_k, cache_seqlens_ptr[0:1], cache_seqlens_offset, 4, 1, _, _, _')
  rst.append(f'[N-swD---]    INT.ADD temp_s.s32, ConstI{nr_n_block-1}.s32, actual_seqlen_k.s32')
  rst.append(f'[Nsw-D---]    BIT.ROT.LSR end_block_idx, ConstI{lg2_nr_n_block}, temp_s')
  rst.append(f'[Ns--D---]    INT.BYP.TE p0, end_idx, batch_id')
  rst.append(f'[Ns--D---] P0 FOP.MOV end_block_idx, sched_end_block_idx')
  rst.append(f'[Nws-D---]    INT.ADD remain_loop.s32, end_block_idx.s32, start_block_idx.neg.s32')

  rst.append(f'[NwwsD---]    INT.BYP.TE p0, role_idx.s32, ConstI1.s32')
  rst.append(f'[NwwwD---]    CTRL.BR.ANYP0T S23_BLOCK')
  squad01_block(rst, "S01_BLOCK")
  squad23_block(rst, "S23_BLOCK")

  rst.append('GLOBAL_END:')

  code_end(rst)
  # print('\n'.join(rst))
  # assert False
code = '\n'.join(rst)
</CODE>
