import enum
import inspect
from collections import namedtuple
from asm_render import MuArch, AsmMode
import math
import numpy as np


def ceil_div(x, y):
    return (x + y - 1) // y


class UniDict(dict):
    def insert_rst(self, rst, key):
        if key not in self:
            return
        cmd = self[key]
        if isinstance(cmd, list):
            rst.extend(cmd)
        else:
            rst.append(cmd)

    def __setitem__(self, __key, __value) -> None:
        assert __key not in self, (
            f"can not insert [{__key}:{__value}] for [{__key}:{self[__key]}] exist"
        )
        return super().__setitem__(__key, __value)

    def xappend(self, __key, __value):
        assert isinstance(__value, list), "xappend value must be list"
        if __key in self:
            obj = self[__key]
            if not isinstance(obj, list):
                obj = [obj]
            if isinstance(__value, list):
                temp = []
                for l in __value:
                    if isinstance(l, list):
                        temp.extend(l)
                    else:
                        temp.append(l)
                obj.extend(temp)
            else:
                obj.extend(__value)
            super().__setitem__(__key, obj)
        else:
            temp = []
            if isinstance(__value, list):
                for l in __value:
                    if isinstance(l, list):
                        temp.extend(l)
                    else:
                        temp.append(l)
            else:
                temp = __value
            super().__setitem__(__key, temp)


class AutoNFence:
    def __init__(self, fence):
        next_fence = fence[1] + fence[0]
        self.fence = [fence, next_fence]
        self.cnt = 0

    def __call__(self):
        fence = self.fence[self.cnt % 2]
        self.cnt = self.cnt + 1
        return fence


DtypePack = namedtuple(
    "DtypePack", "str dsize bits prefix mma_suffix is_fp hg_mma_suffix"
)


class Dtype(enum.Enum):
    # autopep8: off
    # fmt: off
    int4        = DtypePack("int4",     1,  4,   "s4",      "s4",   False   , "s4")
    fp4_e2m1    = DtypePack("fp4_e2m1", 1,  4,   "e2m1",    "e2m1", True    , "mx_fp4_e2m1")
    int8        = DtypePack("int8",     1,  8,   "s8",      "s8",   False   , "s8")
    fp8_e4m3    = DtypePack("fp8_e4m3", 1,  8,   "e4m3",    "e4m3", True    , "mx_e4m3")
    fp8_e5m2    = DtypePack("fp8_e5m2", 1,  8,   "e5m2",    "e5m2", True    , "mx_e5m2")
    fp8_e8m0    = DtypePack("fp8_e8m0", 1,  8,   "e8m0",    "e8m0", True    , None)
    half        = DtypePack("half",     2,  16,  "h",       "f16",  True    , "fp16")
    bf16        = DtypePack("bfloat16", 2,  16,  "bf16",    "bf16", True    , "bf16")
    int16       = DtypePack("int16",    2,  16,  "s16",     "s16",  False   , "s16" )
    float       = DtypePack("float",    4,  32,  "s",       None,   True    , None)
    tf32        = DtypePack("tfloat32", 4,  32,  "tf32",    "tf32", True    , "tf32")
    tf32_ftz    = DtypePack("tfloat32_ftz", 4,  32,  "tf32",    "tf32", True, "tf32")
    tf32_rne    = DtypePack("tfloat32_rne", 4,  32,  "tf32",    "tf32", True, "tf32")
    tf32_ftz_rne= DtypePack("tfloat32_ftz_rne", 4,  32,  "tf32","tf32", True, "tf32")
    int32       = DtypePack("int32",    4,  32,  "i",       "s32",  False   , "s32")
    double      = DtypePack("double",   8,  64,  "d",       None,   True    , None)
    complex     = DtypePack("complex",  8,  64,  "c",       None,   True    , None)
    # fmt: on
    # autopep8: on

    @property
    def bits(self):
        return self.value.bits

    @property
    def size(self):
        return self.value.dsize

    @property
    def prefix(self):
        return self.value.prefix

    @property
    def mma_suffix(self):
        return self.value.mma_suffix

    @property
    def hg_mma_suffix(self):
        return self.value.hg_mma_suffix

    def from_ctype(c_type):
        for en in Dtype:
            if c_type == en.value.str:
                return en
        assert False, f"not support {c_type}"


class TCE:
    class LeadingStride(enum.IntEnum):
        B8 = 1
        B16 = 2
        B32 = 3
        B64 = 4
        B128 = 5
        B256 = 6

    class SwizzlePattern(enum.IntEnum):
        SG_NONE = 0
        SG_16B = 1
        SG_32B = 2
        SG_64B = 3

    class SwizzleStride(enum.IntEnum):
        SS_32B = 0
        SS_64B = 1
        SS_128B = 2
        SS_256B = 3

    class NVF4SharedScale(enum.IntEnum):
        MXF4 = 0
        NVF4 = 1

    @staticmethod
    def swizzle_pattern_get(trans_mode: bool, dtype: Dtype, arch: MuArch = MuArch.PH1):
        if dtype.size == 4:
            if trans_mode:
                return 64
            else:
                return 16
        elif dtype.size == 2:
            if trans_mode:
                return 32
            else:
                return 16
        else:
            assert dtype.size == 1
            return 16

    # @return yyy_msk, msk_sft
    # @usage: offset = offset ^ shiftr(offset & yyy_msk, msk_sft)
    @staticmethod
    def get_tce_swizzle_functor(is_k_major: bool, dtype: Dtype):
        if is_k_major:
            return 3840, 4
        else:
            if dtype.size == 4:
                return 768, 2
            elif dtype.size == 2:
                return 1792, 3
            else:
                return 3840, 4

    @staticmethod
    def tce_lms_desc(
        lm_start_byte: int,
        leading_stride_bytes: int,
        swizzle_pattern: SwizzlePattern,
        arch: MuArch = MuArch.PH1,
        swizzle_stride: SwizzleStride = None,
        nvf4: NVF4SharedScale = NVF4SharedScale.MXF4,
    ):
        """this desc only use for src1"""
        if arch == MuArch.PH1:
            assert (
                swizzle_stride is None or swizzle_stride == TCE.SwizzleStride.SS_256B
            ), f"ph1 tce only support ss_256B, but get {swizzle_stride}"
            return (
                swizzle_pattern.value << 21
                | TCE.LeadingStride[f"B{leading_stride_bytes}"].value << 18
                | lm_start_byte
            )
        else:
            is_swizzle_bit = 1 if swizzle_pattern != TCE.SwizzlePattern.SG_NONE else 0
            sg_bit = swizzle_pattern.value - 1
            ss_bit = (
                TCE.SwizzleStride.SS_256B
                if swizzle_stride is None
                else swizzle_stride.value
            )
            lms_desc = (
                ss_bit << 24
                | sg_bit << 22
                | is_swizzle_bit << 21
                | TCE.LeadingStride[f"B{leading_stride_bytes}"].value << 18
                | lm_start_byte
            )
            if nvf4 == TCE.NVF4SharedScale.NVF4:
                """this desc only use for src1"""
                lms_desc = 1 << 31 | lms_desc
            return lms_desc


class TME:
    class SwizzleLine(enum.IntEnum):
        SL_128B = 0
        SL_256B = 1

    class SwizzleGranularity(enum.IntEnum):
        SG_NONE = 0
        SG_16B = 1
        SG_32B = 2
        SG_64B = 3

    class SwizzleStride(enum.IntEnum):
        SS_32B = 0
        SS_64B = 1
        SS_128B = 2
        SS_256B = 3

    def get_tme_swizzle_functor(sg, ss, sl):
        # ref https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/include/cute/swizzle.hpp#L45
        sg, ss, sl = np.int32(sg), np.int32(ss), np.int32(sl)
        assert sl >= ss and ss >= sg, f"invalid sg ss sl"
        num_base = np.int32(int(math.log2(sg)))
        num_bits = np.int32(int(math.log2(ss / sg)))
        num_shift = num_bits + np.int32(int(math.log2(sl / ss)))
        assert num_base >= 0
        assert num_bits >= 0
        assert abs(num_shift) >= num_bits
        bit_mask = (1 << num_bits) - 1
        yyy_mask = bit_mask << (num_base + max(0, num_shift))
        return yyy_mask, num_shift


def lop4_lut(expr: str) -> int:
    env = {
        "S0": 0xFF00,
        "F": 0xF0F0,
        "SH": 0xCCCC,
        "MSK": 0xAAAA,
        "ZERO": 0x0000,
        "ONE": 0xFFFF,
    }
    return int(eval(expr, {"__builtins__": {}}, env)) & 0xFFFF


def get_cmap_ablist_8x8(arch: MuArch, dtype=Dtype.float, transpose=False):
    if dtype == Dtype.float:
        if arch == MuArch.QY2:
            # fmt: off
            c_map = {5: 0, 0: 1, 1: 2, 3: 3, 2: 4, 7: 5, 4: 6, 6: 7, 9: 8, 12: 9, 10: 10, 8: 11, 14: 12, 11: 13, 13: 14, 15: 15,
                     16: 16, 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22, 23: 23, 24: 24, 25: 25, 26: 26, 27: 27, 28: 28, 29: 29, 30: 30, 31: 31,
                     32: 32, 33: 33, 34: 34, 35: 35, 36: 36, 37: 37, 38: 38, 39: 39, 40: 40, 41: 41, 42: 42, 43: 43, 44: 44, 45: 45, 46: 46, 47: 47,
                     51: 48, 49: 49, 55: 50, 53: 51, 48: 52, 50: 53, 52: 54, 54: 55, 56: 56, 58: 57, 60: 58, 62: 59, 57: 60, 59: 61, 61: 62, 63: 63}
            ab_list = [(0, 1, '.BYP_SRC1', '+I0'), (1, 0, '.BYP_SRC1', '+I1'), (0, 0), (1, 1),
                       (2, 1, '.BYP_SRC0', '+I2'), (3, 0, '.BYP_SRC0', '+I3'), (2, 0), (3, 1),
                       (4, 1, '.BYP_SRC0', '+I2'), (5, 0, '.BYP_SRC0', '+I3'), (4, 0), (5, 1),
                       (6, 1, '.BYP_SRC0', '+I2'), (7, 0, '.BYP_SRC0', '+I3'), (6, 0), (7, 1),
                       (6, 3, '.BYP_SRC1', '+I0'), (7, 2, '.BYP_SRC1', '+I1'), (6, 2), (7, 3),
                       (4, 3, '.BYP_SRC0', '+I2'), (5, 2, '.BYP_SRC0', '+I3'), (4, 2), (5, 3),
                       (2, 3, '.BYP_SRC0', '+I2'), (3, 2, '.BYP_SRC0', '+I3'), (2, 2), (3, 3),
                       (0, 3, '.BYP_SRC0', '+I2'), (1, 2, '.BYP_SRC0', '+I3'), (0, 2), (1, 3),
                       (0, 5, '.BYP_SRC1', '+I0'), (1, 4, '.BYP_SRC1', '+I1'), (0, 4), (1, 5),
                       (2, 5, '.BYP_SRC0', '+I2'), (3, 4, '.BYP_SRC0', '+I3'), (2, 4), (3, 5),
                       (4, 5, '.BYP_SRC0', '+I2'), (5, 4, '.BYP_SRC0', '+I3'), (4, 4), (5, 5),
                       (6, 5, '.BYP_SRC0', '+I2'), (7, 4, '.BYP_SRC0', '+I3'), (6, 4), (7, 5),
                       (6, 7, '.BYP_SRC1', '+I0'), (7, 6, '.BYP_SRC1', '+I1'), (6, 6), (7, 7),
                       (4, 7, '.BYP_SRC0', '+I2'), (5, 6, '.BYP_SRC0', '+I3'), (4, 6), (5, 7),
                       (2, 7, '.BYP_SRC0', '+I2'), (3, 6, '.BYP_SRC0', '+I3'), (2, 6), (3, 7),
                       (0, 7, '.BYP_SRC0', '+I2'), (1, 6, '.BYP_SRC0', '+I3'), (0, 6), (1, 7)]
            # fmt: on
        else:
            if False:
                # fmt: off
                c_map = {8: 0, 0: 1, 9: 2, 16: 3, 24: 4, 17: 5, 25: 6, 32: 7, 40: 8, 33: 9, 41: 10, 48: 11, 56: 12, 49: 13, 57: 14, 2: 15,
                         10: 16, 18: 17, 11: 18, 19: 19, 26: 20, 34: 21, 27: 22, 35: 23, 42: 24, 50: 25, 43: 26, 51: 27, 58: 28, 4: 29, 59: 30, 20: 31,
                         12: 32, 21: 33, 13: 34, 36: 35, 28: 36, 37: 37, 29: 38, 52: 39, 44: 40, 53: 41, 45: 42, 6: 43, 60: 44, 22: 45, 61: 46, 23: 47,
                         14: 48, 38: 49, 15: 50, 39: 51, 30: 52, 54: 53, 31: 54, 55: 55, 46: 56, 1: 57, 47: 58, 3: 59, 62: 60, 5: 61, 63: 62, 7: 63}
                # fmt: on
            else:
                c_map = {i: i for i in range(8 * 8)}
            # fmt: off
            ab_list = [(0, 0, '.BYP_SRC1', '+I0'), (0, 1, '.BYP_SRC1', '+I1'), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1), (5, 0), (5, 1), (6, 0), (6, 1), (7, 0), (7, 1),
                       (0, 2, '.BYP_SRC1', '+I0'), (0, 3, '.BYP_SRC1', '+I1'), (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (4, 3), (5, 2), (5, 3), (6, 2), (6, 3), (7, 2), (7, 3),
                       (0, 4, '.BYP_SRC1', '+I0'), (0, 5, '.BYP_SRC1', '+I1'), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5), (4, 4), (4, 5), (5, 4), (5, 5), (6, 4), (6, 5), (7, 4), (7, 5),
                       (0, 6, '.BYP_SRC1', '+I0'), (0, 7, '.BYP_SRC1', '+I1'), (1, 6), (1, 7), (2, 6), (2, 7), (3, 6), (3, 7), (4, 6), (4, 7), (5, 6), (5, 7), (6, 6), (6, 7), (7, 6), (7, 7)]
            # fmt: on

            def swap_ab(ab_list):
                new_list = []
                for ab_pack in ab_list:
                    if len(ab_pack) == 4:
                        m, n, bypass, iflag = ab_pack
                        new_pack = (n, m, bypass.replace("1", "0"), iflag)
                    else:
                        m, n = ab_pack
                        new_pack = (n, m)
                    new_list.append(new_pack)
                return new_list

            if transpose:
                ab_list = swap_ab(ab_list)
    else:
        c_map = {i: i for i in range(8 * 8)}
        # fmt: off
        ab_list = [(0, 1, '.BYP_SRC1', '+I1'), (1, 0, '.BYP_SRC1', '+I1'), (1, 1), (0, 0),
                   (2, 1, '.BYP_SRC0', '+I0'), (3, 0, '.BYP_SRC0', '+I0'), (3, 1), (2, 0),
                   (4, 1, '.BYP_SRC0', '+I0'), (5, 0, '.BYP_SRC0', '+I0'), (5, 1), (4, 0),
                   (6, 1, '.BYP_SRC0', '+I0'), (7, 0, '.BYP_SRC0', '+I0'), (7, 1), (6, 0),
                   (6, 3, '.BYP_SRC1', '+I1'), (7, 2, '.BYP_SRC1', '+I1'), (7, 3), (6, 2),
                   (4, 3, '.BYP_SRC0', '+I0'), (5, 2, '.BYP_SRC0', '+I0'), (5, 3), (4, 2),
                   (2, 3, '.BYP_SRC0', '+I0'), (3, 2, '.BYP_SRC0', '+I0'), (3, 3), (2, 2),
                   (0, 3, '.BYP_SRC0', '+I0'), (1, 2, '.BYP_SRC0', '+I0'), (1, 3), (0, 2),
                   (0, 5, '.BYP_SRC1', '+I1'), (1, 4, '.BYP_SRC1', '+I1'), (1, 5), (0, 4),
                   (2, 5, '.BYP_SRC0', '+I0'), (3, 4, '.BYP_SRC0', '+I0'), (3, 5), (2, 4),
                   (4, 5, '.BYP_SRC0', '+I0'), (5, 4, '.BYP_SRC0', '+I0'), (5, 5), (4, 4),
                   (6, 5, '.BYP_SRC0', '+I0'), (7, 4, '.BYP_SRC0', '+I0'), (7, 5), (6, 4),
                   (6, 7, '.BYP_SRC1', '+I1'), (7, 6, '.BYP_SRC1', '+I1'), (7, 7), (6, 6),
                   (4, 7, '.BYP_SRC0', '+I0'), (5, 6, '.BYP_SRC0', '+I0'), (5, 7), (4, 6),
                   (2, 7, '.BYP_SRC0', '+I0'), (3, 6, '.BYP_SRC0', '+I0'), (3, 7), (2, 6),
                   (0, 7, '.BYP_SRC0', '+I0'), (1, 6, '.BYP_SRC0', '+I0'), (1, 7), (0, 6)]
        # fmt: on
    return c_map, ab_list


def c_map_contig_check(c_map, idx, length):
    for i in range(1, length):
        if c_map[idx + i] != c_map[idx + i - 1] + 1:
            return False
    return True


class AutoInternal:
    def __init__(self, nr_internal=8):
        self.nr_internal = nr_internal
        self.internal = {}
        self.hit_record = {}

    def add(self, i_num, r_num, half_flag=None):
        key = f"I{i_num}" if half_flag == None else f"I{i_num}{half_flag}"
        self.internal[key] = r_num
        self.hit_record[key] = 0

    def get(self, r_num):
        for key, val in self.internal.items():
            if val is not None and val == r_num:
                self.hit_record[key] += 1
                return key
        return None


def decode_ab_list(
    cnt,
    rst,
    nd_flag,
    ab_list,
    c_map,
    auto_internal,
    read_reg_idx,
    nr_n_thread,
    nr_m_thread,
    transpose=False,
    dtype=Dtype.float,
):
    is_f32 = dtype == Dtype.float
    ab_pack = ab_list[cnt]
    if len(ab_pack) == 4:
        m, n, bypass, iflag = ab_pack
    else:
        m, n = ab_pack
        bypass = ""
        iflag = ""
    if transpose:
        c_idx = n * nr_m_thread + m
    else:
        c_idx = m * nr_n_thread + n
    c_reg = c_map[c_idx]
    a_suffix = ""
    b_suffix = ""
    if not is_f32:
        a_suffix = ".l" if m % 2 == 0 else ".h"
        b_suffix = ".l" if n % 2 == 0 else ".h"
        m = m // 2
        n = n // 2
    a_reg = f"a{read_reg_idx}_reg{m}{a_suffix}"
    b_reg = f"b{read_reg_idx}_reg{n}{b_suffix}"

    a_reg = auto_internal.get(a_reg) if auto_internal.get(a_reg) is not None else a_reg
    b_reg = auto_internal.get(b_reg) if auto_internal.get(b_reg) is not None else b_reg
    # i.e.
    # [N--D---]       FOP.FMA.BYP_SRC1 R4+I0, R80, R92, R4
    # [N--D---]       FOP.FMA.BYP_SRC1 R5+I1, R80, R93, R5
    rst.append(
        f"{nd_flag}       FOP.FMA{bypass} c_rst{c_reg}{iflag}, {a_reg}, {b_reg}, c_rst{c_reg}"
    )
    if bypass == ".BYP_SRC0":
        auto_internal.add(int(iflag[2:]), f"{a_reg}", a_suffix)
    elif bypass == ".BYP_SRC1":
        auto_internal.add(int(iflag[2:]), f"{b_reg}", b_suffix)


def common_core_loop_8x8(
    rst,
    arch: MuArch,
    nr_m_block,
    nr_n_block,
    nr_k_block,
    nr_c_thread,
    nr_n_thread,
    nr_m_thread,
    insert_map_ori,
    ab_list,
    c_map,
    wait_shmem_load_idx_vec,
    lm_a_base,
    lm_b_base,
    lds_a_step,
    lds_b_step,
    for_label="MAIN_LOOP",
    last_append=None,
    transpose=False,
    dtype=Dtype.float,
    no_loop=False,
    last_loop=False,
    custom_lds_idx_vec=None,
    custom_lds_stride_vec=None,
    asm_mode=AsmMode.llvm_mc,
):
    assert dtype in (Dtype.float, Dtype.half)
    nr_mid = 8
    nr_nid = 8
    if not no_loop:
        rst.append(for_label + ":")
    new_than_ph1 = arch.new_equal(MuArch.PH1)
    fop_bst = 4 if new_than_ph1 else 1
    extra_Nfence = "-" if new_than_ph1 else ""
    insert_map = UniDict(insert_map_ori.copy())
    for k in range(nr_k_block):
        read_reg_idx = k % 2
        write_reg_idx = (k + 1) % 2
        lds_idx = (k + 1) % nr_k_block
        lds_a_stride = nr_m_block
        lds_b_stride = nr_n_block
        if custom_lds_stride_vec is not None:
            lds_a_stride = custom_lds_stride_vec[0]
            lds_b_stride = custom_lds_stride_vec[1]
        lds_a_offset = lds_idx * lds_a_stride
        lds_b_offset = lds_idx * lds_b_stride
        lds_idx_vec = [12, 16, 20, 24]
        if custom_lds_idx_vec is not None:
            lds_idx_vec = custom_lds_idx_vec[k]
        if last_loop and k == nr_k_block - 1:
            continue
        if True:
            if dtype == Dtype.float:
                if arch.enable_lma():
                    if asm_mode == AsmMode.musaasm:
                        insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                            f"[N-w-D--s]       LMA.RD.BST2  a{write_reg_idx}_reg[0], LM[a_offset*4 + {lm_a_base * 4 + lds_a_offset * 4}].B128, {lds_a_step * 4}"
                        )
                        insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                            f"[N---D--s]       LMA.RD.BST2  b{write_reg_idx}_reg[0], LM[b_offset*4 + {lm_b_base * 4 + lds_b_offset * 4}].B128, {lds_b_step * 4}"
                        )
                    else:
                        insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                            f"[N-w-D--s]       LMA.LD.B128.BST2  a{write_reg_idx}_reg, [a_offset X4 + {lm_a_base * 4 + lds_a_offset * 4}], burst_stride={lds_a_step * 4}"
                        )
                        insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                            f"[N---D--s]       LMA.LD.B128.BST2  b{write_reg_idx}_reg, [b_offset X4 + {lm_b_base * 4 + lds_b_offset * 4}], burst_stride={lds_b_step * 4}"
                        )
                elif not arch.enable_ldma():
                    # load the register from shared
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-wD--s]       MOV.LD.LM.B128  a{write_reg_idx}_reg[0:3], LM{lm_a_base + lds_a_offset}[a_offset]"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[1]}"] = (
                        f"[N--D--s]       MOV.LD.LM.B128  a{write_reg_idx}_reg[4:7], LM{lm_a_base + lds_a_offset + lds_a_step}[a_offset]"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                        f"[N--D--s]       MOV.LD.LM.B128  b{write_reg_idx}_reg[0:3], LM{lm_b_base + lds_b_offset}[b_offset]"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[3]}"] = (
                        f"[N--D--s]       MOV.LD.LM.B128  b{write_reg_idx}_reg[4:7], LM{lm_b_base + lds_b_offset + lds_b_step}[b_offset]"
                    )
                else:
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-wD--s]       LDMA.RD.B128.BST2  a{write_reg_idx}_reg[0:7], a_offset, X4, {lm_a_base * 4 + lds_a_offset * 4}, BURST_STRIDE={lds_a_step * 4}"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                        f"[N--D--s]       LDMA.RD.B128.BST2  b{write_reg_idx}_reg[0:7], b_offset, X4, {lm_b_base * 4 + lds_b_offset * 4}, BURST_STRIDE={lds_b_step * 4}"
                    )
            else:
                if not arch.enable_ldma_x2():
                    # load the register from shared
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-wD--s]       MOV.LD.LM.B128  a{write_reg_idx}_reg[0:3], LM{lm_a_base + lds_a_offset // 2}[a_offset]"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                        f"[N--D--s]       MOV.LD.LM.B128  b{write_reg_idx}_reg[0:3], LM{lm_b_base + lds_b_offset // 2}[b_offset]"
                    )
                else:
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-wD--s]       LDMA.RD.B128.BST1  a{write_reg_idx}_reg[0:3], a_offset, X2, {lm_a_base * 2 + lds_a_offset * 2}, BURST_STRIDE=16"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                        f"[N--D--s]       LDMA.RD.B128.BST1  b{write_reg_idx}_reg[0:3], b_offset, X2, {lm_b_base * 2 + lds_b_offset * 2}, BURST_STRIDE=16"
                    )

            assert wait_shmem_load_idx_vec[k] > lds_idx_vec[3]
            assert nr_k_block >= 4
            # a_offset b_offset iterators are immediate operands through python

    for k in range(nr_k_block):
        read_reg_idx = k % 2
        write_reg_idx = (k + 1) % 2
        auto_internal = AutoInternal()
        for cnt in range(nr_c_thread):
            if cnt == nr_c_thread - fop_bst:
                flag = "s"
            else:
                flag = "-"
            wait_flag = "w" if cnt == 0 and k != 0 else "-"

            # smem load latency is fix number, early wait will change schedule result
            if cnt == wait_shmem_load_idx_vec[k] and not (
                last_loop and k == nr_k_block - 1
            ):
                rst.append(f"[N--{extra_Nfence}D--w]       CTRL.NOP")
            key = f"j{k}c{cnt}"
            if key in insert_map:
                insert_map.insert_rst(rst, key)
            nd_flag = f"[N{wait_flag}{flag}{extra_Nfence}D---]"
            if new_than_ph1:
                if arch == arch.PH1S:
                    half_nr_nid = nr_nid // 2
                    half_regs = half_nr_nid * nr_mid
                    mid = cnt % half_regs // half_nr_nid
                    nid = cnt // half_regs * half_nr_nid + cnt % half_nr_nid
                    nid_i = cnt % 4
                else:
                    mid = cnt // nr_nid
                    nid = cnt % nr_nid
                    nid_i = nid
                if nid % fop_bst != 0:
                    continue
                a_suffix = ""
                b_suffix = ""
                a_reg = f"a{read_reg_idx}_reg{mid}{a_suffix}"
                b_reg = f"b{read_reg_idx}_reg[{nid}:{nid + fop_bst - 1}]{b_suffix}"
                if asm_mode == AsmMode.musaasm:
                    if mid == 0:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} {{cy{mid}x[{nid}:{nid + fop_bst - 1}], ireg[{nid_i}:{nid_i + fop_bst - 1}].SRC1}}, {a_reg}, {b_reg}, cy{mid}x[{nid}:{nid + 3}]"
                        )
                    else:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}], {a_reg}, ireg[{nid_i}:{nid_i + fop_bst - 1}], cy{mid}x[{nid}:{nid + 3}]"
                        )
                else:
                    if mid == 0:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}]+ireg[{nid}:{nid + fop_bst - 1}].src1, {a_reg}.reuse, {b_reg}, cy{mid}x[{nid}:{nid + 3}]"
                        )
                    else:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}], {a_reg}.reuse, ireg[{nid}:{nid + fop_bst - 1}], cy{mid}x[{nid}:{nid + 3}]"
                        )
            else:
                decode_ab_list(
                    cnt,
                    rst,
                    nd_flag,
                    ab_list,
                    c_map,
                    auto_internal,
                    read_reg_idx,
                    nr_n_thread,
                    nr_m_thread,
                    transpose,
                    dtype,
                )

    if last_append is not None:
        rst.extend(last_append)
    if not no_loop:
        if asm_mode == AsmMode.musaasm:
            rst.append(f"[Nww{extra_Nfence}D---]        CTRL.BR.ANYP0T _, {for_label}")
        else:
            rst.append(f"[Nww{extra_Nfence}D---]        CTRL.BR.ANYP0T {for_label}")


def get_cmap_ablist_8x4(arch: MuArch):
    if arch == MuArch.QY2:
        # fmt: off
        c_map = {5: 0, 0: 1, 1: 2, 3: 3, 2: 4, 7: 5, 4: 6, 6: 7, 9: 8, 12: 9, 10: 10, 8: 11, 14: 12, 11: 13, 13: 14, 15: 15, 16: 16,
                 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22, 23: 23, 24: 24, 25: 25, 26: 26, 27: 27, 28: 28, 29: 29, 30: 30, 31: 31}
        ab_list = [(0, 1, '.BYP_SRC1', '+I0'), (1, 0, '.BYP_SRC1', '+I1'), (0, 0), (1, 1),
                   (2, 1, '.BYP_SRC0', '+I2'), (3, 0, '.BYP_SRC0', '+I3'), (2, 0), (3, 1),
                   (4, 1, '.BYP_SRC0', '+I2'), (5, 0, '.BYP_SRC0', '+I3'), (4, 0), (5, 1),
                   (6, 1, '.BYP_SRC0', '+I2'), (7, 0, '.BYP_SRC0', '+I3'), (6, 0), (7, 1),
                   (6, 3, '.BYP_SRC1', '+I0'), (7, 2, '.BYP_SRC1', '+I1'), (6, 2), (7, 3),
                   (4, 3, '.BYP_SRC0', '+I2'), (5, 2, '.BYP_SRC0', '+I3'), (4, 2), (5, 3),
                   (2, 3, '.BYP_SRC0', '+I2'), (3, 2, '.BYP_SRC0', '+I3'), (2, 2), (3, 3),
                   (0, 3, '.BYP_SRC0', '+I2'), (1, 2, '.BYP_SRC0', '+I3'), (0, 2), (1, 3)]
        # fmt: on
    else:
        if False:
            assert False
            # fmt: off
            c_map = {8: 0, 0: 1, 9: 2, 16: 3, 24: 4, 17: 5, 25: 6, 32: 7, 40: 8, 33: 9, 41: 10, 48: 11, 56: 12, 49: 13, 57: 14, 2: 15,
                     10: 16, 18: 17, 11: 18, 19: 19, 26: 20, 34: 21, 27: 22, 35: 23, 42: 24, 50: 25, 43: 26, 51: 27, 58: 28, 4: 29, 59: 30, 20: 31,
                     12: 32, 21: 33, 13: 34, 36: 35, 28: 36, 37: 37, 29: 38, 52: 39, 44: 40, 53: 41, 45: 42, 6: 43, 60: 44, 22: 45, 61: 46, 23: 47,
                     14: 48, 38: 49, 15: 50, 39: 51, 30: 52, 54: 53, 31: 54, 55: 55, 46: 56, 1: 57, 47: 58, 3: 59, 62: 60, 5: 61, 63: 62, 7: 63}
            # fmt: on
        else:
            c_map = {i: i for i in range(8 * 4)}
        # fmt: off
        ab_list = [(0, 0, '.BYP_SRC1', '+I0'), (0, 1, '.BYP_SRC1', '+I1'), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1), (5, 0), (5, 1), (6, 0), (6, 1), (7, 0), (7, 1),
                   (0, 2, '.BYP_SRC1', '+I0'), (0, 3, '.BYP_SRC1', '+I1'), (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (4, 3), (5, 2), (5, 3), (6, 2), (6, 3), (7, 2), (7, 3)]
        # fmt: on
    return c_map, ab_list


def rcp_hp(rst, x, b, t, bst=1):
    rst.append(f"[Nws-D---]    AF32.RCP.BST{bst} {x}, {b}")
    rst.append(f"[N-w-D---]    FOP.FMA.BST{bst} {t}, {b}, {x}.neg, ConstF1")
    rst.append(f"[Ns--D---]    FOP.FMA.BST{bst} {x}, {x}, {t}, {x}")


def common_core_loop_8x4(
    rst,
    arch: MuArch,
    nr_m_block,
    nr_n_block,
    nr_k_block,
    nr_c_thread,
    nr_n_thread,
    nr_m_thread,
    insert_map_ori,
    ab_list,
    c_map,
    wait_shmem_load_idx_vec,
    lm_a_base,
    lm_b_base,
    lds_a_step,
    for_label="MAIN_LOOP",
    last_append=None,
    is_last_loop=False,
    custom_lds_idx_vec=None,
    asm_mode=AsmMode.llvm_mc,
):
    nr_mid = 8
    nr_nid = 4
    new_than_ph1 = arch.new_equal(MuArch.PH1)
    fop_bst = 4 if new_than_ph1 else 1
    extra_Nfence = "-" if new_than_ph1 else ""

    insert_map = UniDict(insert_map_ori.copy())
    for k in range(nr_k_block):
        read_reg_idx = k % 2
        write_reg_idx = (k + 1) % 2
        lds_idx = (k + 1) % nr_k_block
        lds_a_offset = lds_idx * nr_m_block
        lds_b_offset = lds_idx * nr_n_block
        lds_idx_vec = [8, 12, 16]
        if custom_lds_idx_vec is not None:
            lds_idx_vec = custom_lds_idx_vec[k]

        if is_last_loop and k == nr_k_block - 1:
            continue
        if True:
            if arch.enable_lma():
                if asm_mode == AsmMode.musaasm:
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-w-D--s]       LMA.RD.BST2  a{write_reg_idx}_reg[0], LM[a_offset*4 + {lm_a_base * 4 + lds_a_offset * 4}].B128, {lds_a_step * 4}"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[1]}"] = (
                        f"[N---D--s]       LMA.RD.BST1  b{write_reg_idx}_reg[0], LM[b_offset*4 + {lm_b_base * 4 + lds_b_offset * 4}].B128, 128"
                    )
                else:
                    insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                        f"[N-w-D--s]       LMA.LD.B128.BST2  a{write_reg_idx}_reg[0:7], [a_offset X4 + {lm_a_base * 4 + lds_a_offset * 4}], burst_stride={lds_a_step * 4}"
                    )
                    insert_map[f"j{k}c{lds_idx_vec[1]}"] = (
                        f"[N---D--s]       LMA.LD.B128.BST1  b{write_reg_idx}_reg[0:3], [b_offset X4 + {lm_b_base * 4 + lds_b_offset * 4}], burst_stride=128"
                    )
            elif not arch.enable_ldma():
                # load the register from shared
                insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                    f"[N-wD--s]       MOV.LD.LM.B128  a{write_reg_idx}_reg[0:3], LM{lm_a_base + lds_a_offset}[a_offset]"
                )
                insert_map[f"j{k}c{lds_idx_vec[1]}"] = (
                    f"[N--D--s]       MOV.LD.LM.B128  a{write_reg_idx}_reg[4:7], LM{lm_a_base + lds_a_offset + lds_a_step}[a_offset]"
                )
                insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                    f"[N--D--s]       MOV.LD.LM.B128  b{write_reg_idx}_reg[0:3], LM{lm_b_base + lds_b_offset}[b_offset]"
                )

            else:
                insert_map[f"j{k}c{lds_idx_vec[0]}"] = (
                    f"[N-wD--s]       LDMA.RD.B128.BST1  a{write_reg_idx}_reg[0:3], a_offset, X4, {lm_a_base * 4 + lds_a_offset * 4}, BURST_STRIDE=16"
                )
                insert_map[f"j{k}c{lds_idx_vec[1]}"] = (
                    f"[N--D--s]       LDMA.RD.B128.BST1  a{write_reg_idx}_reg[4:7], a_offset, X4, {lm_a_base * 4 + lds_a_offset * 4 + lds_a_step * 4}, BURST_STRIDE=16"
                )
                insert_map[f"j{k}c{lds_idx_vec[2]}"] = (
                    f"[N--D--s]       LDMA.RD.B128.BST1  b{write_reg_idx}_reg[0:3], b_offset, X4, {lm_b_base * 4 + lds_b_offset * 4}, BURST_STRIDE=16"
                )

            assert wait_shmem_load_idx_vec[k] > lds_idx_vec[-1]
            assert nr_k_block >= 4
            # a_offset b_offset iterators are immediate operands through python

    for k in range(nr_k_block):
        read_reg_idx = k % 2
        write_reg_idx = (k + 1) % 2
        auto_internal = AutoInternal()
        for cnt in range(nr_c_thread):
            if cnt == nr_c_thread - fop_bst:
                flag = "s"
            else:
                flag = "-"
            wait_flag = "w" if cnt == 0 and k != 0 else "-"

            # smem load latency is fix number, early wait will change schedule result
            if cnt == wait_shmem_load_idx_vec[k] and not (
                is_last_loop and k == nr_k_block - 1
            ):
                rst.append(f"[N--{extra_Nfence}D--w]       CTRL.NOP")
            key = f"j{k}c{cnt}"
            if key in insert_map:
                insert_map.insert_rst(rst, key)

            nd_flag = f"[N{wait_flag}{flag}{extra_Nfence}D---]"
            if new_than_ph1:
                mid = cnt // nr_nid
                nid = cnt % nr_nid
                if nid % fop_bst != 0:
                    continue
                a_suffix = ""
                b_suffix = ""
                a_reg = f"a{read_reg_idx}_reg{mid}{a_suffix}"
                b_reg = f"b{read_reg_idx}_reg[{nid}:{nid + fop_bst - 1}]{b_suffix}"
                if asm_mode == AsmMode.musaasm:
                    if mid == 0:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} {{cy{mid}x[{nid}:{nid + fop_bst - 1}], ireg[{nid}:{nid + fop_bst - 1}].SRC1}}, {a_reg}, {b_reg}, cy{mid}x[{nid}:{nid + 3}]"
                        )
                    else:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}], {a_reg}, ireg[{nid}:{nid + fop_bst - 1}], cy{mid}x[{nid}:{nid + 3}]"
                        )
                else:
                    if mid == 0:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}]+ireg[{nid}:{nid + fop_bst - 1}].src1, {a_reg}.reuse, {b_reg}, cy{mid}x[{nid}:{nid + 3}]"
                        )
                    else:
                        rst.append(
                            f"{nd_flag}       FOP.FMA.BST{fop_bst} cy{mid}x[{nid}:{nid + fop_bst - 1}], {a_reg}.reuse, ireg[{nid}:{nid + fop_bst - 1}], cy{mid}x[{nid}:{nid + 3}]"
                        )
            else:
                decode_ab_list(
                    cnt,
                    rst,
                    nd_flag,
                    ab_list,
                    c_map,
                    auto_internal,
                    read_reg_idx,
                    nr_n_thread,
                    nr_m_thread,
                )
    if last_append is not None:
        rst.extend(last_append)


class AutoStep:
    def __init__(self, start, step, end, forbid=[]):
        self.start = start
        self.cnt = start
        self.step = step
        self.end = end
        self.forbid = forbid

    def __call__(self):
        while self.cnt in self.forbid:
            self.cnt = self.cnt + self.step
        ans = self.cnt
        assert ans < self.end
        self.cnt = self.cnt + self.step
        return ans

    def reset(self):
        self.cnt = self.start


def format_slice(start, end):
    assert end >= start, f"assert {end} >= {start}"
    if end > start:
        return f"{start}:{end}"
    else:
        return f"{start}"


def stack_reach(name):
    for f in inspect.stack():
        if name in f[0].f_locals:
            return f[0].f_locals[name]
    return None


def dtype_suffix(dtype_size):
    if dtype_size == 1:
        return ".e0"
    elif dtype_size == 2:
        return ".l"
    return ""


def assert_predefine_val(*args):
    predef_val = stack_reach("_predef_val_")
    var_set = set(predef_val.keys())
    for i in args:
        if i in var_set:
            var_set.remove(i)
    # asm_render.py set predefine_val_map["mu_arch"]
    var_set.discard("mu_arch")
    var_set.discard("asm_mode")
    assert len(var_set) == 0, f"need remove args {var_set} to make define clear"


def init_val(name, val):
    predef_val = stack_reach("_predef_val_")
    if name in predef_val:
        return predef_val[name]
    return val


def get_fast_divmod_args(divisor: int):
    uint_divisor = np.int32(divisor).view("uint32")
    sft = 31 + int(math.ceil(math.log2(uint_divisor)))
    mul = np.uint32((np.uint64(2**sft) + uint_divisor - 1) // uint_divisor)
    sft = np.uint32(sft - 32)
    return mul, sft


def fast_divmod(
    quo,
    rem,
    dividend,
    divisor,
    multiplier,
    shift_right,
    fence_setter,
    temp_div="temp_div",
    arch=MuArch.QY2,
    asm_mode=AsmMode.llvm_mc,
    divisor_no_one=False,
):
    ndf = "-" if arch.new_equal(MuArch.PH1) else ""
    movc_modify = ".MOVC.PRB" if asm_mode == AsmMode.llvm_mc else ".PRB"
    prb_byp_modify = "" if asm_mode == AsmMode.llvm_mc else ".BYP0"
    if arch.new_equal(MuArch.LS):
        rst = [
            f"-|--:--:--:--:--:--|w1  INT_TST.CMP.TE _, {divisor}, ConstI1",
            f"-|--:--:--:--:b-:--|w1  INT_MAIN.MADD.HIGH {temp_div}[0].UINT64, {multiplier}.UINT32, {dividend}.UINT32, ConstI0.UINT32",
            f"-|--:--:--:--:--:--|w4  BIT.LSR {quo}, {temp_div}[0], {shift_right}, [0], [0]",
            f"-|--:--:--:--:-w:--|w6 P0 INT_MAIN.ADD {quo}, {dividend}, ConstI0",
            f"-|--:--:--:--:bw:--|w1  INT_MAIN.MADD {rem}.SINT32, {divisor}.SINT32.neg, {quo}.SINT32, {dividend}.SINT32"
            if rem is not None
            else "",
        ]
        return "\n".join(rst)
    else:
        rst = [
            f"[N{fence_setter()}{ndf}D---] INT.BYP.TE p0, {divisor}.s32, ConstI1.s32",
            f"[N{fence_setter()}{ndf}D---] !P0 INT.MUL {temp_div}.u64, {multiplier}.u32, {dividend}.u32",
            f"[N{fence_setter()}{ndf}D---] !P0 BIT.ROT.LSR {quo}, {shift_right}, {temp_div}[1]",
            f"[N{fence_setter()}{ndf}D---] INT.BYP{movc_modify} {quo}.s32, {dividend}.s32, {quo}.s32{prb_byp_modify}, p0",
            (
                f"[N{fence_setter()}{ndf}D---] INT.MADD {rem}.s32, {divisor}.neg.s32, {dividend}.s32, {quo}.s32"
                if rem is not None
                else ""
            ),
        ]
        if divisor_no_one:
            rst = [
                f"[N{fence_setter()}{ndf}D---]  INT.MUL {temp_div}.u64, {multiplier}.u32, {dividend}.u32",
                f"[N{fence_setter()}{ndf}D---]  BIT.ROT.LSR {quo}, {shift_right}, {temp_div}[1]",
                (
                    f"[N{fence_setter()}{ndf}D---] INT.MADD {rem}.s32, {divisor}.neg.s32, {dividend}.s32, {quo}.s32"
                    if rem is not None
                    else ""
                ),
            ]
        return rst


def u64_lsr(src0, src1, temp, shift_bit, fence_list, dst0=None, dst1=None):
    assert 32 > shift_bit > 0
    rst = []
    dst0 = src0 if dst0 is None else dst0
    dst1 = src1 if dst1 is None else dst1
    rst.append(f"{fence_list[0]}        BIT.ROT.LSR {dst1}, ConstI{shift_bit}, {src1}")
    rst.append(f"{fence_list[1]}        BIT.ROT.LSR {temp}, ConstI{shift_bit}, {src0}")
    rst.append(
        f"{fence_list[2]}        BIT.LSL.OR {dst0}, {src1}, ConstI{32 - shift_bit}, {temp}"
    )
    return rst


def s64_mul(rst, dst, src0, src1, fence_list, src1_64bit=True):
    assert dst != src0 and dst != src1, "s64_mul_s64 not support dst equal with src"
    ret_flag = rst is None
    rst = [] if rst is None else rst
    rst.append(
        f"{fence_list[0]}        INT.MUL {dst}[0:1].u64, {src0}[0].u32, {src1}[0].u32"
    )
    rst.append(
        f"{fence_list[1]}       INT.MADD {dst}[1].s32, {src0}[1].s32, {dst}[1].s32, {src1}[0].s32"
    )
    if src1_64bit:
        rst.append(
            f"{fence_list[2]}       INT.MADD {dst}[1].s32, {src0}[0].s32, {dst}[1].s32, {src1}[1].s32"
        )
    return rst if ret_flag else None


def u64_add(
    rst, dst, src0, src1, fence_list, src1_64bit=True, asm_mode=AsmMode.llvm_mc
):
    ret_flag = rst is None
    rst = [] if rst is None else rst
    # be careful with fence here, u64_add uses p0 implicitly
    if asm_mode == AsmMode.musaasm:
        rst.append(
            f"{fence_list[0]}        INT.ADD.TC.PW {dst}[0].u32, {src0}[0].u32, {src1}[0].u32"
        )
        if src1_64bit:
            rst.append(
                f"{fence_list[1]}       INT.ADD.CIN.TZ {dst}[1].u32, {src0}[1].u32, {src1}[1].u32"
            )
        else:
            rst.append(
                f"{fence_list[1]}       INT.ADD.CIN.TZ {dst}[1].u32, {src0}[1].u32, ConstI0.u32"
            )
    else:
        rst.append(
            f"{fence_list[0]}        INT.ADD_COUT {dst}[0].u32, {src0}[0].u32, {src1}[0].u32"
        )
        if src1_64bit:
            rst.append(
                f"{fence_list[1]}       INT.ADD_CIN {dst}[1].u32, {src0}[1].u32, {src1}[1].u32"
            )
        else:
            rst.append(
                f"{fence_list[1]}       INT.ADD_CIN {dst}[1].u32, {src0}[1].u32, ConstI0.u32"
            )
    return rst if ret_flag else None


"""
nv sass reference(c:R7 = a:R2 / b:R5), about 20 instructions
        /*00e0*/                   I2F.U32.RP R0, R5 ;
        /*00f0*/                   IMAD.MOV R9, RZ, RZ, -R5 ;
        /*0100*/                   ISETP.NE.U32.AND P2, PT, R5, RZ, PT ;
        /*0110*/                   MUFU.RCP R0, R0 ;
        /*0120*/                   IADD3 R6, R0, 0xffffffe, RZ ;
        /*0130*/                   F2I.FTZ.U32.TRUNC.NTZ R7, R6 ;
        /*0140*/                   MOV R6, RZ ;
        /*0150*/                   IMAD R9, R9, R7, RZ ;
        /*0160*/                   IMAD.HI.U32 R7, R7, R9, R6 ;
        /*0170*/                   IMAD.HI.U32 R7, R7, R2, RZ ;
        /*0180*/                   IMAD.MOV R3, RZ, RZ, -R7 ;
        /*0190*/                   IMAD R2, R5, R3, R2 ;
        /*01a0*/                   MOV R3, UR7 ;
        /*01b0*/                   ISETP.GE.U32.AND P0, PT, R2, R5, PT ;
        /*01c0*/               @P0 IADD3 R2, -R5, R2, RZ ;
        /*01d0*/               @P0 IADD3 R7, R7, 0x1, RZ ;
        /*01e0*/                   ISETP.GE.U32.AND P1, PT, R2, R5, PT ;
        /*01f0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0200*/               @P1 IADD3 R7, R7, 0x1, RZ ;
        /*0210*/              @!P2 LOP3.LUT R7, RZ, R5, RZ, 0x33, !PT ;
"""


def round_to_nearest_power_of_2(n):
    return 2 ** math.ceil(math.log2(n))


def uint32_divmod(
    quo,
    rem,
    dividend,
    divisor,
    fence_setter,
    temp0,
    temp1,
    internal_u64,
    skip_zero_divisor=False,
    arch=MuArch.QY2,
    asm_mode=AsmMode.llvm_mc,
    use_cvt_inst=False,
):
    movc_modify = ".MOVC.PRB" if asm_mode == AsmMode.llvm_mc else ".PRB"
    prb_byp_modify = "" if asm_mode == AsmMode.llvm_mc else ".BYP0"
    ndf = "-" if arch.new_equal(MuArch.PH1) else ""
    cvt_u32_suffix = "SAT.U32" if arch == MuArch.PH1S else "U32"
    rst = [
        # I2F.RP divisor(R5)
        (
            f"[N{fence_setter()}{ndf}D---] CVT.RTZ {temp0}.F32, {divisor}.U32, 1"
            if use_cvt_inst
            else f"[N{fence_setter()}{ndf}D---] MOV.U32_TO_F32_RTZ {temp0}, {divisor}"
        ),
        (
            f"[N{fence_setter()}{ndf}D---] CVT.RTZ {temp1}.{cvt_u32_suffix}, {temp0}.F32, 1"
            if use_cvt_inst
            else f"[N{fence_setter()}{ndf}D---] MOV.F32_TO_U32_RTZ {temp1}, {temp0}"
        ),
        f"[N{fence_setter()}{ndf}D---] INT.BYP.TG p0, {divisor}.u32, {temp1}.u32",
        f"[N{fence_setter()}{ndf}D---] INT.BYP{movc_modify} {temp1}.s32, C33.s32, C0.s32{prb_byp_modify}, p0",
        f"[N{fence_setter()}{ndf}D---] INT.ADD {temp0}.u32, {temp1}.u32, {temp0}.u32",
        # Now temp0 hold __uint2float_ru(divisor), then RCP it(a.k.a R0)
        f"[N{fence_setter()}{ndf}D---] AF32.RCP {temp0}, {temp0}",
        # add 0xffffffe as u32, temp0 then hold R6
        f"[N{fence_setter()}{ndf}D---] INT.ADD {temp0}.u32, ConstI{0xFFFFFFE}.u32, {temp0}.u32",
        # F2I.RTZ, temp0 then hold R7
        (
            f"[N{fence_setter()}{ndf}D---] CVT.RTZ {temp0}.{cvt_u32_suffix}, {temp0}.F32, 1"
            if use_cvt_inst
            else f"[N{fence_setter()}{ndf}D---] MOV.F32_TO_U32_RTZ {temp0}, {temp0}"
        ),
        # R9 = R9(-divisor) * R7
        f"[N{fence_setter()}{ndf}D---] INT.MUL {temp1}.s32, {divisor}.neg.s32, {temp0}.s32",
        # IMADD HI, quo will hold R7
        f"[N{fence_setter()}{ndf}D---] FOP.MOV {internal_u64}[0], ConstI0",
        f"[N{fence_setter()}{ndf}D---] FOP.MOV {internal_u64}[1], {temp0}",
        f"[N{fence_setter()}{ndf}D---] INT.MADD {internal_u64}.u64, {temp0}.u32, {internal_u64}.u64, {temp1}.u32",
        f"[N{fence_setter()}{ndf}D---] INT.MUL {internal_u64}.u64, {internal_u64}[1].u32, {dividend}.u32",
        f"[N{fence_setter()}{ndf}D---] FOP.MOV {quo}, {internal_u64}[1]",
        # R2 = -R7 * divisor(R5) + dividend(R2), temp1 will hold R2
        f"[N{fence_setter()}{ndf}D---] INT.MADD {temp1}.s32, {quo}.neg.s32, {dividend}.s32, {divisor}.s32",
        f"[N{fence_setter()}{ndf}D---] INT.BYP.TGE p0, {temp1}.u32, {divisor}.u32",
        f"[N{fence_setter()}{ndf}D---] P0 INT.ADD {temp1}.s32, {temp1}.s32, {divisor}.neg.s32",
        f"[N{fence_setter()}{ndf}D---] P0 INT.ADD {quo}.u32, ConstI1.u32, {quo}.u32",
        f"[N{fence_setter()}{ndf}D---] INT.BYP.TGE p0, {temp1}.u32, {divisor}.u32",
        f"[N{fence_setter()}{ndf}D---] P0 INT.ADD {quo}.u32, ConstI1.u32, {quo}.u32",
        # We can skip the next 2 instructions because divisor is almost never equal to 0
        (
            f"[N{fence_setter()}{ndf}D---] INT.BYP.TNE p0, {divisor}.s32, ConstI0.s32"
            if not skip_zero_divisor
            else ""
        ),
        (
            f"[N{fence_setter()}{ndf}D---] INT.BYP{movc_modify} {quo}.s32, {quo}.s32, ConstI{0xFFFFFFFF}.s32{prb_byp_modify}, p0"
            if not skip_zero_divisor
            else ""
        ),
        # calc rem if needed
        (
            f"[N{fence_setter()}{ndf}D---] INT.MADD {rem}.s32, {divisor}.neg.s32, {dividend}.s32, {quo}.s32"
            if rem is not None
            else ""
        ),
    ]
    return rst


def swizzle_functor(rst, lms_addr, yyy, sft, temp, fence_list, lms_addr_in=None):
    lms_addr_in = lms_addr_in if lms_addr_in is not None else lms_addr
    rst.append(f"{fence_list[0]} BIT.AND.LSR {temp}, {sft}, {yyy}, {lms_addr_in}")
    rst.append(f"{fence_list[1]} BIT.LUT.XOR {lms_addr}, {temp}, {lms_addr_in}")


class LutProg:
    SRC0 = np.uint32(0xF0)
    SRC1 = np.uint32(0xCC)
    SRC2 = np.uint32(0xAA)
    AND = SRC0 & SRC1
    OR = SRC0 | SRC1
    XOR = SRC0 ^ SRC1


def split_inst(
    final_rst: list, rst: list, targe_dict: UniDict, slice_list: list, last_key=None
):
    if targe_dict is None:
        final_rst.extend(rst)
    else:
        assert slice_list is not None and isinstance(slice_list, list), (
            "slice_list can not be None when targe_dict exist"
        )
        slice_list = sorted(slice_list, key=lambda x: x[0])
        idx = 0
        for key, nr_inst in slice_list:
            if key == last_key:
                targe_dict.xappend(key, rst[idx:])
                idx = len(rst)
            else:
                end = min(idx + nr_inst, len(rst))
                targe_dict.xappend(key, rst[idx:end])
                idx += nr_inst
        if idx < len(rst):
            key, _ = slice_list[-1]
            targe_dict.xappend(key, rst[idx:])


def is_power_2(x):
    assert isinstance(x, int), f"assert {x} is int, but {type(x)}"
    return x & (x - 1) == 0


def dma_load_args(nr_thread, rows, cols):
    assert nr_thread % rows == 0, "assert nr_thread % rows == 0"
    thread_per_row = nr_thread // rows
    assert is_power_2(thread_per_row) and cols % thread_per_row == 0, (
        "assert is_power_2(thread_per_row) and cols % thread_per_row == 0"
    )
    thread_elem = cols // thread_per_row
    assert is_power_2(thread_elem), "assert is_power_2(thread_elem)"
    return (
        f"ConstI{int(math.log2(thread_elem))}",
        f"ConstI{thread_per_row - 1}",
        f"ConstI{int(math.log2(thread_per_row))}",
    )


class ActivationMode(enum.Enum):
    Identity = 0
    Sigmoid = 1
    Relu = 2
    Tanh = 3
    ClippedRelu = 4
    Elu = 5
    Swish = 6
    Silu = 7
    LeakyRelu = 8
    PRelu = 9
    Gelu = 10

    def from_str(act_str):
        for act_mode in ActivationMode:
            if act_str == act_mode.name:
                return act_mode
        assert False, f"not support act {act_str}"

    @staticmethod
    def enum_key(s):
        try:
            return ActivationMode[s]
        except KeyError:
            raise ValueError()


def activation_epilogue(
    rst,
    act_func,
    fence_setter,
    src_reg_list: list,
    dst_reg_list=[],
    calc_num=1,
    temp_reg_list=[],
    suffix="",
    rcp_scale_o=None,
):
    log2e_neg = -math.log(math.e, 2)
    assert len(src_reg_list) == calc_num, "Number of src_reg must match calc_num"
    if dst_reg_list:
        assert len(dst_reg_list) == calc_num, "Number of dst_reg must match calc_num"

    if act_func == "SIGMOID":
        if calc_num == 1:
            src_reg = src_reg_list[0]
            rst.append(
                f"[N{fence_setter()}D---] FOP.MUL {src_reg}, ConstF{log2e_neg}, {src_reg}"
            )
            rst.append(f"[N{fence_setter()}D---] AF32.EXP2 {src_reg}, {src_reg}")
            rst.append(f"[N{fence_setter()}D---] FOP.ADD {src_reg}, ConstF1, {src_reg}")
            rst.append(f"[N{fence_setter()}D---] AF32.RCP {src_reg}, {src_reg}")
            if dst_reg_list:
                dst_reg = dst_reg_list[0]
                if rcp_scale_o:
                    rst.append(
                        f"[N{fence_setter()}D---] FOP.MUL {dst_reg}, {src_reg}, {rcp_scale_o}"
                    )
                else:
                    rst.append(
                        f"[N{fence_setter()}D---] FOP.ADD {dst_reg}, ConstF0, {src_reg}"
                    )
            else:
                if rcp_scale_o:
                    rst.append(
                        f"[N{fence_setter()}D---] FOP.MUL {src_reg}, {src_reg}, {rcp_scale_o}"
                    )
        elif calc_num == 2:
            src_reg0, src_reg1 = src_reg_list
            rst.append(f"[NwwD---] FOP.MUL {src_reg0}, ConstF{log2e_neg}, {src_reg0}")
            rst.append(f"[N-sD---] FOP.MUL {src_reg1}, ConstF{log2e_neg}, {src_reg1}")
            rst.append(f"[NswD---] AF32.EXP2 {src_reg0}, {src_reg0}")
            rst.append(f"[N-sD---] AF32.EXP2 {src_reg1}, {src_reg1}")
            rst.append(f"[Nw-D---] FOP.ADD {src_reg0}, ConstF1, {src_reg0}")
            rst.append(f"[NswD---] FOP.ADD {src_reg1}, ConstF1, {src_reg1}")
            rst.append(f"[NwsD---] AF32.RCP {src_reg0}, {src_reg0}")
            rst.append(f"[Ns-D---] AF32.RCP {src_reg1}, {src_reg1}")
            if dst_reg_list:
                dst_reg0, dst_reg1 = dst_reg_list
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {dst_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[NwsD---] FOP.MUL {dst_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
                else:
                    rst.append(f"[N-wD---] FOP.ADD {dst_reg0}, ConstF0, {src_reg0}")
                    rst.append(f"[NwsD---] FOP.ADD {dst_reg1}, ConstF0, {src_reg1}")
            else:
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {src_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[NwsD---] FOP.MUL {src_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
        elif calc_num == 4:
            src_reg0, src_reg1, src_reg2, src_reg3 = src_reg_list
            rst.append(f"[NwwD---] FOP.MUL {src_reg0}, ConstF{log2e_neg}, {src_reg0}")
            rst.append(f"[N-sD---] FOP.MUL {src_reg1}, ConstF{log2e_neg}, {src_reg1}")
            rst.append(f"[N--D---] FOP.MUL {src_reg2}, ConstF{log2e_neg}, {src_reg2}")
            rst.append(f"[Ns-D---] FOP.MUL {src_reg3}, ConstF{log2e_neg}, {src_reg3}")
            rst.append(f"[N-wD---] AF32.EXP2 {src_reg0}, {src_reg0}")
            rst.append(f"[N-sD---] AF32.EXP2 {src_reg1}, {src_reg1}")
            rst.append(f"[Nw-D---] AF32.EXP2 {src_reg2}, {src_reg2}")
            rst.append(f"[Ns-D---] AF32.EXP2 {src_reg3}, {src_reg3}")
            rst.append(f"[N-wD---] FOP.ADD {src_reg0}, ConstF1, {src_reg0}")
            rst.append(f"[N-sD---] FOP.ADD {src_reg1}, ConstF1, {src_reg1}")
            rst.append(f"[Nw-D---] FOP.ADD {src_reg2}, ConstF1, {src_reg2}")
            rst.append(f"[Ns-D---] FOP.ADD {src_reg3}, ConstF1, {src_reg3}")
            rst.append(f"[N-wD---] AF32.RCP {src_reg0}, {src_reg0}")
            rst.append(f"[N-sD---] AF32.RCP {src_reg1}, {src_reg1}")
            rst.append(f"[Nw-D---] AF32.RCP {src_reg2}, {src_reg2}")
            rst.append(f"[Ns-D---] AF32.RCP {src_reg3}, {src_reg3}")
            if dst_reg_list:
                dst_reg0, dst_reg1, dst_reg2, dst_reg3 = dst_reg_list
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {dst_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {dst_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Nw-D---] FOP.MUL {dst_reg2}, {src_reg2}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Ns-D---] FOP.MUL {dst_reg3}, {src_reg3}, {rcp_scale_o}"
                    )
                else:
                    rst.append(f"[N-wD---] FOP.ADD {dst_reg0}, ConstF0, {src_reg0}")
                    rst.append(f"[N-sD---] FOP.ADD {dst_reg1}, ConstF0, {src_reg1}")
                    rst.append(f"[Nw-D---] FOP.ADD {dst_reg2}, ConstF0, {src_reg2}")
                    rst.append(f"[Ns-D---] FOP.ADD {dst_reg3}, ConstF0, {src_reg3}")
            else:
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {src_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N--D---] FOP.MUL {src_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Nw-D---] FOP.MUL {src_reg2}, {src_reg2}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {src_reg3}, {src_reg3}, {rcp_scale_o}"
                    )

    elif act_func == "SILU":
        assert len(temp_reg_list) == calc_num, "Number of temp_reg must match calc_num"
        if calc_num == 1:
            temp_reg = temp_reg_list[0]
            rst.append(
                f"[N{fence_setter()}D---] FOP.MUL {temp_reg}, ConstF{log2e_neg}, {src_reg}"
            )
            rst.append(f"[N{fence_setter()}D---] AF32.EXP2 {temp_reg}, {temp_reg}")
            rst.append(
                f"[N{fence_setter()}D---] FOP.ADD {temp_reg}, ConstF1, {temp_reg}"
            )
            rst.append(f"[N{fence_setter()}D---] AF32.RCP {temp_reg}, {temp_reg}")
            if dst_reg_list:
                dst_reg = dst_reg_list[0]
                rst.append(
                    f"[N{fence_setter()}D---] FOP.MUL {dst_reg}, {temp_reg}, {src_reg}"
                )
                if rcp_scale_o:
                    rst.append(
                        f"[N{fence_setter()}D---] FOP.MUL {dst_reg}, {dst_reg}, {rcp_scale_o}"
                    )
            else:
                rst.append(
                    f"[N{fence_setter()}D---] FOP.MUL {src_reg}, {temp_reg}, {src_reg}"
                )
                if rcp_scale_o:
                    rst.append(
                        f"[N{fence_setter()}D---] FOP.MUL {src_reg}, {src_reg}, {rcp_scale_o}"
                    )
        elif calc_num == 2:
            src_reg0, src_reg1 = src_reg_list
            temp_reg0, temp_reg1 = temp_reg_list
            rst.append(f"[NwwD---] FOP.MUL {temp_reg0}, ConstF{log2e_neg}, {src_reg0}")
            rst.append(f"[N-sD---] FOP.MUL {temp_reg1}, ConstF{log2e_neg}, {src_reg1}")
            rst.append(f"[NswD---] AF32.EXP2 {temp_reg0}, {temp_reg0}")
            rst.append(f"[N-sD---] AF32.EXP2 {temp_reg1}, {temp_reg1}")
            rst.append(f"[Nw-D---] FOP.ADD {temp_reg0}, ConstF1, {temp_reg0}")
            rst.append(f"[NswD---] FOP.ADD {temp_reg1}, ConstF1, {temp_reg1}")
            rst.append(f"[NwsD---] AF32.RCP {temp_reg0}, {temp_reg0}")
            rst.append(f"[Ns-D---] AF32.RCP {temp_reg1}, {temp_reg1}")
            if dst_reg_list:
                dst_reg0, dst_reg1 = dst_reg_list
                rst.append(f"[N-wD---] FOP.MUL {dst_reg0}, {temp_reg0}, {src_reg0}")
                rst.append(f"[NwsD---] FOP.MUL {dst_reg1}, {temp_reg1}, {src_reg1}")
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {dst_reg0}, {dst_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {dst_reg1}, {dst_reg1}, {rcp_scale_o}"
                    )
            else:
                rst.append(f"[N-wD---] FOP.MUL {src_reg0}, {temp_reg0}, {src_reg0}")
                rst.append(f"[NwsD---] FOP.MUL {src_reg1}, {temp_reg1}, {src_reg1}")
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {src_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {src_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
        elif calc_num == 4:
            src_reg0, src_reg1, src_reg2, src_reg3 = src_reg_list
            temp_reg0, temp_reg1, temp_reg2, temp_reg3 = temp_reg_list
            rst.append(f"[NwwD---] FOP.MUL {temp_reg0}, ConstF{log2e_neg}, {src_reg0}")
            rst.append(f"[N-sD---] FOP.MUL {temp_reg1}, ConstF{log2e_neg}, {src_reg1}")
            rst.append(f"[N--D---] FOP.MUL {temp_reg2}, ConstF{log2e_neg}, {src_reg2}")
            rst.append(f"[Ns-D---] FOP.MUL {temp_reg3}, ConstF{log2e_neg}, {src_reg3}")
            rst.append(f"[N-wD---] AF32.EXP2 {temp_reg0}, {temp_reg0}")
            rst.append(f"[N-sD---] AF32.EXP2 {temp_reg1}, {temp_reg1}")
            rst.append(f"[Nw-D---] AF32.EXP2 {temp_reg2}, {temp_reg2}")
            rst.append(f"[Ns-D---] AF32.EXP2 {temp_reg3}, {temp_reg3}")
            rst.append(f"[N-wD---] FOP.ADD {temp_reg0}, ConstF1, {temp_reg0}")
            rst.append(f"[N-sD---] FOP.ADD {temp_reg1}, ConstF1, {temp_reg1}")
            rst.append(f"[Nw-D---] FOP.ADD {temp_reg2}, ConstF1, {temp_reg2}")
            rst.append(f"[Ns-D---] FOP.ADD {temp_reg3}, ConstF1, {temp_reg3}")
            rst.append(f"[N-wD---] AF32.RCP {temp_reg0}, {temp_reg0}")
            rst.append(f"[N-sD---] AF32.RCP {temp_reg1}, {temp_reg1}")
            rst.append(f"[Nw-D---] AF32.RCP {temp_reg2}, {temp_reg2}")
            rst.append(f"[Ns-D---] AF32.RCP {temp_reg3}, {temp_reg3}")
            if dst_reg_list:
                dst_reg0, dst_reg1, dst_reg2, dst_reg3 = dst_reg_list
                rst.append(f"[N-wD---] FOP.MUL {dst_reg0}, {temp_reg0}, {src_reg0}")
                rst.append(f"[N-sD---] FOP.MUL {dst_reg1}, {temp_reg1}, {src_reg1}")
                rst.append(f"[Nw-D---] FOP.MUL {dst_reg2}, {temp_reg2}, {src_reg2}")
                rst.append(f"[Ns-D---] FOP.MUL {dst_reg3}, {temp_reg3}, {src_reg3}")
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {dst_reg0}, {dst_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {dst_reg1}, {dst_reg1}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Nw-D---] FOP.MUL {dst_reg2}, {dst_reg2}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Ns-D---] FOP.MUL {dst_reg3}, {dst_reg3}, {rcp_scale_o}"
                    )
            else:
                rst.append(f"[N-wD---] FOP.MUL {src_reg0}, {temp_reg0}, {src_reg0}")
                rst.append(f"[N-sD---] FOP.MUL {src_reg1}, {temp_reg1}, {src_reg1}")
                rst.append(f"[Nw-D---] FOP.MUL {src_reg2}, {temp_reg2}, {src_reg2}")
                rst.append(f"[Ns-D---] FOP.MUL {src_reg3}, {temp_reg3}, {src_reg3}")
                if rcp_scale_o:
                    rst.append(
                        f"[N-wD---] FOP.MUL {src_reg0}, {src_reg0}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[N-sD---] FOP.MUL {src_reg1}, {src_reg1}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Nw-D---] FOP.MUL {src_reg2}, {src_reg2}, {rcp_scale_o}"
                    )
                    rst.append(
                        f"[Ns-D---] FOP.MUL {src_reg3}, {src_reg3}, {rcp_scale_o}"
                    )
        else:
            assert False, f"calc_num {calc_num} is not supported"

    elif act_func == "RELU":
        src_reg = src_reg_list[0]
        rst.append(
            f"[N{fence_setter}D---] FOP.CMP_MOVC.MAX.TST {src_reg}{suffix}, {src_reg}{suffix}, ConstI0{suffix}"
        )
    else:
        assert False, f"{act_func} is not supported"


def get_lma_io_suffix(dtype_size):
    dtype_map = {4: "U32", 2: "U16", 1: "B8", 8: "U64", 16: "B128"}
    return dtype_map[dtype_size]


def get_map_magic_u(map_list, num_bit=2):
    """gen magic maping 0, 1, 2 ... to map_list[0], map_list[1], map_list[2], value should be small"""
    assert len(map_list) * num_bit <= 32
    rst = np.uint32(0)
    for i, number in enumerate(map_list):
        assert isinstance(number, int) and number < pow(2, num_bit)
        rst = rst | (np.uint32(number) << (i * num_bit))
    return rst


class CallingCounter(object):
    def __init__(self, func):
        self.func = func
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        kwargs["call_cnt"] = self.count
        return self.func(*args, **kwargs)
