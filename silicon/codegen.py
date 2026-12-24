"""Raw ARM64 + NEON (.2d) code generator for dist/liquidity_arm64.

Emits a standalone macOS Apple Silicon binary implementing:
  1. Direct Darwin syscalls (open, fstat64, stat64, mmap, munmap, write, close, exit)
  2. Strict input==output aliasing guard (st_dev, st_ino) before O_TRUNC
  3. Overflow-safe header/size validation, IEEE-754 NaN/+-Inf rejection (0x7FF mask),
     non-negativity & [0, 1] grid/factor domain checks, and zero-denominator guards
  4. Mode 1: Vectorized NEON .2d exact BCBS LCR30 waterfall (40% L2 cap, 15% L2B cap,
     75% inflow cap) + NSF30 ASF/RSF engine (with scalar tail for odd M)
  5. Mode 2: 4-runoff register-tiled NEON .2d bank-sector deposit run-off reverse
     stress sweep across all FDIC banks x (P x Q) stress scenarios (with scalar tails
     for odd N and P % 4)
  6. Live hardware CNTFRQ_EL0 + ISB-bracketed CNTVCT_EL0 timing
"""

from __future__ import annotations

from pathlib import Path

from silicon.arm64 import (
    COND_CS,
    COND_EQ,
    COND_GE,
    COND_GT,
    COND_HI,
    COND_LE,
    COND_LT,
    COND_NE,
    SP,
    Arm64Asm,
)
from silicon.macho import emit_macho_arm64

# Syscall numbers (macOS ARM64)
SYS_EXIT = 1
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_STAT64 = 338
SYS_FSTAT64 = 339

O_RDONLY = 0x0
O_WR_CREAT_TRUNC = 0x601
PROT_READ = 0x1
PROT_RW = 0x3
MAP_PRIVATE = 0x2
MAP_PRIVATE_ANON = 0x1002

# struct stat offsets on macOS ARM64 (sizeof = 144)
STAT_OFF_DEV = 0
STAT_OFF_INO = 8
STAT_OFF_SIZE = 96

# Deterministic exit codes (exact parity with C baselines)
EXIT_BAD_ARGS = 10
EXIT_IO_ERROR = 11
EXIT_ALIAS_ERROR = 12
EXIT_BAD_HEADER = 13
EXIT_NONFINITE = 14
EXIT_DOMAIN_ERROR = 15
EXIT_ZERO_DENOM = 16

INPUT_MAGIC = 0x31306C695351494C   # b"LIQSil01"
OUTPUT_MAGIC = 0x31306F695351494C  # b"LIQSio01"
EXP_MASK_U64 = 0x7FF0000000000000

MAX_REG = 65536
MAX_BANKS = 1000000
MAX_GRID = 1024

# Stack frame layout (512 bytes, 16-byte aligned)
FRAME_SIZE = 512
ST_IN_OFF = 0       # 144 bytes [0..143]
ST_OUT_OFF = 144    # 144 bytes [144..287]
S_IN_PATH = 288
S_OUT_PATH = 296
S_IN_MAP = 304
S_IN_SIZE = 312
S_OUT_MAP = 320
S_OUT_SIZE = 328
S_M = 336
S_N = 344
S_P = 352
S_Q = 360
S_S = 368
S_T0 = 376
S_TM2 = 384
S_CONST_BASE = 392
S_P_RUNOFF = 400
S_P_HAIRCUT = 408
S_P_ASSET = 416
S_P_CASH = 424
S_P_SECMV = 432
S_P_UNINS = 440
S_O_RSTAR = 448
S_O_LACR = 456
S_O_SURV = 464
S_O_FAIL = 472
S_O_SF = 480
S_O_FSHARE = 488
S_INV_TOT_A = 496   # float64
S_FD_TMP = 504

# Constant table offsets (bytes from const_tbl)
C_ZERO = 0 * 8
C_ONE = 1 * 8
C_L2A_KEEP = 2 * 8
C_CAP_15_85 = 3 * 8
C_CAP_15_60 = 4 * 8
C_CAP_40_60 = 5 * 8
C_INFLOW_CAP = 6 * 8
C_ASF_95 = 7 * 8
C_ASF_90 = 8 * 8
C_ASF_50 = 9 * 8
C_RSF_65 = 10 * 8
C_RSF_85 = 11 * 8
C_LACR_CAP = 12 * 8
C_MILLI = 13 * 8


def build_liquidity_asm() -> Arm64Asm:
    a = Arm64Asm()

    # Constant table in __TEXT,__const
    a.add_f64_table(
        "const_tbl",
        [
            0.0,            # C_ZERO
            1.0,            # C_ONE
            0.85,           # C_L2A_KEEP
            15.0 / 85.0,    # C_CAP_15_85
            0.25,           # C_CAP_15_60 (15/60 exact)
            40.0 / 60.0,    # C_CAP_40_60 (2/3)
            0.75,           # C_INFLOW_CAP
            0.95,           # C_ASF_95
            0.90,           # C_ASF_90
            0.50,           # C_ASF_50 / RSF_50
            0.65,           # C_RSF_65
            0.85,           # C_RSF_85
            100.0,          # C_LACR_CAP
            0.001,          # C_MILLI (USD $M -> $B)
        ],
    )

    # =========================================================================
    # _start / LC_MAIN entry: x0 = argc, x1 = argv
    # =========================================================================
    a.sub_sp_imm(SP, FRAME_SIZE)
    a.adr(19, "const_tbl")
    a.str_x_sp(19, S_CONST_BASE)

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond(COND_NE, "err_bad_args")

    a.ldr_x(20, 1, 8)   # argv[1] = in_path
    a.ldr_x(21, 1, 16)  # argv[2] = out_path
    a.str_x_sp(20, S_IN_PATH)
    a.str_x_sp(21, S_OUT_PATH)

    # open(in_path, O_RDONLY, 0)
    a.mov(0, 20)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")
    a.mov(22, 0)  # x22 = fd_in

    # fstat64(fd_in, &st_in)
    a.mov(0, 22)
    a.add_sp_imm(1, ST_IN_OFF)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")

    # Check in_size >= 64
    a.ldr_x_sp(23, ST_IN_OFF + STAT_OFF_SIZE)  # x23 = in_size
    a.cmp_imm(23, 64)
    a.b_cond(COND_LT, "err_bad_header")
    a.str_x_sp(23, S_IN_SIZE)

    # stat64(out_path, &st_out) -> check input==output aliasing BEFORE O_TRUNC!
    a.mov(0, 21)
    a.add_sp_imm(1, ST_OUT_OFF)
    a.movz(16, SYS_STAT64)
    a.svc(0x80)
    a.b_cond(COND_CS, "alias_ok")  # ENOENT / does not exist yet -> safe

    # Both exist: compare st_dev (32-bit) and st_ino (64-bit)
    a.ldr_w_sp(0, ST_IN_OFF + STAT_OFF_DEV)
    a.ldr_w_sp(1, ST_OUT_OFF + STAT_OFF_DEV)
    a.cmp_wreg(0, 1)
    a.b_cond(COND_NE, "alias_ok")
    a.ldr_x_sp(0, ST_IN_OFF + STAT_OFF_INO)
    a.ldr_x_sp(1, ST_OUT_OFF + STAT_OFF_INO)
    a.cmp_reg(0, 1)
    a.b_cond(COND_EQ, "err_alias")

    a.label("alias_ok")

    # mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0)
    a.movz(0, 0)
    a.mov(1, 23)
    a.movz(2, PROT_READ)
    a.movz(3, MAP_PRIVATE)
    a.mov(4, 22)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")
    a.mov(24, 0)  # x24 = in_map
    a.str_x_sp(24, S_IN_MAP)

    # close(fd_in)
    a.mov(0, 22)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)

    # =========================================================================
    # Header parsing, bounds & overflow-checked byte size verification
    # =========================================================================
    a.ldr_x(0, 24, 0)   # magic
    a.mov_imm64(1, INPUT_MAGIC)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "err_bad_header")

    a.ldr_x(25, 24, 8)   # M = n_reg
    a.ldr_x(26, 24, 16)  # N = n_banks
    a.ldr_x(27, 24, 24)  # P = n_runoff
    a.ldr_x(28, 24, 32)  # Q = n_haircut

    a.cbz(25, "err_bad_header")
    a.mov_imm64(0, MAX_REG)
    a.cmp_reg(25, 0)
    a.b_cond(COND_HI, "err_bad_header")

    a.cbz(26, "err_bad_header")
    a.mov_imm64(0, MAX_BANKS)
    a.cmp_reg(26, 0)
    a.b_cond(COND_HI, "err_bad_header")

    a.cbz(27, "err_bad_header")
    a.mov_imm64(0, MAX_GRID)
    a.cmp_reg(27, 0)
    a.b_cond(COND_HI, "err_bad_header")

    a.cbz(28, "err_bad_header")
    a.cmp_reg(28, 0)
    a.b_cond(COND_HI, "err_bad_header")

    a.str_x_sp(25, S_M)
    a.str_x_sp(26, S_N)
    a.str_x_sp(27, S_P)
    a.str_x_sp(28, S_Q)
    a.mul(0, 27, 28)
    a.str_x_sp(0, S_S)

    # total_f64 = 18*M + P + Q + 4*N
    a.movz(1, 18)
    a.mul(2, 25, 1)        # 18*M
    a.add(2, 2, 27)        # + P
    a.add(2, 2, 28)        # + Q
    a.add(2, 2, 26, lsl=2) # + 4*N  -> x2 = total_f64

    # computed_bytes = 64 + total_f64 * 8
    a.lsl_imm(3, 2, 3)
    a.add_imm(3, 3, 64)
    a.ldr_x(4, 24, 48)  # hdr[6] = expected_file_bytes
    a.cmp_reg(3, 4)
    a.b_cond(COND_NE, "err_bad_header")
    a.cmp_reg(3, 23)    # compare against fstat in_size
    a.b_cond(COND_NE, "err_bad_header")

    # =========================================================================
    # Strict Finiteness (NaN & +/-Inf via 0x7FF mask) & Non-Negativity Scan
    # =========================================================================
    a.add_imm(5, 24, 64)          # ptr = in_map + 64
    a.mov(6, 2)                   # count = total_f64
    a.mov_imm64(7, EXP_MASK_U64)  # 0x7FF0000000000000

    a.label("scan_finite_loop")
    a.ldr_x_post(8, 5, 8)         # x8 = raw f64 bits, ptr += 8
    a.and_reg(9, 8, 7)
    a.cmp_reg(9, 7)
    a.b_cond(COND_EQ, "err_nonfinite")
    a.fmov_d_x(0, 8)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LT, "err_domain")
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "scan_finite_loop")

    # =========================================================================
    # Compute Section Pointers & Check [0, 1] Bounds on l2b_keep, runoff, haircut
    # =========================================================================
    # Input section starts at in_map + 64:
    #   reg arrays: 0..17, each M*8 bytes -> l2b_keep is index 3 (offset 3*M*8)
    #   runoff_grid: offset 18*M*8 (length P)
    #   haircut_grid: runoff + P*8 (length Q)
    #   bank_asset: haircut + Q*8 (length N)
    #   bank_cash:  bank_asset + N*8
    #   bank_secmv: bank_cash + N*8
    #   bank_unins: bank_secmv + N*8
    a.lsl_imm(10, 25, 3)  # x10 = M * 8 (stride_m)
    a.lsl_imm(11, 26, 3)  # x11 = N * 8 (stride_n)
    a.lsl_imm(12, 27, 3)  # x12 = P * 8
    a.lsl_imm(13, 28, 3)  # x13 = Q * 8

    a.add_imm(14, 24, 64)  # x14 = base of Mode 1 arrays
    a.movz(1, 3)
    a.madd(5, 10, 1, 14)   # x5 = l2b_keep pointer

    a.ldr_d(1, 19, C_ONE)  # d1 = 1.0

    # Check l2b_keep[0..M-1] <= 1.0
    a.mov(6, 25)
    a.label("chk_l2bk_loop")
    a.ldr_x_post(8, 5, 8)
    a.fmov_d_x(0, 8)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "err_domain")
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "chk_l2bk_loop")

    # Pointer to runoff_grid = base + 18 * M * 8
    a.movz(1, 18)
    a.madd(5, 10, 1, 14)
    a.str_x_sp(5, S_P_RUNOFF)
    a.add(6, 5, 12)
    a.str_x_sp(6, S_P_HAIRCUT)
    a.add(7, 6, 13)
    a.str_x_sp(7, S_P_ASSET)
    a.add(7, 7, 11)
    a.str_x_sp(7, S_P_CASH)
    a.add(7, 7, 11)
    a.str_x_sp(7, S_P_SECMV)
    a.add(7, 7, 11)
    a.str_x_sp(7, S_P_UNINS)

    # Check runoff_grid[0..P-1] and haircut_grid[0..Q-1] <= 1.0 (contiguous P+Q floats!)
    a.add(6, 27, 28)  # P + Q
    a.label("chk_grid_loop")
    a.ldr_x_post(8, 5, 8)
    a.fmov_d_x(0, 8)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "err_domain")
    a.sub_imm(6, 6, 1)
    a.cbnz(6, "chk_grid_loop")

    # =========================================================================
    # Allocate Anonymous Output Buffer via mmap(PROT_RW, MAP_PRIVATE|MAP_ANON)
    # =========================================================================
    # out_f64 = 11*M + 2*N + 4*S; out_size = 64 + out_f64*8
    a.ldr_x_sp(0, S_S)
    a.movz(1, 11)
    a.mul(2, 25, 1)        # 11*M
    a.add(2, 2, 26, lsl=1) # + 2*N
    a.add(2, 2, 0, lsl=2)  # + 4*S
    a.lsl_imm(2, 2, 3)
    a.add_imm(2, 2, 64)    # out_size
    a.str_x_sp(2, S_OUT_SIZE)

    a.movz(0, 0)
    a.mov(1, 2)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)  # fd = -1
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")
    a.mov(29, 0)  # x29 = out_map
    a.str_x_sp(29, S_OUT_MAP)

    # Compute Mode 2 output pointers
    a.add_imm(0, 29, 64)      # out_base = out_map + 64
    a.movz(1, 11)
    a.madd(2, 10, 1, 0)       # o_rstar = out_base + 11*M*8
    a.str_x_sp(2, S_O_RSTAR)
    a.add(2, 2, 11)           # o_lacr
    a.str_x_sp(2, S_O_LACR)
    a.add(2, 2, 11)           # o_surv
    a.str_x_sp(2, S_O_SURV)
    a.ldr_x_sp(3, S_S)
    a.lsl_imm(3, 3, 3)        # S * 8
    a.add(2, 2, 3)            # o_fail
    a.str_x_sp(2, S_O_FAIL)
    a.add(2, 2, 3)            # o_sf
    a.str_x_sp(2, S_O_SF)
    a.add(2, 2, 3)            # o_fshare
    a.str_x_sp(2, S_O_FSHARE)

    # =========================================================================
    # START KERNEL TIMER (ISB + MRS CNTVCT_EL0 + ISB)
    # =========================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.isb()
    a.str_x_sp(0, S_T0)

    # =========================================================================
    # MODE 1: Vectorized NEON .2d Exact BCBS LCR30 Waterfall & NSF30 Engine
    # =========================================================================
    # Register usage in Mode 1:
    #   x19 = const_tbl, x14 = in_m1_base, x15 = out_m1_base, x10 = stride_m (M*8)
    #   x25 = M, x20 = byte offset i*8 (loop counter, steps by 16 for NEON, 8 for tail)
    #   NEON constants:
    #     v0 = 0.0, v1 = 0.85 (L2A_KEEP), v2 = 15/85, v3 = 0.25 (15/60),
    #     v4 = 40/60, v5 = 0.75 (INFLOW_CAP), v6 = 0.95 (ASF95),
    #     v7 = 0.90 (ASF90), v8 = 0.50 (ASF50/RSF50), v9 = 0.65 (RSF65),
    #     v10 = 0.85 (RSF85)
    a.add_imm(15, 29, 64)  # out_m1_base

    a.movi_2d_zero(0)
    for vreg, coff in [
        (1, C_L2A_KEEP),
        (2, C_CAP_15_85),
        (3, C_CAP_15_60),
        (4, C_CAP_40_60),
        (5, C_INFLOW_CAP),
        (6, C_ASF_95),
        (7, C_ASF_90),
        (8, C_ASF_50),
        (9, C_RSF_65),
        (10, C_RSF_85),
    ]:
        a.ldr_d(vreg, 19, coff)
        a.dup_2d_d0(vreg, vreg)

    a.movz(20, 0)  # byte_off = 0
    a.mov(21, 25)  # rem = M

    a.label("m1_vec_loop")
    a.cmp_imm(21, 2)
    a.b_cond(COND_LT, "m1_tail_check")

    # Helper to compute address of input/output column col_idx + byte_off (x20)
    def m1_in_load_q(qt: int, col: int) -> None:
        a.movz(0, col)
        a.madd(1, 10, 0, 14)  # in_base + col * stride_m
        a.ldr_q_reg(qt, 1, 20)

    def m1_out_store_q(qt: int, col: int) -> None:
        a.movz(0, col)
        a.madd(1, 10, 0, 15)  # out_base + col * stride_m
        a.str_q_reg(qt, 1, 20)

    # LCR30 Waterfall
    m1_in_load_q(16, 0)   # v16 = l1_unw
    m1_in_load_q(17, 1)   # v17 = l2a_unw
    a.fmul_2d(17, 1, 17)  # v17 = l2a_post = 0.85 * l2a_unw
    m1_out_store_q(17, 0)

    m1_in_load_q(18, 2)   # v18 = l2b_unw
    m1_in_load_q(19, 3)   # v19 = l2b_keep
    a.fmul_2d(18, 19, 18) # v18 = l2b_post = l2b_keep * l2b_unw
    m1_out_store_q(18, 1)

    # lim15_a = (15/85) * (l1 + l2a_post), lim15_b = (15/60) * l1
    a.fadd_2d(20, 16, 17)
    a.fmul_2d(20, 2, 20)  # lim15_a
    a.fmul_2d(21, 3, 16)  # lim15_b
    a.fsub_2d(20, 18, 20) # l2b - lim15_a
    a.fsub_2d(21, 18, 21) # l2b - lim15_b
    a.fmax_2d(20, 20, 21)
    a.fmax_2d(20, 0, 20)  # v20 = adj_15
    m1_out_store_q(20, 2)

    # adj_40 = max(0, (l2a + l2b - adj_15) - (40/60)*l1)
    a.fadd_2d(21, 17, 18)
    a.fsub_2d(21, 21, 20) # l2_after_15
    a.fmul_2d(22, 4, 16)  # (40/60)*l1
    a.fsub_2d(21, 21, 22)
    a.fmax_2d(21, 0, 21)  # v21 = adj_40
    m1_out_store_q(21, 3)

    # hqla_final = ((l1 + l2a) + l2b) - adj_15 - adj_40
    a.fadd_2d(22, 16, 17)
    a.fadd_2d(22, 22, 18)
    a.fsub_2d(22, 22, 20)
    a.fsub_2d(22, 22, 21) # v22 = hqla_final
    m1_out_store_q(22, 4)

    # inflows_capped = min(inflows_w, 0.75 * outflows_w); nco = (outflows_w - inflows_capped) + maturity_addon
    m1_in_load_q(23, 4)   # v23 = outflows_w
    m1_in_load_q(24, 5)   # v24 = inflows_w
    a.fmul_2d(25, 5, 23)  # 0.75 * outflows_w
    a.fmin_2d(24, 24, 25) # v24 = inflows_capped
    m1_out_store_q(24, 5)

    m1_in_load_q(25, 6)   # v25 = maturity_addon
    a.fsub_2d(26, 23, 24)
    a.fadd_2d(26, 26, 25) # v26 = nco
    # Zero-outflow guard: both lanes must be > 0.0
    a.fcmgt_2d_zero(27, 26)
    a.umov_x_d(2, 27, 0)
    a.cbz(2, "err_zero_denom")
    a.umov_x_d(2, 27, 1)
    a.cbz(2, "err_zero_denom")
    m1_out_store_q(26, 6)

    a.fdiv_2d(27, 22, 26) # v27 = lcr
    m1_out_store_q(27, 7)

    # NSF30 ASF = asf_100 + 0.95*asf_95 + 0.90*asf_90 + 0.50*asf_50 + asf_other_w - asf_sub_excl
    m1_in_load_q(16, 7)   # asf_100
    m1_in_load_q(17, 8)   # asf_95
    a.fmul_2d(17, 6, 17)
    a.fadd_2d(16, 16, 17)
    m1_in_load_q(17, 9)   # asf_90
    a.fmul_2d(17, 7, 17)
    a.fadd_2d(16, 16, 17)
    m1_in_load_q(17, 10)  # asf_50
    a.fmul_2d(17, 8, 17)
    a.fadd_2d(16, 16, 17)
    m1_in_load_q(17, 11)  # asf_other_w
    a.fadd_2d(16, 16, 17)
    m1_in_load_q(17, 12)  # asf_sub_excl
    a.fsub_2d(16, 16, 17) # v16 = asf
    m1_out_store_q(16, 8)

    # NSF30 RSF = rsf_hqla_w + 0.50*rsf_50 + 0.65*rsf_65 + 0.85*rsf_85 + rsf_100_other_w
    m1_in_load_q(18, 13)  # rsf_hqla_w
    m1_in_load_q(19, 14)  # rsf_50
    a.fmul_2d(19, 8, 19)
    a.fadd_2d(18, 18, 19)
    m1_in_load_q(19, 15)  # rsf_65
    a.fmul_2d(19, 9, 19)
    a.fadd_2d(18, 18, 19)
    m1_in_load_q(19, 16)  # rsf_85
    a.fmul_2d(19, 10, 19)
    a.fadd_2d(18, 18, 19)
    m1_in_load_q(19, 17)  # rsf_100_other_w
    a.fadd_2d(18, 18, 19) # v18 = rsf
    # Zero-RSF guard
    a.fcmgt_2d_zero(27, 18)
    a.umov_x_d(2, 27, 0)
    a.cbz(2, "err_zero_denom")
    a.umov_x_d(2, 27, 1)
    a.cbz(2, "err_zero_denom")
    m1_out_store_q(18, 9)

    a.fdiv_2d(19, 16, 18) # v19 = nsfr
    m1_out_store_q(19, 10)

    a.add_imm(20, 20, 16)
    a.sub_imm(21, 21, 2)
    a.b("m1_vec_loop")

    # Mode 1 scalar tail (for odd M)
    a.label("m1_tail_check")
    a.cbz(21, "m1_done")

    def m1_in_load_d(dt: int, col: int) -> None:
        a.movz(0, col)
        a.madd(1, 10, 0, 14)
        a.ldr_d_reg(dt, 1, 20)

    def m1_out_store_d(dt: int, col: int) -> None:
        a.movz(0, col)
        a.madd(1, 10, 0, 15)
        a.str_d_reg(dt, 1, 20)

    m1_in_load_d(16, 0)
    m1_in_load_d(17, 1)
    a.fmul_d(17, 1, 17)
    m1_out_store_d(17, 0)
    m1_in_load_d(18, 2)
    m1_in_load_d(19, 3)
    a.fmul_d(18, 19, 18)
    m1_out_store_d(18, 1)

    a.fadd_d(20, 16, 17)
    a.fmul_d(20, 2, 20)
    a.fmul_d(21, 3, 16)
    a.fsub_d(20, 18, 20)
    a.fsub_d(21, 18, 21)
    a.fmax_d(20, 20, 21)
    a.fmax_d(20, 0, 20)
    m1_out_store_d(20, 2)

    a.fadd_d(21, 17, 18)
    a.fsub_d(21, 21, 20)
    a.fmul_d(22, 4, 16)
    a.fsub_d(21, 21, 22)
    a.fmax_d(21, 0, 21)
    m1_out_store_d(21, 3)

    a.fadd_d(22, 16, 17)
    a.fadd_d(22, 22, 18)
    a.fsub_d(22, 22, 20)
    a.fsub_d(22, 22, 21)
    m1_out_store_d(22, 4)

    m1_in_load_d(23, 4)
    m1_in_load_d(24, 5)
    a.fmul_d(25, 5, 23)
    a.fmin_d(24, 24, 25)
    m1_out_store_d(24, 5)
    m1_in_load_d(25, 6)
    a.fsub_d(26, 23, 24)
    a.fadd_d(26, 26, 25)
    a.fcmp_d_zero(26)
    a.b_cond(COND_LE, "err_zero_denom")
    m1_out_store_d(26, 6)
    a.fdiv_d(27, 22, 26)
    m1_out_store_d(27, 7)

    m1_in_load_d(16, 7)
    m1_in_load_d(17, 8)
    a.fmul_d(17, 6, 17)
    a.fadd_d(16, 16, 17)
    m1_in_load_d(17, 9)
    a.fmul_d(17, 7, 17)
    a.fadd_d(16, 16, 17)
    m1_in_load_d(17, 10)
    a.fmul_d(17, 8, 17)
    a.fadd_d(16, 16, 17)
    m1_in_load_d(17, 11)
    a.fadd_d(16, 16, 17)
    m1_in_load_d(17, 12)
    a.fsub_d(16, 16, 17)
    m1_out_store_d(16, 8)

    m1_in_load_d(18, 13)
    m1_in_load_d(19, 14)
    a.fmul_d(19, 8, 19)
    a.fadd_d(18, 18, 19)
    m1_in_load_d(19, 15)
    a.fmul_d(19, 9, 19)
    a.fadd_d(18, 18, 19)
    m1_in_load_d(19, 16)
    a.fmul_d(19, 10, 19)
    a.fadd_d(18, 18, 19)
    m1_in_load_d(19, 17)
    a.fadd_d(18, 18, 19)
    a.fcmp_d_zero(18)
    a.b_cond(COND_LE, "err_zero_denom")
    m1_out_store_d(18, 9)
    a.fdiv_d(19, 16, 18)
    m1_out_store_d(19, 10)

    a.label("m1_done")

    # =========================================================================
    # MODE 2 TIMER MARK
    # =========================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.isb()
    a.str_x_sp(0, S_TM2)

    # =========================================================================
    # MODE 2 PART A: Per-Bank r_star, lacr & Total Assets Sum (NEON .2d + tail)
    # =========================================================================
    a.ldr_x_sp(10, S_P_ASSET)
    a.ldr_x_sp(11, S_P_CASH)
    a.ldr_x_sp(12, S_P_SECMV)
    a.ldr_x_sp(13, S_P_UNINS)
    a.ldr_x_sp(14, S_O_RSTAR)
    a.ldr_x_sp(15, S_O_LACR)
    a.ldr_x_sp(26, S_N)

    a.movi_2d_zero(0)          # v0 = 0.0
    a.ldr_d(1, 19, C_ONE)
    a.dup_2d_d0(1, 1)          # v1 = 1.0
    a.ldr_d(2, 19, C_LACR_CAP)
    a.dup_2d_d0(2, 2)          # v2 = 100.0
    a.movi_2d_zero(3)          # v3 = v_tot_assets

    a.movz(20, 0)              # byte_off = 0
    a.mov(21, 26)              # rem = N

    a.label("m2a_vec_loop")
    a.cmp_imm(21, 2)
    a.b_cond(COND_LT, "m2a_tail")

    a.ldr_q_reg(16, 10, 20)    # va
    a.ldr_q_reg(17, 11, 20)    # vc
    a.ldr_q_reg(18, 12, 20)    # vs
    a.ldr_q_reg(19, 13, 20)    # vu
    a.fadd_2d(3, 3, 16)        # v_tot_assets += va

    a.fcmgt_2d_zero(20, 19)    # pos_u = (vu > 0.0)
    a.mov_16b(21, 20)
    a.bsl_16b(21, 19, 1)       # safe_u = pos_u ? vu : 1.0
    a.fadd_2d(22, 17, 18)      # buf0 = vc + vs
    a.fdiv_2d(22, 22, 21)      # cov = buf0 / safe_u

    a.fmin_2d(23, 1, 22)       # min(1.0, cov)
    a.mov_16b(24, 20)
    a.bsl_16b(24, 23, 1)       # r_star = pos_u ? min(1, cov) : 1.0
    a.str_q_reg(24, 14, 20)

    a.fmin_2d(23, 2, 22)       # min(100.0, cov)
    a.mov_16b(24, 20)
    a.bsl_16b(24, 23, 2)       # lacr = pos_u ? min(100, cov) : 100.0
    a.str_q_reg(24, 15, 20)

    a.add_imm(20, 20, 16)
    a.sub_imm(21, 21, 2)
    a.b("m2a_vec_loop")

    a.label("m2a_tail")
    a.faddp_d_2d(3, 3)         # d3 = total_assets (from vector lanes)
    a.cbz(21, "m2a_done")

    a.ldr_d_reg(16, 10, 20)
    a.fadd_d(3, 3, 16)
    a.ldr_d_reg(17, 11, 20)
    a.ldr_d_reg(18, 12, 20)
    a.ldr_d_reg(19, 13, 20)
    a.fcmp_d_zero(19)
    a.b_cond(COND_LE, "m2a_tail_zero_u")
    a.fadd_d(22, 17, 18)
    a.fdiv_d(22, 22, 19)
    a.fmin_d(23, 1, 22)
    a.fmin_d(24, 2, 22)
    a.str_d_reg(23, 14, 20)
    a.str_d_reg(24, 15, 20)
    a.b("m2a_done")

    a.label("m2a_tail_zero_u")
    a.str_d_reg(1, 14, 20)
    a.str_d_reg(2, 15, 20)

    a.label("m2a_done")
    # Guard total_assets > 0.0 and save inv_total_assets = 1.0 / total_assets
    a.fcmp_d_zero(3)
    a.b_cond(COND_LE, "err_zero_denom")
    a.fdiv_d(4, 1, 3)          # d4 = 1.0 / total_assets
    a.str_d_sp(4, S_INV_TOT_A)

    # =========================================================================
    # MODE 2 PART B: 4-Runoff Register-Tiled NEON .2d 2D Reverse Stress Sweep
    # =========================================================================
    # Outer loop: iq = 0 .. Q-1 (x22)
    #   Middle loop 1: ip = 0, 4, 8, ... while ip + 4 <= P (x23)
    #     Inner loop: j_off = 0, 16, 32, ... while j + 2 <= N (x20, rem x21)
    #       Zero spills! Registers used:
    #         v0  = 0.0
    #         v1  = omh = 1.0 - haircut[iq]
    #         v2..v5  = r0, r1, r2, r3
    #         v6..v9  = sf0..sf3 (shortfall .2d)
    #         v10..v13 = fa0..fa3 (failing assets .2d)
    #         v14..v17 = fc0..fc3 (failing count .2d uint64)
    #         v18..v21 = vu, vc, vs, va
    #         v22 = vb = vc + omh * vs
    #         v23 = d_k, v24 = m_k, v25 = scratch
    #     Scalar tail if N is odd (x21 == 1)
    #   Middle loop 2: remaining ip < P (1 runoff at a time)
    #
    # Integer regs held hot across loops:
    #   x10 = bank_asset, x11 = bank_cash, x12 = bank_sec_mv, x13 = bank_unins
    #   x14 = runoff_grid, x15 = haircut_grid
    #   x19 = const_tbl, x26 = N, x27 = P, x28 = Q
    #   x22 = iq, x23 = ip
    a.ldr_x_sp(14, S_P_RUNOFF)
    a.ldr_x_sp(15, S_P_HAIRCUT)
    a.ldr_x_sp(27, S_P)
    a.ldr_x_sp(28, S_Q)
    a.movi_2d_zero(0)

    a.movz(22, 0)  # iq = 0

    a.label("iq_loop")
    a.cmp_reg(22, 28)
    a.b_cond(COND_GE, "m2b_done")

    # Load omh = 1.0 - haircut_grid[iq] into v1.2d
    a.lsl_imm(0, 22, 3)
    a.ldr_d_reg(1, 15, 0)       # d1 = haircut[iq]
    a.ldr_d(25, 19, C_ONE)      # d25 = 1.0
    a.fsub_d(1, 25, 1)          # d1 = 1.0 - haircut[iq]
    a.dup_2d_d0(1, 1)           # v1 = omh (.2d)

    a.movz(23, 0)  # ip = 0

    # --- 4-runoff tiled loop ---
    a.label("ip4_loop")
    a.add_imm(0, 23, 4)
    a.cmp_reg(0, 27)
    a.b_cond(COND_GT, "ip1_loop")

    # Load r0..r3 into v2..v5 (.2d)
    a.lsl_imm(0, 23, 3)
    a.add(1, 14, 0)
    for k in range(4):
        a.ldr_d(2 + k, 1, k * 8)
        a.dup_2d_d0(2 + k, 2 + k)

    # Zero accumulators v6..v17
    for vr in range(6, 18):
        a.movi_2d_zero(vr)

    a.movz(20, 0)   # byte_off = 0
    a.mov(21, 26)   # rem = N

    a.label("j4_vec_loop")
    a.cmp_imm(21, 2)
    a.b_cond(COND_LT, "j4_reduce")

    a.ldr_q_reg(18, 13, 20)     # vu = bank_unins
    a.ldr_q_reg(19, 11, 20)     # vc = bank_cash
    a.ldr_q_reg(20, 12, 20)     # vs = bank_sec_mv
    a.ldr_q_reg(21, 10, 20)     # va = bank_asset
    a.fmul_2d(22, 1, 20)        # omh * vs
    a.fadd_2d(22, 19, 22)       # vb = vc + omh * vs

    # ILP-interleaved across 4 runoffs (separate scratch regs v23..v31, zero false WAW hazards)
    for k in range(4):
        a.fmul_2d(23 + k, 2 + k, 18)       # need_k = r_k * vu
    for k in range(4):
        a.fsub_2d(23 + k, 23 + k, 22)      # d_k = need_k - vb
    for k in range(4):
        a.fcmgt_2d_zero(27 + k, 23 + k)    # m_k = (d_k > 0.0) ? ~0 : 0
    for k in range(4):
        a.fmax_2d(23 + k, 23 + k, 0)       # sf_lane_k = max(d_k, 0.0)
    for k in range(4):
        a.fadd_2d(6 + k, 6 + k, 23 + k)    # sf_k += sf_lane_k
    for k in range(4):
        a.sub_2d(14 + k, 14 + k, 27 + k)   # fc_k -= mask_k  (+1 per failing lane)
    for k in range(4):
        a.and_16b(23 + k, 21, 27 + k)      # fa_lane_k = va & m_k
    for k in range(4):
        a.fadd_2d(10 + k, 10 + k, 23 + k)  # fa_k += fa_lane_k

    a.add_imm(20, 20, 16)
    a.sub_imm(21, 21, 2)
    a.b("j4_vec_loop")

    # Pairwise horizontal reduction of v6..v17 into scalar d6..d17 (and scalar tail if N odd)
    a.label("j4_reduce")
    for k in range(4):
        a.faddp_d_2d(6 + k, 6 + k)    # d(6+k) = sf_k
        a.faddp_d_2d(10 + k, 10 + k)  # d(10+k) = fa_k
        a.addp_d_2d(14 + k, 14 + k)   # d(14+k) = uint64 fc_k

    # Scalar tail if N is odd (x21 == 1)
    a.cbz(21, "j4_store")
    a.ldr_d_reg(18, 13, 20)     # u
    a.ldr_d_reg(19, 11, 20)     # c
    a.ldr_d_reg(20, 12, 20)     # s
    a.ldr_d_reg(21, 10, 20)     # a
    a.fmul_d(22, 1, 20)
    a.fadd_d(22, 19, 22)        # buf
    for k in range(4):
        skip_lbl = f"j4_tail_skip_{k}"
        a.fmul_d(23, 2 + k, 18)
        a.fsub_d(23, 23, 22)
        a.fcmp_d_zero(23)
        a.b_cond(COND_LE, skip_lbl)
        a.fadd_d(6 + k, 6 + k, 23)
        a.fadd_d(10 + k, 10 + k, 21)
        a.fmov_x_d(0, 14 + k)
        a.add_imm(0, 0, 1)
        a.fmov_d_x(14 + k, 0)
        a.label(skip_lbl)

    # Store 4 scenario results: idx = (ip + k) * Q + iq
    a.label("j4_store")
    a.ldr_d(26, 19, C_MILLI)        # d26 = 0.001
    a.ldr_d_sp(27, S_INV_TOT_A)     # d27 = 1.0 / total_assets
    a.ldr_x_sp(2, S_O_SURV)
    a.ldr_x_sp(3, S_O_FAIL)
    a.ldr_x_sp(4, S_O_SF)
    a.ldr_x_sp(5, S_O_FSHARE)

    for k in range(4):
        if k == 0:
            a.madd(0, 23, 28, 22)   # idx = ip * Q + iq
        else:
            a.add(0, 0, 28)         # idx += Q
        a.lsl_imm(1, 0, 3)          # byte_off = idx * 8

        a.fmov_x_d(6, 14 + k)       # x6 = fail_cnt
        a.sub(7, 26, 6)             # x7 = N - fail_cnt
        a.ucvtf_d_x(28, 7)          # d28 = surviving_count
        a.ucvtf_d_x(29, 6)          # d29 = failing_count
        a.fmul_d(30, 6 + k, 26)     # d30 = sf * 0.001
        a.fmul_d(31, 10 + k, 27)    # d31 = fa * inv_total_assets

        a.str_d_reg(28, 2, 1)
        a.str_d_reg(29, 3, 1)
        a.str_d_reg(30, 4, 1)
        a.str_d_reg(31, 5, 1)

    a.add_imm(23, 23, 4)
    a.b("ip4_loop")

    # --- 1-runoff tail loop (when P % 4 != 0) ---
    a.label("ip1_loop")
    a.cmp_reg(23, 27)
    a.b_cond(COND_GE, "iq_next")

    a.lsl_imm(0, 23, 3)
    a.ldr_d_reg(2, 14, 0)
    a.dup_2d_d0(2, 2)           # v2 = r_ip

    a.movi_2d_zero(6)           # sf
    a.movi_2d_zero(10)          # fa
    a.movi_2d_zero(14)          # fc

    a.movz(20, 0)
    a.mov(21, 26)

    a.label("j1_vec_loop")
    a.cmp_imm(21, 2)
    a.b_cond(COND_LT, "j1_reduce")

    a.ldr_q_reg(18, 13, 20)
    a.ldr_q_reg(19, 11, 20)
    a.ldr_q_reg(20, 12, 20)
    a.ldr_q_reg(21, 10, 20)
    a.fmul_2d(22, 1, 20)
    a.fadd_2d(22, 19, 22)

    a.fmul_2d(23, 2, 18)
    a.fsub_2d(23, 23, 22)
    a.fcmgt_2d_zero(24, 23)
    a.fmax_2d(25, 23, 0)
    a.fadd_2d(6, 6, 25)
    a.sub_2d(14, 14, 24)
    a.and_16b(25, 21, 24)
    a.fadd_2d(10, 10, 25)

    a.add_imm(20, 20, 16)
    a.sub_imm(21, 21, 2)
    a.b("j1_vec_loop")

    a.label("j1_reduce")
    a.faddp_d_2d(6, 6)
    a.faddp_d_2d(10, 10)
    a.addp_d_2d(14, 14)

    a.cbz(21, "j1_store")
    a.ldr_d_reg(18, 13, 20)
    a.ldr_d_reg(19, 11, 20)
    a.ldr_d_reg(20, 12, 20)
    a.ldr_d_reg(21, 10, 20)
    a.fmul_d(22, 1, 20)
    a.fadd_d(22, 19, 22)
    a.fmul_d(23, 2, 18)
    a.fsub_d(23, 23, 22)
    a.fcmp_d_zero(23)
    a.b_cond(COND_LE, "j1_store")
    a.fadd_d(6, 6, 23)
    a.fadd_d(10, 10, 21)
    a.fmov_x_d(0, 14)
    a.add_imm(0, 0, 1)
    a.fmov_d_x(14, 0)

    a.label("j1_store")
    a.ldr_d(26, 19, C_MILLI)
    a.ldr_d_sp(27, S_INV_TOT_A)
    a.ldr_x_sp(2, S_O_SURV)
    a.ldr_x_sp(3, S_O_FAIL)
    a.ldr_x_sp(4, S_O_SF)
    a.ldr_x_sp(5, S_O_FSHARE)

    a.madd(0, 23, 28, 22)
    a.lsl_imm(1, 0, 3)
    a.fmov_x_d(6, 14)
    a.sub(7, 26, 6)
    a.ucvtf_d_x(28, 7)
    a.ucvtf_d_x(29, 6)
    a.fmul_d(30, 6, 26)
    a.fmul_d(31, 10, 27)
    a.str_d_reg(28, 2, 1)
    a.str_d_reg(29, 3, 1)
    a.str_d_reg(30, 4, 1)
    a.str_d_reg(31, 5, 1)

    a.add_imm(23, 23, 1)
    a.b("ip1_loop")

    a.label("iq_next")
    a.add_imm(22, 22, 1)
    a.b("iq_loop")

    a.label("m2b_done")

    # =========================================================================
    # STOP TIMER, WRITE OUTPUT HEADER, WRITE FILE, CLEANUP, EXIT 0
    # =========================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.isb()
    a.mrs_cntfrq(1)

    a.ldr_x_sp(2, S_T0)
    a.ldr_x_sp(3, S_TM2)
    a.sub(4, 0, 2)  # kernel_ticks = t1 - t0
    a.sub(5, 0, 3)  # mode2_ticks  = t1 - t_m2

    a.ldr_x_sp(29, S_OUT_MAP)
    a.mov_imm64(6, OUTPUT_MAGIC)
    a.str_x(6, 29, 0)
    a.ldr_x_sp(7, S_M)
    a.str_x(7, 29, 8)
    a.ldr_x_sp(7, S_N)
    a.str_x(7, 29, 16)
    a.ldr_x_sp(7, S_P)
    a.str_x(7, 29, 24)
    a.ldr_x_sp(7, S_Q)
    a.str_x(7, 29, 32)
    a.str_x(1, 29, 40)  # cntfrq_el0
    a.str_x(4, 29, 48)  # kernel_ticks
    a.str_x(5, 29, 56)  # mode2_ticks

    # munmap(in_map, in_size)
    a.ldr_x_sp(0, S_IN_MAP)
    a.ldr_x_sp(1, S_IN_SIZE)
    a.movz(16, SYS_MUNMAP)
    a.svc(0x80)

    # open(out_path, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    a.ldr_x_sp(0, S_OUT_PATH)
    a.movz(1, O_WR_CREAT_TRUNC)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")
    a.mov(22, 0)  # fd_out

    # Loop write(fd_out, ptr, remaining) until all bytes written
    a.ldr_x_sp(23, S_OUT_MAP)
    a.ldr_x_sp(24, S_OUT_SIZE)

    a.label("write_loop")
    a.cbz(24, "write_done")
    a.mov(0, 22)
    a.mov(1, 23)
    a.mov(2, 24)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.b_cond(COND_CS, "err_io")
    a.cbz(0, "err_io")
    a.add(23, 23, 0)
    a.sub(24, 24, 0)
    a.b("write_loop")

    a.label("write_done")
    a.mov(0, 22)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)

    a.ldr_x_sp(0, S_OUT_MAP)
    a.ldr_x_sp(1, S_OUT_SIZE)
    a.movz(16, SYS_MUNMAP)
    a.svc(0x80)

    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc(0x80)

    # =========================================================================
    # Deterministic Error Exits
    # =========================================================================
    for lbl, code in [
        ("err_bad_args", EXIT_BAD_ARGS),
        ("err_io", EXIT_IO_ERROR),
        ("err_alias", EXIT_ALIAS_ERROR),
        ("err_bad_header", EXIT_BAD_HEADER),
        ("err_nonfinite", EXIT_NONFINITE),
        ("err_domain", EXIT_DOMAIN_ERROR),
        ("err_zero_denom", EXIT_ZERO_DENOM),
    ]:
        a.label(lbl)
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc(0x80)

    return a


def build_binary(out_path: Path) -> dict:
    asm = build_liquidity_asm()
    machine_bytes, code_len = asm.finalize()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="liquidity_arm64")


if __name__ == "__main__":
    info = build_binary(Path("dist/liquidity_arm64"))
    print(
        f"Emitted {info['path']}: {info['bytes']:,} B "
        f"(code={info['code_bytes']} B, const={info['const_bytes']} B, sig={info['sig_bytes']} B) "
        f"sha256={info['sha256']}"
    )
