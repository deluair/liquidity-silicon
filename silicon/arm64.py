"""Raw Apple Silicon AArch64 + NEON (.2d) instruction encoder.

Strictly enforces register hygiene:
- Prohibits Darwin platform register x18 across all integer instructions.
- Separates SP (31) from XZR (31) via dedicated SP methods vs GPR checks (0..30).
- Resolves all forward/backward PC-relative branches and ADR labels automatically.
"""

from __future__ import annotations

import struct

XZR = 31
SP = 31

COND_EQ = 0x0
COND_NE = 0x1
COND_CS = 0x2  # HS / carry set
COND_CC = 0x3  # LO / carry clear
COND_MI = 0x4
COND_PL = 0x5
COND_HI = 0x8  # unsigned >
COND_LS = 0x9  # unsigned <=
COND_GE = 0xA  # signed >= (FP >=)
COND_LT = 0xB  # signed <  (FP <)
COND_GT = 0xC  # signed >  (FP >)
COND_LE = 0xD  # signed <= (FP <=)


def _chk_gpr(r: int, *, allow_zr: bool = False) -> int:
    if r == 18:
        raise ValueError("x18 is reserved on Apple Darwin ARM64 and must never be used")
    if r == 31:
        if not allow_zr:
            raise ValueError("reg 31 (SP/XZR) not allowed here; use explicit *_sp or XZR")
        return 31
    if not (0 <= r <= 30):
        raise ValueError(f"Invalid GPR {r}")
    return r


def _chk_v(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid SIMD/FP register v{v}")
    return v


class Arm64Asm:
    """Minimal, auditable AArch64 + NEON assembler emitting little-endian 32-bit words."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.rodata = bytearray()
        self.rodata_labels: dict[str, int] = {}

    @property
    def pc(self) -> int:
        return len(self.words) * 4

    def emit(self, insn: int) -> None:
        self.words.append(insn & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc

    def add_f64_const(self, name: str, value: float) -> int:
        while len(self.rodata) % 8 != 0:
            self.rodata.append(0)
        off = len(self.rodata)
        self.rodata_labels[name] = off
        self.rodata.extend(struct.pack("<d", value))
        return off

    def add_f64_table(self, name: str, values: list[float]) -> int:
        while len(self.rodata) % 16 != 0:
            self.rodata.append(0)
        off = len(self.rodata)
        self.rodata_labels[name] = off
        for v in values:
            self.rodata.extend(struct.pack("<d", v))
        return off

    # --- System & Control ---
    def nop(self) -> None:
        self.emit(0xD503201F)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def ret(self, rn: int = 30) -> None:
        self.emit(0xD65F0000 | (_chk_gpr(rn) << 5))

    def mrs_cntfrq(self, rt: int) -> None:
        self.emit(0xD53BE000 | _chk_gpr(rt))

    def mrs_cntvct(self, rt: int) -> None:
        self.emit(0xD53BE040 | _chk_gpr(rt))

    # --- Branches & PC-relative ---
    def b(self, target: str) -> None:
        self.fixups.append((len(self.words), "b26", target))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.words), "bl26", target))
        self.emit(0x94000000)

    def b_cond(self, cond: int, target: str) -> None:
        self.fixups.append((len(self.words), f"bcond:{cond}", target))
        self.emit(0x54000000 | (cond & 0xF))

    def cbz(self, rt: int, target: str) -> None:
        self.fixups.append((len(self.words), f"cbz:{_chk_gpr(rt)}", target))
        self.emit(0xB4000000 | _chk_gpr(rt))

    def cbnz(self, rt: int, target: str) -> None:
        self.fixups.append((len(self.words), f"cbnz:{_chk_gpr(rt)}", target))
        self.emit(0xB5000000 | _chk_gpr(rt))

    def adr(self, rd: int, target: str) -> None:
        self.fixups.append((len(self.words), f"adr:{_chk_gpr(rd)}", target))
        self.emit(0x10000000 | _chk_gpr(rd))

    # --- Immediate & Move ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _chk_gpr(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        chunks = [(val >> (16 * k)) & 0xFFFF for k in range(4)]
        first = True
        for k, ch in enumerate(chunks):
            if ch != 0 or (first and k == 3):
                if first:
                    self.movz(rd, ch, 16 * k)
                    first = False
                else:
                    self.movk(rd, ch, 16 * k)

    def mov(self, rd: int, rm: int) -> None:
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (_chk_gpr(rm, allow_zr=True) << 16) | _chk_gpr(rd))

    def mov_from_sp(self, rd: int) -> None:
        # ADD Xd, SP, #0
        self.emit(0x91000000 | (SP << 5) | _chk_gpr(rd))

    # --- Integer Arithmetic & Logic (64-bit) ---
    def add_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0x91000000 | (imm12 << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xD1000000 | (imm12 << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def add_sp_imm(self, rd: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        rd_c = SP if rd == SP else _chk_gpr(rd)
        self.emit(0x91000000 | (imm12 << 10) | (SP << 5) | rd_c)

    def sub_sp_imm(self, rd: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        rd_c = SP if rd == SP else _chk_gpr(rd)
        self.emit(0xD1000000 | (imm12 << 10) | (SP << 5) | rd_c)

    def add(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | (_chk_gpr(rm) << 16) | (lsl << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def sub(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | (_chk_gpr(rm) << 16) | (lsl << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(
            0x9B000000
            | (_chk_gpr(rm) << 16)
            | (_chk_gpr(ra, allow_zr=True) << 10)
            | (_chk_gpr(rn) << 5)
            | _chk_gpr(rd)
        )

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_chk_gpr(rn) << 5) | _chk_gpr(rd))

    def cmp_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5))

    def cmp_wreg(self, rn: int, rm: int) -> None:
        self.emit(0x6B00001F | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF100001F | (imm12 << 10) | (_chk_gpr(rn) << 5))

    # --- Loads & Stores (GPR) ---
    def ldr_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def str_x(self, rt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_gpr(rt, allow_zr=True))

    def ldr_x_post(self, rt: int, rn: int, simm9: int = 8) -> None:
        assert -256 <= simm9 <= 255
        self.emit(0xF8400400 | ((simm9 & 0x1FF) << 12) | (_chk_gpr(rn) << 5) | _chk_gpr(rt))

    def ldr_x_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (SP << 5) | _chk_gpr(rt))

    def str_x_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (SP << 5) | _chk_gpr(rt, allow_zr=True))

    def ldr_w_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) < 4096
        self.emit(0xB9400000 | ((byte_off // 4) << 10) | (SP << 5) | _chk_gpr(rt))

    # --- Scalar FP (64-bit double) ---
    def ldr_d(self, dt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_v(dt))

    def str_d(self, dt: int, rn: int, byte_off: int = 0) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (_chk_gpr(rn) << 5) | _chk_v(dt))

    def ldr_d_sp(self, dt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (SP << 5) | _chk_v(dt))

    def str_d_sp(self, dt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) < 4096
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (SP << 5) | _chk_v(dt))

    def ldr_d_reg(self, dt: int, rn: int, rm: int) -> None:
        # LDR Dt, [Xn, Xm] (unscaled byte offset in Xm)
        self.emit(0xFC606800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(dt))

    def str_d_reg(self, dt: int, rn: int, rm: int) -> None:
        # STR Dt, [Xn, Xm]
        self.emit(0xFC206800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(dt))

    def fmov_d_x(self, dd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(dd))

    def fmov_x_d(self, rd: int, dn: int) -> None:
        self.emit(0x9E660000 | (_chk_v(dn) << 5) | _chk_gpr(rd))

    def ucvtf_d_x(self, dd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn, allow_zr=True) << 5) | _chk_v(dd))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fmax_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E604800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fmin_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E605800 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5) | _chk_v(dd))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | (_chk_v(dn) << 5))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | (_chk_v(dm) << 16) | (_chk_v(dn) << 5))

    def fcsel_d(self, dd: int, dn: int, dm: int, cond: int) -> None:
        self.emit(0x1E600C00 | (_chk_v(dm) << 16) | ((cond & 0xF) << 12) | (_chk_v(dn) << 5) | _chk_v(dd))

    # --- NEON 128-bit Vector (.2d / .16b) ---
    def ldr_q_reg(self, qt: int, rn: int, rm: int) -> None:
        # LDR Qt, [Xn, Xm] (unscaled byte offset in Xm)
        self.emit(0x3CE06800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(qt))

    def str_q_reg(self, qt: int, rn: int, rm: int) -> None:
        # STR Qt, [Xn, Xm]
        self.emit(0x3CA06800 | (_chk_gpr(rm) << 16) | (_chk_gpr(rn) << 5) | _chk_v(qt))

    def movi_2d_zero(self, vd: int) -> None:
        self.emit(0x6F00E400 | _chk_v(vd))

    def dup_2d_d0(self, vd: int, vn: int) -> None:
        # DUP Vd.2D, Vn.D[0]
        self.emit(0x4E080400 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmgt_2d_zero(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0C800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        # Vd = (Vd & Vn) | (~Vd & Vm)
        self.emit(0x6E601C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        # ORR Vd.16B, Vn.16B, Vn.16B
        self.emit(0x4EA01C00 | (_chk_v(vn) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def faddp_d_2d(self, dd: int, vn: int) -> None:
        # FADDP Dd, Vn.2D (scalar pairwise sum of 2 float64 lanes)
        self.emit(0x7E70D800 | (_chk_v(vn) << 5) | _chk_v(dd))

    def addp_d_2d(self, dd: int, vn: int) -> None:
        # ADDP Dd, Vn.2D (scalar pairwise sum of 2 uint64 lanes)
        self.emit(0x5EF1B800 | (_chk_v(vn) << 5) | _chk_v(dd))

    def umov_x_d(self, rd: int, vn: int, lane: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E003C00 | (imm5 << 16) | (_chk_v(vn) << 5) | _chk_gpr(rd))

    # --- Link & Finalize ---
    def finalize(self) -> tuple[bytes, int]:
        """Resolve all branch & ADR fixups and return (code + aligned rodata, code_len)."""
        # Pad code to 16-byte alignment before rodata
        while (len(self.words) * 4) % 16 != 0:
            self.nop()
        code_len = len(self.words) * 4

        all_labels = dict(self.labels)
        for name, ro_off in self.rodata_labels.items():
            if name in all_labels:
                raise ValueError(f"Label collision between code and rodata: {name}")
            all_labels[name] = code_len + ro_off

        for widx, kind, target in self.fixups:
            if target not in all_labels:
                raise ValueError(f"Undefined label: {target}")
            pc = widx * 4
            delta = all_labels[target] - pc

            if kind in ("b26", "bl26"):
                assert delta % 4 == 0
                imm26 = delta // 4
                if not (-(1 << 25) <= imm26 < (1 << 25)):
                    raise ValueError(f"Branch out of range for {target}: {delta}")
                base = 0x14000000 if kind == "b26" else 0x94000000
                self.words[widx] = base | (imm26 & 0x03FFFFFF)
            elif kind.startswith("bcond:"):
                cond = int(kind.split(":")[1])
                assert delta % 4 == 0
                imm19 = delta // 4
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"Cond branch out of range for {target}: {delta}")
                self.words[widx] = 0x54000000 | ((imm19 & 0x7FFFF) << 5) | cond
            elif kind.startswith(("cbz:", "cbnz:")):
                op, r_s = kind.split(":")
                rt = int(r_s)
                assert delta % 4 == 0
                imm19 = delta // 4
                if not (-(1 << 18) <= imm19 < (1 << 18)):
                    raise ValueError(f"CBZ/CBNZ out of range for {target}: {delta}")
                base = 0xB4000000 if op == "cbz" else 0xB5000000
                self.words[widx] = base | ((imm19 & 0x7FFFF) << 5) | rt
            elif kind.startswith("adr:"):
                rd = int(kind.split(":")[1])
                if not (-(1 << 20) <= delta < (1 << 20)):
                    raise ValueError(f"ADR out of range for {target}: {delta}")
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                self.words[widx] = 0x10000000 | (immlo << 29) | (immhi << 5) | rd
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        code_bytes = struct.pack(f"<{len(self.words)}I", *self.words)
        return code_bytes + bytes(self.rodata), code_len
