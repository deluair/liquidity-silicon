"""Comprehensive verification suite for liquidity-silicon.

Tests:
  1. Class A (< 1e-12) parity across ARM64+NEON, NEON-C, Scalar-C vs NumPy oracle
  2. Primary-source Pillar 3 LIQ1/LIQ2 reconciliation (Goldman Sachs 2026 & Citigroup Europe plc 2025)
  3. Exact BCBS LCR30 40%/15% HQLA caps & 75% inflow cap algebraic invariants
  4. Odd-dimension and tail-path parity (odd M, odd N, P % 4 != 0, zero uninsured deposits)
  5. Exact deterministic exit codes (10..16) across all three binaries (NEVER generic != 0)
  6. Input==Output aliasing guard via (st_dev, st_ino) preserving input file bytes intact
  7. Strict finiteness rejection for qNaN, sNaN, +Inf, -Inf (0x7FF mask)
  8. Mach-O hardening: <= 65,536 B, nm -u empty, codesign -vvv, otool -tvj disassembly audit
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts import fetch_data
from silicon.oracle import (
    INPUT_MAGIC,
    compare_outputs,
    read_input_binary,
    read_output_binary,
    reconcile_pillar3,
    run_oracle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_BIN = REPO_ROOT / "data/processed/liquidity_input.bin"
PILLAR3_JSON = REPO_ROOT / "data/processed/pillar3_cases.json"

BIN_ARM64 = REPO_ROOT / "dist/liquidity_arm64"
BIN_NEON_C = REPO_ROOT / "build/liquidity_c_simd"
BIN_SCALAR_C = REPO_ROOT / "build/liquidity_c"

ALL_BINARIES = [
    pytest.param(BIN_ARM64, id="arm64_neon"),
    pytest.param(BIN_NEON_C, id="neon_c"),
    pytest.param(BIN_SCALAR_C, id="scalar_c"),
]


def _pack_custom_input(
    m: int,
    n: int,
    p: int,
    q: int,
    *,
    reg_cols: list[np.ndarray] | None = None,
    runoff: np.ndarray | None = None,
    haircut: np.ndarray | None = None,
    bank_cols: list[np.ndarray] | None = None,
) -> bytes:
    if reg_cols is None:
        reg_cols = [
            np.full(m, 600.0, dtype="<f8"),   # l1_unw
            np.full(m, 300.0, dtype="<f8"),   # l2a_unw
            np.full(m, 200.0, dtype="<f8"),   # l2b_unw
            np.full(m, 0.50, dtype="<f8"),    # l2b_keep
            np.full(m, 1000.0, dtype="<f8"),  # outflows_w
            np.full(m, 250.0, dtype="<f8"),   # inflows_w
            np.full(m, 10.0, dtype="<f8"),    # maturity_addon
            np.full(m, 500.0, dtype="<f8"),   # asf_100
            np.full(m, 200.0, dtype="<f8"),   # asf_95
            np.full(m, 150.0, dtype="<f8"),   # asf_90
            np.full(m, 100.0, dtype="<f8"),   # asf_50
            np.full(m, 50.0, dtype="<f8"),    # asf_other_w
            np.full(m, 10.0, dtype="<f8"),    # asf_sub_excl
            np.full(m, 80.0, dtype="<f8"),    # rsf_hqla_w
            np.full(m, 100.0, dtype="<f8"),   # rsf_50
            np.full(m, 200.0, dtype="<f8"),   # rsf_65
            np.full(m, 300.0, dtype="<f8"),   # rsf_85
            np.full(m, 100.0, dtype="<f8"),   # rsf_100_other_w
        ]
    if runoff is None:
        runoff = np.linspace(0.10, 1.00, p, dtype="<f8")
    if haircut is None:
        haircut = np.linspace(0.00, 0.24, q, dtype="<f8")
    if bank_cols is None:
        rng = np.random.default_rng(20260930)
        assets = rng.uniform(50.0, 5000.0, size=n).astype("<f8")
        cash = assets * rng.uniform(0.03, 0.20, size=n)
        secmv = assets * rng.uniform(0.05, 0.30, size=n)
        unins = assets * rng.uniform(0.0, 0.65, size=n)
        if n >= 2:
            unins[0] = 0.0  # Explicitly test zero uninsured deposits branch
        bank_cols = [assets, cash, secmv, unins]

    total_f64 = 18 * m + p + q + 4 * n
    expected_bytes = 64 + total_f64 * 8
    hdr = struct.pack("<8Q", INPUT_MAGIC, m, n, p, q, 0, expected_bytes, 0)
    parts = [hdr] + [a.astype("<f8").tobytes() for a in reg_cols] + [
        runoff.astype("<f8").tobytes(),
        haircut.astype("<f8").tobytes(),
    ] + [a.astype("<f8").tobytes() for a in bank_cols]
    return b"".join(parts)


@pytest.mark.parametrize("binary", ALL_BINARIES)
def test_full_dataset_class_a_parity(binary: Path, tmp_path: Path) -> None:
    out_bin = tmp_path / f"{binary.name}_out.bin"
    res = subprocess.run([str(binary), str(INPUT_BIN), str(out_bin)], capture_output=True, check=False)
    assert res.returncode == 0, f"{binary} exited {res.returncode}: {res.stderr}"

    inp = read_input_binary(INPUT_BIN)
    ref = run_oracle(inp)
    cand = read_output_binary(out_bin)
    cmp = compare_outputs(ref, cand, tol=1e-12)
    assert cmp["max_rel"] < 1e-12
    assert cand.cntfrq_el0 > 0
    assert cand.kernel_ticks > 0
    assert cand.mode2_ticks > 0
    assert cand.mode2_ticks <= cand.kernel_ticks


def test_pillar3_reconciliation_and_bcbs_caps(tmp_path: Path) -> None:
    out_bin = tmp_path / "arm64_p3.bin"
    res = subprocess.run([str(BIN_ARM64), str(INPUT_BIN), str(out_bin)], capture_output=True, check=False)
    assert res.returncode == 0
    out = read_output_binary(out_bin)
    recs = {r["id"]: r for r in reconcile_pillar3(PILLAR3_JSON, out)}

    # Goldman Sachs Q3 2026 LCR: 475,273.5 / 358,855 = 132.44% (disclosed 132%)
    gs3 = recs["GS_2026Q3_LCR"]
    assert abs(gs3["hqla_final"] - 475273.0) <= 0.5
    assert gs3["nco"] == 358855.0
    assert round(gs3["lcr_pct"]) == 132

    # Goldman Sachs Q2 2026 matched LCR & pre-exclusion NSFR (NO back-solved Footnote-2 plug!)
    gs2 = recs["GS_2026Q2_LCR_NSFR"]
    assert abs(gs2["hqla_final"] - 454349.0) <= 0.7
    assert gs2["nco"] == 359599.0
    assert round(gs2["lcr_pct"]) == 126
    assert abs(gs2["asf"] - 975037.25) < 1e-6
    assert abs(gs2["rsf"] - 771997.5) < 1e-6
    assert abs(gs2["nsfr_pct"] - 126.3005709) < 1e-4

    # Citigroup Europe plc Q4 2025 EU LIQ1 & EU LIQ2 (point-in-time NSFR exact to 2 decimals!)
    citi4 = recs["CITI_CEP_2025Q4_LIQ1_LIQ2"]
    assert citi4["hqla_final"] == 60001.0
    assert citi4["nco"] == 46991.0
    assert abs(citi4["lcr_pct"] - 127.686153) < 1e-4
    assert abs(citi4["nsfr_pct"] - 149.15) < 0.01

    # BCBS LCR30.33-39 & LCR40.1/77 statutory cap invariants (only synthetic fixtures bind caps)
    c40 = recs["BCBS_CAP_40_ONLY"]
    assert abs(c40["adj_15"] - 0.0) < 1e-12
    assert abs(c40["adj_40"] - 110.0) < 1e-12
    assert abs(c40["hqla_final"] - 1000.0) < 1e-12

    c15 = recs["BCBS_CAP_15_ONLY"]
    expected_l2b_15 = (15.0 / 85.0) * 700.0
    assert abs(c15["adj_15"] - (200.0 - expected_l2b_15)) < 1e-12
    assert abs(c15["adj_40"] - 0.0) < 1e-12
    assert abs(expected_l2b_15 / c15["hqla_final"] - 0.15) < 1e-12

    cboth = recs["BCBS_CAP_BOTH_40_15"]
    assert abs(cboth["adj_15"] - 50.0) < 1e-12
    assert abs(cboth["adj_40"] - 50.0) < 1e-12
    assert abs(cboth["hqla_final"] - 1000.0) < 1e-12

    c75 = recs["BCBS_INFLOW_75_CAP"]
    assert abs(c75["inflows_capped"] - 750.0) < 1e-12
    assert abs(c75["nco"] - 250.0) < 1e-12

    cbreach = recs["BCBS_STRESSED_BREACH"]
    assert abs(cbreach["asf"] - 535.0) < 1e-12
    assert abs(cbreach["rsf"] - 670.0) < 1e-12
    assert abs(cbreach["lcr_pct"] - (500.0 / 580.0 * 100.0)) < 1e-10


@pytest.mark.parametrize("binary", ALL_BINARIES)
@pytest.mark.parametrize(
    ("m", "n", "p", "q"),
    [
        (1, 1, 1, 1),
        (3, 5, 3, 2),
        (5, 7, 5, 3),
        (2, 9, 7, 4),
        (4, 131, 11, 27),  # Exercises multi-block jb > 128, multi-tile q0 > 25, ip5 + ip1 tail, odd N
    ],
)
def test_odd_tail_dimensions(binary: Path, m: int, n: int, p: int, q: int, tmp_path: Path) -> None:
    in_path = tmp_path / f"in_{m}_{n}_{p}_{q}.bin"
    out_path = tmp_path / f"out_{binary.name}_{m}_{n}_{p}_{q}.bin"
    in_path.write_bytes(_pack_custom_input(m, n, p, q))

    res = subprocess.run([str(binary), str(in_path), str(out_path)], capture_output=True, check=False)
    assert res.returncode == 0
    ref = run_oracle(read_input_binary(in_path))
    cand = read_output_binary(out_path)
    cmp = compare_outputs(ref, cand, tol=1e-12)
    assert cmp["max_rel"] < 1e-12


@pytest.mark.parametrize("binary", ALL_BINARIES)
def test_deterministic_exit_codes(binary: Path, tmp_path: Path) -> None:
    # 10: bad CLI arg counts
    for args in ([], [str(INPUT_BIN)], [str(INPUT_BIN), "a", "b"]):
        res = subprocess.run([str(binary), *args], capture_output=True, check=False)
        assert res.returncode == 10

    # 11: missing input file
    res = subprocess.run([str(binary), str(tmp_path / "does_not_exist.bin"), str(tmp_path / "o.bin")], capture_output=True, check=False)
    assert res.returncode == 11

    # 12: input == output aliasing (same path, symlink, AND hardlink) -> must NOT truncate input!
    alias_in = tmp_path / "alias_in.bin"
    valid_bytes = _pack_custom_input(2, 4, 4, 2)
    alias_in.write_bytes(valid_bytes)
    res_same = subprocess.run([str(binary), str(alias_in), str(alias_in)], capture_output=True, check=False)
    assert res_same.returncode == 12
    assert alias_in.read_bytes() == valid_bytes, "Input file was modified on aliasing!"

    sym_out = tmp_path / "alias_sym.bin"
    os.symlink(alias_in, sym_out)
    res_sym = subprocess.run([str(binary), str(alias_in), str(sym_out)], capture_output=True, check=False)
    assert res_sym.returncode == 12
    assert alias_in.read_bytes() == valid_bytes

    hard_out = tmp_path / "alias_hard.bin"
    os.link(alias_in, hard_out)
    res_hard = subprocess.run([str(binary), str(alias_in), str(hard_out)], capture_output=True, check=False)
    assert res_hard.returncode == 12
    assert alias_in.read_bytes() == valid_bytes, "Input file was modified on hardlink aliasing!"

    # 13: bad header (short file, bad magic, M=0, size mismatch, AND overflowing/out-of-bounds dimensions)
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(b"short")
    assert subprocess.run([str(binary), str(short_f), str(tmp_path / "o.bin")], check=False).returncode == 13

    bad_magic = bytearray(valid_bytes)
    bad_magic[0] ^= 0xFF
    bm_f = tmp_path / "bad_magic.bin"
    bm_f.write_bytes(bytes(bad_magic))
    assert subprocess.run([str(binary), str(bm_f), str(tmp_path / "o.bin")], check=False).returncode == 13

    trunc_f = tmp_path / "trunc.bin"
    trunc_f.write_bytes(valid_bytes[:-8])
    assert subprocess.run([str(binary), str(trunc_f), str(tmp_path / "o.bin")], check=False).returncode == 13

    zero_m = bytearray(valid_bytes)
    struct.pack_into("<Q", zero_m, 8, 0)
    zm_f = tmp_path / "zero_m.bin"
    zm_f.write_bytes(bytes(zero_m))
    assert subprocess.run([str(binary), str(zm_f), str(tmp_path / "o.bin")], check=False).returncode == 13

    for label, hdr_dims in [
        ("m_over", (65537, 4, 4, 2)),
        ("n_over", (2, 1000001, 4, 2)),
        ("p_over", (2, 4, 1025, 2)),
        ("q_over", (2, 4, 4, 1025)),
        ("u64_ovf", (1 << 62, 1 << 62, 1024, 1024)),
    ]:
        ovf_b = bytearray(valid_bytes)
        struct.pack_into("<4Q", ovf_b, 8, *hdr_dims)
        ovf_f = tmp_path / f"hdr_{label}.bin"
        ovf_f.write_bytes(bytes(ovf_b))
        assert subprocess.run([str(binary), str(ovf_f), str(tmp_path / "o.bin")], check=False).returncode == 13

    # 14: non-finite IEEE-754 float64 inputs (qNaN, sNaN, +Inf, -Inf)
    for label, raw_u64 in [
        ("qnan", 0x7FF8000000000000),
        ("snan", 0x7FF0000000000001),
        ("pinf", 0x7FF0000000000000),
        ("ninf", 0xFFF0000000000000),
    ]:
        bad_nf = bytearray(valid_bytes)
        struct.pack_into("<Q", bad_nf, 64 + 16, raw_u64)
        nf_f = tmp_path / f"nf_{label}.bin"
        nf_f.write_bytes(bytes(bad_nf))
        assert subprocess.run([str(binary), str(nf_f), str(tmp_path / "o.bin")], check=False).returncode == 14

    # 14: post-compute arithmetic overflow to +Inf (HQLA=1e308 / NCO=0.25 -> +Inf LCR; asset sum overflow; shortfall overflow)
    inf_lcr = bytearray(valid_bytes)
    # col 0 = l1_unw = 1e308, col 4 = outflows_w = 0.25, col 5 = inflows_w = 0.0, col 6 = maturity_addon = 0.0 (m=2)
    struct.pack_into("<d", inf_lcr, 64 + 0 * 2 * 8, 1e308)
    struct.pack_into("<d", inf_lcr, 64 + 4 * 2 * 8, 0.25)
    struct.pack_into("<d", inf_lcr, 64 + 5 * 2 * 8, 0.0)
    struct.pack_into("<d", inf_lcr, 64 + 6 * 2 * 8, 0.0)
    inf_lcr_f = tmp_path / "inf_lcr.bin"
    inf_lcr_out = tmp_path / "inf_lcr_out.bin"
    inf_lcr_f.write_bytes(bytes(inf_lcr))
    assert subprocess.run([str(binary), str(inf_lcr_f), str(inf_lcr_out)], check=False).returncode == 14
    assert not inf_lcr_out.exists(), "Output file must not be created on post-compute +Inf!"

    inf_assets = bytearray(valid_bytes)
    # bank_asset starts at 64 + (18*2 + 4 + 2)*8 = 64 + 42*8 (n=4)
    struct.pack_into("<d", inf_assets, 64 + 42 * 8, 1e308)
    struct.pack_into("<d", inf_assets, 64 + 43 * 8, 1e308)
    inf_a_f = tmp_path / "inf_assets.bin"
    inf_a_out = tmp_path / "inf_assets_out.bin"
    inf_a_f.write_bytes(bytes(inf_assets))
    assert subprocess.run([str(binary), str(inf_a_f), str(inf_a_out)], check=False).returncode == 14
    assert not inf_a_out.exists()

    inf_sf = bytearray(valid_bytes)
    # bank_cash at 42+4=46, bank_sec_mv at 50, bank_unins at 54 (n=4)
    for k in range(2):
        struct.pack_into("<d", inf_sf, 64 + (46 + k) * 8, 0.0)
        struct.pack_into("<d", inf_sf, 64 + (50 + k) * 8, 0.0)
        struct.pack_into("<d", inf_sf, 64 + (54 + k) * 8, 1e308)
    inf_sf_f = tmp_path / "inf_sf.bin"
    inf_sf_out = tmp_path / "inf_sf_out.bin"
    inf_sf_f.write_bytes(bytes(inf_sf))
    assert subprocess.run([str(binary), str(inf_sf_f), str(inf_sf_out)], check=False).returncode == 14
    assert not inf_sf_out.exists()

    # 15: domain error (negative value in payload, l2b_keep > 1.0, runoff > 1.0)
    neg_b = bytearray(valid_bytes)
    struct.pack_into("<d", neg_b, 64, -1.0)
    neg_f = tmp_path / "neg.bin"
    neg_f.write_bytes(bytes(neg_b))
    assert subprocess.run([str(binary), str(neg_f), str(tmp_path / "o.bin")], check=False).returncode == 15

    bad_keep = bytearray(valid_bytes)
    # l2b_keep is column 3 of Mode 1 (m=2 -> offset 64 + 3*2*8 = 112)
    struct.pack_into("<d", bad_keep, 64 + 3 * 2 * 8, 1.05)
    bk_f = tmp_path / "bad_keep.bin"
    bk_f.write_bytes(bytes(bad_keep))
    assert subprocess.run([str(binary), str(bk_f), str(tmp_path / "o.bin")], check=False).returncode == 15

    bad_grid = bytearray(valid_bytes)
    # runoff_grid starts at 64 + 18*2*8 = 352
    struct.pack_into("<d", bad_grid, 64 + 18 * 2 * 8, 1.25)
    bg_f = tmp_path / "bad_grid.bin"
    bg_f.write_bytes(bytes(bad_grid))
    assert subprocess.run([str(binary), str(bg_f), str(tmp_path / "o.bin")], check=False).returncode == 15

    # 16: zero-outflow (NCO == 0), zero-RSF (RSF == 0), zero total assets
    z_nco = bytearray(valid_bytes)
    # outflows_w = col 4, maturity_addon = col 6 -> zero element 0
    struct.pack_into("<d", z_nco, 64 + 4 * 2 * 8, 0.0)
    struct.pack_into("<d", z_nco, 64 + 6 * 2 * 8, 0.0)
    znco_f = tmp_path / "zero_nco.bin"
    znco_f.write_bytes(bytes(z_nco))
    assert subprocess.run([str(binary), str(znco_f), str(tmp_path / "o.bin")], check=False).returncode == 16

    z_rsf = bytearray(valid_bytes)
    for col in (13, 14, 15, 16, 17):
        struct.pack_into("<d", z_rsf, 64 + col * 2 * 8, 0.0)
    zrsf_f = tmp_path / "zero_rsf.bin"
    zrsf_f.write_bytes(bytes(z_rsf))
    assert subprocess.run([str(binary), str(zrsf_f), str(tmp_path / "o.bin")], check=False).returncode == 16

    z_assets = bytearray(valid_bytes)
    # bank_asset starts at 64 + (18*2 + 4 + 2)*8 = 64 + 42*8 = 400 (n=4)
    for k in range(4):
        struct.pack_into("<d", z_assets, 64 + (42 + k) * 8, 0.0)
    za_f = tmp_path / "zero_assets.bin"
    za_f.write_bytes(bytes(z_assets))
    assert subprocess.run([str(binary), str(za_f), str(tmp_path / "o.bin")], check=False).returncode == 16


def test_macho_hardening_and_disassembly() -> None:
    size = BIN_ARM64.stat().st_size
    assert size <= 65_536, f"Binary exceeds 65,536 B limit: {size}"

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "", f"Unexpected undefined symbols: {nm.stdout}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign failed: {cs.stderr}"

    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if "\t" in ln and not ln.startswith("dist/")]
    assert len(insn_lines) >= 200

    # Zero invalid / .long / udf instructions
    bad_ops = [ln for ln in insn_lines if ".long" in ln or "\tudf\t" in ln]
    assert not bad_ops, f"Invalid opcodes found: {bad_ops[:5]}"

    # Zero Darwin platform register x18 / w18 usage
    x18_hits = [ln for ln in insn_lines if re.search(r"\b[xw]18\b", ln)]
    assert not x18_hits, f"x18/w18 register used: {x18_hits[:5]}"

    # Genuine NEON .2d opcodes (tight threshold matching exact emitted binary)
    neon_2d = [ln for ln in insn_lines if ".2d" in ln]
    assert len(neon_2d) >= 140, f"Expected >= 140 NEON .2d instructions, got {len(neon_2d)}"
    bench_path = REPO_ROOT / "data/benchmark_results.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        assert len(neon_2d) == bench["binaries"]["arm64_neon"]["neon_2d_opcodes"]

    # Zero reg-31 SP/XZR misuse: sp must only appear in stack frame ops (sub/add/ldr/str/mov xN, sp)
    for ln in insn_lines:
        if re.search(r"\bsp\b", ln):
            parts = ln.split("\t")
            op = parts[2]
            ops = parts[3] if len(parts) > 3 else ""
            if op == "mov":
                assert re.fullmatch(r"x\d+,\s*sp", ops.strip()), f"Unexpected SP mov: {ln}"
            else:
                assert op in ("sub", "add", "ldr", "str"), f"Unexpected SP use: {ln}"
        assert not re.search(r"\b[xw]zr\b", ln), f"Unexpected XZR/WZR register in disassembly: {ln}"


def test_manifest_verify_fails_closed(tmp_path: Path) -> None:
    """Verify scripts/fetch_data.py --verify fails closed on partial manifests, missing raw files, or missing metadata."""
    manifest = json.loads((REPO_ROOT / "data/manifest.json").read_text(encoding="utf-8"))

    # 1. Partial manifest missing one required processed file must fail
    m_missing_proc = json.loads(json.dumps(manifest))
    del m_missing_proc["files"]["data/processed/pillar3_cases.json"]
    p1 = tmp_path / "m_missing_proc.json"
    p1.write_text(json.dumps(m_missing_proc), encoding="utf-8")
    assert fetch_data.do_verify(manifest_path=p1, repo_root=REPO_ROOT) == 1

    # 2. Partial manifest missing one required upstream source must fail
    m_missing_up = json.loads(json.dumps(manifest))
    del m_missing_up["upstream_sources"]["gs_nsfr_1q2q2026"]
    p2 = tmp_path / "m_missing_up.json"
    p2.write_text(json.dumps(m_missing_up), encoding="utf-8")
    assert fetch_data.do_verify(manifest_path=p2, repo_root=REPO_ROOT) == 1

    # 3. Missing raw_sha256 metadata must fail even with --processed-only
    m_bad_meta = json.loads(json.dumps(manifest))
    m_bad_meta["upstream_sources"]["citi_cep_q4_2025"]["raw_sha256"] = ""
    p3 = tmp_path / "m_bad_meta.json"
    p3.write_text(json.dumps(m_bad_meta), encoding="utf-8")
    assert fetch_data.do_verify(processed_only=True, manifest_path=p3, repo_root=REPO_ROOT) == 1

    # 4. Missing local raw file must fail default --verify (but pass --processed-only if processed files present)
    fake_root = tmp_path / "repo"
    (fake_root / "data/processed").mkdir(parents=True)
    for rel in fetch_data.REQUIRED_PROCESSED_FILES:
        shutil.copy2(REPO_ROOT / rel, fake_root / rel)
    p4 = fake_root / "data/manifest.json"
    p4.write_text(json.dumps(manifest), encoding="utf-8")
    assert fetch_data.do_verify(manifest_path=p4, repo_root=fake_root) == 1
    assert fetch_data.do_verify(processed_only=True, manifest_path=p4, repo_root=fake_root) == 0
