"""Independent NumPy reference oracle for liquidity-silicon (Mode 1 BCBS LCR30/NSF30 + Mode 2 FDIC reverse stress).

Provides exact IEEE-754 float64 reference calculations, binary I/O helpers, and
primary-source Pillar 3 reconciliation verification against Goldman Sachs (Q2/Q3 2026)
and Citigroup Europe plc (Q4 2025 EU LIQ1 & EU LIQ2).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUT_MAGIC = 0x31306C695351494C   # b"LIQSil01"
OUTPUT_MAGIC = 0x31306F695351494C  # b"LIQSio01"

# Exact BCBS LCR30 statutory constants
L2A_KEEP = 0.85
CAP_15_85 = 15.0 / 85.0
CAP_15_60 = 15.0 / 60.0  # 0.25 exact
CAP_40_60 = 40.0 / 60.0  # 2/3
INFLOW_CAP_RATIO = 0.75

# Exact BCBS NSF30 statutory weights
ASF_W_95 = 0.95
ASF_W_90 = 0.90
ASF_W_50 = 0.50
RSF_W_50 = 0.50
RSF_W_65 = 0.65
RSF_W_85 = 0.85

LACR_CAP = 100.0


@dataclass
class LiquidityInput:
    n_reg: int
    n_banks: int
    n_runoff: int
    n_haircut: int
    # Mode 1 (18 arrays of shape (M,))
    l1_unw: np.ndarray
    l2a_unw: np.ndarray
    l2b_unw: np.ndarray
    l2b_keep: np.ndarray
    outflows_w: np.ndarray
    inflows_w: np.ndarray
    maturity_addon: np.ndarray
    asf_100: np.ndarray
    asf_95: np.ndarray
    asf_90: np.ndarray
    asf_50: np.ndarray
    asf_other_w: np.ndarray
    asf_sub_excl: np.ndarray
    rsf_hqla_w: np.ndarray
    rsf_50: np.ndarray
    rsf_65: np.ndarray
    rsf_85: np.ndarray
    rsf_100_other_w: np.ndarray
    # Mode 2
    runoff_grid: np.ndarray
    haircut_grid: np.ndarray
    bank_asset: np.ndarray
    bank_cash: np.ndarray
    bank_sec_mv: np.ndarray
    bank_unins: np.ndarray


@dataclass
class LiquidityOutput:
    n_reg: int
    n_banks: int
    n_runoff: int
    n_haircut: int
    cntfrq_el0: int
    kernel_ticks: int
    mode2_ticks: int
    # Mode 1 (11 arrays of shape (M,))
    l2a_post: np.ndarray
    l2b_post: np.ndarray
    adj_15: np.ndarray
    adj_40: np.ndarray
    hqla_final: np.ndarray
    inflows_capped: np.ndarray
    nco: np.ndarray
    lcr: np.ndarray
    asf: np.ndarray
    rsf: np.ndarray
    nsfr: np.ndarray
    # Mode 2 per-bank (2 arrays of shape (N,))
    r_star: np.ndarray
    lacr: np.ndarray
    # Mode 2 scenario grid (4 arrays of shape (P * Q,))
    surviving_count: np.ndarray
    failing_count: np.ndarray
    agg_shortfall_usd_b: np.ndarray
    failing_asset_share: np.ndarray


def read_input_binary(path: Path) -> LiquidityInput:
    buf = path.read_bytes()
    if len(buf) < 64:
        raise ValueError("Input file shorter than 64-byte header")
    magic, m, n, p, q, _flags, expected_bytes, _res = struct.unpack_from("<8Q", buf, 0)
    if magic != INPUT_MAGIC:
        raise ValueError(f"Bad input magic: {magic:#x}")
    if len(buf) != expected_bytes:
        raise ValueError(f"Size mismatch: actual {len(buf)} != header {expected_bytes}")

    offset = 64

    def take(count: int) -> np.ndarray:
        nonlocal offset
        nbytes = count * 8
        arr = np.frombuffer(buf, dtype="<f8", count=count, offset=offset).copy()
        offset += nbytes
        return arr

    reg = [take(m) for _ in range(18)]
    runoff_grid = take(p)
    haircut_grid = take(q)
    banks = [take(n) for _ in range(4)]

    return LiquidityInput(
        n_reg=m,
        n_banks=n,
        n_runoff=p,
        n_haircut=q,
        l1_unw=reg[0],
        l2a_unw=reg[1],
        l2b_unw=reg[2],
        l2b_keep=reg[3],
        outflows_w=reg[4],
        inflows_w=reg[5],
        maturity_addon=reg[6],
        asf_100=reg[7],
        asf_95=reg[8],
        asf_90=reg[9],
        asf_50=reg[10],
        asf_other_w=reg[11],
        asf_sub_excl=reg[12],
        rsf_hqla_w=reg[13],
        rsf_50=reg[14],
        rsf_65=reg[15],
        rsf_85=reg[16],
        rsf_100_other_w=reg[17],
        runoff_grid=runoff_grid,
        haircut_grid=haircut_grid,
        bank_asset=banks[0],
        bank_cash=banks[1],
        bank_sec_mv=banks[2],
        bank_unins=banks[3],
    )


def read_output_binary(path: Path) -> LiquidityOutput:
    buf = path.read_bytes()
    if len(buf) < 64:
        raise ValueError("Output file shorter than 64-byte header")
    magic, m, n, p, q, cntfrq, kernel_ticks, mode2_ticks = struct.unpack_from("<8Q", buf, 0)
    if magic != OUTPUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic:#x}")
    s = p * q
    expected_bytes = 64 + (11 * m + 2 * n + 4 * s) * 8
    if len(buf) != expected_bytes:
        raise ValueError(f"Output size mismatch: actual {len(buf)} != expected {expected_bytes}")

    offset = 64

    def take(count: int) -> np.ndarray:
        nonlocal offset
        arr = np.frombuffer(buf, dtype="<f8", count=count, offset=offset).copy()
        offset += count * 8
        return arr

    m1 = [take(m) for _ in range(11)]
    r_star = take(n)
    lacr = take(n)
    surv = take(s)
    fail = take(s)
    shortfall = take(s)
    fail_share = take(s)

    return LiquidityOutput(
        n_reg=m,
        n_banks=n,
        n_runoff=p,
        n_haircut=q,
        cntfrq_el0=cntfrq,
        kernel_ticks=kernel_ticks,
        mode2_ticks=mode2_ticks,
        l2a_post=m1[0],
        l2b_post=m1[1],
        adj_15=m1[2],
        adj_40=m1[3],
        hqla_final=m1[4],
        inflows_capped=m1[5],
        nco=m1[6],
        lcr=m1[7],
        asf=m1[8],
        rsf=m1[9],
        nsfr=m1[10],
        r_star=r_star,
        lacr=lacr,
        surviving_count=surv,
        failing_count=fail,
        agg_shortfall_usd_b=shortfall,
        failing_asset_share=fail_share,
    )


def run_oracle(inp: LiquidityInput) -> LiquidityOutput:
    """Pure NumPy float64 oracle implementing exact Mode 1 (BCBS LCR30/NSF30) and Mode 2 (FDIC reverse stress)."""
    # --- Mode 1: Exact BCBS LCR30 Waterfall ---
    l1 = inp.l1_unw
    l2a_post = L2A_KEEP * inp.l2a_unw
    l2b_post = inp.l2b_keep * inp.l2b_unw

    # Exact BCBS LCR30.33-39 post-cap adjustment formulas (for pre-unwind adjusted balances):
    # Adj_15 = max(0, L2B - (15/85)*(L1 + L2A), L2B - (15/60)*L1)
    # Adj_40 = max(0, (L2A + L2B - Adj_15) - (40/60)*L1)
    lim15_a = CAP_15_85 * (l1 + l2a_post)
    lim15_b = CAP_15_60 * l1
    adj_15 = np.maximum(0.0, np.maximum(l2b_post - lim15_a, l2b_post - lim15_b))

    l2_after_15 = (l2a_post + l2b_post) - adj_15
    adj_40 = np.maximum(0.0, l2_after_15 - CAP_40_60 * l1)

    hqla_final = (l1 + l2a_post + l2b_post) - adj_15 - adj_40

    inflows_capped = np.minimum(inp.inflows_w, INFLOW_CAP_RATIO * inp.outflows_w)
    nco = (inp.outflows_w - inflows_capped) + inp.maturity_addon
    if np.any(nco <= 0.0):
        raise ValueError("Zero or negative Net Cash Outflows (NCO) encountered in Mode 1")
    lcr = hqla_final / nco

    # --- Mode 1: Exact BCBS NSF30 Engine ---
    asf = (
        inp.asf_100
        + ASF_W_95 * inp.asf_95
        + ASF_W_90 * inp.asf_90
        + ASF_W_50 * inp.asf_50
        + inp.asf_other_w
        - inp.asf_sub_excl
    )
    rsf = (
        inp.rsf_hqla_w
        + RSF_W_50 * inp.rsf_50
        + RSF_W_65 * inp.rsf_65
        + RSF_W_85 * inp.rsf_85
        + inp.rsf_100_other_w
    )
    if np.any(rsf <= 0.0):
        raise ValueError("Zero or negative Required Stable Funding (RSF) encountered in Mode 1")
    nsfr = asf / rsf

    # --- Mode 2: System-Wide US Commercial Bank Deposit Run-Off Reverse Stress Proxy ---
    # Baseline (h = 0): liquid buffer = cash_repo + sec_mv
    buf0 = inp.bank_cash + inp.bank_sec_mv
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_cov = np.where(inp.bank_unins > 0.0, buf0 / inp.bank_unins, LACR_CAP)
    r_star = np.where(inp.bank_unins > 0.0, np.minimum(1.0, raw_cov), 1.0)
    lacr = np.where(inp.bank_unins > 0.0, np.minimum(LACR_CAP, raw_cov), LACR_CAP)

    p, q, n = inp.n_runoff, inp.n_haircut, inp.n_banks
    s = p * q
    surviving_count = np.empty(s, dtype="<f8")
    failing_count = np.empty(s, dtype="<f8")
    agg_shortfall_usd_b = np.empty(s, dtype="<f8")
    failing_asset_share = np.empty(s, dtype="<f8")

    total_assets = float(np.sum(inp.bank_asset))
    if not np.isfinite(total_assets):
        raise ValueError("Non-finite total banking system assets encountered in Mode 2")
    if total_assets <= 0.0:
        raise ValueError("Total banking system assets must be positive")

    idx = 0
    for ip in range(p):
        r_p = float(inp.runoff_grid[ip])
        need = r_p * inp.bank_unins
        for iq in range(q):
            omh = 1.0 - float(inp.haircut_grid[iq])
            buf = inp.bank_cash + omh * inp.bank_sec_mv
            diff = need - buf
            fail_mask = diff > 0.0
            sf = np.maximum(diff, 0.0)
            n_fail = int(np.sum(fail_mask))
            failing_count[idx] = float(n_fail)
            surviving_count[idx] = float(n - n_fail)
            agg_shortfall_usd_b[idx] = float(np.sum(sf)) / 1000.0
            failing_asset_share[idx] = float(np.sum(inp.bank_asset[fail_mask])) / total_assets
            idx += 1

    out = LiquidityOutput(
        n_reg=inp.n_reg,
        n_banks=n,
        n_runoff=p,
        n_haircut=q,
        cntfrq_el0=0,
        kernel_ticks=0,
        mode2_ticks=0,
        l2a_post=l2a_post,
        l2b_post=l2b_post,
        adj_15=adj_15,
        adj_40=adj_40,
        hqla_final=hqla_final,
        inflows_capped=inflows_capped,
        nco=nco,
        lcr=lcr,
        asf=asf,
        rsf=rsf,
        nsfr=nsfr,
        r_star=r_star,
        lacr=lacr,
        surviving_count=surviving_count,
        failing_count=failing_count,
        agg_shortfall_usd_b=agg_shortfall_usd_b,
        failing_asset_share=failing_asset_share,
    )
    for fname in (
        "l2a_post", "l2b_post", "adj_15", "adj_40", "hqla_final", "inflows_capped",
        "nco", "lcr", "asf", "rsf", "nsfr", "r_star", "lacr",
        "surviving_count", "failing_count", "agg_shortfall_usd_b", "failing_asset_share",
    ):
        if not np.all(np.isfinite(getattr(out, fname))):
            raise ValueError(f"Non-finite output encountered in oracle field '{fname}'")
    return out


def compare_outputs(ref: LiquidityOutput, cand: LiquidityOutput, tol: float = 1e-12) -> dict:
    """Compare candidate engine output against oracle across all fields (Class A < 1e-12)."""
    fields = [
        "l2a_post",
        "l2b_post",
        "adj_15",
        "adj_40",
        "hqla_final",
        "inflows_capped",
        "nco",
        "lcr",
        "asf",
        "rsf",
        "nsfr",
        "r_star",
        "lacr",
        "surviving_count",
        "failing_count",
        "agg_shortfall_usd_b",
        "failing_asset_share",
    ]
    report = {}
    max_abs = 0.0
    max_rel = 0.0
    scenario_count_mismatches = 0
    for f in fields:
        a = getattr(ref, f)
        b = getattr(cand, f)
        if a.shape != b.shape:
            raise AssertionError(f"Shape mismatch on {f}: {a.shape} vs {b.shape}")
        if not np.all(np.isfinite(b)):
            raise AssertionError(f"Non-finite value in candidate output field {f}")
        abs_err = float(np.max(np.abs(a - b)))
        denom = np.maximum(np.abs(a), 1.0)
        rel_err = float(np.max(np.abs(a - b) / denom))
        report[f] = {"max_abs": abs_err, "max_rel": rel_err}
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        # Strict Class A check: relative error (with floor 1.0) < tol, and exact 0 on scenario counts!
        if f in ("surviving_count", "failing_count"):
            mism = int(np.sum(a != b))
            scenario_count_mismatches += mism
            if abs_err != 0.0:
                raise AssertionError(f"Scenario count mismatch on {f}: max_abs={abs_err}, mismatches={mism}")
        elif rel_err >= tol:
            raise AssertionError(f"Field {f} failed Class A tolerance {tol}: rel={rel_err:.3e}, abs={abs_err:.3e}")
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "scenario_count_mismatches": scenario_count_mismatches,
        "fields": report,
    }


def reconcile_pillar3(pillar3_json: Path, out: LiquidityOutput) -> list[dict]:
    """Reconcile Mode 1 engine output against disclosed primary-source Pillar 3 tables."""
    payload = json.loads(pillar3_json.read_text(encoding="utf-8"))
    results = []
    for i, case in enumerate(payload["cases"]):
        rec = {
            "id": case["id"],
            "kind": case["kind"],
            "entity": case["entity"],
            "currency": case["currency"],
            "lcr_period": case["lcr_period"],
            "nsfr_period": case["nsfr_period"],
            "nsfr_matched_quarter": case.get("nsfr_matched_quarter", True),
            "hqla_final": float(out.hqla_final[i]),
            "adj_15": float(out.adj_15[i]),
            "adj_40": float(out.adj_40[i]),
            "inflows_capped": float(out.inflows_capped[i]),
            "nco": float(out.nco[i]),
            "lcr_pct": float(out.lcr[i] * 100.0),
            "asf": float(out.asf[i]),
            "rsf": float(out.rsf[i]),
            "nsfr_pct": float(out.nsfr[i] * 100.0),
        }
        if "disclosed" in case:
            disc = case["disclosed"]
            rec["disclosed"] = disc
            rec["hqla_diff"] = round(rec["hqla_final"] - disc["hqla_w"], 4)
            rec["nco_diff"] = round(rec["nco"] - disc["nco_w"], 4)
            rec["lcr_diff_pp"] = round(rec["lcr_pct"] - disc["lcr_pct"], 4)
            rec["asf_diff"] = round(rec["asf"] - disc["asf_w"], 4)
            rec["rsf_diff"] = round(rec["rsf"] - disc["rsf_w"], 4)
            rec["nsfr_diff_pp"] = round(rec["nsfr_pct"] - disc["nsfr_pct"], 4)
        results.append(rec)
    return results
