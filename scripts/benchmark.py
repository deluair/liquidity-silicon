#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for liquidity-silicon.

Records live CNTFRQ_EL0 per binary, uses overflow-safe integer nanosecond conversion
((ticks * 1_000_000_000) // cntfrq_el0), verifies every binary's output against the
NumPy oracle (< 1e-12), and writes an auditable receipt to data/benchmark_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from silicon.oracle import (
    compare_outputs,
    read_input_binary,
    read_output_binary,
    reconcile_pillar3,
    run_oracle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_BIN = REPO_ROOT / "data/processed/liquidity_input.bin"
PILLAR3_JSON = REPO_ROOT / "data/processed/pillar3_cases.json"
OUT_JSON = REPO_ROOT / "data/benchmark_results.json"

BIN_ARM64 = REPO_ROOT / "dist/liquidity_arm64"
BIN_NEON_C = REPO_ROOT / "build/liquidity_c_simd"
BIN_SCALAR_C = REPO_ROOT / "build/liquidity_c"

N_WARMUP = 5
N_REPS = 30


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticks_to_ns(ticks: int, freq_hz: int) -> int:
    """Overflow-safe exact integer conversion from counter ticks to nanoseconds."""
    return (int(ticks) * 1_000_000_000) // int(freq_hz)


def run_binary_once(binary: Path, out_path: Path) -> tuple[int, int, int, int]:
    """Run binary once; return (cntfrq_el0, kernel_ticks, mode2_ticks, wall_ns)."""
    t0 = time.perf_counter_ns()
    res = subprocess.run([str(binary), str(INPUT_BIN), str(out_path)], capture_output=True, check=False)
    t1 = time.perf_counter_ns()
    if res.returncode != 0:
        raise RuntimeError(f"{binary} failed with rc={res.returncode}: {res.stderr}")
    out = read_output_binary(out_path)
    return out.cntfrq_el0, out.kernel_ticks, out.mode2_ticks, (t1 - t0)


def summarize_ns(samples_ns: list[int], n_evals: int) -> dict:
    arr = np.array(samples_ns, dtype=np.float64)
    med_ns = float(np.median(arr))
    p10_ns = float(np.percentile(arr, 10))
    p90_ns = float(np.percentile(arr, 90))
    min_ns = float(np.min(arr))
    max_ns = float(np.max(arr))
    return {
        "median_ns": round(med_ns, 1),
        "median_us": round(med_ns / 1e3, 2),
        "median_ms": round(med_ns / 1e6, 4),
        "p10_ms": round(p10_ns / 1e6, 4),
        "p90_ms": round(p90_ns / 1e6, 4),
        "min_ms": round(min_ns / 1e6, 4),
        "max_ms": round(max_ns / 1e6, 4),
        "evals_per_sec_millions": round((n_evals / (med_ns / 1e9)) / 1e6, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Interleaved multi-rep benchmark harness for liquidity-silicon")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_JSON,
        help="Destination path for JSON receipt (default: data/benchmark_results.json)",
    )
    args = parser.parse_args()

    inp = read_input_binary(INPUT_BIN)
    ref = run_oracle(inp)
    n_evals = inp.n_banks * inp.n_runoff * inp.n_haircut

    engines = [
        ("arm64_neon", BIN_ARM64),
        ("neon_c", BIN_NEON_C),
        ("scalar_c", BIN_SCALAR_C),
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out_paths = {name: td_p / f"{name}.bin" for name, _ in engines}

        # Verify accuracy first and record per-binary CNTFRQ_EL0
        accuracy: dict[str, dict] = {}
        cntfrq_per_bin: dict[str, int] = {}
        outputs_by_name = {}
        for name, bpath in engines:
            freq, _, _, _ = run_binary_once(bpath, out_paths[name])
            cand = read_output_binary(out_paths[name])
            outputs_by_name[name] = cand
            cmp = compare_outputs(ref, cand, tol=1e-12)
            cntfrq_per_bin[name] = freq
            accuracy[name] = {
                "max_rel_err": cmp["max_rel"],
                "max_abs_err": cmp["max_abs"],
                "class_a_pass": cmp["max_rel"] < 1e-12,
                "scenario_count_mismatches": int(cmp["scenario_count_mismatches"]),
                "max_rstar_abs_err": cmp["fields"]["r_star"]["max_abs"],
            }

        direct_cmp = compare_outputs(outputs_by_name["arm64_neon"], outputs_by_name["neon_c"], tol=1e-12)
        accuracy["direct_arm64_vs_neon_c"] = {
            "max_rel_err": direct_cmp["max_rel"],
            "max_abs_err": direct_cmp["max_abs"],
            "scenario_count_mismatches": int(direct_cmp["scenario_count_mismatches"]),
            "exact_bit_parity": direct_cmp["max_abs"] == 0.0,
        }

        # Warmup
        for _ in range(N_WARMUP):
            for name, bpath in engines:
                run_binary_once(bpath, out_paths[name])
            _ = run_oracle(inp)

        # Interleaved multi-rep measurement (rotating order across reps)
        kernel_ns: dict[str, list[int]] = {name: [] for name, _ in engines}
        mode2_ns: dict[str, list[int]] = {name: [] for name, _ in engines}
        wall_ns: dict[str, list[int]] = {name: [] for name, _ in engines}
        numpy_ns: list[int] = []

        for rep in range(N_REPS):
            rot = rep % len(engines)
            ordered = engines[rot:] + engines[:rot]
            for name, bpath in ordered:
                freq, kt, m2t, wns = run_binary_once(bpath, out_paths[name])
                kernel_ns[name].append(ticks_to_ns(kt, freq))
                mode2_ns[name].append(ticks_to_ns(m2t, freq))
                wall_ns[name].append(wns)

            t0 = time.perf_counter_ns()
            _ = run_oracle(inp)
            t1 = time.perf_counter_ns()
            numpy_ns.append(t1 - t0)

    # Disassembly metrics for dist/liquidity_arm64
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if "\t" in ln and not ln.startswith("dist/")]
    neon_2d_count = sum(1 for ln in insn_lines if ".2d" in ln)
    neon_16b_count = sum(1 for ln in insn_lines if ".16b" in ln)

    # Hardware info (generic, no hostnames/machine nicknames)
    cpu_brand = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()

    k_arm = summarize_ns(kernel_ns["arm64_neon"], n_evals)
    k_nc = summarize_ns(kernel_ns["neon_c"], n_evals)
    k_sc = summarize_ns(kernel_ns["scalar_c"], n_evals)
    k_np = summarize_ns(numpy_ns, n_evals)

    # Mode 1 & Mode 2 empirical findings (derived directly from verified run)
    p3_recs = reconcile_pillar3(PILLAR3_JSON, ref)

    def scenario_slice(ip: int, iq: int) -> dict:
        idx = ip * inp.n_haircut + iq
        return {
            "runoff_pct": round(float(inp.runoff_grid[ip] * 100.0), 4),
            "haircut_pct": round(float(inp.haircut_grid[iq] * 100.0), 4),
            "failing_banks": int(ref.failing_count[idx]),
            "surviving_banks": int(ref.surviving_count[idx]),
            "failing_asset_share_pct": round(float(ref.failing_asset_share[idx] * 100.0), 4),
            "agg_shortfall_usd_b": round(float(ref.agg_shortfall_usd_b[idx]), 4),
        }

    receipt = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
        },
        "workload": {
            "fdic_repdte": "20260930",
            "mode1_entities": inp.n_reg,
            "mode2_banks": inp.n_banks,
            "mode2_runoff_steps": inp.n_runoff,
            "mode2_haircut_steps": inp.n_haircut,
            "mode2_scenarios": inp.n_runoff * inp.n_haircut,
            "mode2_bank_scenario_evals": n_evals,
            "warmup_reps": N_WARMUP,
            "timed_reps": N_REPS,
        },
        "binaries": {
            "arm64_neon": {
                "path": "dist/liquidity_arm64",
                "bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
                "cntfrq_el0_hz": cntfrq_per_bin["arm64_neon"],
                "instructions": len(insn_lines),
                "neon_2d_opcodes": neon_2d_count,
                "neon_16b_opcodes": neon_16b_count,
            },
            "neon_c": {
                "path": "build/liquidity_c_simd",
                "bytes": BIN_NEON_C.stat().st_size,
                "sha256": sha256_file(BIN_NEON_C),
                "cntfrq_el0_hz": cntfrq_per_bin["neon_c"],
            },
            "scalar_c": {
                "path": "build/liquidity_c",
                "bytes": BIN_SCALAR_C.stat().st_size,
                "sha256": sha256_file(BIN_SCALAR_C),
                "cntfrq_el0_hz": cntfrq_per_bin["scalar_c"],
            },
            "input_sha256": sha256_file(INPUT_BIN),
        },
        "timings": {
            "kernel": {
                "arm64_neon": k_arm,
                "neon_c": k_nc,
                "scalar_c": k_sc,
                "python_numpy": k_np,
            },
            "mode2_only": {
                "arm64_neon": summarize_ns(mode2_ns["arm64_neon"], n_evals),
                "neon_c": summarize_ns(mode2_ns["neon_c"], n_evals),
                "scalar_c": summarize_ns(mode2_ns["scalar_c"], n_evals),
            },
            "end_to_end_wall": {
                "arm64_neon": summarize_ns(wall_ns["arm64_neon"], n_evals),
                "neon_c": summarize_ns(wall_ns["neon_c"], n_evals),
                "scalar_c": summarize_ns(wall_ns["scalar_c"], n_evals),
            },
            "speedups": {
                "arm64_vs_scalar_c": round(k_sc["median_ns"] / k_arm["median_ns"], 3),
                "arm64_vs_neon_c": round(k_nc["median_ns"] / k_arm["median_ns"], 3),
                "arm64_vs_numpy": round(k_np["median_ns"] / k_arm["median_ns"], 2),
                "neon_c_vs_scalar_c": round(k_sc["median_ns"] / k_nc["median_ns"], 3),
            },
        },
        "accuracy": accuracy,
        "pillar3_reconciliation": p3_recs,
        "us_banking_findings": {
            "total_banks": inp.n_banks,
            "total_assets_usd_t": round(float(inp.bank_asset.sum()) / 1e6, 3),
            "cash_and_repo_usd_t": round(float(inp.bank_cash.sum()) / 1e6, 3),
            "securities_mv_usd_t": round(float(inp.bank_sec_mv.sum()) / 1e6, 3),
            "est_dom_uninsured_usd_t": round(float(inp.bank_unins.sum()) / 1e6, 3),
            "banks_rstar_lt_25pct": int((ref.r_star < 0.25).sum()),
            "banks_rstar_lt_50pct": int((ref.r_star < 0.50).sum()),
            "banks_rstar_lt_100pct": int((ref.r_star < 1.00).sum()),
            "highlights": {
                "mild_10r_0h": scenario_slice(0, 0),
                "moderate_29r_10h": scenario_slice(4, 10),
                "svb_like_53r_10h": scenario_slice(9, 10),
                "severe_76r_10h": scenario_slice(14, 10),
                "full_run_100r_0h": scenario_slice(19, 0),
                "full_run_100r_10h": scenario_slice(19, 10),
                "extreme_100r_24h": scenario_slice(19, 24),
            },
        },
    }

    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(
        f"Kernel median: ARM64+NEON={k_arm['median_ms']:.4f} ms ({k_arm['evals_per_sec_millions']:.0f}M/s) | "
        f"NEON-C={k_nc['median_ms']:.4f} ms | Scalar-C={k_sc['median_ms']:.4f} ms | "
        f"NumPy={k_np['median_ms']:.4f} ms"
    )
    print(
        f"Speedups: ARM64/Scalar-C={receipt['timings']['speedups']['arm64_vs_scalar_c']}x | "
        f"ARM64/NEON-C={receipt['timings']['speedups']['arm64_vs_neon_c']}x | "
        f"ARM64/NumPy={receipt['timings']['speedups']['arm64_vs_numpy']}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
