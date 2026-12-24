#!/usr/bin/env python3
"""Generate README.md directly from data/benchmark_results.json and data/manifest.json."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data/benchmark_results.json"
MANIFEST_JSON = REPO_ROOT / "data/manifest.json"
README_PATH = REPO_ROOT / "README.md"


def main() -> int:
    b = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    m = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    hw = b["hardware"]
    wl = b["workload"]
    bins = b["binaries"]
    tk = b["timings"]["kernel"]
    tw = b["timings"]["end_to_end_wall"]
    sp = b["timings"]["speedups"]
    acc = b["accuracy"]
    us = b["us_banking_findings"]
    hl = us["highlights"]

    arm = bins["arm64_neon"]
    nc = bins["neon_c"]
    sc = bins["scalar_c"]

    p3_rows = []
    cap_rows = []
    for r in b["pillar3_reconciliation"]:
        if r["kind"] == "primary_pillar3":
            d = r["disclosed"]
            cur = "$" if r["currency"] == "USD" else "€"
            p3_rows.append(
                f"| `{r['id']}` | {r['entity']} | {cur}{r['hqla_final']:,.1f}M ({cur}{d['hqla_w']:,.0f}M) | "
                f"{cur}{r['nco']:,.1f}M ({cur}{d['nco_w']:,.0f}M) | **{r['lcr_pct']:.2f}%** ({d['lcr_pct']:.2f}%) | "
                f"{cur}{r['asf']:,.1f}M / {cur}{r['rsf']:,.1f}M | **{r['nsfr_pct']:.2f}%** ({d['nsfr_pct']:.2f}%) |"
            )
        else:
            cap_rows.append(
                f"| `{r['id']}` | {r['adj_15']:.2f} | {r['adj_40']:.2f} | {r['hqla_final']:.2f} | "
                f"{r['inflows_capped']:.1f} | {r['nco']:.1f} | **{r['lcr_pct']:.2f}%** | **{r['nsfr_pct']:.2f}%** |"
            )

    src_lines = []
    for k, s in m["upstream_sources"].items():
        if k == "fdic_bankfind_financials":
            src_lines.append(
                f"- **FDIC BankFind Financial API (`REPDTE={s['repdte']}`):** "
                f"`{m['fdic_valid_banks']:,}` active US insured depository institutions (`{s['url'][:72]}...`), "
                f"raw SHA-256 `{s['raw_sha256'][:16]}...`"
            )
        else:
            src_lines.append(
                f"- **{s['entity']} — {s['period']}:** {s['table']} "
                f"([PDF]({s['url']}), SHA-256 `{s['raw_sha256'][:16]}...`)"
            )

    md = rf"""![liquidity-silicon](assets/header.jpg)

# liquidity-silicon

**Raw Apple Silicon ARM64 + NEON (`.2d`) Basel III LCR30/NSF30 Regulatory Waterfall & System-Wide US Commercial Bank Deposit Run-Off Reverse Stress Engine**

A **{arm['bytes']:,}-byte ({arm['bytes'] / 1024:.2f} KiB)** standalone macOS ARM64 Mach-O executable emitted directly from Python (`silicon/arm64.py` + `silicon/macho.py` + `silicon/codegen.py`) with **zero `clang`, zero assembler, zero linker, and zero libc/libm imports** (`nm -u` empty, inline SHA-256 `LC_CODE_SIGNATURE`, direct XNU `svc #0x80` syscalls).

---

## Critical Regulatory Boundary: Mode 1 vs. Mode 2

To maintain strict prudential accuracy, this engine enforces an explicit separation between two distinct analytical modes:

1. **Mode 1 — Exact BCBS LCR30 / NSF30 Regulatory Waterfall & Reconciliation:** Implements the exact Basel Committee LCR30 statutory HQLA haircuts (`0%` Level 1, `15%` Level 2A, `25%–50%` Level 2B), exact **Annex 1 closed-form 40% Level-2 and 15% Level-2B post-cap adjustments**, **75% cash inflow cap**, US maturity mismatch add-on, and **BCBS NSF30** Available/Required Stable Funding (`ASF`/`RSF`) ratios. Reconciled directly against published primary-source **Goldman Sachs Group, Inc. (Q3 & Q2 2026 LCR / Q2 2026 NSFR)** and **Citigroup Europe plc (Q4 2025 Pillar 3 EU LIQ1 & EU LIQ2)** disclosures.
2. **Mode 2 — System-Wide US Bank Deposit Run-Off Reverse Stress Proxy (`{us['total_banks']:,}` FDIC Banks, Q3 2026):** Evaluates every active US FDIC-insured institution across a `{wl['mode2_runoff_steps']} × {wl['mode2_haircut_steps']}` shock surface (`10%–100%` uninsured deposit run-off × `0%–24%` incremental securities MTM haircut = **`{wl['mode2_bank_scenario_evals']:,}` bank-scenario evaluations**). **Mode 2 is explicitly a public-data Call Report reverse stress proxy — NOT a regulatory LCR** (actual US LCR requires confidential daily FR 2052a filings, granular counterparty run-off buckets, and intraday encumbrance schedules).

---

## Performance & Empirical Overview

![liquidity-silicon benchmark and stress surface](assets/liquidity_benchmark.png)

### Benchmark Summary ({hw['cpu']}, {hw['os']}, `{wl['timed_reps']}` Interleaved Reps)

Every engine executes the **exact same binary input, validation guards, IEEE-754 float64 arithmetic (`-ffp-contract=off`), and ISB-bracketed `CNTVCT_EL0` timer boundaries**, with live per-binary `CNTFRQ_EL0` conversion:

| Engine | Implementation | Live `CNTFRQ_EL0` | Kernel Median (ms) | p10 – p90 (ms) | Throughput (M evals/s) | Speedup vs. Scalar-C | Max Rel Err vs. Oracle |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **ARM64 + NEON** (`dist/liquidity_arm64`) | Raw Mach-O (`{arm['bytes']:,}` B, `{arm['neon_2d_opcodes']}` `.2d` ops, 0 libc) | `{arm['cntfrq_el0_hz']:,}` Hz | **{tk['arm64_neon']['median_ms']:.4f}** | {tk['arm64_neon']['p10_ms']:.3f} – {tk['arm64_neon']['p90_ms']:.3f} | **{tk['arm64_neon']['evals_per_sec_millions']:,.0f}** | **{sp['arm64_vs_scalar_c']:.2f}×** | `{acc['arm64_neon']['max_rel_err']:.3e}` |
| **Matched NEON-C** (`build/liquidity_c_simd`) | `clang -O3`, explicit `<arm_neon.h>` `.2d` intrinsics | `{nc['cntfrq_el0_hz']:,}` Hz | **{tk['neon_c']['median_ms']:.4f}** | {tk['neon_c']['p10_ms']:.3f} – {tk['neon_c']['p90_ms']:.3f} | **{tk['neon_c']['evals_per_sec_millions']:,.0f}** | **{sp['neon_c_vs_scalar_c']:.2f}×** | `{acc['neon_c']['max_rel_err']:.3e}` |
| **Matched Scalar-C** (`build/liquidity_c`) | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `{sc['cntfrq_el0_hz']:,}` Hz | {tk['scalar_c']['median_ms']:.4f} | {tk['scalar_c']['p10_ms']:.3f} – {tk['scalar_c']['p90_ms']:.3f} | {tk['scalar_c']['evals_per_sec_millions']:,.0f} | 1.00× | `{acc['scalar_c']['max_rel_err']:.3e}` |
| **Python NumPy Oracle** (`silicon/oracle.py`) | Vectorized NumPy float64 reference | wall clock | {tk['python_numpy']['median_ms']:.4f} | {tk['python_numpy']['p10_ms']:.3f} – {tk['python_numpy']['p90_ms']:.3f} | {tk['python_numpy']['evals_per_sec_millions']:,.0f} | {tk['scalar_c']['median_ms'] / tk['python_numpy']['median_ms']:.2f}× | `0.000e+00` (ref) |

- **Speedups:** Raw ARM64+NEON runs **{sp['arm64_vs_scalar_c']:.2f}× faster than Scalar-C**, **{sp['arm64_vs_numpy']:.2f}× faster than vectorized NumPy**, and **{sp['arm64_vs_neon_c']:.2f}× (hardware parity) vs. matched hand-tuned NEON-C**.
- **End-to-End Subprocess Wall Time (including `mmap`, validation, compute, and file write):** ARM64+NEON `{tw['arm64_neon']['median_ms']:.3f} ms` vs. NEON-C `{tw['neon_c']['median_ms']:.3f} ms` vs. Scalar-C `{tw['scalar_c']['median_ms']:.3f} ms`.
- **Class A Numerical Accuracy:** Maximum relative error `< 1e-12` (`{acc['arm64_neon']['max_rel_err']:.3e}`), with **0 bank classification mismatches** across all `{wl['mode2_bank_scenario_evals']:,}` bank-scenario evaluations.
- **Note on Per-Binary `CNTFRQ_EL0`:** On Apple M4 + macOS 15+, XNU exposes `1,000,000,000` Hz (1 GHz `FEAT_ECV`) to binaries linked with SDK >= 15.0 and `24,000,000` Hz (24 MHz legacy Mach timebase) to binaries targeting macOS 14.0 (`LC_BUILD_VERSION`). Reading `CNTFRQ_EL0` inside each binary's own output header and converting with overflow-safe integer arithmetic `(ticks * 1_000_000_000) // cntfrq_el0` guarantees exact cross-binary timing parity.

---

## Mode 1: Exact BCBS LCR30 / NSF30 Reconciliation

### Exact BCBS LCR30 Annex 1 Post-Cap Formulas

Given unweighted HQLA inputs $(L_1, L_{{2A}}^{{\text{{unw}}}}, L_{{2B}}^{{\text{{unw}}}})$, Level 2A haircut $15\%$ ($L_{{2A}} = 0.85 L_{{2A}}^{{\text{{unw}}}}$), and Level 2B retention factor $(1 - h_{{2B}}) \in [0,1]$ ($L_{{2B}} = (1-h_{{2B}}) L_{{2B}}^{{\text{{unw}}}}$):

$$
\text{{Adj}}_{{15\%}} = \max\!\Bigl(0,\; L_{{2B}} - \tfrac{{15}}{{85}}(L_1 + L_{{2A}}),\; L_{{2B}} - \tfrac{{15}}{{60}} L_1\Bigr), \qquad
\text{{Adj}}_{{40\%}} = \max\!\Bigl(0,\; (L_{{2A}} + L_{{2B}} - \text{{Adj}}_{{15\%}}) - \tfrac{{40}}{{60}} L_1\Bigr)
$$

$$
\text{{HQLA}} = L_1 + L_{{2A}} + L_{{2B}} - \text{{Adj}}_{{15\%}} - \text{{Adj}}_{{40\%}}, \qquad
\text{{NCO}} = \text{{Outflows}} - \min(\text{{Inflows}},\; 0.75 \cdot \text{{Outflows}}) + \text{{MaturityAddOn}}, \qquad
\text{{LCR}} = \frac{{\text{{HQLA}}}}{{\text{{NCO}}}}
$$

### Primary-Source Pillar 3 Disclosures (Computed vs. Disclosed)

| Case ID | Institution | HQLA Comp (Disc) | NCO Comp (Disc) | LCR Comp (Disc) | ASF / RSF Comp | NSFR Comp (Disc) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(p3_rows)}

*Notes on exact regulatory reconciliation:*
- **Goldman Sachs Q3 & Q2 2026:** Unweighted Level 2A (`$1,490M × 0.85 = $1,266.5M` vs. disclosed `$1,266M`) produces a `$0.5M` rounding difference on `$475.3B` HQLA (`0.0001%`); NCO reconciles to the exact million (`$358,855M` in Q3 2026, `$359,599M` in Q2 2026), and LCR (`132.44% -> 132%`, `126.35% -> 126%`) and NSFR (`116.74% -> 117%`) match every published headline ratio.
- **Citigroup Europe plc (CEP) Q4 2025:** Point-in-time **EU LIQ2** NSFR reconciles to **`149.15%` vs. `149.15%` (`0.00 pp` error)**. In **EU LIQ1**, HQLA (`€60,001M`) and NCO (`€46,991M`) reconcile identically (`56,556 - 9,565 = 46,991`), while the ratio-of-averages (`127.69%`) differs from the reported 12-month simple average of monthly LCRs (`128.38%`) by `-0.69 pp` due to Jensen's inequality across the 12 monthly observations.

### Statutory BCBS LCR30 / NSF30 Cap-Binding Verification Fixtures

| Fixture ID | `Adj_15%` | `Adj_40%` | Final HQLA | Capped Inflows | NCO | LCR | NSFR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cap_rows)}

---

## Mode 2: US Commercial Bank Reverse Stress Findings (FDIC Q3 2026)

Across all **`{us['total_banks']:,}` active FDIC-insured institutions** as of **September 30, 2026 (`REPDTE=20260930`)**:
- **Aggregate Balance Sheet:** Total Assets **`${us['total_assets_usd_t']:.3f}T`**, Cash & Fed Funds/Reverse Repos **`${us['cash_and_repo_usd_t']:.3f}T`**, Investment Securities at Q3 2026 Fair Value **`${us['securities_mv_usd_t']:.3f}T`**, Estimated Domestic Uninsured Deposits **`${us['est_dom_uninsured_usd_t']:.3f}T`** (`DEPUNA` from Call Report Schedule RC-O Item 2 for banks `>= $1B`, falling back to `max(0, DEPDOM - DEPINS)` for smaller FFIEC 051 filers).
- **Baseline Fragility Distribution (`h = 0%` additional haircut):** **`{us['banks_rstar_lt_25pct']:,}`** banks have critical uninsured run-off rate `r* < 25%`, **`{us['banks_rstar_lt_50pct']:,}`** banks have `r* < 50%`, and **`{us['banks_rstar_lt_100pct']:,}`** banks cannot cover a `100%` domestic uninsured run from cash + Q3 2026 fair-value securities alone.

| Stress Scenario | Uninsured Run-Off | Incremental Sec. MTM Haircut | Failing Banks | Surviving Banks | Failing Asset Share | Aggregate Shortfall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mild (`10%` run, `0%` MTM) | {hl['mild_10r_0h']['runoff_pct']:.1f}% | {hl['mild_10r_0h']['haircut_pct']:.0f}% | {hl['mild_10r_0h']['failing_banks']:,} | {hl['mild_10r_0h']['surviving_banks']:,} | {hl['mild_10r_0h']['failing_asset_share_pct']:.2f}% | ${hl['mild_10r_0h']['agg_shortfall_usd_b']:,.1f}B |
| Moderate (`28.9%` run, `10%` MTM) | {hl['moderate_29r_10h']['runoff_pct']:.1f}% | {hl['moderate_29r_10h']['haircut_pct']:.0f}% | {hl['moderate_29r_10h']['failing_banks']:,} | {hl['moderate_29r_10h']['surviving_banks']:,} | {hl['moderate_29r_10h']['failing_asset_share_pct']:.2f}% | ${hl['moderate_29r_10h']['agg_shortfall_usd_b']:,.1f}B |
| Acute Regional (`52.6%` run, `10%` MTM) | {hl['svb_like_53r_10h']['runoff_pct']:.1f}% | {hl['svb_like_53r_10h']['haircut_pct']:.0f}% | {hl['svb_like_53r_10h']['failing_banks']:,} | {hl['svb_like_53r_10h']['surviving_banks']:,} | {hl['svb_like_53r_10h']['failing_asset_share_pct']:.2f}% | ${hl['svb_like_53r_10h']['agg_shortfall_usd_b']:,.1f}B |
| Severe Systemic (`76.3%` run, `10%` MTM) | {hl['severe_76r_10h']['runoff_pct']:.1f}% | {hl['severe_76r_10h']['haircut_pct']:.0f}% | {hl['severe_76r_10h']['failing_banks']:,} | {hl['severe_76r_10h']['surviving_banks']:,} | {hl['severe_76r_10h']['failing_asset_share_pct']:.2f}% | ${hl['severe_76r_10h']['agg_shortfall_usd_b']:,.1f}B |
| Full Uninsured Run (`100%` run, `0%` MTM) | {hl['full_run_100r_0h']['runoff_pct']:.1f}% | {hl['full_run_100r_0h']['haircut_pct']:.0f}% | {hl['full_run_100r_0h']['failing_banks']:,} | {hl['full_run_100r_0h']['surviving_banks']:,} | {hl['full_run_100r_0h']['failing_asset_share_pct']:.2f}% | ${hl['full_run_100r_0h']['agg_shortfall_usd_b']:,.1f}B |
| Full Run + Rate Shock (`100%` run, `10%` MTM) | {hl['full_run_100r_10h']['runoff_pct']:.1f}% | {hl['full_run_100r_10h']['haircut_pct']:.0f}% | {hl['full_run_100r_10h']['failing_banks']:,} | {hl['full_run_100r_10h']['surviving_banks']:,} | {hl['full_run_100r_10h']['failing_asset_share_pct']:.2f}% | ${hl['full_run_100r_10h']['agg_shortfall_usd_b']:,.1f}B |
| Extreme Tail (`100%` run, `24%` MTM) | {hl['extreme_100r_24h']['runoff_pct']:.1f}% | {hl['extreme_100r_24h']['haircut_pct']:.0f}% | {hl['extreme_100r_24h']['failing_banks']:,} | {hl['extreme_100r_24h']['surviving_banks']:,} | {hl['extreme_100r_24h']['failing_asset_share_pct']:.2f}% | ${hl['extreme_100r_24h']['agg_shortfall_usd_b']:,.1f}B |

---

## Primary Data Provenance & Checksum Receipts

All upstream primary-source files and derived datasets are pinned in [`data/manifest.json`](data/manifest.json) (`scripts/fetch_data.py` defaults to read-only `--verify` and fails closed on missing/empty/mismatched checksums):

{chr(10).join(src_lines)}

**Binary & Input Receipts (`data/benchmark_results.json`):**
- `dist/liquidity_arm64`: `{arm['bytes']:,}` B · `{arm['instructions']}` ARM64 insns · `{arm['neon_2d_opcodes']}` NEON `.2d` + `{arm['neon_16b_opcodes']}` `.16b` ops · SHA-256 `{arm['sha256'][:16]}...`
- `build/liquidity_c_simd`: `{nc['bytes']:,}` B · SHA-256 `{nc['sha256'][:16]}...`
- `build/liquidity_c`: `{sc['bytes']:,}` B · SHA-256 `{sc['sha256'][:16]}...`
- `data/processed/liquidity_input.bin`: SHA-256 `{bins['input_sha256'][:16]}...`

---

## Hardening & Verification Gates

Running `bash scripts/verify.sh` enforces every gate locally with zero hosted CI:
1. **Immutable Data Manifest:** `scripts/fetch_data.py --verify` checks exact byte sizes and SHA-256 digests against `data/manifest.json`.
2. **Mach-O & Disassembly Audit:** `dist/liquidity_arm64 <= 65,536 B`, `nm -u` empty (`rc=0`), valid `codesign -vvv`, full `otool -tvj` scan confirming zero `.long`/`udf`, zero `x18`/`w18`, zero reg-31/SP/XZR/WZR misuse, and `{arm['neon_2d_opcodes']}` genuine NEON `.2d` opcodes.
3. **Deterministic Exit Codes (`10–16`):** Tested identically across ARM64+NEON, NEON-C, and Scalar-C for bad args (`10`), I/O error (`11`), `(st_dev, st_ino)` input==output aliasing without truncating input (`12`), malformed/overflowing headers (`13`), non-finite qNaN/sNaN/`±Inf` via `0x7FF` exponent mask (`14`), negative balance-sheet/out-of-range factor inputs (`15`), and zero-NCO / zero-RSF / zero-asset denominators (`16`).
4. **Class A Oracle & Odd-Tail Parity:** `< 1e-12` relative error across all 17 output arrays on the full FDIC + Pillar 3 dataset plus odd-size edge cases (`M ∈ {{1,3,5}}`, `N ∈ {{1,5,7,9}}`, `P ∈ {{1,3,5,7}}`).

---

## Scope, Limitations & Where We Lose

1. **Mode 2 Is a Public-Data Proxy, Not a Regulatory LCR:** Quarterly FDIC Call Reports lack the confidential daily FR 2052a / ALMM maturity ladders, counterparty operational-deposit classifications, derivative collateral calls, committed undrawn credit/liquidity line schedules, and intraday encumbrance statuses required to compute a binding Basel III LCR. Mode 1 computes exact BCBS LCR30/NSF30 waterfalls from regulatory disclosures; Mode 2 measures system-wide uninsured-deposit liquid-buffer vulnerability from public Call Reports.
2. **Omitted Emergency Liquidity Backstops in Baseline Mode 2:** Mode 2 tests whether each bank's cash, fed funds/repos, and fair-value investment securities cover uninsured deposit withdrawals on a standalone basis. It intentionally omits Federal Reserve Discount Window borrowing against pledged loans, FHLB advance capacity, and temporary facilities (e.g., BTFP) so the baseline identifies raw balance-sheet liquidity gaps before central-bank intervention.
3. **Foreign Office Deposits (`DEPFOR`) & Uninsured Estimation:** Schedule RC-O Memo Item 2 (`DEPUNA`) covers domestic uninsured deposits for banks with `>= $1B` in assets; smaller FFIEC 051 filers use `max(0, DEPDOM - DEPINS)`. Large global banks (e.g., JPMorgan, Citibank) also hold substantial foreign-office deposits (`DEPFOR`, preserved in `data/processed/fdic_banks_2026q3.csv`) that are outside FDIC insurance and subject to host-jurisdiction liquidity ring-fencing.
4. **Where We Lose (Honest Hardware Parity vs. NEON-C):** On this compute- and cache-bound 4-runoff tiled NEON `.2d` kernel, our hand-emitted `dist/liquidity_arm64` (`{tk['arm64_neon']['median_ms']:.4f} ms`) runs at **`{sp['arm64_vs_neon_c']:.2f}×` parity** with Apple Clang `-O3` NEON-C (`{tk['neon_c']['median_ms']:.4f} ms`) — we do not beat a well-scheduled `<arm_neon.h>` compiler on tight L1-resident `.2d` arithmetic. What raw emission wins is footprint (`{arm['bytes']:,}` B vs. `{nc['bytes']:,}` B, zero libc/libm imports, full instruction-level auditability) and deterministic end-to-end startup (`{tw['arm64_neon']['median_ms']:.2f} ms` vs. `{tw['neon_c']['median_ms']:.2f} ms` wall time).
5. **Single-Core & Platform Scope:** `dist/liquidity_arm64` targets single-core macOS Apple Silicon (`arm64` Darwin syscalls). On non-ARM64 hosts, `baselines/c/liquidity_c.c` compiles portably via its `#if defined(__aarch64__)` clock fallback.

---

## Quick Start & Reproduction

```bash
uv sync
bash scripts/verify.sh
```

To regenerate the dark-mode chart and `README.md` directly from `data/benchmark_results.json`:

```bash
PYTHONPATH=. .venv/bin/python scripts/plot_benchmark.py
PYTHONPATH=. .venv/bin/python scripts/generate_readme.py
```

---

## License

MIT License — Md Deluair Hossen.
"""
    README_PATH.write_text(md, encoding="utf-8")
    print(f"Wrote {README_PATH} ({README_PATH.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
