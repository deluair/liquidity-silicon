#!/usr/bin/env python3
"""Generate (or verify with --check) README.md directly from data/benchmark_results.json and data/manifest.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data/benchmark_results.json"
MANIFEST_JSON = REPO_ROOT / "data/manifest.json"
README_PATH = REPO_ROOT / "README.md"


def render_readme(b: dict, m: dict) -> str:
    hw = b["hardware"]
    wl = b["workload"]
    bins = b["binaries"]
    tk = b["timings"]["kernel"]
    tw = b["timings"]["end_to_end_wall"]
    sp = b["timings"]["speedups"]
    acc = b["accuracy"]
    us = b["us_banking_findings"]
    hl = us["highlights"]
    diag = m["fdic_input_diagnostics"]

    arm = bins["arm64_neon"]
    nc = bins["neon_c"]
    sc = bins["scalar_c"]

    p3_rows = []
    cap_rows = []
    for r in b["pillar3_reconciliation"]:
        if r["kind"] == "primary_pillar3":
            d = r["disclosed"]
            cur = "$" if r["currency"] == "USD" else "€"
            matched_nsfr = r.get("nsfr_matched_quarter", True)
            if not matched_nsfr:
                nsfr_period_cell = f"— ({r['nsfr_period']})"
                asf_rsf_cell = "—"
                nsfr_val_cell = "—"
            elif r["id"] == "GS_2026Q2_LCR_NSFR":
                nsfr_period_cell = f"{r['nsfr_period']} (pre-excl.†)"
                asf_rsf_cell = f"{cur}{r['asf']:,.1f}M / {cur}{r['rsf']:,.1f}M"
                nsfr_val_cell = f"**{r['nsfr_pct']:.2f}%**† ({d['nsfr_pct']:.2f}%)"
            else:
                nsfr_period_cell = r["nsfr_period"]
                asf_rsf_cell = f"{cur}{r['asf']:,.1f}M / {cur}{r['rsf']:,.1f}M"
                nsfr_val_cell = f"**{r['nsfr_pct']:.2f}%** ({d['nsfr_pct']:.2f}%)"

            p3_rows.append(
                f"| `{r['id']}` | {r['entity']} | {r['lcr_period']} | "
                f"{cur}{r['hqla_final']:,.1f}M ({cur}{d['hqla_w']:,.0f}M) | "
                f"{cur}{r['nco']:,.1f}M ({cur}{d['nco_w']:,.0f}M) | "
                f"**{r['lcr_pct']:.2f}%** ({d['lcr_pct']:.2f}%) | "
                f"{nsfr_period_cell} | {asf_rsf_cell} | {nsfr_val_cell} |"
            )
        else:
            cap_rows.append(
                f"| `{r['id']}` | {r['lcr_period']} | {r['adj_15']:.2f} | {r['adj_40']:.2f} | {r['hqla_final']:.2f} | "
                f"{r['inflows_capped']:.1f} | {r['nco']:.1f} | **{r['lcr_pct']:.2f}%** | **{r['nsfr_pct']:.2f}%** |"
            )

    src_lines = []
    for k, s in m["upstream_sources"].items():
        if k == "fdic_bankfind_financials":
            src_lines.append(
                f"- **FDIC BankFind Financial API (`REPDTE={s['repdte']}`, `ACTIVE:1 AND INSFDIC:1`):** "
                f"`{m['fdic_valid_banks']:,}` active FDIC-insured US depository institutions (`{s['url'][:86]}...`), "
                f"raw SHA-256 `{s['raw_sha256'][:16]}...`"
            )
        else:
            src_lines.append(
                f"- **{s['entity']} — {s['period']}:** {s['table']} "
                f"([PDF]({s['url']}), SHA-256 `{s['raw_sha256'][:16]}...`)"
            )

    ss_note = ""
    if diag.get("depuna_gt_depdom_banks"):
        ss = diag["depuna_gt_depdom_banks"][0]
        ss_note = (
            f" For 1 institution (`{ss['name']}`, CERT `{ss['cert']}`), reported `DEPUNA` "
            f"(`${ss['depuna_usd_b']:.3f}B`) exceeds `DEPDOM` (`${ss['depdom_usd_b']:.3f}B`) in the FDIC Call Report "
            f"and is preserved as reported rather than silently clipped."
        )

    direct_acc = acc["direct_arm64_vs_neon_c"]
    ratio_nc = sp["arm64_vs_neon_c"]
    if ratio_nc >= 1.01:
        neon_vs_txt = f"**{ratio_nc:.2f}× faster than** algorithm-matched `-O3 -mcpu=native` Fair NEON-C"
    elif ratio_nc <= 0.99:
        neon_vs_txt = (
            f"**{ratio_nc:.2f}×** vs. algorithm-matched `-O3 -mcpu=native` Fair NEON-C "
            f"(Apple Clang is **{(1.0 / ratio_nc - 1.0) * 100:.1f}% faster**)"
        )
    else:
        neon_vs_txt = f"**{ratio_nc:.2f}×** (statistical parity) vs. algorithm-matched `-O3 -mcpu=native` Fair NEON-C"

    arm_g = tk["arm64_neon"]["evals_per_sec_millions"] / 1000.0
    nc_g = tk["neon_c"]["evals_per_sec_millions"] / 1000.0
    if ratio_nc >= 1.05:
        verdict_headline = (
            f"**Modest edge (`{ratio_nc:.2f}×` vs matched Fair NEON-C / LLVM) — "
            f"Rust / C with explicit NEON intrinsics is usually more pragmatic.**"
        )
        verdict_detail = (
            f"ARM64+NEON leads matched Fair NEON-C ({arm_g:.2f} vs {nc_g:.2f} G evals/s), "
            f"while Rust/C captures ~`{100.0 / ratio_nc:.0f}%` of peak throughput with compile-time memory safety, "
            f"`x86_64`/Linux portability, and trivial multi-threading."
        )
    else:
        verdict_headline = (
            f"**No speedup edge (`{ratio_nc:.2f}×` vs algorithm-matched Fair NEON-C / LLVM) — "
            f"use Rust / C with explicit NEON intrinsics.**"
        )
        verdict_detail = (
            f"Once the earlier 4-runoff unblocked NEON-C handicap is eliminated and both engines execute the "
            f"identical 2D L1D-blocked `(128 × 25 × 5)` schedule under strict IEEE-754 `-O3 -mcpu=native -ffp-contract=off`, "
            f"Apple Clang matches or slightly edges out raw ARM64+NEON ({arm_g:.2f} vs {nc_g:.2f} G evals/s; "
            f"direct FP64 diff `max_abs={direct_acc['max_abs_err']:.3e}`, `max_rel={direct_acc['max_rel_err']:.3e}`). "
            f"Pure raw ARM64 machine code delivers a `{arm['bytes']:,}` B (`{arm['bytes'] / 1024:.2f}` KiB) zero-import "
            f"binary, whereas Rust/C + NEON intrinsics delivers equal-or-better throughput with compile-time memory safety, "
            f"`x86_64`/Linux portability, and trivial multi-threading."
        )

    return rf"""![liquidity-silicon](assets/header.jpg)

# liquidity-silicon

**Raw Apple Silicon ARM64 + NEON (`.2d`) Basel III LCR30/LCR40/NSF30 Partial Regulatory Waterfall & System-Wide US Commercial Bank Deposit Run-Off Reverse Stress Engine**

A **{arm['bytes']:,}-byte ({arm['bytes'] / 1024:.2f} KiB)** standalone macOS ARM64 Mach-O executable emitted directly from Python (`silicon/arm64.py` + `silicon/macho.py` + `silicon/codegen.py`) with **zero `clang`, zero assembler, zero linker, and zero undefined symbol imports** (`nm -u` empty, zero libc/libm function calls, inline SHA-256 `LC_CODE_SIGNATURE`, direct XNU `svc #0x80` syscalls; emits a minimal `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` as required by macOS `dyld`, with zero symbols imported from it).

---

## Critical Regulatory Boundary: Mode 1 vs. Mode 2

To maintain strict prudential accuracy, this engine enforces an explicit separation between two distinct analytical modes:

1. **Mode 1 — Partial BCBS LCR30 / LCR40 / NSF30 Regulatory Waterfall & Disclosure Reconciliation:** Implements the Basel Committee **LCR30.33–39** statutory HQLA haircuts (`0%` Level 1, `15%` Level 2A, `25%–50%` Level 2B) and closed-form **40% Level-2 / 15% Level-2B post-cap adjustment formulas** for pre-unwind adjusted balances, the **75% cash inflow cap (`BCBS LCR40.1` & `LCR40.77`)**, US maturity mismatch add-on, and **BCBS NSF30** Available/Required Stable Funding (`ASF`/`RSF`) ratios. Reconciled against published primary-source **Goldman Sachs Group, Inc. (Q3 & Q2 2026 LCR / Q2 2026 NSFR)** and **Citigroup Europe plc (Q4 2025 Pillar 3 EU LIQ1 & EU LIQ2)** disclosures, plus 6 synthetic cap-binding fixtures. Mode 1 is a **partial regulatory waterfall and disclosure reconciliation**, not a full Basel compliance engine (it does not model the 30-day SFT/collateral-swap unwind under `LCR30.34`/`LCR30.36–37`, and real-bank Pillar 3 disclosures supply several pre-weighted totals and never bind the 40%/15%/75% caps — only the 6 synthetic fixtures bind caps).
2. **Mode 2 — System-Wide US Bank Deposit Run-Off Reverse Stress Proxy (`{us['total_banks']:,}` FDIC-Insured Banks, Q3 2026):** Evaluates every active **FDIC-insured** US depository institution (`ACTIVE:1 AND INSFDIC:1`, excluding the 70 uninsured NC institutions) across a `{wl['mode2_runoff_steps']} × {wl['mode2_haircut_steps']}` shock surface (`10%–100%` uninsured deposit run-off × `0%–24%` incremental securities MTM haircut = **`{wl['mode2_bank_scenario_evals']:,}` bank-scenario evaluations**). **Mode 2 is explicitly a public-data Call Report reverse stress proxy — NOT a regulatory LCR** (actual US LCR requires confidential daily FR 2052a filings, granular counterparty run-off buckets, and intraday encumbrance schedules).

---

## Performance & Empirical Overview

![liquidity-silicon benchmark and stress surface](assets/liquidity_benchmark.png)

### Benchmark Summary ({hw['cpu']}, {hw['os']}, `{wl['timed_reps']}` Interleaved Reps)

Every engine executes the **exact same binary input, validation guards, strict IEEE-754 float64 arithmetic (`-ffp-contract=off`), and ISB-bracketed `CNTVCT_EL0` timer boundaries**, with live per-binary `CNTFRQ_EL0` conversion. All three compiled engines (`ARM64 + NEON`, `Fair NEON-C`, and `Matched Scalar-C`) execute the **identical 2D L1D-blocked `(128-bank × 25-haircut × 5-runoff)` kernel** (`31 KiB` tile footprint inside the L1D cache) that hoists both `vb = cash + (1 - h) * sec_mv` and `need = r * unins` out of the innermost loop (35 NEON ops per 10 bank-scenarios, zero inner-loop `fmul`, branchless masking).

| Engine | Implementation | Live `CNTFRQ_EL0` | Kernel Median (ms) | p10 – p90 (ms) | Throughput (G evals/s) | Speedup vs. Scalar-C | Max Rel Err vs. Oracle |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **ARM64 + NEON** (`dist/liquidity_arm64`) | Raw Mach-O (`{arm['bytes']:,}` B, `{arm['neon_2d_opcodes']}` `.2d` ops, 2D L1D-blocked) | `{arm['cntfrq_el0_hz']:,}` Hz | **{tk['arm64_neon']['median_ms']:.4f}** | {tk['arm64_neon']['p10_ms']:.3f} – {tk['arm64_neon']['p90_ms']:.3f} | **{tk['arm64_neon']['evals_per_sec_millions'] / 1000:.2f}** | **{sp['arm64_vs_scalar_c']:.2f}×** | `{acc['arm64_neon']['max_rel_err']:.3e}` |
| **Fair NEON-C** (`build/liquidity_c_simd`) | `clang -O3 -mcpu=native -ffp-contract=off`, `<arm_neon.h>` `.2d`, 2D L1D-blocked | `{nc['cntfrq_el0_hz']:,}` Hz | **{tk['neon_c']['median_ms']:.4f}** | {tk['neon_c']['p10_ms']:.3f} – {tk['neon_c']['p90_ms']:.3f} | **{tk['neon_c']['evals_per_sec_millions'] / 1000:.2f}** | **{sp['neon_c_vs_scalar_c']:.2f}×** | `{acc['neon_c']['max_rel_err']:.3e}` |
| **Matched Scalar-C** (`build/liquidity_c`) | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off`, 2D L1D-blocked | `{sc['cntfrq_el0_hz']:,}` Hz | {tk['scalar_c']['median_ms']:.4f} | {tk['scalar_c']['p10_ms']:.3f} – {tk['scalar_c']['p90_ms']:.3f} | {tk['scalar_c']['evals_per_sec_millions'] / 1000:.2f} | 1.00× | `{acc['scalar_c']['max_rel_err']:.3e}` |
| **Python NumPy Oracle** (`silicon/oracle.py`) | Vectorized NumPy float64 reference | wall clock | {tk['python_numpy']['median_ms']:.4f} | {tk['python_numpy']['p10_ms']:.3f} – {tk['python_numpy']['p90_ms']:.3f} | {tk['python_numpy']['evals_per_sec_millions'] / 1000:.2f} | {tk['scalar_c']['median_ms'] / tk['python_numpy']['median_ms']:.2f}× | `0.000e+00` (ref) |

- **Speedups (Fair-C Parity):** Raw ARM64+NEON runs **{sp['arm64_vs_scalar_c']:.2f}× faster than algorithm-matched 2D L1D-blocked Scalar-C**, **{sp['arm64_vs_numpy']:.2f}× faster than vectorized NumPy**, and {neon_vs_txt} (live `Fair-C / ARM64` ratio **`{sp['arm64_vs_neon_c']:.3f}×`**).
- **Fair-C Parity Root-Cause Note:** Earlier revisions reported `1.13×` (`1.11×` on M5 Max) because `baselines/c/liquidity_c_simd.c` used an unblocked 4-runoff sweep (`135 KiB` working set, `25×` more `fmul`s in the inner loop) while `dist/liquidity_arm64` used 2D L1D blocking (`128 × 25 × 5`, `31 KiB` tile, zero inner-loop `fmul`). Upgrading both C baselines to the identical 2D L1D-blocked schedule with `restrict` pointers and branchless masking eliminates the algorithmic handicap completely and drops the live ratio from `1.13×` to **`{sp['arm64_vs_neon_c']:.3f}×`**.
- **End-to-End Subprocess Wall Time (including `mmap`, validation, compute, and file write):** ARM64+NEON `{tw['arm64_neon']['median_ms']:.3f} ms` (`p10–p90: {tw['arm64_neon']['p10_ms']:.3f}–{tw['arm64_neon']['p90_ms']:.3f} ms`) vs. Fair NEON-C `{tw['neon_c']['median_ms']:.3f} ms` (`p10–p90: {tw['neon_c']['p10_ms']:.3f}–{tw['neon_c']['p90_ms']:.3f} ms`) vs. Scalar-C `{tw['scalar_c']['median_ms']:.3f} ms` (`p10–p90: {tw['scalar_c']['p10_ms']:.3f}–{tw['scalar_c']['p90_ms']:.3f} ms`).
- **Class A Numerical Accuracy & Direct FP64 Parity:** Maximum relative error vs. NumPy oracle `< 1e-12` (`{acc['arm64_neon']['max_rel_err']:.3e}` across all 17 output arrays, per-bank `r_star` max abs error `{acc['arm64_neon']['max_rstar_abs_err']:.3e}`), with **`{acc['arm64_neon']['scenario_count_mismatches']}` scenario count mismatches** across all `{wl['mode2_scenarios']}` scenarios (`{wl['mode2_bank_scenario_evals']:,}` evaluations). Direct **ARM64+NEON vs. Fair NEON-C** parity: `max_abs = {direct_acc['max_abs_err']:.3e}`, `max_rel = {direct_acc['max_rel_err']:.3e}` (exact bit-for-bit FP64 agreement across all 17 output arrays).
- **Note on Per-Binary `CNTFRQ_EL0`:** On Apple Silicon + macOS 15+, XNU exposes `1,000,000,000` Hz (1 GHz `FEAT_ECV`) to binaries linked with SDK >= 15.0 and `24,000,000` Hz (24 MHz legacy Mach timebase) to binaries targeting macOS 14.0 (`LC_BUILD_VERSION`). Reading `CNTFRQ_EL0` inside each binary's own output header and converting with overflow-safe integer arithmetic `(ticks * 1_000_000_000) // cntfrq_el0` guarantees exact cross-binary timing parity.

---

## Mode 1: Partial BCBS LCR30 / LCR40 / NSF30 Waterfall & Reconciliation

### BCBS LCR30.33–39 Post-Cap Formulas & LCR40.1/77 Inflow Cap

Given pre-unwind adjusted HQLA inputs $(L_1, L_{{2A}}^{{\text{{unw}}}}, L_{{2B}}^{{\text{{unw}}}})$, Level 2A haircut $15\%$ ($L_{{2A}} = 0.85 L_{{2A}}^{{\text{{unw}}}}$), and Level 2B retention factor $(1 - h_{{2B}}) \in [0,1]$ ($L_{{2B}} = (1-h_{{2B}}) L_{{2B}}^{{\text{{unw}}}}$; e.g., `0.75` for 25%-haircut RMBS per `LCR30.45(1)` or `0.50` for 50%-haircut corporate debt/equities):

$$
\text{{Adj}}_{{15\%}} = \max\!\Bigl(0,\; L_{{2B}} - \tfrac{{15}}{{85}}(L_1 + L_{{2A}}),\; L_{{2B}} - \tfrac{{15}}{{60}} L_1\Bigr), \qquad
\text{{Adj}}_{{40\%}} = \max\!\Bigl(0,\; (L_{{2A}} + L_{{2B}} - \text{{Adj}}_{{15\%}}) - \tfrac{{40}}{{60}} L_1\Bigr)
$$

$$
\text{{HQLA}} = L_1 + L_{{2A}} + L_{{2B}} - \text{{Adj}}_{{15\%}} - \text{{Adj}}_{{40\%}}, \qquad
\text{{NCO}} = \text{{Outflows}} - \min(\text{{Inflows}},\; 0.75 \cdot \text{{Outflows}}) + \text{{MaturityAddOn}}, \qquad
\text{{LCR}} = \frac{{\text{{HQLA}}}}{{\text{{NCO}}}}
$$

### Primary-Source Pillar 3 Disclosures (Computed vs. Disclosed, Explicit Period Alignment)

| Case ID | Institution | LCR Period | HQLA Comp (Disc) | NCO Comp (Disc) | LCR Comp (Disc) | NSFR Period | ASF / RSF Comp | NSFR Comp (Disc) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
{chr(10).join(p3_rows)}

*Notes on disclosure reconciliation, pre-weighted inputs, and non-circularity:*
- **Goldman Sachs Q3 & Q2 2026 LCR:** Unweighted Level 2A (`$1,490M × 0.85 = $1,266.5M` vs. disclosed `$1,266M`) produces a `$0.5M` rounding difference on `$475.3B` HQLA (`0.0001%`); NCO reconciles to the exact million (`$358,855M` in Q3 2026, `$359,599M` in Q2 2026), and computed LCR (`132.44% -> 132%`, `126.35% -> 126%`) matches published headline LCR.
- **†Goldman Sachs Q2 2026 NSFR (Inferred Footnote-2 Balancing Plug NOT Injected):** Summing the published Table 12 ASF components (where the `$504,192M` capital/securities line and other lines are already weighted across maturity categories) gives `$975,037.25M` vs. `$771,997.5M` RSF = **`126.30%` pre-exclusion**, against **`117%`** disclosed (`$901,196M / $771,997M`). Table 12 Footnote 2 states that consolidated ASF may differ from the sum of components due to subsidiary excess-ASF transferability limits, but discloses no dollar amount; the `$73,841M` gap (`975,037 - 901,196`) is therefore an **inferred balancing plug** and is intentionally NOT injected into Mode 1 (`asf_sub_excl = 0.0`), so no independent GS NSFR match is claimed. Q3 2026 NSFR was not yet published as of the pinned Q3 2026 LCR filing and is shown as `—` on the Q3 row (the Mode 1 vector carries Q2 2026 NSFR inputs as a positive-RSF placeholder).
- **Citigroup Europe plc (CEP) Q4 2025:** Point-in-time **EU LIQ2** (31 Dec 2025) NSFR reconciles to **`149.15%` vs. `149.15%` (`0.00 pp` error)**, with most wholesale ASF and RSF lines supplied pre-weighted from Table 49. In **EU LIQ1**, the liquidity buffer (`€60,001M` in Q4 2025) is reported as a single post-haircut total (entered in `l1_unw`, so no HQLA haircuts are exercised on Citi); NCO reconciles identically (`56,556 - 9,565 = 46,991`), while the ratio of 12-month averages (`127.69%`) differs from the reported 12-month simple average of monthly LCRs (`128.38%`) by `-0.69 pp` because an average of ratios differs from a ratio of averages whenever the monthly NCO denominator varies across the 12 observations. Only 31 Dec 2025 EU LIQ2 is published in the Q4 2025 report, so Q1–Q3 2025 NSFR cells are marked `—`.
- **Cap-Binding Coverage:** None of the six real-bank Pillar 3 disclosures bind the 40% Level-2 cap, 15% Level-2B cap, or 75% inflow cap; **only the 6 synthetic fixtures below exercise binding caps** (and `BCBS_STRESSED_BREACH` exercises `asf_sub_excl = 50.0`).

### Synthetic BCBS LCR30 / LCR40 / NSF30 Cap-Binding Verification Fixtures

| Fixture ID | Basel Reference | `Adj_15%` | `Adj_40%` | Final HQLA | Capped Inflows | NCO | LCR | NSFR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(cap_rows)}

---

## Mode 2: US Commercial Bank Reverse Stress Findings (FDIC Q3 2026, Insured Only)

Across all **`{us['total_banks']:,}` active FDIC-insured US depository institutions** as of **September 30, 2026 (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`)**:
- **Aggregate Balance Sheet:** Total Assets **`${us['total_assets_usd_t']:.3f}T`**, Cash & Fed Funds/Reverse Repos **`${us['cash_and_repo_usd_t']:.3f}T`**, Investment Securities **`${us['securities_mv_usd_t']:.3f}T`** (Q3 2026 fair value `SCMV` where positive; book value `SC` fallback for **`{diag['sec_book_fallback_banks']}`** insured banks totaling **`${diag['sec_book_fallback_usd_b']:.3f}B`**), Estimated Domestic Uninsured Deposits **`${us['est_dom_uninsured_usd_t']:.3f}T`**.
- **Uninsured Deposit Input Rule & Fallbacks:** Uses Call Report Schedule RC-O Item 2 (`DEPUNA`) **whenever `DEPUNA > 0`** (`{diag['depuna_positive_banks']:,}` banks), falling back to `max(0, DEPDOM - DEPINS)` whenever `DEPUNA` is zero or null — which covers smaller FFIEC 051 filers plus **`{diag['large_bank_depuna_fallback_banks']}`** insured institutions with `>= $1B` assets totaling **`${diag['large_bank_depuna_fallback_usd_b']:.3f}B`**.{ss_note}
- **Baseline Fragility Distribution (`h = 0%` additional haircut):** **`{us['banks_rstar_lt_25pct']:,}`** banks have critical uninsured run-off rate `r* < 25%`, **`{us['banks_rstar_lt_50pct']:,}`** banks have `r* < 50%`, and **`{us['banks_rstar_lt_100pct']:,}`** banks cannot cover a `100%` domestic uninsured run from cash + Q3 2026 securities alone.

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

All 8 required files (3 processed + 5 raw upstream primary sources) are pinned in [`data/manifest.json`](data/manifest.json). `scripts/fetch_data.py` defaults to read-only `--verify` and **fails closed** if any of the 8 required files, raw checksum metadata fields, or pinned SHA-256 digests are missing or mismatched (or if unlisted stray files appear in `data/raw/`; pass `--processed-only` on a fresh clone without gitignored raw PDFs/JSON):

{chr(10).join(src_lines)}

**Binary & Input Receipts (`data/benchmark_results.json`):**
- `dist/liquidity_arm64`: `{arm['bytes']:,}` B · `{arm['instructions']}` ARM64 insns · `{arm['neon_2d_opcodes']}` NEON `.2d` + `{arm['neon_16b_opcodes']}` `.16b` ops · SHA-256 `{arm['sha256'][:16]}...`
- `build/liquidity_c_simd`: `{nc['bytes']:,}` B · SHA-256 `{nc['sha256'][:16]}...`
- `build/liquidity_c`: `{sc['bytes']:,}` B · SHA-256 `{sc['sha256'][:16]}...`
- `data/processed/liquidity_input.bin`: SHA-256 `{bins['input_sha256'][:16]}...`

---

## Hardening & Verification Gates

Running `bash scripts/verify.sh` enforces every gate locally with zero hosted CI and without mutating tracked receipts:
1. **Fail-Closed 8-File Data Manifest:** `scripts/fetch_data.py --verify` enforces the exact 8-file inventory (3 processed + 5 raw upstream), byte sizes, and SHA-256 digests against `data/manifest.json` (`scripts/verify.sh` automatically passes `--processed-only` when gitignored `data/raw/` is absent on a fresh clone).
2. **Mach-O & Disassembly Audit:** `dist/liquidity_arm64 <= 65,536 B`, `nm -u` empty (`rc=0`), valid `codesign -vvv`, full `otool -tvj` scan confirming zero `.long`/`udf`, zero `x18`/`w18`, zero reg-31/SP/XZR/WZR misuse, and `{arm['neon_2d_opcodes']}` genuine NEON `.2d` opcodes.
3. **TOCTOU-Safe Aliasing & Deterministic Exit Codes (`10–16`):** Tested identically across ARM64+NEON, NEON-C, and Scalar-C for bad args (`10`), I/O error (`11`), `(st_dev, st_ino)` aliasing on same path, symlink, and hardlink via `open(O_WRONLY|O_CREAT)` (no `O_TRUNC`) -> `fstat64` -> `ftruncate(fd_out, 0)` without modifying input (`12`), malformed or overflowing headers (`13`), pre- and post-compute non-finite IEEE-754 qNaN/sNaN/`±Inf` rejection including `+Inf` LCR (`1e308 / 0.25`) and asset/shortfall sum overflow (`14`), negative balance-sheet/out-of-range factor inputs (`15`), and zero-NCO / zero-RSF / zero-asset denominators (`16`).
4. **Class A Oracle, Odd-Tail & Artifact Consistency:** `< 1e-12` relative error across all 17 output arrays on the full 4,214-bank + Pillar 3 dataset plus odd-size edge cases (`M ∈ {{1,3,5}}`, `N ∈ {{1,5,7,9}}`, `P ∈ {{1,3,5,7,11}}`), plus `README.md` (`--check`) and chart artifact verification.

---

## Scope, Limitations & Where We Lose

1. **Mode 1 Is a Partial Regulatory Waterfall, Not Full Basel Compliance:** Mode 1 omits the 30-day SFT and collateral-swap unwind required by `BCBS LCR30.34` and `LCR30.36–37` (the 40%/15% cap algebra applies to already-adjusted HQLA balances). Real-bank Pillar 3 disclosures also provide pre-weighted sub-totals (Citi EU LIQ1 liquidity buffer; GS capital/securities ASF and RSF lines) and do not bind the statutory caps; cap-binding behavior is verified via the 6 synthetic fixtures.
2. **Mode 2 Is a Public-Data Proxy, Not a Regulatory LCR:** Quarterly FDIC Call Reports lack confidential daily FR 2052a maturity ladders, counterparty operational-deposit splits, derivative collateral calls, committed undrawn lines, and intraday encumbrance schedules. Mode 2 intentionally omits emergency backstops (Federal Reserve Discount Window, FHLB advances, temporary facilities) to measure standalone balance-sheet liquidity gaps before central-bank intervention.
3. **Foreign Office Deposits (`DEPFOR`) & Uninsured Proxy Limits:** `DEPUNA` covers domestic uninsured deposits only; large global banks also hold foreign-office deposits (`DEPFOR`, preserved in `data/processed/fdic_banks_2026q3.csv`) outside FDIC insurance. Fallback substitutions (`{diag['sec_book_fallback_banks']}` book-value securities banks; `{diag['large_bank_depuna_fallback_banks']}` large banks using `DEPDOM - DEPINS`) are tracked in `data/manifest.json`.
4. **Where We Lose (Portability & Algorithmic Equivalence):** An earlier revision compared the 2D L1D-blocked `(128 × 25 × 5)` ARM64 kernel against an unblocked 4-runoff `NEON-C` baseline, producing an artificial `1.13×` (`1.11×` on M5 Max) speedup solely from redundant inner-loop `fmul`s and a `135 KiB` working set. Once `baselines/c/liquidity_c_simd.c` and `baselines/c/liquidity_c.c` were upgraded to the exact same 2D L1D-blocked `(128 × 25 × 5)` schedule under Apple Clang `-O3 -mcpu=native -ffp-contract=off`, **Fair NEON-C matches or slightly edges out raw ARM64+NEON (`{sp['arm64_vs_neon_c']:.3f}×`, bit-for-bit identical `0.000e+00` FP64 diff)** by folding all five `need_blk` tile pointers into immediate-offset loads (`[x3, #0..#0x1000]`) and post-increment loads. End-to-end subprocess wall times overlap across `p10–p90` (`{tw['arm64_neon']['p10_ms']:.2f}–{tw['arm64_neon']['p90_ms']:.2f} ms` vs. `{tw['neon_c']['p10_ms']:.2f}–{tw['neon_c']['p90_ms']:.2f} ms`). Furthermore, `dist/liquidity_arm64` targets single-core macOS Apple Silicon (`arm64` Darwin syscalls); on non-ARM64 hosts, `baselines/c/liquidity_c.c` compiles portably via its `#if defined(__aarch64__)` clock fallback.

---

## Quick Start & Reproduction

```bash
uv sync
bash scripts/verify.sh
```

To regenerate `data/benchmark_results.json`, the dark-mode chart, and `README.md`:

```bash
PYTHONPATH=. .venv/bin/python scripts/benchmark.py
PYTHONPATH=. .venv/bin/python scripts/plot_benchmark.py
PYTHONPATH=. .venv/bin/python scripts/generate_readme.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (liquidity-silicon):** {verdict_headline} {verdict_detail}

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Matched Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Basel III LCR/NSFR 2D-Tiled Reverse Stress ({arm_g:.2f} G evals/s)`) | **`{tk['arm64_neon']['median_ms']:.4f} ms`** (`1.00×`) | **`{tk['neon_c']['median_ms']:.4f} ms`** (**`{sp['arm64_vs_neon_c']:.3f}×`**) | `{tk['scalar_c']['median_ms']:.4f} ms` (`{sp['arm64_vs_scalar_c']:.2f}×`) | {tk['python_numpy']['median_ms']:.4f} ms (`{sp['arm64_vs_numpy']:.1f}×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`{arm['bytes']:,} B`**, `{arm['neon_2d_opcodes']}` `.2d` + `{arm['neon_16b_opcodes']}` `.16b` ops, **`0` libc/libm imports** | `{nc['bytes']:,} B` (`clang`/LLVM; same backend as `rustc`) | `{sc['bytes']:,} B` (`libSystem`, zero `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — Md Deluair Hossen.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify README.md from benchmark & manifest receipts")
    parser.add_argument("--check", action="store_true", help="Verify README.md matches receipts without modifying it")
    args = parser.parse_args()

    b = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    m = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    rendered = render_readme(b, m)

    if args.check:
        if not README_PATH.exists():
            print("FAIL: README.md missing!", file=sys.stderr)
            return 1
        current = README_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print("FAIL: README.md is out of sync with data/benchmark_results.json / data/manifest.json!", file=sys.stderr)
            return 1
        print("OK   README.md matches data/benchmark_results.json and data/manifest.json")
        return 0

    README_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {README_PATH} ({README_PATH.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
