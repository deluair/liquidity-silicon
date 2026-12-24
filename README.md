![liquidity-silicon](assets/header.jpg)

# liquidity-silicon

**Raw Apple Silicon ARM64 + NEON (`.2d`) Basel III LCR30/NSF30 Regulatory Waterfall & System-Wide US Commercial Bank Deposit Run-Off Reverse Stress Engine**

A **16,636-byte (16.25 KiB)** standalone macOS ARM64 Mach-O executable emitted directly from Python (`silicon/arm64.py` + `silicon/macho.py` + `silicon/codegen.py`) with **zero `clang`, zero assembler, zero linker, and zero libc/libm imports** (`nm -u` empty, inline SHA-256 `LC_CODE_SIGNATURE`, direct XNU `svc #0x80` syscalls).

---

## Critical Regulatory Boundary: Mode 1 vs. Mode 2

To maintain strict prudential accuracy, this engine enforces an explicit separation between two distinct analytical modes:

1. **Mode 1 — Exact BCBS LCR30 / NSF30 Regulatory Waterfall & Reconciliation:** Implements the exact Basel Committee LCR30 statutory HQLA haircuts (`0%` Level 1, `15%` Level 2A, `25%–50%` Level 2B), exact **Annex 1 closed-form 40% Level-2 and 15% Level-2B post-cap adjustments**, **75% cash inflow cap**, US maturity mismatch add-on, and **BCBS NSF30** Available/Required Stable Funding (`ASF`/`RSF`) ratios. Reconciled directly against published primary-source **Goldman Sachs Group, Inc. (Q3 & Q2 2026 LCR / Q2 2026 NSFR)** and **Citigroup Europe plc (Q4 2025 Pillar 3 EU LIQ1 & EU LIQ2)** disclosures.
2. **Mode 2 — System-Wide US Bank Deposit Run-Off Reverse Stress Proxy (`4,284` FDIC Banks, Q3 2026):** Evaluates every active US FDIC-insured institution across a `20 × 25` shock surface (`10%–100%` uninsured deposit run-off × `0%–24%` incremental securities MTM haircut = **`2,142,000` bank-scenario evaluations**). **Mode 2 is explicitly a public-data Call Report reverse stress proxy — NOT a regulatory LCR** (actual US LCR requires confidential daily FR 2052a filings, granular counterparty run-off buckets, and intraday encumbrance schedules).

---

## Performance & Empirical Overview

![liquidity-silicon benchmark and stress surface](assets/liquidity_benchmark.png)

### Benchmark Summary (Apple M4, macOS 26.7.5, `30` Interleaved Reps)

Every engine executes the **exact same binary input, validation guards, IEEE-754 float64 arithmetic (`-ffp-contract=off`), and ISB-bracketed `CNTVCT_EL0` timer boundaries**, with live per-binary `CNTFRQ_EL0` conversion:

| Engine | Implementation | Live `CNTFRQ_EL0` | Kernel Median (ms) | p10 – p90 (ms) | Throughput (M evals/s) | Speedup vs. Scalar-C | Max Rel Err vs. Oracle |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **ARM64 + NEON** (`dist/liquidity_arm64`) | Raw Mach-O (`16,636` B, `139` `.2d` ops, 0 libc) | `24,000,000` Hz | **0.5910** | 0.579 – 0.594 | **3,624** | **3.23×** | `2.024e-15` |
| **Matched NEON-C** (`build/liquidity_c_simd`) | `clang -O3`, explicit `<arm_neon.h>` `.2d` intrinsics | `1,000,000,000` Hz | **0.5879** | 0.574 – 0.590 | **3,644** | **3.25×** | `2.024e-15` |
| **Matched Scalar-C** (`build/liquidity_c`) | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000,000,000` Hz | 1.9109 | 1.884 – 1.931 | 1,121 | 1.00× | `2.998e-15` |
| **Python NumPy Oracle** (`silicon/oracle.py`) | Vectorized NumPy float64 reference | wall clock | 7.5572 | 7.449 – 7.708 | 283 | 0.25× | `0.000e+00` (ref) |

- **Speedups:** Raw ARM64+NEON runs **3.23× faster than Scalar-C**, **12.79× faster than vectorized NumPy**, and **0.99× (hardware parity) vs. matched hand-tuned NEON-C**.
- **End-to-End Subprocess Wall Time (including `mmap`, validation, compute, and file write):** ARM64+NEON `2.380 ms` vs. NEON-C `2.451 ms` vs. Scalar-C `3.761 ms`.
- **Class A Numerical Accuracy:** Maximum relative error `< 1e-12` (`2.024e-15`), with **0 bank classification mismatches** across all `2,142,000` bank-scenario evaluations.
- **Note on Per-Binary `CNTFRQ_EL0`:** On Apple M4 + macOS 15+, XNU exposes `1,000,000,000` Hz (1 GHz `FEAT_ECV`) to binaries linked with SDK >= 15.0 and `24,000,000` Hz (24 MHz legacy Mach timebase) to binaries targeting macOS 14.0 (`LC_BUILD_VERSION`). Reading `CNTFRQ_EL0` inside each binary's own output header and converting with overflow-safe integer arithmetic `(ticks * 1_000_000_000) // cntfrq_el0` guarantees exact cross-binary timing parity.

---

## Mode 1: Exact BCBS LCR30 / NSF30 Reconciliation

### Exact BCBS LCR30 Annex 1 Post-Cap Formulas

Given unweighted HQLA inputs $(L_1, L_{2A}^{\text{unw}}, L_{2B}^{\text{unw}})$, Level 2A haircut $15\%$ ($L_{2A} = 0.85 L_{2A}^{\text{unw}}$), and Level 2B retention factor $(1 - h_{2B}) \in [0,1]$ ($L_{2B} = (1-h_{2B}) L_{2B}^{\text{unw}}$):

$$
\text{Adj}_{15\%} = \max\!\Bigl(0,\; L_{2B} - \tfrac{15}{85}(L_1 + L_{2A}),\; L_{2B} - \tfrac{15}{60} L_1\Bigr), \qquad
\text{Adj}_{40\%} = \max\!\Bigl(0,\; (L_{2A} + L_{2B} - \text{Adj}_{15\%}) - \tfrac{40}{60} L_1\Bigr)
$$

$$
\text{HQLA} = L_1 + L_{2A} + L_{2B} - \text{Adj}_{15\%} - \text{Adj}_{40\%}, \qquad
\text{NCO} = \text{Outflows} - \min(\text{Inflows},\; 0.75 \cdot \text{Outflows}) + \text{MaturityAddOn}, \qquad
\text{LCR} = \frac{\text{HQLA}}{\text{NCO}}
$$

### Primary-Source Pillar 3 Disclosures (Computed vs. Disclosed)

| Case ID | Institution | HQLA Comp (Disc) | NCO Comp (Disc) | LCR Comp (Disc) | ASF / RSF Comp | NSFR Comp (Disc) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `GS_2026Q3_LCR` | The Goldman Sachs Group, Inc. | $475,273.5M ($475,273M) | $358,855.0M ($358,855M) | **132.44%** (132.00%) | $901,196.2M / $771,997.5M | **116.74%** (117.00%) |
| `GS_2026Q2_LCR_NSFR` | The Goldman Sachs Group, Inc. | $454,348.4M ($454,349M) | $359,599.0M ($359,599M) | **126.35%** (126.00%) | $901,196.2M / $771,997.5M | **116.74%** (117.00%) |
| `CITI_CEP_2025Q4_LIQ1_LIQ2` | Citigroup Europe plc (CEP) | €60,001.0M (€60,001M) | €46,991.0M (€46,991M) | **127.69%** (128.38%) | €61,567.8M / €41,279.5M | **149.15%** (149.15%) |
| `CITI_CEP_2025Q3_LIQ1` | Citigroup Europe plc (CEP) | €59,022.0M (€59,022M) | €45,778.0M (€45,778M) | **128.93%** (129.82%) | €61,567.8M / €41,279.5M | **149.15%** (149.15%) |
| `CITI_CEP_2025Q2_LIQ1` | Citigroup Europe plc (CEP) | €56,934.0M (€56,934M) | €43,399.0M (€43,399M) | **131.19%** (132.48%) | €61,567.8M / €41,279.5M | **149.15%** (149.15%) |
| `CITI_CEP_2025Q1_LIQ1` | Citigroup Europe plc (CEP) | €55,030.0M (€55,030M) | €41,522.0M (€41,521M) | **132.53%** (133.46%) | €61,567.8M / €41,279.5M | **149.15%** (149.15%) |

*Notes on exact regulatory reconciliation:*
- **Goldman Sachs Q3 & Q2 2026:** Unweighted Level 2A (`$1,490M × 0.85 = $1,266.5M` vs. disclosed `$1,266M`) produces a `$0.5M` rounding difference on `$475.3B` HQLA (`0.0001%`); NCO reconciles to the exact million (`$358,855M` in Q3 2026, `$359,599M` in Q2 2026), and LCR (`132.44% -> 132%`, `126.35% -> 126%`) and NSFR (`116.74% -> 117%`) match every published headline ratio.
- **Citigroup Europe plc (CEP) Q4 2025:** Point-in-time **EU LIQ2** NSFR reconciles to **`149.15%` vs. `149.15%` (`0.00 pp` error)**. In **EU LIQ1**, HQLA (`€60,001M`) and NCO (`€46,991M`) reconcile identically (`56,556 - 9,565 = 46,991`), while the ratio-of-averages (`127.69%`) differs from the reported 12-month simple average of monthly LCRs (`128.38%`) by `-0.69 pp` due to Jensen's inequality across the 12 monthly observations.

### Statutory BCBS LCR30 / NSF30 Cap-Binding Verification Fixtures

| Fixture ID | `Adj_15%` | `Adj_40%` | Final HQLA | Capped Inflows | NCO | LCR | NSFR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BCBS_CAP_40_ONLY` | 0.00 | 110.00 | 1000.00 | 200.0 | 800.0 | **125.00%** | **110.83%** |
| `BCBS_CAP_15_ONLY` | 76.47 | 0.00 | 823.53 | 100.0 | 700.0 | **117.65%** | **118.77%** |
| `BCBS_CAP_BOTH_40_15` | 50.00 | 50.00 | 1000.00 | 300.0 | 950.0 | **105.26%** | **107.71%** |
| `BCBS_CAP_25_RMBS_15` | 83.82 | 0.00 | 941.18 | 150.0 | 750.0 | **125.49%** | **131.14%** |
| `BCBS_INFLOW_75_CAP` | 0.00 | 0.00 | 405.00 | 750.0 | 250.0 | **162.00%** | **116.88%** |
| `BCBS_STRESSED_BREACH` | 75.00 | 215.00 | 500.00 | 1500.0 | 580.0 | **86.21%** | **79.85%** |

---

## Mode 2: US Commercial Bank Reverse Stress Findings (FDIC Q3 2026)

Across all **`4,284` active FDIC-insured institutions** as of **September 30, 2026 (`REPDTE=20260930`)**:
- **Aggregate Balance Sheet:** Total Assets **`$26.953T`**, Cash & Fed Funds/Reverse Repos **`$3.473T`**, Investment Securities at Q3 2026 Fair Value **`$5.469T`**, Estimated Domestic Uninsured Deposits **`$8.934T`** (`DEPUNA` from Call Report Schedule RC-O Item 2 for banks `>= $1B`, falling back to `max(0, DEPDOM - DEPINS)` for smaller FFIEC 051 filers).
- **Baseline Fragility Distribution (`h = 0%` additional haircut):** **`36`** banks have critical uninsured run-off rate `r* < 25%`, **`399`** banks have `r* < 50%`, and **`1,647`** banks cannot cover a `100%` domestic uninsured run from cash + Q3 2026 fair-value securities alone.

| Stress Scenario | Uninsured Run-Off | Incremental Sec. MTM Haircut | Failing Banks | Surviving Banks | Failing Asset Share | Aggregate Shortfall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mild (`10%` run, `0%` MTM) | 10.0% | 0% | 2 | 4,282 | 0.02% | $0.2B |
| Moderate (`28.9%` run, `10%` MTM) | 28.9% | 10% | 70 | 4,214 | 0.56% | $2.3B |
| Acute Regional (`52.6%` run, `10%` MTM) | 52.6% | 10% | 528 | 3,756 | 7.76% | $84.8B |
| Severe Systemic (`76.3%` run, `10%` MTM) | 76.3% | 10% | 1,181 | 3,103 | 34.92% | $513.8B |
| Full Uninsured Run (`100%` run, `0%` MTM) | 100.0% | 0% | 1,647 | 2,637 | 41.42% | $1,259.0B |
| Full Run + Rate Shock (`100%` run, `10%` MTM) | 100.0% | 10% | 1,805 | 2,479 | 53.06% | $1,480.4B |
| Extreme Tail (`100%` run, `24%` MTM) | 100.0% | 24% | 2,043 | 2,241 | 71.71% | $1,984.2B |

---

## Primary Data Provenance & Checksum Receipts

All upstream primary-source files and derived datasets are pinned in [`data/manifest.json`](data/manifest.json) (`scripts/fetch_data.py` defaults to read-only `--verify` and fails closed on missing/empty/mismatched checksums):

- **FDIC BankFind Financial API (`REPDTE=20260930`):** `4,284` active US insured depository institutions (`https://api.fdic.gov/banks/financials?filters=ACTIVE:1%20AND%20REPDTE:20...`), raw SHA-256 `f7ee9ba9fb45bab9...`
- **The Goldman Sachs Group, Inc. — Three Months Ended September 30, 2026 (Q3 2026):** Table 2 (p. 3 / PDF p. 5) & Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/3q-2026-liquidity-coverage-ratio.pdf), SHA-256 `4d89640e58b56ed5...`)
- **The Goldman Sachs Group, Inc. — Three Months Ended June 30, 2026 (Q2 2026):** Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/2q-2026-liquidity-coverage-ratio.pdf), SHA-256 `e76d8126d5f28c65...`)
- **The Goldman Sachs Group, Inc. — Three Months Ended June 30, 2026 (Q2 2026) & March 31, 2026 (Q1 2026):** Table 1 (p. 3 / PDF p. 5) & Table 12: Net Stable Funding Ratio Summary (pp. 10-11 / PDF pp. 12-13) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/1q-2q-nsfr-2026.pdf), SHA-256 `59381f84a0838c5d...`)
- **Citigroup Europe plc (CEP) — As of 31 December 2025 (Q4 2025):** Table 48: EU LIQ1 (pp. 54-55 / PDF pp. 55-56) & Table 49: EU LIQ2 (p. 56 / PDF p. 57) ([PDF](https://www.citigroup.com/rcs/citigpa/storage/public/cep-pillar-3-disclosures-q4-2025.pdf), SHA-256 `b693e91b1567a180...`)

**Binary & Input Receipts (`data/benchmark_results.json`):**
- `dist/liquidity_arm64`: `16,636` B · `892` ARM64 insns · `139` NEON `.2d` + `11` `.16b` ops · SHA-256 `352ed4499b31f307...`
- `build/liquidity_c_simd`: `33,840` B · SHA-256 `fae1eaaed1249944...`
- `build/liquidity_c`: `33,832` B · SHA-256 `16a6814491af52d6...`
- `data/processed/liquidity_input.bin`: SHA-256 `9cac7f4df17fd8aa...`

---

## Hardening & Verification Gates

Running `bash scripts/verify.sh` enforces every gate locally with zero hosted CI:
1. **Immutable Data Manifest:** `scripts/fetch_data.py --verify` checks exact byte sizes and SHA-256 digests against `data/manifest.json`.
2. **Mach-O & Disassembly Audit:** `dist/liquidity_arm64 <= 65,536 B`, `nm -u` empty (`rc=0`), valid `codesign -vvv`, full `otool -tvj` scan confirming zero `.long`/`udf`, zero `x18`/`w18`, zero reg-31/SP/XZR/WZR misuse, and `139` genuine NEON `.2d` opcodes.
3. **Deterministic Exit Codes (`10–16`):** Tested identically across ARM64+NEON, NEON-C, and Scalar-C for bad args (`10`), I/O error (`11`), `(st_dev, st_ino)` input==output aliasing without truncating input (`12`), malformed/overflowing headers (`13`), non-finite qNaN/sNaN/`±Inf` via `0x7FF` exponent mask (`14`), negative balance-sheet/out-of-range factor inputs (`15`), and zero-NCO / zero-RSF / zero-asset denominators (`16`).
4. **Class A Oracle & Odd-Tail Parity:** `< 1e-12` relative error across all 17 output arrays on the full FDIC + Pillar 3 dataset plus odd-size edge cases (`M ∈ {1,3,5}`, `N ∈ {1,5,7,9}`, `P ∈ {1,3,5,7}`).

---

## Scope, Limitations & Where We Lose

1. **Mode 2 Is a Public-Data Proxy, Not a Regulatory LCR:** Quarterly FDIC Call Reports lack the confidential daily FR 2052a / ALMM maturity ladders, counterparty operational-deposit classifications, derivative collateral calls, committed undrawn credit/liquidity line schedules, and intraday encumbrance statuses required to compute a binding Basel III LCR. Mode 1 computes exact BCBS LCR30/NSF30 waterfalls from regulatory disclosures; Mode 2 measures system-wide uninsured-deposit liquid-buffer vulnerability from public Call Reports.
2. **Omitted Emergency Liquidity Backstops in Baseline Mode 2:** Mode 2 tests whether each bank's cash, fed funds/repos, and fair-value investment securities cover uninsured deposit withdrawals on a standalone basis. It intentionally omits Federal Reserve Discount Window borrowing against pledged loans, FHLB advance capacity, and temporary facilities (e.g., BTFP) so the baseline identifies raw balance-sheet liquidity gaps before central-bank intervention.
3. **Foreign Office Deposits (`DEPFOR`) & Uninsured Estimation:** Schedule RC-O Memo Item 2 (`DEPUNA`) covers domestic uninsured deposits for banks with `>= $1B` in assets; smaller FFIEC 051 filers use `max(0, DEPDOM - DEPINS)`. Large global banks (e.g., JPMorgan, Citibank) also hold substantial foreign-office deposits (`DEPFOR`, preserved in `data/processed/fdic_banks_2026q3.csv`) that are outside FDIC insurance and subject to host-jurisdiction liquidity ring-fencing.
4. **Where We Lose (Honest Hardware Parity vs. NEON-C):** On this compute- and cache-bound 4-runoff tiled NEON `.2d` kernel, our hand-emitted `dist/liquidity_arm64` (`0.5910 ms`) runs at **`0.99×` parity** with Apple Clang `-O3` NEON-C (`0.5879 ms`) — we do not beat a well-scheduled `<arm_neon.h>` compiler on tight L1-resident `.2d` arithmetic. What raw emission wins is footprint (`16,636` B vs. `33,840` B, zero libc/libm imports, full instruction-level auditability) and deterministic end-to-end startup (`2.38 ms` vs. `2.45 ms` wall time).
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
