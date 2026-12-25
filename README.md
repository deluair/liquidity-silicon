![liquidity-silicon](assets/header.jpg)

# liquidity-silicon

**Raw Apple Silicon ARM64 + NEON (`.2d`) Basel III LCR30/LCR40/NSF30 Partial Regulatory Waterfall & System-Wide US Commercial Bank Deposit Run-Off Reverse Stress Engine**

A **16,636-byte (16.25 KiB)** standalone macOS ARM64 Mach-O executable emitted directly from Python (`silicon/arm64.py` + `silicon/macho.py` + `silicon/codegen.py`) with **zero `clang`, zero assembler, zero linker, and zero undefined symbol imports** (`nm -u` empty, zero libc/libm function calls, inline SHA-256 `LC_CODE_SIGNATURE`, direct XNU `svc #0x80` syscalls; emits a minimal `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` as required by macOS `dyld`, with zero symbols imported from it).

---

## Critical Regulatory Boundary: Mode 1 vs. Mode 2

To maintain strict prudential accuracy, this engine enforces an explicit separation between two distinct analytical modes:

1. **Mode 1 — Partial BCBS LCR30 / LCR40 / NSF30 Regulatory Waterfall & Disclosure Reconciliation:** Implements the Basel Committee **LCR30.33–39** statutory HQLA haircuts (`0%` Level 1, `15%` Level 2A, `25%–50%` Level 2B) and closed-form **40% Level-2 / 15% Level-2B post-cap adjustment formulas** for pre-unwind adjusted balances, the **75% cash inflow cap (`BCBS LCR40.1` & `LCR40.77`)**, US maturity mismatch add-on, and **BCBS NSF30** Available/Required Stable Funding (`ASF`/`RSF`) ratios. Reconciled against published primary-source **Goldman Sachs Group, Inc. (Q3 & Q2 2026 LCR / Q2 2026 NSFR)** and **Citigroup Europe plc (Q4 2025 Pillar 3 EU LIQ1 & EU LIQ2)** disclosures, plus 6 synthetic cap-binding fixtures. Mode 1 is a **partial regulatory waterfall and disclosure reconciliation**, not a full Basel compliance engine (it does not model the 30-day SFT/collateral-swap unwind under `LCR30.34`/`LCR30.36–37`, and real-bank Pillar 3 disclosures supply several pre-weighted totals and never bind the 40%/15%/75% caps — only the 6 synthetic fixtures bind caps).
2. **Mode 2 — System-Wide US Bank Deposit Run-Off Reverse Stress Proxy (`4,214` FDIC-Insured Banks, Q3 2026):** Evaluates every active **FDIC-insured** US depository institution (`ACTIVE:1 AND INSFDIC:1`, excluding the 70 uninsured NC institutions) across a `20 × 25` shock surface (`10%–100%` uninsured deposit run-off × `0%–24%` incremental securities MTM haircut = **`2,107,000` bank-scenario evaluations**). **Mode 2 is explicitly a public-data Call Report reverse stress proxy — NOT a regulatory LCR** (actual US LCR requires confidential daily FR 2052a filings, granular counterparty run-off buckets, and intraday encumbrance schedules).

---

## Performance & Empirical Overview

![liquidity-silicon benchmark and stress surface](assets/liquidity_benchmark.png)

### Benchmark Summary (Apple M5 Max, macOS 27.3.1, `30` Interleaved Reps)

Every engine executes the **exact same binary input, validation guards, strict IEEE-754 float64 arithmetic (`-ffp-contract=off`), and ISB-bracketed `CNTVCT_EL0` timer boundaries**, with live per-binary `CNTFRQ_EL0` conversion. All three compiled engines (`ARM64 + NEON`, `Fair NEON-C`, and `Matched Scalar-C`) execute the **identical 2D L1D-blocked `(128-bank × 25-haircut × 5-runoff)` kernel** (`31 KiB` tile footprint inside the L1D cache) that hoists both `vb = cash + (1 - h) * sec_mv` and `need = r * unins` out of the innermost loop (35 NEON ops per 10 bank-scenarios, zero inner-loop `fmul`, branchless masking).

| Engine | Implementation | Live `CNTFRQ_EL0` | Kernel Median (ms) | p10 – p90 (ms) | Throughput (G evals/s) | Speedup vs. Scalar-C | Max Rel Err vs. Oracle |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **ARM64 + NEON** (`dist/liquidity_arm64`) | Raw Mach-O (`16,636` B, `144` `.2d` ops, 2D L1D-blocked) | `24,000,000` Hz | **0.4803** | 0.476 – 0.489 | **4.39** | **1.68×** | `6.255e-16` |
| **Fair NEON-C** (`build/liquidity_c_simd`) | `clang -O3 -mcpu=native -ffp-contract=off`, `<arm_neon.h>` `.2d`, 2D L1D-blocked | `1,000,000,000` Hz | **0.4765** | 0.473 – 0.484 | **4.42** | **1.69×** | `6.255e-16` |
| **Matched Scalar-C** (`build/liquidity_c`) | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -ffp-contract=off`, 2D L1D-blocked | `1,000,000,000` Hz | 0.8051 | 0.797 – 0.815 | 2.62 | 1.00× | `2.109e-15` |
| **Python NumPy Oracle** (`silicon/oracle.py`) | Vectorized NumPy float64 reference | wall clock | 6.9195 | 6.864 – 6.980 | 0.30 | 0.12× | `0.000e+00` (ref) |

- **Speedups (Fair-C Parity):** Raw ARM64+NEON runs **1.68× faster than algorithm-matched 2D L1D-blocked Scalar-C**, **14.41× faster than vectorized NumPy**, and **0.99×** (statistical parity) vs. algorithm-matched `-O3 -mcpu=native` Fair NEON-C (live `Fair-C / ARM64` ratio **`0.992×`**).
- **Fair-C Parity Root-Cause Note:** Earlier revisions reported `1.13×` (`1.11×` on M5 Max) because `baselines/c/liquidity_c_simd.c` used an unblocked 4-runoff sweep (`135 KiB` working set, `25×` more `fmul`s in the inner loop) while `dist/liquidity_arm64` used 2D L1D blocking (`128 × 25 × 5`, `31 KiB` tile, zero inner-loop `fmul`). Upgrading both C baselines to the identical 2D L1D-blocked schedule with `restrict` pointers and branchless masking eliminates the algorithmic handicap completely and drops the live ratio from `1.13×` to **`0.992×`**.
- **End-to-End Subprocess Wall Time (including `mmap`, validation, compute, and file write):** ARM64+NEON `2.799 ms` (`p10–p90: 2.395–2.974 ms`) vs. Fair NEON-C `2.834 ms` (`p10–p90: 2.574–3.129 ms`) vs. Scalar-C `3.192 ms` (`p10–p90: 2.874–3.346 ms`).
- **Class A Numerical Accuracy & Direct FP64 Parity:** Maximum relative error vs. NumPy oracle `< 1e-12` (`6.255e-16` across all 17 output arrays, per-bank `r_star` max abs error `0.000e+00`), with **`0` scenario count mismatches** across all `500` scenarios (`2,107,000` evaluations). Direct **ARM64+NEON vs. Fair NEON-C** parity: `max_abs = 0.000e+00`, `max_rel = 0.000e+00` (exact bit-for-bit FP64 agreement across all 17 output arrays).
- **Note on Per-Binary `CNTFRQ_EL0`:** On Apple Silicon + macOS 15+, XNU exposes `1,000,000,000` Hz (1 GHz `FEAT_ECV`) to binaries linked with SDK >= 15.0 and `24,000,000` Hz (24 MHz legacy Mach timebase) to binaries targeting macOS 14.0 (`LC_BUILD_VERSION`). Reading `CNTFRQ_EL0` inside each binary's own output header and converting with overflow-safe integer arithmetic `(ticks * 1_000_000_000) // cntfrq_el0` guarantees exact cross-binary timing parity.

---

## Mode 1: Partial BCBS LCR30 / LCR40 / NSF30 Waterfall & Reconciliation

### BCBS LCR30.33–39 Post-Cap Formulas & LCR40.1/77 Inflow Cap

Given pre-unwind adjusted HQLA inputs $(L_1, L_{2A}^{\text{unw}}, L_{2B}^{\text{unw}})$, Level 2A haircut $15\%$ ($L_{2A} = 0.85 L_{2A}^{\text{unw}}$), and Level 2B retention factor $(1 - h_{2B}) \in [0,1]$ ($L_{2B} = (1-h_{2B}) L_{2B}^{\text{unw}}$; e.g., `0.75` for 25%-haircut RMBS per `LCR30.45(1)` or `0.50` for 50%-haircut corporate debt/equities):

$$
\text{Adj}_{15\%} = \max\!\Bigl(0,\; L_{2B} - \tfrac{15}{85}(L_1 + L_{2A}),\; L_{2B} - \tfrac{15}{60} L_1\Bigr), \qquad
\text{Adj}_{40\%} = \max\!\Bigl(0,\; (L_{2A} + L_{2B} - \text{Adj}_{15\%}) - \tfrac{40}{60} L_1\Bigr)
$$

$$
\text{HQLA} = L_1 + L_{2A} + L_{2B} - \text{Adj}_{15\%} - \text{Adj}_{40\%}, \qquad
\text{NCO} = \text{Outflows} - \min(\text{Inflows},\; 0.75 \cdot \text{Outflows}) + \text{MaturityAddOn}, \qquad
\text{LCR} = \frac{\text{HQLA}}{\text{NCO}}
$$

### Primary-Source Pillar 3 Disclosures (Computed vs. Disclosed, Explicit Period Alignment)

| Case ID | Institution | LCR Period | HQLA Comp (Disc) | NCO Comp (Disc) | LCR Comp (Disc) | NSFR Period | ASF / RSF Comp | NSFR Comp (Disc) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `GS_2026Q3_LCR` | The Goldman Sachs Group, Inc. | Q3 2026 (3M ended 2026-09-30) | $475,273.5M ($475,273M) | $358,855.0M ($358,855M) | **132.44%** (132.00%) | — (Q2 2026 (prior pub., 3M ended 2026-06-30)) | — | — |
| `GS_2026Q2_LCR_NSFR` | The Goldman Sachs Group, Inc. | Q2 2026 (3M ended 2026-06-30) | $454,348.4M ($454,349M) | $359,599.0M ($359,599M) | **126.35%** (126.00%) | Q2 2026 (matched quarter) (pre-excl.†) | $975,037.2M / $771,997.5M | **126.30%**† (117.00%) |
| `CITI_CEP_2025Q4_LIQ1_LIQ2` | Citigroup Europe plc (CEP) | Q4 2025 (12M avg ended 2025-12-31) | €60,001.0M (€60,001M) | €46,991.0M (€46,991M) | **127.69%** (128.38%) | 2025-12-31 (matched EU LIQ2) | €61,567.8M / €41,279.5M | **149.15%** (149.15%) |
| `CITI_CEP_2025Q3_LIQ1` | Citigroup Europe plc (CEP) | Q3 2025 (12M avg ended 2025-09-30) | €59,022.0M (€59,022M) | €45,778.0M (€45,778M) | **128.93%** (129.82%) | — (2025-12-31 (Q4 LIQ2 ref., Q3 not pub.)) | — | — |
| `CITI_CEP_2025Q2_LIQ1` | Citigroup Europe plc (CEP) | Q2 2025 (12M avg ended 2025-06-30) | €56,934.0M (€56,934M) | €43,399.0M (€43,399M) | **131.19%** (132.48%) | — (2025-12-31 (Q4 LIQ2 ref., Q2 not pub.)) | — | — |
| `CITI_CEP_2025Q1_LIQ1` | Citigroup Europe plc (CEP) | Q1 2025 (12M avg ended 2025-03-31) | €55,030.0M (€55,030M) | €41,522.0M (€41,521M) | **132.53%** (133.46%) | — (2025-12-31 (Q4 LIQ2 ref., Q1 not pub.)) | — | — |

*Notes on disclosure reconciliation, pre-weighted inputs, and non-circularity:*
- **Goldman Sachs Q3 & Q2 2026 LCR:** Unweighted Level 2A (`$1,490M × 0.85 = $1,266.5M` vs. disclosed `$1,266M`) produces a `$0.5M` rounding difference on `$475.3B` HQLA (`0.0001%`); NCO reconciles to the exact million (`$358,855M` in Q3 2026, `$359,599M` in Q2 2026), and computed LCR (`132.44% -> 132%`, `126.35% -> 126%`) matches published headline LCR.
- **†Goldman Sachs Q2 2026 NSFR (Inferred Footnote-2 Balancing Plug NOT Injected):** Summing the published Table 12 ASF components (where the `$504,192M` capital/securities line and other lines are already weighted across maturity categories) gives `$975,037.25M` vs. `$771,997.5M` RSF = **`126.30%` pre-exclusion**, against **`117%`** disclosed (`$901,196M / $771,997M`). Table 12 Footnote 2 states that consolidated ASF may differ from the sum of components due to subsidiary excess-ASF transferability limits, but discloses no dollar amount; the `$73,841M` gap (`975,037 - 901,196`) is therefore an **inferred balancing plug** and is intentionally NOT injected into Mode 1 (`asf_sub_excl = 0.0`), so no independent GS NSFR match is claimed. Q3 2026 NSFR was not yet published as of the pinned Q3 2026 LCR filing and is shown as `—` on the Q3 row (the Mode 1 vector carries Q2 2026 NSFR inputs as a positive-RSF placeholder).
- **Citigroup Europe plc (CEP) Q4 2025:** Point-in-time **EU LIQ2** (31 Dec 2025) NSFR reconciles to **`149.15%` vs. `149.15%` (`0.00 pp` error)**, with most wholesale ASF and RSF lines supplied pre-weighted from Table 49. In **EU LIQ1**, the liquidity buffer (`€60,001M` in Q4 2025) is reported as a single post-haircut total (entered in `l1_unw`, so no HQLA haircuts are exercised on Citi); NCO reconciles identically (`56,556 - 9,565 = 46,991`), while the ratio of 12-month averages (`127.69%`) differs from the reported 12-month simple average of monthly LCRs (`128.38%`) by `-0.69 pp` because an average of ratios differs from a ratio of averages whenever the monthly NCO denominator varies across the 12 observations. Only 31 Dec 2025 EU LIQ2 is published in the Q4 2025 report, so Q1–Q3 2025 NSFR cells are marked `—`.
- **Cap-Binding Coverage:** None of the six real-bank Pillar 3 disclosures bind the 40% Level-2 cap, 15% Level-2B cap, or 75% inflow cap; **only the 6 synthetic fixtures below exercise binding caps** (and `BCBS_STRESSED_BREACH` exercises `asf_sub_excl = 50.0`).

### Synthetic BCBS LCR30 / LCR40 / NSF30 Cap-Binding Verification Fixtures

| Fixture ID | Basel Reference | `Adj_15%` | `Adj_40%` | Final HQLA | Capped Inflows | NCO | LCR | NSFR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BCBS_CAP_40_ONLY` | BCBS LCR30.33-39 | 0.00 | 110.00 | 1000.00 | 200.0 | 800.0 | **125.00%** | **110.83%** |
| `BCBS_CAP_15_ONLY` | BCBS LCR30.33-39 | 76.47 | 0.00 | 823.53 | 100.0 | 700.0 | **117.65%** | **118.77%** |
| `BCBS_CAP_BOTH_40_15` | BCBS LCR30.33-39 | 50.00 | 50.00 | 1000.00 | 300.0 | 950.0 | **105.26%** | **107.71%** |
| `BCBS_CAP_25_RMBS_15` | BCBS LCR30.45(1) | 83.82 | 0.00 | 941.18 | 150.0 | 750.0 | **125.49%** | **131.14%** |
| `BCBS_INFLOW_75_CAP` | BCBS LCR40.1/77 | 0.00 | 0.00 | 405.00 | 750.0 | 250.0 | **162.00%** | **116.88%** |
| `BCBS_STRESSED_BREACH` | BCBS LCR30/40 | 75.00 | 215.00 | 500.00 | 1500.0 | 580.0 | **86.21%** | **79.85%** |

---

## Mode 2: US Commercial Bank Reverse Stress Findings (FDIC Q3 2026, Insured Only)

Across all **`4,214` active FDIC-insured US depository institutions** as of **September 30, 2026 (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`)**:
- **Aggregate Balance Sheet:** Total Assets **`$26.771T`**, Cash & Fed Funds/Reverse Repos **`$3.403T`**, Investment Securities **`$5.457T`** (Q3 2026 fair value `SCMV` where positive; book value `SC` fallback for **`18`** insured banks totaling **`$0.130B`**), Estimated Domestic Uninsured Deposits **`$8.854T`**.
- **Uninsured Deposit Input Rule & Fallbacks:** Uses Call Report Schedule RC-O Item 2 (`DEPUNA`) **whenever `DEPUNA > 0`** (`991` banks), falling back to `max(0, DEPDOM - DEPINS)` whenever `DEPUNA` is zero or null — which covers smaller FFIEC 051 filers plus **`71`** insured institutions with `>= $1B` assets totaling **`$25.060B`**. For 1 institution (`STATE STREET BANK&TRUST CO`, CERT `14`), reported `DEPUNA` (`$241.693B`) exceeds `DEPDOM` (`$237.082B`) in the FDIC Call Report and is preserved as reported rather than silently clipped.
- **Baseline Fragility Distribution (`h = 0%` additional haircut):** **`34`** banks have critical uninsured run-off rate `r* < 25%`, **`397`** banks have `r* < 50%`, and **`1,642`** banks cannot cover a `100%` domestic uninsured run from cash + Q3 2026 securities alone.

| Stress Scenario | Uninsured Run-Off | Incremental Sec. MTM Haircut | Failing Banks | Surviving Banks | Failing Asset Share | Aggregate Shortfall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mild (`10%` run, `0%` MTM) | 10.0% | 0% | 1 | 4,213 | 0.02% | $0.2B |
| Moderate (`28.9%` run, `10%` MTM) | 28.9% | 10% | 68 | 4,146 | 0.54% | $2.3B |
| Acute Regional (`52.6%` run, `10%` MTM) | 52.6% | 10% | 526 | 3,688 | 7.79% | $84.7B |
| Severe Systemic (`76.3%` run, `10%` MTM) | 76.3% | 10% | 1,178 | 3,036 | 34.89% | $508.2B |
| Full Uninsured Run (`100%` run, `0%` MTM) | 100.0% | 0% | 1,642 | 2,572 | 41.16% | $1,239.7B |
| Full Run + Rate Shock (`100%` run, `10%` MTM) | 100.0% | 10% | 1,800 | 2,414 | 52.88% | $1,460.4B |
| Extreme Tail (`100%` run, `24%` MTM) | 100.0% | 24% | 2,038 | 2,176 | 71.65% | $1,963.1B |

---

## Primary Data Provenance & Checksum Receipts

All 8 required files (3 processed + 5 raw upstream primary sources) are pinned in [`data/manifest.json`](data/manifest.json). `scripts/fetch_data.py` defaults to read-only `--verify` and **fails closed** if any of the 8 required files, raw checksum metadata fields, or pinned SHA-256 digests are missing or mismatched (or if unlisted stray files appear in `data/raw/`; pass `--processed-only` on a fresh clone without gitignored raw PDFs/JSON):

- **FDIC BankFind Financial API (`REPDTE=20260930`, `ACTIVE:1 AND INSFDIC:1`):** `4,214` active FDIC-insured US depository institutions (`https://api.fdic.gov/banks/financials?filters=ACTIVE:1%20AND%20REPDTE:20260930%20AND%2...`), raw SHA-256 `fb99a0fa66abf988...`
- **The Goldman Sachs Group, Inc. — Three Months Ended September 30, 2026 (Q3 2026):** Table 2 (p. 3 / PDF p. 5) & Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/3q-2026-liquidity-coverage-ratio.pdf), SHA-256 `4d89640e58b56ed5...`)
- **The Goldman Sachs Group, Inc. — Three Months Ended June 30, 2026 (Q2 2026):** Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/2q-2026-liquidity-coverage-ratio.pdf), SHA-256 `e76d8126d5f28c65...`)
- **The Goldman Sachs Group, Inc. — Three Months Ended June 30, 2026 (Q2 2026) & March 31, 2026 (Q1 2026):** Table 1 (p. 3 / PDF p. 5) & Table 12: Net Stable Funding Ratio Summary (pp. 10-11 / PDF pp. 12-13) ([PDF](https://www.goldmansachs.com/investor-relations/financials/other-information/2026/1q-2q-nsfr-2026.pdf), SHA-256 `59381f84a0838c5d...`)
- **Citigroup Europe plc (CEP) — As of 31 December 2025 (Q4 2025):** Table 48: EU LIQ1 (pp. 54-55 / PDF pp. 55-56) & Table 49: EU LIQ2 (p. 56 / PDF p. 57) ([PDF](https://www.citigroup.com/rcs/citigpa/storage/public/cep-pillar-3-disclosures-q4-2025.pdf), SHA-256 `b693e91b1567a180...`)

**Binary & Input Receipts (`data/benchmark_results.json`):**
- `dist/liquidity_arm64`: `16,636` B · `1192` ARM64 insns · `144` NEON `.2d` + `18` `.16b` ops · SHA-256 `b66bd0f4b2d5f260...`
- `build/liquidity_c_simd`: `34,080` B · SHA-256 `502566e2ea2f65fb...`
- `build/liquidity_c`: `34,072` B · SHA-256 `8134f4e1862e23af...`
- `data/processed/liquidity_input.bin`: SHA-256 `870d1a6b4c47356a...`

---

## Hardening & Verification Gates

Running `bash scripts/verify.sh` enforces every gate locally with zero hosted CI and without mutating tracked receipts:
1. **Fail-Closed 8-File Data Manifest:** `scripts/fetch_data.py --verify` enforces the exact 8-file inventory (3 processed + 5 raw upstream), byte sizes, and SHA-256 digests against `data/manifest.json` (`scripts/verify.sh` automatically passes `--processed-only` when gitignored `data/raw/` is absent on a fresh clone).
2. **Mach-O & Disassembly Audit:** `dist/liquidity_arm64 <= 65,536 B`, `nm -u` empty (`rc=0`), valid `codesign -vvv`, full `otool -tvj` scan confirming zero `.long`/`udf`, zero `x18`/`w18`, zero reg-31/SP/XZR/WZR misuse, and `144` genuine NEON `.2d` opcodes.
3. **TOCTOU-Safe Aliasing & Deterministic Exit Codes (`10–16`):** Tested identically across ARM64+NEON, NEON-C, and Scalar-C for bad args (`10`), I/O error (`11`), `(st_dev, st_ino)` aliasing on same path, symlink, and hardlink via `open(O_WRONLY|O_CREAT)` (no `O_TRUNC`) -> `fstat64` -> `ftruncate(fd_out, 0)` without modifying input (`12`), malformed or overflowing headers (`13`), pre- and post-compute non-finite IEEE-754 qNaN/sNaN/`±Inf` rejection including `+Inf` LCR (`1e308 / 0.25`) and asset/shortfall sum overflow (`14`), negative balance-sheet/out-of-range factor inputs (`15`), and zero-NCO / zero-RSF / zero-asset denominators (`16`).
4. **Class A Oracle, Odd-Tail & Artifact Consistency:** `< 1e-12` relative error across all 17 output arrays on the full 4,214-bank + Pillar 3 dataset plus odd-size edge cases (`M ∈ {1,3,5}`, `N ∈ {1,5,7,9}`, `P ∈ {1,3,5,7,11}`), plus `README.md` (`--check`) and chart artifact verification.

---

## Scope, Limitations & Where We Lose

1. **Mode 1 Is a Partial Regulatory Waterfall, Not Full Basel Compliance:** Mode 1 omits the 30-day SFT and collateral-swap unwind required by `BCBS LCR30.34` and `LCR30.36–37` (the 40%/15% cap algebra applies to already-adjusted HQLA balances). Real-bank Pillar 3 disclosures also provide pre-weighted sub-totals (Citi EU LIQ1 liquidity buffer; GS capital/securities ASF and RSF lines) and do not bind the statutory caps; cap-binding behavior is verified via the 6 synthetic fixtures.
2. **Mode 2 Is a Public-Data Proxy, Not a Regulatory LCR:** Quarterly FDIC Call Reports lack confidential daily FR 2052a maturity ladders, counterparty operational-deposit splits, derivative collateral calls, committed undrawn lines, and intraday encumbrance schedules. Mode 2 intentionally omits emergency backstops (Federal Reserve Discount Window, FHLB advances, temporary facilities) to measure standalone balance-sheet liquidity gaps before central-bank intervention.
3. **Foreign Office Deposits (`DEPFOR`) & Uninsured Proxy Limits:** `DEPUNA` covers domestic uninsured deposits only; large global banks also hold foreign-office deposits (`DEPFOR`, preserved in `data/processed/fdic_banks_2026q3.csv`) outside FDIC insurance. Fallback substitutions (`18` book-value securities banks; `71` large banks using `DEPDOM - DEPINS`) are tracked in `data/manifest.json`.
4. **Where We Lose (Portability & Algorithmic Equivalence):** An earlier revision compared the 2D L1D-blocked `(128 × 25 × 5)` ARM64 kernel against an unblocked 4-runoff `NEON-C` baseline, producing an artificial `1.13×` (`1.11×` on M5 Max) speedup solely from redundant inner-loop `fmul`s and a `135 KiB` working set. Once `baselines/c/liquidity_c_simd.c` and `baselines/c/liquidity_c.c` were upgraded to the exact same 2D L1D-blocked `(128 × 25 × 5)` schedule under Apple Clang `-O3 -mcpu=native -ffp-contract=off`, **Fair NEON-C matches or slightly edges out raw ARM64+NEON (`0.992×`, bit-for-bit identical `0.000e+00` FP64 diff)** by folding all five `need_blk` tile pointers into immediate-offset loads (`[x3, #0..#0x1000]`) and post-increment loads. End-to-end subprocess wall times overlap across `p10–p90` (`2.39–2.97 ms` vs. `2.57–3.13 ms`). Furthermore, `dist/liquidity_arm64` targets single-core macOS Apple Silicon (`arm64` Darwin syscalls); on non-ARM64 hosts, `baselines/c/liquidity_c.c` compiles portably via its `#if defined(__aarch64__)` clock fallback.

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

> **Empirical Verdict (liquidity-silicon):** **No speedup edge (`0.99×` vs algorithm-matched Fair NEON-C / LLVM) — use Rust / C with explicit NEON intrinsics.** Once the earlier 4-runoff unblocked NEON-C handicap is eliminated and both engines execute the identical 2D L1D-blocked `(128 × 25 × 5)` schedule under strict IEEE-754 `-O3 -mcpu=native -ffp-contract=off`, Apple Clang matches or slightly edges out raw ARM64+NEON (4.39 vs 4.42 G evals/s; direct FP64 diff `max_abs=0.000e+00`, `max_rel=0.000e+00`). Pure raw ARM64 machine code delivers a `16,636` B (`16.25` KiB) zero-import binary, whereas Rust/C + NEON intrinsics delivers equal-or-better throughput with compile-time memory safety, `x86_64`/Linux portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Matched Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Basel III LCR/NSFR 2D-Tiled Reverse Stress (4.39 G evals/s)`) | **`0.4803 ms`** (`1.00×`) | **`0.4765 ms`** (**`0.992×`**) | `0.8051 ms` (`1.68×`) | 6.9195 ms (`14.4×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`16,636 B`**, `144` `.2d` + `18` `.16b` ops, **`0` libc/libm imports** | `34,080 B` (`clang`/LLVM; same backend as `rustc`) | `34,072 B` (`libSystem`, zero `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — Md Deluair Hossen.
