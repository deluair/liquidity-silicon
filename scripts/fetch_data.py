#!/usr/bin/env python3
"""Fetch, parse, build, and verify primary-source data for liquidity-silicon.

Default mode (`--verify`) is strictly read-only and fails closed if
`data/manifest.json` is missing, empty, or any pinned SHA-256 mismatches.

Modes:
  --verify       (default) Verify data/manifest.json and all tracked file checksums.
  --build-input  Rebuild data/processed/liquidity_input.bin deterministically from
                 tracked CSV/JSON and verify against data/manifest.json.
  --fetch        Download live Q3 2026 FDIC BankFind API financials and official
                 Goldman Sachs (2026 LCR/NSFR) & Citigroup Europe plc (Q4 2025
                 Pillar 3 LIQ1/LIQ2) PDFs, regenerate processed datasets, and
                 write data/manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

FDIC_REPDTE = "20260930"
FDIC_FIELDS = (
    "CERT,NAME,STALP,BKCLASS,INSFDIC,REPDTE,ASSET,CHBAL,FREPO,SC,SCMV,"
    "SCUST,SCAGE,SCUS,SCMTGBK,DEP,DEPDOM,DEPFOR,DEPINS,DEPUNA,DEPUNINS,"
    "FREPP,OTHBRF,EQ,EQTOT"
)
FDIC_BASE_URL = (
    "https://api.fdic.gov/banks/financials"
    f"?filters=ACTIVE:1%20AND%20REPDTE:{FDIC_REPDTE}%20AND%20INSFDIC:1"
    f"&fields={FDIC_FIELDS}&sort_by=CERT&sort_order=ASC"
)

REQUIRED_PROCESSED_FILES = (
    "data/processed/fdic_banks_2026q3.csv",
    "data/processed/pillar3_cases.json",
    "data/processed/liquidity_input.bin",
)
REQUIRED_UPSTREAM_KEYS = (
    "fdic_bankfind_financials",
    "gs_lcr_3q2026",
    "gs_lcr_2q2026",
    "gs_nsfr_1q2q2026",
    "citi_cep_q4_2025",
)

PILLAR3_SOURCES = {
    "gs_lcr_3q2026": {
        "entity": "The Goldman Sachs Group, Inc.",
        "period": "Three Months Ended September 30, 2026 (Q3 2026)",
        "table": "Table 2 (p. 3 / PDF p. 5) & Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9)",
        "url": "https://www.goldmansachs.com/investor-relations/financials/other-information/2026/3q-2026-liquidity-coverage-ratio.pdf",
        "filename": "gs_lcr_3q2026.pdf",
    },
    "gs_lcr_2q2026": {
        "entity": "The Goldman Sachs Group, Inc.",
        "period": "Three Months Ended June 30, 2026 (Q2 2026)",
        "table": "Table 8: Liquidity Coverage Ratio Summary (p. 7 / PDF p. 9)",
        "url": "https://www.goldmansachs.com/investor-relations/financials/other-information/2026/2q-2026-liquidity-coverage-ratio.pdf",
        "filename": "gs_lcr_2q2026.pdf",
    },
    "gs_nsfr_1q2q2026": {
        "entity": "The Goldman Sachs Group, Inc.",
        "period": "Three Months Ended June 30, 2026 (Q2 2026) & March 31, 2026 (Q1 2026)",
        "table": "Table 1 (p. 3 / PDF p. 5) & Table 12: Net Stable Funding Ratio Summary (pp. 10-11 / PDF pp. 12-13)",
        "url": "https://www.goldmansachs.com/investor-relations/financials/other-information/2026/1q-2q-nsfr-2026.pdf",
        "filename": "gs_nsfr_1q2q2026.pdf",
    },
    "citi_cep_q4_2025": {
        "entity": "Citigroup Europe plc (CEP)",
        "period": "As of 31 December 2025 (Q4 2025)",
        "table": "Table 48: EU LIQ1 (pp. 54-55 / PDF pp. 55-56) & Table 49: EU LIQ2 (p. 56 / PDF p. 57)",
        "url": "https://www.citigroup.com/rcs/citigpa/storage/public/cep-pillar-3-disclosures-q4-2025.pdf",
        "filename": "citi_cep_q4_2025.pdf",
    },
}

INPUT_MAGIC = 0x31306C695351494C  # b"LIQSil01" little-endian
N_RUNOFF = 20
N_HAIRCUT = 25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pillar3_cases(raw_hashes: dict[str, str]) -> dict:
    """Construct verified Pillar 3 LIQ1/LIQ2 cases + BCBS LCR30/NSF30 cap-binding fixtures.

    Primary-source figures are drawn from the pinned official PDFs (verified against PDF
    page & table citations and SHA-256 digests). Where disclosures report pre-weighted
    totals (Citi EU LIQ1 liquidity buffer; Goldman Sachs capital/securities ASF and
    aggregated RSF lines), inputs are explicitly documented as pre-weighted. No
    back-solved balancing plugs are injected into Mode 1 inputs.
    """
    cases = [
        # --- Real Primary-Source Pillar 3 / US Regulatory Liquidity Disclosures ---
        {
            "id": "GS_2026Q3_LCR",
            "kind": "primary_pillar3",
            "entity": "The Goldman Sachs Group, Inc.",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "Q3 2026 (3M ended 2026-09-30)",
            "nsfr_period": "Q2 2026 (prior pub., 3M ended 2026-06-30)",
            "nsfr_matched_quarter": False,
            "source_keys": ["gs_lcr_3q2026", "gs_nsfr_1q2q2026"],
            "citation": "GS 3Q2026 LCR Table 8 (PDF p. 9) & GS 1Q-2Q2026 NSFR Table 12 (PDF p. 12)",
            # Exact Table 8 unweighted Eligible HQLA: L1=473,768, L2A=1,490 (15% haircut -> 1,266.5 vs 1,266 rounded),
            # L2B=478 (50% haircut -> 239.0).
            # Using exact unweighted balances verifies haircut application directly.
            "l1_unw": 473768.0,
            "l2a_unw": 1490.0,
            "l2b_unw": 478.0,
            "l2b_keep": 0.50,
            "outflows_w": 634897.0,
            "inflows_w": 289258.0,
            "maturity_addon": 13216.0,
            # GS Q2 2026 NSFR Table 12 (latest published NSFR; Q3 2026 NSFR not yet published):
            # Capital & securities 504,192 (pre-weighted total across maturity buckets in Table 12),
            # Stable retail 95,525 (95% -> 90,748.75 vs 90,749),
            # Less stable retail 143,870 (90% -> 129,483), Operational wholesale 28,901 (50% -> 14,450.5 vs 14,450),
            # Other pre-weighted ASF (brokered 85,279 + other retail 2,028 + other wholesale 143,731 + other liab 5,125 = 236,163).
            # Pre-exclusion ASF sum = 975,037.25 vs Table 12 disclosed total 901,196 (Footnote 2 cites subsidiary
            # transferability limits without disclosing a dollar figure; inferred balancing plug = 73,841).
            # Kept at 0.0 here so Mode 1 does NOT back-solve the disclosed NSFR.
            "asf_100": 504192.0,
            "asf_95": 95525.0,
            "asf_90": 143870.0,
            "asf_50": 28901.0,
            "asf_other_w": 236163.0,
            "asf_sub_excl": 0.0,
            # RSF: HQLA 16,182 + 0%-bucket residual 599 + OpDep 11,825*0.50 (5,912.5 vs 5,912)
            # + Loans&Sec 517,016 + Other 217,126 + Undrawn 303,230*0.05 (15,161.5 vs 15,162)
            "rsf_hqla_w": 16182.0,
            "rsf_50": 11825.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 749903.0,  # 599 + 517,016 + 2,995 + 102,347 + 5,490 + 9,493 + 96,801 + 15,162
            "disclosed": {
                "hqla_w": 475273.0,
                "nco_w": 358855.0,
                "lcr_pct": 132.0,
                "asf_components_sum_w": 975037.0,
                "asf_inferred_fn2_plug_w": 73841.0,
                "asf_w": 901196.0,
                "rsf_w": 771997.0,
                "nsfr_pct": 117.0,
                "nsfr_pre_excl_pct": 126.30,
                "rounding_note": (
                    "Q3 2026 LCR matched; NSFR uses prior published Q2 2026 Table 12 components "
                    "(pre-exclusion 975,037/771,997 = 126.30% vs 117% disclosed; $73,841M inferred Footnote-2 plug not injected)"
                ),
            },
        },
        {
            "id": "GS_2026Q2_LCR_NSFR",
            "kind": "primary_pillar3",
            "entity": "The Goldman Sachs Group, Inc.",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "Q2 2026 (3M ended 2026-06-30)",
            "nsfr_period": "Q2 2026 (matched quarter)",
            "nsfr_matched_quarter": True,
            "source_keys": ["gs_lcr_2q2026", "gs_nsfr_1q2q2026"],
            "citation": "GS 2Q2026 LCR Table 8 (PDF p. 9) & GS 1Q-2Q2026 NSFR Table 12 (PDF p. 12)",
            "l1_unw": 452808.0,
            "l2a_unw": 1674.0,
            "l2b_unw": 235.0,
            "l2b_keep": 0.50,
            "outflows_w": 640943.0,
            "inflows_w": 293655.0,
            "maturity_addon": 12311.0,
            "asf_100": 504192.0,
            "asf_95": 95525.0,
            "asf_90": 143870.0,
            "asf_50": 28901.0,
            "asf_other_w": 236163.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 16182.0,
            "rsf_50": 11825.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 749903.0,
            "disclosed": {
                "hqla_w": 454349.0,
                "nco_w": 359599.0,
                "lcr_pct": 126.0,
                "asf_components_sum_w": 975037.0,
                "asf_inferred_fn2_plug_w": 73841.0,
                "asf_w": 901196.0,
                "rsf_w": 771997.0,
                "nsfr_pct": 117.0,
                "nsfr_pre_excl_pct": 126.30,
                "rounding_note": (
                    "Matched Q2 2026 LCR & NSFR; pre-exclusion NSFR is 975,037/771,997 = 126.30% vs 117% disclosed "
                    "because Table 12 Footnote 2 omits the dollar transferability exclusion ($73,841M inferred balancing plug)"
                ),
            },
        },
        {
            "id": "CITI_CEP_2025Q4_LIQ1_LIQ2",
            "kind": "primary_pillar3",
            "entity": "Citigroup Europe plc (CEP)",
            "currency": "EUR",
            "units": "millions",
            "lcr_period": "Q4 2025 (12M avg ended 2025-12-31)",
            "nsfr_period": "2025-12-31 (matched EU LIQ2)",
            "nsfr_matched_quarter": True,
            "source_keys": ["citi_cep_q4_2025"],
            "citation": "Citigroup Europe plc Pillar 3 Dec 2025 Table 48 EU LIQ1 (PDF pp. 55-56) & Table 49 EU LIQ2 (PDF p. 57)",
            # EU LIQ1 reports a single aggregate post-haircut liquidity buffer (Row 21 = 60,001);
            # entered in l1_unw with l2a_unw = l2b_unw = 0, so Mode 1 exercises no HQLA haircuts on Citi.
            "l1_unw": 60001.0,
            "l2a_unw": 0.0,
            "l2b_unw": 0.0,
            "l2b_keep": 0.50,
            "outflows_w": 56556.0,
            "inflows_w": 9565.0,
            "maturity_addon": 0.0,
            # EU LIQ2 (point-in-time 31 Dec 2025):
            # Own funds 15,506 (100%), Stable retail 1,648 (95% -> 1,565.6 vs 1,565),
            # Less stable retail 4,978 (90% -> 4,480.2 vs 4,481; sum 6,045.8 vs 6,046),
            # Operational wholesale 26,930 (50% -> 13,465.0 exact), Other wholesale pre-weighted 26,551.
            "asf_100": 15506.0,
            "asf_95": 1648.0,
            "asf_90": 4978.0,
            "asf_50": 26930.0,
            "asf_other_w": 26551.0,
            "asf_sub_excl": 0.0,
            # RSF: HQLA 4,043 + OpDep 69*0.50 (34.5 vs 35) + Loans/Sec 29,843 + Other 4,582 + OffBS 2,777
            "rsf_hqla_w": 4043.0,
            "rsf_50": 69.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 37202.0,  # 29,843 + 4,582 + 2,777
            "disclosed": {
                "hqla_w": 60001.0,
                "nco_w": 46991.0,
                "lcr_pct": 128.38,
                "lcr_ratio_of_avg_pct": 127.686153,
                "asf_w": 61568.0,
                "rsf_w": 41280.0,
                "nsfr_pct": 149.15,
                "rounding_note": "EU LIQ1 Row 23 is 12M avg-of-ratios (128.38%) vs ratio-of-averages (127.69%); EU LIQ2 is point-in-time (149.15%)",
            },
        },
        {
            "id": "CITI_CEP_2025Q3_LIQ1",
            "kind": "primary_pillar3",
            "entity": "Citigroup Europe plc (CEP)",
            "currency": "EUR",
            "units": "millions",
            "lcr_period": "Q3 2025 (12M avg ended 2025-09-30)",
            "nsfr_period": "2025-12-31 (Q4 LIQ2 ref., Q3 not pub.)",
            "nsfr_matched_quarter": False,
            "source_keys": ["citi_cep_q4_2025"],
            "citation": "Citigroup Europe plc Pillar 3 Dec 2025 Table 48 EU LIQ1 Sep 2025 col (PDF pp. 55-56)",
            "l1_unw": 59022.0,
            "l2a_unw": 0.0,
            "l2b_unw": 0.0,
            "l2b_keep": 0.50,
            "outflows_w": 55710.0,
            "inflows_w": 9932.0,
            "maturity_addon": 0.0,
            "asf_100": 15506.0,
            "asf_95": 1648.0,
            "asf_90": 4978.0,
            "asf_50": 26930.0,
            "asf_other_w": 26551.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 4043.0,
            "rsf_50": 69.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 37202.0,
            "disclosed": {
                "hqla_w": 59022.0,
                "nco_w": 45778.0,
                "lcr_pct": 129.82,
                "lcr_ratio_of_avg_pct": 128.930928,
                "asf_w": 61568.0,
                "rsf_w": 41280.0,
                "nsfr_pct": 149.15,
                "rounding_note": "EU LIQ1 Sep 2025 rolling 12M column (Q3 LIQ2 not published; carries Dec 2025 LIQ2 ref.)",
            },
        },
        {
            "id": "CITI_CEP_2025Q2_LIQ1",
            "kind": "primary_pillar3",
            "entity": "Citigroup Europe plc (CEP)",
            "currency": "EUR",
            "units": "millions",
            "lcr_period": "Q2 2025 (12M avg ended 2025-06-30)",
            "nsfr_period": "2025-12-31 (Q4 LIQ2 ref., Q2 not pub.)",
            "nsfr_matched_quarter": False,
            "source_keys": ["citi_cep_q4_2025"],
            "citation": "Citigroup Europe plc Pillar 3 Dec 2025 Table 48 EU LIQ1 Jun 2025 col (PDF pp. 55-56)",
            "l1_unw": 56934.0,
            "l2a_unw": 0.0,
            "l2b_unw": 0.0,
            "l2b_keep": 0.50,
            "outflows_w": 53470.0,
            "inflows_w": 10071.0,
            "maturity_addon": 0.0,
            "asf_100": 15506.0,
            "asf_95": 1648.0,
            "asf_90": 4978.0,
            "asf_50": 26930.0,
            "asf_other_w": 26551.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 4043.0,
            "rsf_50": 69.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 37202.0,
            "disclosed": {
                "hqla_w": 56934.0,
                "nco_w": 43399.0,
                "lcr_pct": 132.48,
                "lcr_ratio_of_avg_pct": 131.187355,
                "asf_w": 61568.0,
                "rsf_w": 41280.0,
                "nsfr_pct": 149.15,
                "rounding_note": "EU LIQ1 Jun 2025 rolling 12M column (Q2 LIQ2 not published; carries Dec 2025 LIQ2 ref.)",
            },
        },
        {
            "id": "CITI_CEP_2025Q1_LIQ1",
            "kind": "primary_pillar3",
            "entity": "Citigroup Europe plc (CEP)",
            "currency": "EUR",
            "units": "millions",
            "lcr_period": "Q1 2025 (12M avg ended 2025-03-31)",
            "nsfr_period": "2025-12-31 (Q4 LIQ2 ref., Q1 not pub.)",
            "nsfr_matched_quarter": False,
            "source_keys": ["citi_cep_q4_2025"],
            "citation": "Citigroup Europe plc Pillar 3 Dec 2025 Table 48 EU LIQ1 Mar 2025 col (PDF pp. 55-56)",
            "l1_unw": 55030.0,
            "l2a_unw": 0.0,
            "l2b_unw": 0.0,
            "l2b_keep": 0.50,
            "outflows_w": 50753.0,
            "inflows_w": 9231.0,
            "maturity_addon": 0.0,
            "asf_100": 15506.0,
            "asf_95": 1648.0,
            "asf_90": 4978.0,
            "asf_50": 26930.0,
            "asf_other_w": 26551.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 4043.0,
            "rsf_50": 69.0,
            "rsf_65": 0.0,
            "rsf_85": 0.0,
            "rsf_100_other_w": 37202.0,
            "disclosed": {
                "hqla_w": 55030.0,
                "nco_w": 41521.0,
                "lcr_pct": 133.46,
                "lcr_ratio_of_avg_pct": 132.532152,
                "asf_w": 61568.0,
                "rsf_w": 41280.0,
                "nsfr_pct": 149.15,
                "rounding_note": "EU LIQ1 Mar 2025 rolling 12M column (50,753 - 9,231 = 41,522 vs 41,521 rounding; carries Dec 2025 LIQ2 ref.)",
            },
        },
        # --- Synthetic BCBS LCR30 / LCR40 / NSF30 Statutory Cap-Binding Regulatory Test Fixtures ---
        {
            "id": "BCBS_CAP_40_ONLY",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS LCR30.33/38: 40% Level-2 Cap Binding Only",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR30.33-39",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "BCBS LCR30.33 & LCR30.38-39 (40% Level-2 cap: L2_adj <= (2/3)*L1)",
            "l1_unw": 600.0,
            "l2a_unw": 600.0,  # 0.85 * 600 = 510 -> Adj40 = 510 - 400 = 110 -> HQLA = 1000
            "l2b_unw": 0.0,
            "l2b_keep": 0.50,
            "outflows_w": 1000.0,
            "inflows_w": 200.0,
            "maturity_addon": 0.0,
            "asf_100": 400.0,
            "asf_95": 200.0,
            "asf_90": 200.0,
            "asf_50": 200.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 120.0,
            "rsf_50": 200.0,
            "rsf_65": 400.0,
            "rsf_85": 300.0,
            "rsf_100_other_w": 50.0,
        },
        {
            "id": "BCBS_CAP_15_ONLY",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS LCR30.35/38: 15% Level-2B Cap Binding Only",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR30.33-39",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "BCBS LCR30.35 & LCR30.38-39 (15% Level-2B cap: L2B_adj <= (15/85)*(L1+L2A))",
            "l1_unw": 600.0,
            "l2a_unw": 100.0 / 0.85,  # post-haircut L2A = 100.0
            "l2b_unw": 400.0,         # post-50% haircut L2B = 200.0 -> cap = (15/85)*700 = 123.52941176
            "l2b_keep": 0.50,
            "outflows_w": 800.0,
            "inflows_w": 100.0,
            "maturity_addon": 0.0,
            "asf_100": 350.0,
            "asf_95": 300.0,
            "asf_90": 150.0,
            "asf_50": 200.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 100.0,
            "rsf_50": 100.0,
            "rsf_65": 400.0,
            "rsf_85": 350.0,
            "rsf_100_other_w": 25.0,
        },
        {
            "id": "BCBS_CAP_BOTH_40_15",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS LCR30.38-39: Simultaneous 40% & 15% Caps",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR30.33-39",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "BCBS LCR30.38-39 (L1=600, L2A_post=300, L2B_post=200 -> Adj15=50, Adj40=50, H=1000)",
            "l1_unw": 600.0,
            "l2a_unw": 300.0 / 0.85,
            "l2b_unw": 400.0,
            "l2b_keep": 0.50,
            "outflows_w": 1200.0,
            "inflows_w": 300.0,
            "maturity_addon": 50.0,
            "asf_100": 500.0,
            "asf_95": 250.0,
            "asf_90": 250.0,
            "asf_50": 100.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 140.0,
            "rsf_50": 150.0,
            "rsf_65": 500.0,
            "rsf_85": 400.0,
            "rsf_100_other_w": 60.0,
        },
        {
            "id": "BCBS_CAP_25_RMBS_15",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS LCR30.45(1): 25% RMBS Level-2B with 15% Cap",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR30.45(1)",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "BCBS LCR30.45(1) & LCR30.38-39 (25% RMBS Level 2B haircut -> l2b_keep=0.75)",
            "l1_unw": 600.0,
            "l2a_unw": 200.0 / 0.85,
            "l2b_unw": 300.0,  # 0.75 * 300 = 225 -> cap = (15/85)*800 = 141.17647
            "l2b_keep": 0.75,
            "outflows_w": 900.0,
            "inflows_w": 150.0,
            "maturity_addon": 0.0,
            "asf_100": 450.0,
            "asf_95": 200.0,
            "asf_90": 200.0,
            "asf_50": 150.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 110.0,
            "rsf_50": 100.0,
            "rsf_65": 350.0,
            "rsf_85": 300.0,
            "rsf_100_other_w": 40.0,
        },
        {
            "id": "BCBS_INFLOW_75_CAP",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS LCR40.1 & LCR40.77: 75% Inflow Cap Binding",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR40.1/77",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "BCBS LCR40.1 & LCR40.77 (Inflows capped at 75% of gross outflows -> NCO >= 25% outflows)",
            "l1_unw": 300.0,
            "l2a_unw": 100.0,
            "l2b_unw": 40.0,
            "l2b_keep": 0.50,
            "outflows_w": 1000.0,
            "inflows_w": 950.0,  # Capped at 750.0 -> NCO = 250.0
            "maturity_addon": 0.0,
            "asf_100": 600.0,
            "asf_95": 100.0,
            "asf_90": 100.0,
            "asf_50": 300.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 0.0,
            "rsf_hqla_w": 80.0,
            "rsf_50": 300.0,
            "rsf_65": 200.0,
            "rsf_85": 400.0,
            "rsf_100_other_w": 100.0,
        },
        {
            "id": "BCBS_STRESSED_BREACH",
            "kind": "bcbs_cap_fixture",
            "entity": "BCBS Stress Fixture: Dual Caps + 75% Inflow Cap + Sub-100% Breach",
            "currency": "USD",
            "units": "millions",
            "lcr_period": "BCBS LCR30/40",
            "nsfr_period": "BCBS NSF30",
            "source_keys": [],
            "citation": "Stress fixture testing LCR < 100% and NSFR < 100% under all binding caps (incl. asf_sub_excl)",
            "l1_unw": 300.0,
            "l2a_unw": 400.0,   # post 340
            "l2b_unw": 300.0,   # post 150 -> Adj15 = 150 - 75 = 75, Adj40 = (340+75)-200 = 215 -> H = 500
            "l2b_keep": 0.50,
            "outflows_w": 2000.0,
            "inflows_w": 1800.0,  # capped at 1500 -> NCO = 500 + 80 = 580 -> LCR = 500/580 = 86.21%
            "maturity_addon": 80.0,
            "asf_100": 200.0,
            "asf_95": 100.0,
            "asf_90": 100.0,
            "asf_50": 400.0,
            "asf_other_w": 0.0,
            "asf_sub_excl": 50.0,  # ASF = 200 + 95 + 90 + 200 - 50 = 535
            "rsf_hqla_w": 50.0,
            "rsf_50": 100.0,
            "rsf_65": 200.0,
            "rsf_85": 400.0,
            "rsf_100_other_w": 100.0,  # RSF = 50 + 50 + 130 + 340 + 100 = 670 -> NSFR = 535/670 = 79.85%
        },
    ]

    sources_meta = {}
    for k, meta in PILLAR3_SOURCES.items():
        sources_meta[k] = {**meta, "sha256": raw_hashes.get(k, "")}

    return {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": sources_meta,
        "cases": cases,
    }


def fetch_fdic_rows() -> list[dict]:
    """Download all active FDIC Call Report records for FDIC_REPDTE."""
    rows: list[dict] = []
    offset = 0
    page_size = 1000
    while True:
        url = f"{FDIC_BASE_URL}&limit={page_size}&offset={offset}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "liquidity-silicon/0.1 (research)"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.load(resp)
        batch = [item["data"] for item in payload.get("data", [])]
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def clean_fdic_rows(raw_rows: list[dict]) -> tuple[list[dict], int, dict]:
    """Normalize FDIC BankFind rows (USD thousands -> USD millions) with strict INSFDIC=1 & non-negativity."""
    cleaned: list[dict] = []
    excluded = 0
    sec_book_fb_count = 0
    sec_book_fb_usd_k = 0.0
    depuna_used_count = 0
    large_depuna_fb_count = 0
    large_depuna_fb_usd_k = 0.0
    unins_gt_depdom: list[dict] = []

    for r in raw_rows:
        if int(r.get("INSFDIC") or 0) != 1:
            excluded += 1
            continue
        asset_k = float(r.get("ASSET") or 0.0)
        if asset_k <= 0.0:
            excluded += 1
            continue
        chbal_k = max(0.0, float(r.get("CHBAL") or 0.0))
        frepo_k = max(0.0, float(r.get("FREPO") or 0.0))
        sc_k = max(0.0, float(r.get("SC") or 0.0))
        scmv_raw = r.get("SCMV")
        if scmv_raw is not None and float(scmv_raw) > 0.0:
            scmv_k = max(0.0, float(scmv_raw))
        else:
            scmv_k = sc_k
            if sc_k > 0.0:
                sec_book_fb_count += 1
                sec_book_fb_usd_k += sc_k
        scust_k = max(0.0, float(r.get("SCUST") or 0.0))
        scage_k = max(0.0, float(r.get("SCAGE") or 0.0))
        dep_k = max(0.0, float(r.get("DEP") or 0.0))
        depdom_k = max(0.0, float(r.get("DEPDOM") or 0.0))
        depfor_k = max(0.0, float(r.get("DEPFOR") or 0.0))
        depins_k = max(0.0, float(r.get("DEPINS") or 0.0))
        depuna_raw = float(r.get("DEPUNA") or 0.0)
        # Rule: use Schedule RC-O Item 2 (`DEPUNA`) whenever positive (> 0); otherwise fall back
        # to max(0, DEPDOM - DEPINS) (applies to FFIEC 051 filers and large banks reporting DEPUNA=0/null).
        if depuna_raw > 0.0:
            unins_dom_k = depuna_raw
            depuna_used_count += 1
            if depuna_raw > depdom_k:
                unins_gt_depdom.append(
                    {
                        "cert": int(r["CERT"]),
                        "name": str(r.get("NAME") or "").strip(),
                        "depuna_usd_b": round(depuna_raw / 1e6, 3),
                        "depdom_usd_b": round(depdom_k / 1e6, 3),
                    }
                )
        else:
            unins_dom_k = max(0.0, depdom_k - depins_k)
            if asset_k >= 1_000_000.0 and unins_dom_k > 0.0:
                large_depuna_fb_count += 1
                large_depuna_fb_usd_k += unins_dom_k
        othbrf_k = max(0.0, float(r.get("OTHBRF") or 0.0))
        frepp_k = max(0.0, float(r.get("FREPP") or 0.0))
        eq_k = float(r.get("EQ") or 0.0)

        cleaned.append(
            {
                "cert": int(r["CERT"]),
                "name": str(r.get("NAME") or "").strip(),
                "stalp": str(r.get("STALP") or "").strip(),
                "bkclass": str(r.get("BKCLASS") or "").strip(),
                "repdte": str(r.get("REPDTE") or FDIC_REPDTE),
                "asset_m": round(asset_k / 1000.0, 6),
                "cash_repo_m": round((chbal_k + frepo_k) / 1000.0, 6),
                "sec_book_m": round(sc_k / 1000.0, 6),
                "sec_mv_m": round(scmv_k / 1000.0, 6),
                "sec_ust_m": round(scust_k / 1000.0, 6),
                "sec_age_m": round(scage_k / 1000.0, 6),
                "dep_total_m": round(dep_k / 1000.0, 6),
                "dep_dom_m": round(depdom_k / 1000.0, 6),
                "dep_for_m": round(depfor_k / 1000.0, 6),
                "dep_ins_m": round(depins_k / 1000.0, 6),
                "dep_unins_dom_m": round(unins_dom_k / 1000.0, 6),
                "wholesale_borr_m": round((othbrf_k + frepp_k) / 1000.0, 6),
                "equity_m": round(eq_k / 1000.0, 6),
            }
        )
    cleaned.sort(key=lambda x: x["cert"])
    diagnostics = {
        "sec_book_fallback_banks": sec_book_fb_count,
        "sec_book_fallback_usd_b": round(sec_book_fb_usd_k / 1e6, 3),
        "depuna_positive_banks": depuna_used_count,
        "large_bank_depuna_fallback_banks": large_depuna_fb_count,
        "large_bank_depuna_fallback_usd_b": round(large_depuna_fb_usd_k / 1e6, 3),
        "depuna_gt_depdom_banks": unins_gt_depdom,
    }
    return cleaned, excluded, diagnostics


def write_fdic_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_input_binary(pillar3_path: Path, fdic_csv_path: Path, out_bin_path: Path) -> dict:
    """Deterministically pack Mode 1 Pillar 3 cases + Mode 2 FDIC banks into liquidity_input.bin."""
    p3 = json.loads(pillar3_path.read_text(encoding="utf-8"))
    cases = p3["cases"]
    m = len(cases)

    reg_cols = [
        "l1_unw",
        "l2a_unw",
        "l2b_unw",
        "l2b_keep",
        "outflows_w",
        "inflows_w",
        "maturity_addon",
        "asf_100",
        "asf_95",
        "asf_90",
        "asf_50",
        "asf_other_w",
        "asf_sub_excl",
        "rsf_hqla_w",
        "rsf_50",
        "rsf_65",
        "rsf_85",
        "rsf_100_other_w",
    ]
    reg_arrays = [np.array([float(c[col]) for c in cases], dtype="<f8") for col in reg_cols]

    assets, cash, sec_mv, unins = [], [], [], []
    with fdic_csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assets.append(float(row["asset_m"]))
            cash.append(float(row["cash_repo_m"]))
            sec_mv.append(float(row["sec_mv_m"]))
            unins.append(float(row["dep_unins_dom_m"]))

    n = len(assets)
    runoff_grid = np.linspace(0.10, 1.00, N_RUNOFF, dtype="<f8")
    haircut_grid = np.linspace(0.00, 0.24, N_HAIRCUT, dtype="<f8")

    bank_arrays = [
        np.array(assets, dtype="<f8"),
        np.array(cash, dtype="<f8"),
        np.array(sec_mv, dtype="<f8"),
        np.array(unins, dtype="<f8"),
    ]

    total_f64 = 18 * m + N_RUNOFF + N_HAIRCUT + 4 * n
    expected_bytes = 64 + total_f64 * 8

    header = struct.pack(
        "<8Q",
        INPUT_MAGIC,
        m,
        n,
        N_RUNOFF,
        N_HAIRCUT,
        0,
        expected_bytes,
        0,
    )

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    with out_bin_path.open("wb") as f:
        f.write(header)
        for arr in reg_arrays:
            f.write(arr.tobytes())
        f.write(runoff_grid.tobytes())
        f.write(haircut_grid.tobytes())
        for arr in bank_arrays:
            f.write(arr.tobytes())

    actual_bytes = out_bin_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Binary size mismatch: expected {expected_bytes}, got {actual_bytes}")

    return {
        "n_reg": m,
        "n_banks": n,
        "n_runoff": N_RUNOFF,
        "n_haircut": N_HAIRCUT,
        "bytes": actual_bytes,
        "sha256": sha256_file(out_bin_path),
    }


def do_fetch() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    raw_hashes: dict[str, str] = {}
    for key, meta in PILLAR3_SOURCES.items():
        dst = RAW_DIR / meta["filename"]
        if not dst.exists():
            print(f"[fetch] Downloading {key} from {meta['url']} ...")
            req = urllib.request.Request(
                meta["url"], headers={"User-Agent": "Mozilla/5.0 (compatible; LiquiditySiliconResearch/1.0)"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if data[:5] != b"%PDF-":
                raise RuntimeError(f"Downloaded {key} is not a valid PDF!")
            dst.write_bytes(data)
        raw_hashes[key] = sha256_file(dst)
        print(f"[fetch] {key}: {dst.stat().st_size:,} B  sha256={raw_hashes[key][:16]}...")

    print(f"[fetch] Querying FDIC BankFind API for ACTIVE:1 AND REPDTE:{FDIC_REPDTE} AND INSFDIC:1 ...")
    raw_fdic = fetch_fdic_rows()
    fdic_raw_path = RAW_DIR / f"fdic_bankfind_{FDIC_REPDTE}.json"
    fdic_raw_path.write_text(json.dumps(raw_fdic, sort_keys=True), encoding="utf-8")
    fdic_raw_sha = sha256_file(fdic_raw_path)

    cleaned, excluded, fdic_diag = clean_fdic_rows(raw_fdic)
    fdic_csv_path = PROC_DIR / "fdic_banks_2026q3.csv"
    write_fdic_csv(fdic_csv_path, cleaned)

    p3_payload = build_pillar3_cases(raw_hashes)
    p3_path = PROC_DIR / "pillar3_cases.json"
    p3_path.write_text(json.dumps(p3_payload, indent=2) + "\n", encoding="utf-8")

    bin_path = PROC_DIR / "liquidity_input.bin"
    bin_info = build_input_binary(p3_path, fdic_csv_path, bin_path)

    manifest = {
        "schema_version": 2,
        "fetched_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fdic_repdte": FDIC_REPDTE,
        "fdic_insured_only": True,
        "fdic_total_api_rows": len(raw_fdic),
        "fdic_valid_banks": len(cleaned),
        "fdic_excluded_rows": excluded,
        "fdic_input_diagnostics": fdic_diag,
        "mode1_cases": bin_info["n_reg"],
        "mode2_runoff_steps": N_RUNOFF,
        "mode2_haircut_steps": N_HAIRCUT,
        "mode2_total_bank_scenarios": len(cleaned) * N_RUNOFF * N_HAIRCUT,
        "upstream_sources": {
            "fdic_bankfind_financials": {
                "url": FDIC_BASE_URL,
                "repdte": FDIC_REPDTE,
                "raw_file": f"data/raw/fdic_bankfind_{FDIC_REPDTE}.json",
                "raw_sha256": fdic_raw_sha,
            },
            **{
                k: {
                    "entity": v["entity"],
                    "period": v["period"],
                    "table": v["table"],
                    "url": v["url"],
                    "raw_file": f"data/raw/{v['filename']}",
                    "raw_sha256": raw_hashes[k],
                }
                for k, v in PILLAR3_SOURCES.items()
            },
        },
        "files": {
            "data/processed/fdic_banks_2026q3.csv": {
                "bytes": fdic_csv_path.stat().st_size,
                "sha256": sha256_file(fdic_csv_path),
                "tracked_in_git": True,
            },
            "data/processed/pillar3_cases.json": {
                "bytes": p3_path.stat().st_size,
                "sha256": sha256_file(p3_path),
                "tracked_in_git": True,
            },
            "data/processed/liquidity_input.bin": {
                "bytes": bin_info["bytes"],
                "sha256": bin_info["sha256"],
                "tracked_in_git": False,
                "rebuilt_by": "scripts/fetch_data.py --build-input",
            },
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[fetch] Wrote {MANIFEST_PATH} ({len(cleaned)} banks, {bin_info['n_reg']} Mode 1 cases, {bin_info['bytes']:,} B binary)")
    return 0


def do_build_input() -> int:
    if not MANIFEST_PATH.exists():
        print("ERROR: data/manifest.json missing; run --fetch first.", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    p3_path = PROC_DIR / "pillar3_cases.json"
    fdic_csv_path = PROC_DIR / "fdic_banks_2026q3.csv"
    bin_path = PROC_DIR / "liquidity_input.bin"
    info = build_input_binary(p3_path, fdic_csv_path, bin_path)
    expected = manifest.get("files", {}).get("data/processed/liquidity_input.bin", {})
    if expected.get("sha256") != info["sha256"]:
        print(
            f"ERROR: Rebuilt liquidity_input.bin sha256 mismatch!\n"
            f"  expected: {expected.get('sha256')}\n"
            f"  actual:   {info['sha256']}",
            file=sys.stderr,
        )
        return 1
    print(f"[build-input] Rebuilt {bin_path} ({info['bytes']:,} B) SHA-256 MATCH: {info['sha256'][:16]}...")
    return 0


def do_verify(*, processed_only: bool = False, manifest_path: Path | None = None, repo_root: Path | None = None) -> int:
    m_path = manifest_path or MANIFEST_PATH
    root = repo_root or REPO_ROOT
    if not m_path.exists():
        print(f"FAIL: {m_path} is missing!", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: {m_path} unreadable: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: data/manifest.json has empty 'files' map!", file=sys.stderr)
        return 1

    upstream = manifest.get("upstream_sources")
    if not isinstance(upstream, dict) or len(upstream) == 0:
        print("FAIL: data/manifest.json has empty 'upstream_sources' map!", file=sys.stderr)
        return 1

    ok = True
    # Enforce exact required 3 processed files inventory (fail closed on missing entries)
    for req_rel in REQUIRED_PROCESSED_FILES:
        if req_rel not in files:
            print(f"FAIL: required processed file missing from manifest: {req_rel}", file=sys.stderr)
            ok = False

    # Enforce exact required 5 upstream primary sources inventory (total 8 pinned files)
    for req_key in REQUIRED_UPSTREAM_KEYS:
        if req_key not in upstream:
            print(f"FAIL: required upstream source missing from manifest: {req_key}", file=sys.stderr)
            ok = False

    for rel_path, meta in files.items():
        if not isinstance(meta, dict):
            print(f"FAIL: malformed manifest entry for {rel_path}", file=sys.stderr)
            ok = False
            continue
        p = root / rel_path
        expected_sha = meta.get("sha256", "")
        expected_bytes = meta.get("bytes", -1)
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            print(f"FAIL: invalid sha256 entry for {rel_path}", file=sys.stderr)
            ok = False
            continue
        if not isinstance(expected_bytes, int) or expected_bytes <= 0:
            print(f"FAIL: invalid byte size entry for {rel_path}", file=sys.stderr)
            ok = False
            continue
        if not p.exists():
            if meta.get("tracked_in_git", True):
                print(f"FAIL: missing tracked file {rel_path}", file=sys.stderr)
            else:
                print(f"FAIL: missing derived file {rel_path} (run --build-input)", file=sys.stderr)
            ok = False
            continue
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            print(
                f"FAIL: checksum/size mismatch for {rel_path}\n"
                f"  expected: {expected_bytes} B  {expected_sha}\n"
                f"  actual:   {actual_bytes} B  {actual_sha}",
                file=sys.stderr,
            )
            ok = False
        else:
            print(f"OK   {rel_path} ({actual_bytes:,} B, sha256={actual_sha[:16]}...)")

    # Validate raw upstream metadata unconditionally, and verify all 5 raw files (unless --processed-only)
    pinned_raw_names: set[str] = set()
    for src_key, src in upstream.items():
        if not isinstance(src, dict):
            print(f"FAIL: malformed upstream_sources entry for {src_key}", file=sys.stderr)
            ok = False
            continue
        raw_rel = src.get("raw_file")
        raw_sha = src.get("raw_sha256")
        if not isinstance(raw_rel, str) or not raw_rel or not isinstance(raw_sha, str) or len(raw_sha) != 64:
            print(f"FAIL: incomplete raw checksum metadata for upstream source '{src_key}'", file=sys.stderr)
            ok = False
            continue
        pinned_raw_names.add(Path(raw_rel).name)
        rp = root / raw_rel
        if not rp.exists():
            if processed_only:
                print(f"SKIP {raw_rel} (--processed-only mode; run --fetch for raw primary files)")
                continue
            print(f"FAIL: missing pinned raw primary source {raw_rel} (run --fetch or pass --processed-only)", file=sys.stderr)
            ok = False
            continue
        actual = sha256_file(rp)
        if actual != raw_sha:
            print(f"FAIL: raw upstream {raw_rel} sha256 mismatch!", file=sys.stderr)
            ok = False
        else:
            print(f"OK   {raw_rel} (raw primary source verified, sha256={actual[:16]}...)")

    # Flag any unlisted stray files inside data/raw/ when running full 8-file verification
    raw_dir = root / "data/raw"
    if not processed_only and raw_dir.exists():
        for extra in sorted(raw_dir.iterdir()):
            if extra.is_file() and extra.name not in pinned_raw_names:
                print(f"FAIL: unlisted stray file in data/raw/: {extra.name}", file=sys.stderr)
                ok = False

    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="liquidity-silicon data manager")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true", help="Read-only 8-file manifest verification (default)")
    group.add_argument("--build-input", action="store_true", help="Rebuild binary input from tracked CSV/JSON")
    group.add_argument("--fetch", action="store_true", help="Download primary data and regenerate manifest")
    parser.add_argument(
        "--processed-only",
        action="store_true",
        help="With --verify, verify the 3 processed files and manifest metadata even if gitignored raw files are absent",
    )
    args = parser.parse_args()

    if args.fetch:
        return do_fetch()
    if args.build_input:
        return do_build_input()
    return do_verify(processed_only=args.processed_only)


if __name__ == "__main__":
    raise SystemExit(main())
