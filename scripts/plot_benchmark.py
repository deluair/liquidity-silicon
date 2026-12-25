#!/usr/bin/env python3
"""Generate publication dark-mode 3-panel benchmark & liquidity figure from data/benchmark_results.json."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from silicon.oracle import read_input_binary, read_output_binary

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data/benchmark_results.json"
INPUT_BIN = REPO_ROOT / "data/processed/liquidity_input.bin"
BIN_ARM64 = REPO_ROOT / "dist/liquidity_arm64"
OUT_PNG = REPO_ROOT / "assets/liquidity_benchmark.png"

BG = "#0D1117"
PANEL = "#161B22"
GRID = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#F59E0B"
CORAL = "#F87171"
PURPLE = "#A78BFA"


def main() -> int:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    inp = read_input_binary(INPUT_BIN)

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "arm64_plot.bin"
        subprocess.run([str(BIN_ARM64), str(INPUT_BIN), str(out_p)], check=True)
        arm_out = read_output_binary(out_p)

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
        }
    )

    fig = plt.figure(figsize=(16.5, 5.8), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.1], wspace=0.28)

    # -------------------------------------------------------------------------
    # Panel A: Kernel Execution Latency & Speedups
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    tk = bench["timings"]["kernel"]
    sp = bench["timings"]["speedups"]
    arm_kib = bench["binaries"]["arm64_neon"]["bytes"] / 1024.0

    labels = [
        f"ARM64+NEON\n({arm_kib:.2f} KiB, 2D L1D)",
        "Fair NEON-C\n(-O3 -mcpu=native)",
        "Scalar-C\n(2D L1D, no-vec)",
        "Python NumPy\n(Oracle)",
    ]
    vals = [
        tk["arm64_neon"]["median_ms"],
        tk["neon_c"]["median_ms"],
        tk["scalar_c"]["median_ms"],
        tk["python_numpy"]["median_ms"],
    ]
    colors = [CYAN, EMERALD, AMBER, PURPLE]
    y_pos = np.arange(len(labels))

    bars = ax1.barh(y_pos, vals, color=colors, height=0.56, edgecolor="none", zorder=3)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color=TEXT, fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Median Kernel Time (ms) — lower is better", color=MUTED, fontsize=9)
    ax1.set_xlim(0, max(vals) * 1.82)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    nc_rel = sp["arm64_vs_neon_c"]
    if nc_rel >= 1.01:
        nc_note = f"{nc_rel:.3f}x slower"
    elif nc_rel <= 0.99:
        nc_note = f"{nc_rel:.3f}x, {1.0 / nc_rel:.2f}x faster"
    else:
        nc_note = f"{nc_rel:.3f}x parity"
    annotations = [
        f"{vals[0]:.3f} ms ({tk['arm64_neon']['evals_per_sec_millions']/1000:.2f} G evals/s)",
        f"{vals[1]:.3f} ms ({nc_note})",
        f"{vals[2]:.3f} ms ({sp['arm64_vs_scalar_c']:.2f}x slower)",
        f"{vals[3]:.3f} ms ({sp['arm64_vs_numpy']:.1f}x slower)",
    ]
    for bar, txt in zip(bars, annotations, strict=True):
        ax1.text(
            bar.get_width() + max(vals) * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=8.3,
            fontweight="bold",
        )

    ax1.set_title(
        f"A. Kernel Latency ({bench['hardware']['cpu']})\n"
        f"{bench['workload']['mode2_bank_scenario_evals']:,} bank-scenarios · {bench['workload']['timed_reps']} interleaved reps",
        color=TEXT,
        fontsize=10.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    # -------------------------------------------------------------------------
    # Panel B: Mode 2 US Commercial Bank 2D Reverse Stress Proxy Heatmap
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    us = bench["us_banking_findings"]
    fail_share_grid = arm_out.failing_asset_share.reshape(inp.n_runoff, inp.n_haircut) * 100.0
    shortfall_grid = arm_out.agg_shortfall_usd_b.reshape(inp.n_runoff, inp.n_haircut)

    # Use pcolormesh(shading="nearest") so every cell center aligns identically with contour(hx, ry)
    hx, ry = np.meshgrid(inp.haircut_grid * 100.0, inp.runoff_grid * 100.0)
    im = ax2.pcolormesh(
        hx,
        ry,
        fail_share_grid,
        shading="nearest",
        cmap="inferno",
        vmin=0.0,
        vmax=75.0,
    )

    cs = ax2.contour(
        hx,
        ry,
        shortfall_grid,
        levels=[100, 500, 1000, 1500],
        colors=["#E6EDF3"],
        linewidths=0.9,
        linestyles="--",
        alpha=0.85,
    )
    ax2.clabel(cs, fmt="$%.0fB", fontsize=8, colors="#E6EDF3", inline=True)
    ax2.set_xlim(float(inp.haircut_grid[0] * 100.0), float(inp.haircut_grid[-1] * 100.0))
    ax2.set_ylim(float(inp.runoff_grid[0] * 100.0), float(inp.runoff_grid[-1] * 100.0))

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label(f"Failing Asset Share (% of ${us['total_assets_usd_t']:.2f}T)", color=MUTED, fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)

    ax2.set_xlabel("Incremental Securities MTM Haircut (%)", color=MUTED, fontsize=9)
    ax2.set_ylabel("Uninsured Deposit Run-Off Rate (%)", color=MUTED, fontsize=9)
    ax2.set_title(
        f"B. Mode 2: US Bank Reverse Stress Proxy (NOT LCR)\n"
        f"{inp.n_banks:,} FDIC-Insured Banks (Q3 2026) · Dashed = Shortfall ($B)",
        color=TEXT,
        fontsize=10.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    # -------------------------------------------------------------------------
    # Panel C: Mode 1 Primary-Source Pillar 3 LCR & NSFR Reconciliation
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    recs = {r["id"]: r for r in bench["pillar3_reconciliation"]}

    gs3 = recs["GS_2026Q3_LCR"]
    gs2 = recs["GS_2026Q2_LCR_NSFR"]
    citi4 = recs["CITI_CEP_2025Q4_LIQ1_LIQ2"]

    cat_labels = [
        "GS Q3 '26\nLCR",
        "GS Q2 '26\nLCR",
        "GS Q2 '26\nNSFR†",
        "Citi Q4 '25\nEU LIQ1*",
        "Citi Q4 '25\nEU LIQ2",
    ]
    computed_vals = [
        gs3["lcr_pct"],
        gs2["lcr_pct"],
        gs2["nsfr_pct"],
        citi4["lcr_pct"],
        citi4["nsfr_pct"],
    ]
    disclosed_vals = [
        gs3["disclosed"]["lcr_pct"],
        gs2["disclosed"]["lcr_pct"],
        gs2["disclosed"]["nsfr_pct"],
        citi4["disclosed"]["lcr_pct"],
        citi4["disclosed"]["nsfr_pct"],
    ]

    x = np.arange(len(cat_labels))
    w = 0.36
    ax3.bar(x - w / 2, computed_vals, width=w, label="ARM64+NEON Engine", color=CYAN, zorder=3)
    ax3.bar(x + w / 2, disclosed_vals, width=w, label="Published Pillar 3", color=AMBER, zorder=3)
    ax3.axhline(100.0, color=CORAL, linestyle=":", linewidth=1.1, zorder=2, label="Basel III 100% Min")

    for xi, cval, dval in zip(x, computed_vals, disclosed_vals, strict=True):
        top_y = max(cval, dval)
        ax3.text(xi, top_y + 9.5, f"{cval:.1f}%", ha="center", va="bottom", fontsize=7.6, color=CYAN, fontweight="bold")
        ax3.text(xi, top_y + 2.0, f"({dval:.1f}%)", ha="center", va="bottom", fontsize=7.1, color=AMBER)

    ax3.set_xticks(x)
    ax3.set_xticklabels(cat_labels, color=TEXT, fontsize=8.3)
    ax3.set_ylabel("Regulatory Ratio (%)", color=MUTED, fontsize=9)
    ax3.set_ylim(0, 208)
    ax3.set_xlim(-0.65, len(cat_labels) - 0.35)
    ax3.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper center", ncol=2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.5)
    ax3.set_title(
        "C. Mode 1: Pillar 3 Reconciliation (Partial Waterfall)\n"
        f"*LIQ1: {citi4['lcr_pct']:.1f}% vs {citi4['disclosed']['lcr_pct']:.1f}% · "
        f"†GS NSFR: {gs2['nsfr_pct']:.1f}% vs {gs2['disclosed']['nsfr_pct']:.0f}%",
        color=TEXT,
        fontsize=8.6,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    fig.suptitle(
        "liquidity-silicon  ·  Raw Apple Silicon ARM64+NEON Basel III LCR30/NSF30 & US Bank Reverse Stress Engine",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.subplots_adjust(top=0.82, bottom=0.14, left=0.115, right=0.985)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
