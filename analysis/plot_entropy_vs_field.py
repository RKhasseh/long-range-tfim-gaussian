#!/usr/bin/env python3
"""Plot half-chain entropy S_a versus h for representative alpha=2.50 sizes.

Styling follows the supplied publication plotting code: LaTeX/serif text,
a warm-orange -> plum -> blue palette, bold curves and markers, and inward
major ticks.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "alpha_2p50"
SUMMARY_FILE = PROJECT_ROOT / "results" / "tables" / "alpha2p50_fss_full_mx2_summary.csv"
OUTPUT_FILE = PROJECT_ROOT / "results" / "figures" / "entropy_vs_h_alpha2p50.png"

ALPHA = 2.50
L_VALUES = [100, 150, 200, 300, 400, 500, 600, 700, 800, 900]
ONLY_SUCCESSFUL_ROWS = True
XLIM = (1.4, 2.01)
YLIM = (0.35, 1.32)
FONT_SIZE = 22

PROFESSIONAL_L_COLORS = [
    "#D99A1D", "#C45A1A", "#A12B32", "#70224E",
    "#4A3A88", "#3672B2", "#23A7B8",
]
REFERENCE_LINE_COLOR = "#2F6B3C"
CURVE_LINEWIDTH = 2.3
MARKER_SIZE = 7.0
MARKER_EDGEWIDTH = 0.65

mpl.rcParams.update({
    "text.usetex": shutil.which("latex") is not None,
    "font.family": "serif",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": 17,
    "axes.linewidth": 1.7,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
})


def load_hc() -> float:
    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"{SUMMARY_FILE} is missing. Run `python run.py fss` first."
        )
    return float(pd.read_csv(SUMMARY_FILE).iloc[0]["h_c_R2"])


def load_entropy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
    required = {"h", "S_a"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if ONLY_SUCCESSFUL_ROWS and "success" in df.columns:
        df = df[df["success"] == 1].copy()
    df = df[["h", "S_a"]].apply(pd.to_numeric, errors="coerce").dropna().sort_values("h")
    return df["h"].to_numpy(float), df["S_a"].to_numpy(float)


def main() -> None:
    hc = load_hc()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]
    plotted = []

    for k, L in enumerate(L_VALUES):
        path = DATA_ROOT / f"L_{L}" / f"alpha_{ALPHA:.2f}_L_{L}.txt"
        if not path.exists():
            print(f"[warn] skipping L={L}: {path} not found")
            continue
        h, entropy = load_entropy(path)
        color = PROFESSIONAL_L_COLORS[k % len(PROFESSIONAL_L_COLORS)]
        ax.plot(
            h, entropy,
            marker=markers[k % len(markers)], linestyle="-",
            linewidth=CURVE_LINEWIDTH, markersize=MARKER_SIZE,
            color=color, markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=MARKER_EDGEWIDTH,
            label=rf"${L}$", zorder=3,
        )
        plotted.append(L)

    if not plotted:
        raise RuntimeError("No entropy data were plotted")

    ax.axvline(
        x=hc, color=REFERENCE_LINE_COLOR, linestyle="--", linewidth=1.4,
        label=rf"$h_c={hc:.3f},\,\alpha=2.5$", zorder=2,
    )
    ax.set_xlabel(r"$h$", labelpad=10)
    ax.set_ylabel(r"$S^{(1)}$", labelpad=10)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.legend(
        loc="best", frameon=False, fontsize=17, ncol=2,
        handlelength=2.0, handleheight=0.3, markerscale=1.2, columnspacing=0.8,
    )
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plotted L values: {plotted}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
