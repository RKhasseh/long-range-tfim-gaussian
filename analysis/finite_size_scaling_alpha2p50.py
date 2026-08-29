#!/usr/bin/env python3
"""Finite-size scaling for the alpha=2.50 Gaussian-variational dataset.

The analysis uses the full squared magnetization

    <m_x^2> = L^{-2} sum_{i,j} <sigma_i^x sigma_j^x>,

including the exact onsite contribution. No 1/L self-correlation subtraction
is applied.

Procedure
---------
1. For each trial field h, fit
       log <m_x^2> = a - 2(beta/nu) log L
   across all supplied sizes. The maximum R^2 determines h_c.
2. Fix h_c and optimize 1/nu and beta/nu by minimizing the cross-size
   variance of the rescaled curves in the common scaling-variable interval.
3. Save publication-style R^2 diagnostics, the data collapse, CSV tables,
   and a compact text report.

The plotting style follows the supplied alpha=2.50 analysis code: serif/LaTeX
text, strong inward ticks, and a warm-orange -> plum -> blue size palette.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import differential_evolution, minimize_scalar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "alpha_2p50"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

ALPHA = 2.50
L_MIN = 100
L_MAX = 900

R2_H_LEFT = 1.750
R2_H_RIGHT = 1.765
R2_H_POINTS = 1501

COLLAPSE_H_MIN = 1.72
COLLAPSE_H_MAX = 1.80
COLLAPSE_X_POINTS = 180
COLLAPSE_BOUNDS = ((0.35, 2.00), (0.10, 0.21))  # (1/nu, beta/nu)

OUTPUT_PREFIX = "alpha2p50_fss_full_mx2"

PROFESSIONAL_L_COLORS = [
    "#D99A1D", "#D07816", "#C45A1A", "#B63E23", "#A12B32",
    "#87213E", "#70224E", "#5C2A68", "#4A3A88", "#3F55A0",
    "#3672B2", "#2D95C4", "#23A7B8",
]
R2_COLOR = "#174A7E"
FIT_LINE_COLOR = "#C03D2E"
BEST_POINT_COLOR = "#111111"
REFERENCE_LINE_COLOR = "#444444"

mpl.rcParams.update({
    "text.usetex": shutil.which("latex") is not None,
    "font.family": "serif",
    "font.size": 24,
    "axes.labelsize": 24,
    "axes.titlesize": 24,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 18,
    "axes.linewidth": 1.7,
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
})


def size_color_map(sizes: list[int]) -> dict[int, str]:
    sizes = sorted(sizes)
    if len(sizes) <= len(PROFESSIONAL_L_COLORS):
        indices = np.rint(
            np.linspace(0, len(PROFESSIONAL_L_COLORS) - 1, len(sizes))
        ).astype(int)
        colors = [PROFESSIONAL_L_COLORS[i] for i in indices]
    else:
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            "professional_L_palette", PROFESSIONAL_L_COLORS
        )
        colors = [mpl.colors.to_hex(cmap(v)) for v in np.linspace(0, 1, len(sizes))]
    return dict(zip(sizes, colors))


def discover_files() -> dict[int, Path]:
    files: dict[int, Path] = {}
    for path in DATA_ROOT.glob(f"L_*/alpha_{ALPHA:.2f}_L_*.txt"):
        match = re.search(r"_L_(\d+)\.txt$", path.name)
        if match is None:
            continue
        L = int(match.group(1))
        if L_MIN <= L <= L_MAX:
            files[L] = path
    if not files:
        raise FileNotFoundError(f"No alpha={ALPHA:.2f} data found under {DATA_ROOT}")
    return dict(sorted(files.items()))


def read_data(files: dict[int, Path]) -> dict[int, pd.DataFrame]:
    data: dict[int, pd.DataFrame] = {}
    for L, path in files.items():
        df = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
        required = {"h", "Mx2"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if "success" in df.columns:
            df = df[df["success"] == 1].copy()
        clean = (
            df[["h", "Mx2"]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
            .sort_values("h")
            .drop_duplicates("h")
            .reset_index(drop=True)
        )
        if np.any(clean["Mx2"].to_numpy(float) <= 0):
            raise ValueError(f"{path}: non-positive Mx2 encountered")
        data[L] = clean
    return data


def build_interpolators(data: dict[int, pd.DataFrame]) -> dict[int, PchipInterpolator]:
    return {
        L: PchipInterpolator(
            df["h"].to_numpy(float),
            np.log(df["Mx2"].to_numpy(float)),
        )
        for L, df in data.items()
    }


def power_law_fit_at_h(interps: dict[int, PchipInterpolator], h0: float) -> dict[str, object]:
    sizes = np.array(sorted(interps), dtype=float)
    values = np.array([np.exp(interps[int(L)](h0)) for L in sizes])
    x = np.log(sizes)
    y = np.log(values)
    X = np.column_stack([np.ones_like(x), x])
    intercept, slope = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = intercept + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {
        "h": float(h0),
        "intercept": float(intercept),
        "slope": float(slope),
        "beta_over_nu": float(-slope / 2.0),
        "R2": float(r2),
        "sizes": sizes,
        "values": values,
    }


def find_critical_point(interps: dict[int, PchipInterpolator]) -> tuple[dict[str, object], pd.DataFrame]:
    h_grid = np.linspace(R2_H_LEFT, R2_H_RIGHT, R2_H_POINTS)
    rows = [power_law_fit_at_h(interps, h) for h in h_grid]
    table = pd.DataFrame({
        "h": [r["h"] for r in rows],
        "R2": [r["R2"] for r in rows],
        "beta_over_nu": [r["beta_over_nu"] for r in rows],
    })
    i = int(np.argmax(table["R2"].to_numpy()))
    lo = float(table.iloc[max(0, i - 2)]["h"])
    hi = float(table.iloc[min(len(table) - 1, i + 2)]["h"])
    result = minimize_scalar(
        lambda h: -float(power_law_fit_at_h(interps, h)["R2"]),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-14},
    )
    return power_law_fit_at_h(interps, float(result.x)), table


def collapse_cost(
    params: np.ndarray,
    data: dict[int, pd.DataFrame],
    hc: float,
) -> float:
    inv_nu, beta_over_nu = map(float, params)
    if not (COLLAPSE_BOUNDS[0][0] <= inv_nu <= COLLAPSE_BOUNDS[0][1]):
        return 1e100
    if not (COLLAPSE_BOUNDS[1][0] <= beta_over_nu <= COLLAPSE_BOUNDS[1][1]):
        return 1e100

    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for L, df in data.items():
        h = df["h"].to_numpy(float)
        m2 = df["Mx2"].to_numpy(float)
        keep = (h >= COLLAPSE_H_MIN) & (h <= COLLAPSE_H_MAX) & (m2 > 0)
        h = h[keep]
        m2 = m2[keep]
        if len(h) < 6:
            return 1e100
        x = (h - hc) * (float(L) ** inv_nu)
        y = (float(L) ** (2.0 * beta_over_nu)) * m2
        order = np.argsort(x)
        curves.append((x[order], y[order]))

    x_low = max(curve[0][0] for curve in curves)
    x_high = min(curve[0][-1] for curve in curves)
    if x_high <= x_low:
        return 1e100

    x_grid = np.linspace(x_low, x_high, COLLAPSE_X_POINTS)
    values = np.vstack([np.interp(x_grid, x, y) for x, y in curves])
    mean = values.mean(axis=0)
    variance = values.var(axis=0)
    return float(np.mean(variance / np.maximum(mean**2, 1e-30)))


def optimize_collapse(data: dict[int, pd.DataFrame], hc: float) -> tuple[float, float, float]:
    result = differential_evolution(
        lambda q: collapse_cost(q, data, hc),
        bounds=list(COLLAPSE_BOUNDS),
        seed=0,
        popsize=16,
        maxiter=120,
        tol=1e-10,
        polish=True,
    )
    inv_nu, beta_over_nu = map(float, result.x)
    return inv_nu, beta_over_nu, float(result.fun)


def plot_r2_diagnostics(best: dict[str, object], table: pd.DataFrame) -> Path:
    hc = float(best["h"])
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.7))

    ax = axes[0]
    ax.plot(
        table["h"], table["R2"],
        linewidth=2.8, marker="o", markersize=4.6,
        color=R2_COLOR, markerfacecolor=R2_COLOR,
        markeredgecolor="white", markeredgewidth=0.45,
    )
    ax.axvline(hc, linestyle="--", linewidth=2.2, color=REFERENCE_LINE_COLOR)
    ax.scatter([hc], [best["R2"]], s=110, color=BEST_POINT_COLOR, zorder=5)
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"$R^2$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.text(
        0.04, 0.08,
        rf"$\alpha={ALPHA:.2f}$" "\n"
        rf"$h_c={hc:.4f}$" "\n"
        rf"$\beta/\nu={float(best['beta_over_nu']):.4f}$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=21,
    )
    ax.text(0.03, 0.95, r"(a)", transform=ax.transAxes, ha="left", va="top")

    ax = axes[1]
    sizes = np.asarray(best["sizes"], float)
    values = np.asarray(best["values"], float)
    x = np.log(sizes)
    y = np.log(values)
    x_line = np.linspace(x.min(), x.max(), 400)
    y_line = float(best["intercept"]) + float(best["slope"]) * x_line
    ax.scatter(
        x, y, s=95, color=R2_COLOR, edgecolor="white",
        linewidth=0.8, zorder=4, label=r"data",
    )
    ax.plot(x_line, y_line, linewidth=3.0, color=FIT_LINE_COLOR, label=r"linear fit")
    ax.set_xlabel(r"$\ln L$")
    ax.set_ylabel(r"$\ln\langle m_x^2\rangle$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.text(
        0.05, 0.08,
        rf"$\beta/\nu={float(best['beta_over_nu']):.4f}$" "\n"
        rf"$R^2={float(best['R2']):.7f}$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=21,
    )
    ax.text(0.03, 0.95, r"(b)", transform=ax.transAxes, ha="left", va="top")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.96, 0.70))

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.97, wspace=0.32)
    output = FIGURE_DIR / f"{OUTPUT_PREFIX}_R2_diagnostics.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_collapse(
    data: dict[int, pd.DataFrame],
    hc: float,
    inv_nu: float,
    beta_over_nu: float,
) -> Path:
    sizes = sorted(data)
    colors = size_color_map(sizes)
    fig, ax = plt.subplots(figsize=(10.5, 8.0))

    for L in sizes:
        df = data[L]
        h = df["h"].to_numpy(float)
        m2 = df["Mx2"].to_numpy(float)
        keep = (h >= COLLAPSE_H_MIN) & (h <= COLLAPSE_H_MAX) & (m2 > 0)
        x = (h[keep] - hc) * (float(L) ** inv_nu)
        y = (float(L) ** (2.0 * beta_over_nu)) * m2[keep]
        order = np.argsort(x)
        ax.plot(
            x[order], y[order],
            marker="o", linewidth=2.45, markersize=6.7,
            color=colors[L], markerfacecolor=colors[L],
            markeredgecolor="white", markeredgewidth=0.55, alpha=0.98,
            label=rf"$L={L}$",
        )

    ax.axvline(0.0, linestyle="--", linewidth=1.5, color=REFERENCE_LINE_COLOR)
    ax.set_xlabel(r"$(h-h_c)L^{1/\nu}$")
    ax.set_ylabel(r"$L^{2\beta/\nu}\langle m_x^2\rangle$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(
        ncol=2, frameon=False, loc="center right", bbox_to_anchor=(0.985, 0.60),
        columnspacing=0.8, handlelength=1.15, borderaxespad=0.2, fontsize=16,
    )
    ax.text(
        0.03, 0.05,
        rf"$\alpha={ALPHA:.2f}$" "\n"
        rf"$h_c={hc:.4f}$" "\n"
        rf"$\beta/\nu={beta_over_nu:.4f}$" "\n"
        rf"$\nu={1.0/inv_nu:.4f}$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=24,
    )
    fig.tight_layout()
    output = FIGURE_DIR / f"{OUTPUT_PREFIX}_collapse.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    files = discover_files()
    data = read_data(files)
    interps = build_interpolators(data)
    best, r2_table = find_critical_point(interps)
    hc = float(best["h"])
    inv_nu, beta_over_nu_collapse, cost = optimize_collapse(data, hc)
    nu = 1.0 / inv_nu

    r2_csv = TABLE_DIR / f"{OUTPUT_PREFIX}_R2_vs_h.csv"
    r2_table.to_csv(r2_csv, index=False)

    summary = pd.DataFrame([{
        "alpha": ALPHA,
        "L_min": min(data),
        "L_max": max(data),
        "n_sizes": len(data),
        "observable": "full <m_x^2>",
        "self_correlation_subtracted": False,
        "h_c_R2": hc,
        "R2_max": float(best["R2"]),
        "beta_over_nu_R2": float(best["beta_over_nu"]),
        "inv_nu_collapse": inv_nu,
        "nu_collapse": nu,
        "beta_over_nu_collapse": beta_over_nu_collapse,
        "collapse_cost": cost,
        "collapse_h_min": COLLAPSE_H_MIN,
        "collapse_h_max": COLLAPSE_H_MAX,
    }])
    summary_csv = TABLE_DIR / f"{OUTPUT_PREFIX}_summary.csv"
    summary.to_csv(summary_csv, index=False)

    report = TABLE_DIR / f"{OUTPUT_PREFIX}_report.txt"
    report.write_text(
        "Finite-size scaling: alpha=2.50\n"
        "================================\n"
        f"sizes = {sorted(data)}\n"
        "observable = full <m_x^2> (no 1/L subtraction)\n"
        f"h_c (max R^2) = {hc:.12f}\n"
        f"max R^2 = {float(best['R2']):.12f}\n"
        f"beta/nu (critical power law) = {float(best['beta_over_nu']):.12f}\n"
        f"beta/nu (collapse) = {beta_over_nu_collapse:.12f}\n"
        f"1/nu (collapse) = {inv_nu:.12f}\n"
        f"nu (collapse) = {nu:.12f}\n"
        f"collapse cost = {cost:.12e}\n"
        f"collapse h window = [{COLLAPSE_H_MIN:.3f}, {COLLAPSE_H_MAX:.3f}]\n"
    )

    r2_plot = plot_r2_diagnostics(best, r2_table)
    collapse_plot = plot_collapse(data, hc, inv_nu, beta_over_nu_collapse)

    print("\nalpha=2.50 finite-size scaling")
    print("--------------------------------")
    print(f"sizes                 = {sorted(data)}")
    print("observable            = full <m_x^2>")
    print(f"h_c                   = {hc:.12f}")
    print(f"max R^2               = {float(best['R2']):.12f}")
    print(f"beta/nu (R^2)         = {float(best['beta_over_nu']):.12f}")
    print(f"beta/nu (collapse)    = {beta_over_nu_collapse:.12f}")
    print(f"nu (collapse)         = {nu:.12f}")
    print(f"collapse cost         = {cost:.12e}")
    print(f"R^2 plot              = {r2_plot}")
    print(f"collapse plot         = {collapse_plot}")
    print(f"summary               = {summary_csv}")


if __name__ == "__main__":
    main()
