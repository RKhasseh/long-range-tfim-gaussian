#!/usr/bin/env python3
"""Half-chain von Neumann entropy finite-size fit for alpha=2.50.

For each supplied L, the entropy maximum is refined with a three-point
quadratic interpolation. The peak values are fitted to

    S_1(L/2) = A log(L/pi) + B + C/L,
    c_eff = 3 A.

The C/L coefficient is fitted from the data, matching the supplied alpha=2.50
analysis code.
"""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHA = 2.50
DATA_ROOT = PROJECT_ROOT / "data" / "alpha_2p50"
OUTPUT_DIR = PROJECT_ROOT / "results" / "half_chain_entropy"
FILE_GLOB = f"L_*/alpha_{ALPHA:.2f}_L_*.txt"
FIGSIZE = (10, 7)
DPI = 300


def extract_L(path: Path) -> int:
    match = re.search(r"_L_(\d+)", path.name)
    if match is None:
        raise ValueError(f"Could not extract L from {path}")
    return int(match.group(1))


def read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("h "):
                continue
            try:
                values = [float(x) for x in line.split()]
            except ValueError:
                continue
            if len(values) >= 3:
                rows.append(values)
    if not rows:
        raise ValueError(f"No numerical rows in {path}")
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 2]


def quadratic_peak(h: np.ndarray, S: np.ndarray) -> tuple[float, float, str]:
    i = int(np.argmax(S))
    if i == 0 or i == len(S) - 1:
        return float(h[i]), float(S[i]), "grid_max_boundary"
    hh = h[i - 1:i + 2]
    ss = S[i - 1:i + 2]
    a, b, c = np.polyfit(hh, ss, 2)
    if not np.isfinite(a) or a >= 0:
        return float(h[i]), float(S[i]), "grid_max_nonconcave"
    h_peak = float(-b / (2.0 * a))
    if not (hh[0] <= h_peak <= hh[-1]):
        return float(h[i]), float(S[i]), "grid_max_vertex_outside"
    return h_peak, float(np.polyval([a, b, c], h_peak)), "quadratic_3point"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA_ROOT.glob(FILE_GLOB), key=extract_L)
    if len(files) < 3:
        raise FileNotFoundError(f"Need at least three data files under {DATA_ROOT}")

    records = []
    for path in files:
        L = extract_L(path)
        h, S = read_table(path)
        hp, Sp, method = quadratic_peak(h, S)
        records.append((L, hp, Sp, method, path.name))

    Ls = np.asarray([r[0] for r in records], dtype=float)
    h_peaks = np.asarray([r[1] for r in records], dtype=float)
    S_peaks = np.asarray([r[2] for r in records], dtype=float)

    x = np.log(Ls / np.pi)
    inv_L = 1.0 / Ls
    X = np.column_stack([x, np.ones_like(x), inv_L])
    coeff, _, _, _ = np.linalg.lstsq(X, S_peaks, rcond=None)
    A, B, C = map(float, coeff)
    S_fit = A * x + B + C * inv_L
    residuals = S_peaks - S_fit
    c_eff = 3.0 * A

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((S_peaks - np.mean(S_peaks))**2))
    R2 = 1.0 - ss_res / ss_tot
    rms = float(np.sqrt(np.mean(residuals**2)))

    dof = len(Ls) - 3
    if dof > 0:
        sigma2 = ss_res / dof
        covariance = sigma2 * np.linalg.inv(X.T @ X)
        A_err = float(np.sqrt(covariance[0, 0]))
        B_err = float(np.sqrt(covariance[1, 1]))
        C_err = float(np.sqrt(covariance[2, 2]))
        c_eff_err = 3.0 * A_err
    else:
        A_err = B_err = C_err = c_eff_err = np.nan

    peak_csv = OUTPUT_DIR / "SLhalf_peak_data.csv"
    with peak_csv.open("w", encoding="utf-8") as handle:
        handle.write("L,h_peak,S_half_peak,log_L_over_pi,inv_L,C_over_L,S_fit,residual,peak_method,source_file\n")
        for rec, xx, invl, fit, res in zip(records, x, inv_L, S_fit, residuals):
            L, hp, Sp, method, source = rec
            handle.write(
                f"{L},{hp:.12g},{Sp:.12g},{xx:.12g},{invl:.12g},{C*invl:.12g},"
                f"{fit:.12g},{res:.12g},{method},{source}\n"
            )

    result_txt = OUTPUT_DIR / "SLhalf_fit_results.txt"
    result_txt.write_text(
        f"alpha = {ALPHA:.2f}\n"
        f"number_of_sizes = {len(Ls)}\n"
        f"L_min = {int(Ls.min())}\n"
        f"L_max = {int(Ls.max())}\n\n"
        "Fit function:\n"
        "S_1(L/2) = A log(L/pi) + B + C/L\n"
        "c_eff = 3 A\n\n"
        f"A = {A:.12g}\n"
        f"A_error = {A_err:.12g}\n"
        f"B = {B:.12g}\n"
        f"B_error = {B_err:.12g}\n"
        f"C = {C:.12g}\n"
        f"C_error = {C_err:.12g}\n"
        f"c_eff = {c_eff:.12g}\n"
        f"c_eff_error = {c_eff_err:.12g}\n"
        f"R2 = {R2:.12g}\n"
        f"RMS_residual = {rms:.12g}\n",
        encoding="utf-8",
    )

    Lfine = np.linspace(float(Ls.min()), float(Ls.max()), 1000)
    xfine = np.log(Lfine / np.pi)
    Sfine = A * xfine + B + C / Lfine

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(x, S_peaks, s=65, zorder=3, label=r"$S_1(L/2)$ peak data")
    ax.plot(xfine, Sfine, linewidth=2.5, label=r"fit: $A\log(L/\pi)+B+C/L$")
    ax.set_xlabel(r"$\log(L/\pi)$", fontsize=18)
    ax.set_ylabel(r"$S_1(L/2)$", fontsize=18)
    ax.tick_params(axis="both", labelsize=14, direction="in", top=True, right=True)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=13)
    ax.set_title(
        rf"$\alpha={ALPHA:.2f}$, half-chain entropy" + "\n" +
        rf"$c_{{\rm eff}}={c_eff:.6f}\pm{c_eff_err:.6f}$, $R^2={R2:.6f}$",
        fontsize=16,
    )
    fig.tight_layout()
    plot_file = OUTPUT_DIR / "SLhalf_fit.png"
    fig.savefig(plot_file, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    print("\nHalf-chain finite-size fit")
    print("--------------------------")
    print(f"alpha        = {ALPHA:.2f}")
    print(f"sizes        = {len(Ls)} ({int(Ls.min())} ... {int(Ls.max())})")
    print(f"c_eff        = {c_eff:.10f} +/- {c_eff_err:.10f}")
    print(f"R^2          = {R2:.10f}")
    print(f"Fit plot     = {plot_file}")


if __name__ == "__main__":
    main()
