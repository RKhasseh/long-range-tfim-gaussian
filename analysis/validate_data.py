#!/usr/bin/env python3
"""Validate the tracked alpha=2.50 Gaussian-variational observable tables."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "alpha_2p50"
OUTPUT = PROJECT_ROOT / "results" / "tables" / "data_validation.csv"
EXPECTED_SIZES = list(range(100, 901, 50))
EXPECTED_ROWS = 68


def main() -> None:
    files = sorted(
        DATA_ROOT.glob("L_*/alpha_2.50_L_*.txt"),
        key=lambda p: int(re.search(r"_L_(\d+)", p.name).group(1)),
    )
    if not files:
        raise FileNotFoundError(f"No data files found under {DATA_ROOT}")

    found_sizes = [int(re.search(r"_L_(\d+)", p.name).group(1)) for p in files]
    if found_sizes != EXPECTED_SIZES:
        raise ValueError(f"Expected sizes {EXPECTED_SIZES}, found {found_sizes}")

    rows = []
    reference_h = None
    for path in files:
        L = int(re.search(r"_L_(\d+)", path.name).group(1))
        df = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
        required = {"h", "E_opt", "S_a", "Mx2", "Mz", "success"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")

        h = df["h"].to_numpy(float)
        if reference_h is None:
            reference_h = h.copy()
        same_h_grid = bool(h.shape == reference_h.shape and np.allclose(h, reference_h, atol=1e-12, rtol=0))

        checks = {
            "rows_ok": len(df) == EXPECTED_ROWS,
            "all_success": bool(np.all(df["success"].to_numpy() == 1)),
            "finite_table": bool(np.isfinite(df[["h", "E_opt", "S_a", "Mx2", "Mz"]]).all().all()),
            "h_strictly_increasing": bool(np.all(np.diff(h) > 0)),
            "h_grid_matches": same_h_grid,
            "positive_Mx2": bool(np.all(df["Mx2"].to_numpy(float) > 0)),
        }
        rows.append({
            "L": L,
            "rows": len(df),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
            "S_peak_grid": float(df["S_a"].max()),
            "h_at_S_peak_grid": float(df.loc[df["S_a"].idxmax(), "h"]),
            **checks,
            "passed": all(checks.values()),
        })

    out = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)
    print(out.to_string(index=False))
    if not bool(out["passed"].all()):
        raise SystemExit("Validation failed; inspect the table above.")
    print(f"\nValidation passed for {len(out)} sizes. Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
