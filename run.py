#!/usr/bin/env python3
"""Convenient entry point for the LR-TFIM Gaussian-variational repository."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_script(relative_path: str, *args: str) -> None:
    script = ROOT / relative_path
    subprocess.run([sys.executable, str(script), *args], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run validation, analysis, or numerical solvers for the long-range TFIM project."
    )
    parser.add_argument(
        "command",
        choices=["validate", "fss", "entropy-fit", "entropy-plot", "analysis", "gaussian", "ed-validate", "ed"],
    )
    args = parser.parse_args()

    if args.command == "validate":
        run_script("analysis/validate_data.py")
    elif args.command == "fss":
        run_script("analysis/finite_size_scaling_alpha2p50.py")
    elif args.command == "entropy-fit":
        run_script("analysis/half_chain_entropy.py")
    elif args.command == "entropy-plot":
        run_script("analysis/plot_entropy_vs_field.py")
    elif args.command == "analysis":
        run_script("analysis/validate_data.py")
        run_script("analysis/finite_size_scaling_alpha2p50.py")
        run_script("analysis/half_chain_entropy.py")
        run_script("analysis/plot_entropy_vs_field.py")
    elif args.command == "gaussian":
        print("Warning: the Gaussian production calculation is computationally expensive.")
        run_script("src/gaussian_variational.py")
    elif args.command == "ed-validate":
        run_script("src/exact_diagonalization.py", "--validate-only")
    elif args.command == "ed":
        run_script("src/exact_diagonalization.py")


if __name__ == "__main__":
    main()
