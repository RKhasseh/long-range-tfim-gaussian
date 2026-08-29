#!/usr/bin/env python3
"""
Efficient exact diagonalization of the periodic long-range TFIM with QuSpin.

Model
-----
    H = - sum_{i<j} J_ij sigma_i^x sigma_j^x
        - h sum_i sigma_i^z,

with
    J_ij = J / L^alpha *
           [zeta(alpha, r_ij/L) + zeta(alpha, 1-r_ij/L)],

and
    r_ij = min(|i-j|, L-|i-j|).

Main improvements relative to the original script
-------------------------------------------------
1. Uses the ground-state symmetry sector:
       global Ising parity P_z = +1,
       momentum k = 0,
       reflection parity p = +1.
2. Constructs the parameter-dependent Hamiltonian only once per (L, alpha)
   using QuSpin's quantum_operator.
3. Reuses the previous ground state as the Lanczos initial vector v0 when
   scanning neighboring fields.
4. Computes the eigensolver residual and energy variance using one H|psi>
   multiplication instead of explicitly applying H twice.
5. Saves wavefunctions in binary NPZ files rather than slow text files.
6. Includes a direct small-system validation against the original full-basis
   QuSpin construction.

Important
---------
The saved reduced-basis state is not a vector in the full 2^L computational
basis. Set SAVE_FULL_STATES = True when a downstream calculation requires
the full computational-basis amplitudes. Expanding the state removes the
memory advantage of symmetry reduction.

The P_z=+1, k=0, p=+1 sector is appropriate for the ferromagnetic model
J>0 at nonnegative transverse field h. At h=0 the two Ising-parity sectors
are degenerate, but this sector still contains a ground state.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import zeta

from quspin.basis import spin_basis_1d
from quspin.operators import hamiltonian, quantum_operator


# =====================================================================
# User settings
# =====================================================================
L_VALUES = [20]

# Explicit arrays avoid accidental one-point np.arange constructions.

ALPHA_VALUES = np.round(
    np.arange(1.1, 5.0 + 0.05, 0.1),
    decimals=2,
)

H_VALUES = np.round(
    np.arange(0.1, 5.0 + 0.05, 0.1),
    decimals=2,
)

J = 1.0

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "ed_generated"

# Save one binary file per state.
SAVE_REDUCED_STATES = True

# Turn this on only when full computational-basis amplitudes are needed.
SAVE_FULL_STATES = False
MAX_FULL_STATE_L = 22

# Small-system full-basis versus symmetry-reduced validation.
RUN_SMALL_SYSTEM_VALIDATION = True
VALIDATION_L_VALUES = [4, 6, 8]
VALIDATION_ALPHA_VALUES = [1.5, 2.5]
VALIDATION_H_VALUES = [0.5, 1.5, 3.0]
VALIDATION_ENERGY_TOL = 1.0e-10
VALIDATION_OVERLAP_TOL = 1.0e-9

# Lanczos settings.
LANCZOS_TOL = 1.0e-12
LANCZOS_MAXITER = None
LANCZOS_NCV = None

# QuSpin consistency checks are performed once while constructing each
# parameter-dependent operator. Their cost is small compared with ED.
CHECK_SYMMETRIES = True
CHECK_HERMITICITY = True

# Round labels used in filenames.
FILENAME_DECIMALS = 10


# =====================================================================
# Couplings
# =====================================================================
def coupling_by_distance(
    L: int,
    alpha: float,
    J_value: float = 1.0,
) -> np.ndarray:
    """
    Return couplings indexed by chord distance d=0,...,floor(L/2).

    Only floor(L/2) Hurwitz-zeta evaluations are required, rather than
    evaluating the same distance repeatedly for all site pairs.
    """
    if L < 2:
        raise ValueError("L must be at least 2.")
    if not np.isfinite(alpha):
        raise ValueError("alpha must be finite.")
    if np.isclose(alpha, 1.0):
        raise ValueError("alpha=1 is singular for the Hurwitz zeta.")

    max_distance = L // 2
    distances = np.arange(
        1,
        max_distance + 1,
        dtype=np.float64,
    )
    x = distances / float(L)

    values = (
        float(J_value)
        / float(L) ** float(alpha)
        * (
            zeta(float(alpha), x)
            + zeta(float(alpha), 1.0 - x)
        )
    )

    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            f"Nonfinite coupling encountered for L={L}, alpha={alpha}."
        )

    output = np.zeros(max_distance + 1, dtype=np.float64)
    output[1:] = values
    return output


def make_xx_coupling_list(
    L: int,
    alpha: float,
    J_value: float = 1.0,
) -> list[list[float]]:
    """
    QuSpin coupling list for -sum_{i<j} J_ij sigma_i^x sigma_j^x.
    """
    by_distance = coupling_by_distance(
        L=L,
        alpha=alpha,
        J_value=J_value,
    )

    couplings = []

    for i in range(L):
        for j in range(i + 1, L):
            separation = j - i
            distance = min(separation, L - separation)
            couplings.append(
                [-float(by_distance[distance]), i, j]
            )

    return couplings


def compute_J_zeta_matrix(
    L: int,
    alpha: float,
    J_value: float = 1.0,
) -> np.ndarray:
    """
    Full symmetric J_ij matrix, retained for diagnostics and compatibility.
    The production Hamiltonian does not need this matrix.
    """
    by_distance = coupling_by_distance(
        L=L,
        alpha=alpha,
        J_value=J_value,
    )

    matrix = np.zeros((L, L), dtype=np.float64)

    for i in range(L):
        for j in range(i + 1, L):
            separation = j - i
            distance = min(separation, L - separation)
            matrix[i, j] = matrix[j, i] = by_distance[distance]

    return matrix


# Backward-compatible spelling used in the original code.
compute_J_zetta = compute_J_zeta_matrix


# =====================================================================
# Symmetry-reduced basis and Hamiltonian
# =====================================================================
def positive_ising_parity_nup_sectors(L: int) -> list[int]:
    """
    Nup sectors satisfying prod_i sigma_i^z = +1.

    QuSpin uses sigma^z=+1 for an up spin. Therefore
        P_z = (-1)^(L-Nup).
    Hence P_z=+1 requires Nup and L to have the same parity.
    """
    return list(range(L % 2, L + 1, 2))


def make_reduced_basis(L: int):
    """
    P_z=+1, momentum k=0, and reflection-even basis.
    """
    return spin_basis_1d(
        L=L,
        Nup=positive_ising_parity_nup_sectors(L),
        a=1,
        kblock=0,
        pblock=1,
        pauli=1,
    )


def build_parametric_hamiltonian(
    L: int,
    alpha: float,
    basis,
    J_value: float = 1.0,
):
    """
    Build H(h)=Hxx+h*Hz once for fixed (L,alpha).
    """
    xx_terms = make_xx_coupling_list(
        L=L,
        alpha=alpha,
        J_value=J_value,
    )

    # The coefficient -1 is included here; the parameter is h.
    z_terms = [[-1.0, i] for i in range(L)]

    operator_dict = {
        "Hxx": [["xx", xx_terms]],
        "Hz": [["z", z_terms]],
    }

    return quantum_operator(
        operator_dict,
        basis=basis,
        dtype=np.float64,
        matrix_formats={
            "Hxx": "csr",
            "Hz": "dia",
        },
        check_symm=CHECK_SYMMETRIES,
        check_herm=CHECK_HERMITICITY,
        # XX changes Nup by 0 or +/-2. It preserves only Nup parity,
        # represented here as a union of Nup sectors.
        check_pcon=False,
    )


def solve_ground_state(
    H_param,
    h: float,
    v0: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float, float]:
    """
    Return E0, psi0, residual norm, and energy variance.
    """
    parameters = {
        "Hxx": 1.0,
        "Hz": float(h),
    }

    eigsh_kwargs = {
        "k": 1,
        "which": "SA",
        "tol": LANCZOS_TOL,
    }

    if v0 is not None:
        eigsh_kwargs["v0"] = np.asarray(
            v0,
            dtype=np.float64,
        )

    if LANCZOS_MAXITER is not None:
        eigsh_kwargs["maxiter"] = int(
            LANCZOS_MAXITER
        )

    if LANCZOS_NCV is not None:
        eigsh_kwargs["ncv"] = int(LANCZOS_NCV)

    eigenvalues, eigenvectors = H_param.eigsh(
        pars=parameters,
        **eigsh_kwargs,
    )

    energy = float(eigenvalues[0])
    psi = np.asarray(
        eigenvectors[:, 0],
        dtype=np.float64,
    )
    psi /= np.linalg.norm(psi)

    Hpsi = H_param.dot(
        psi,
        pars=parameters,
        check=False,
    )

    residual = float(
        np.linalg.norm(Hpsi - energy * psi)
    )

    # For a normalized state:
    # ||(H-E)|psi>||^2 = <H^2>-E^2.
    energy_variance = residual**2

    return energy, psi, residual, energy_variance


# =====================================================================
# Original full-basis construction for validation
# =====================================================================
def build_original_full_hamiltonian(
    L: int,
    alpha: float,
    h: float,
    J_value: float = 1.0,
):
    """
    Reproduce the Hamiltonian construction used in the original script.
    """
    basis = spin_basis_1d(
        L=L,
        pauli=1,
    )

    z_terms = [[-float(h), i] for i in range(L)]
    xx_terms = make_xx_coupling_list(
        L=L,
        alpha=alpha,
        J_value=J_value,
    )

    no_checks = {
        "check_pcon": False,
        "check_symm": False,
        "check_herm": False,
    }

    Hz = hamiltonian(
        [["z", z_terms]],
        [],
        basis=basis,
        dtype=np.float64,
        **no_checks,
    )
    Hxx = hamiltonian(
        [["xx", xx_terms]],
        [],
        basis=basis,
        dtype=np.float64,
        **no_checks,
    )

    return Hxx + Hz, basis


def expand_reduced_state(
    basis_reduced,
    psi_reduced: np.ndarray,
) -> np.ndarray:
    """
    Transform a reduced-basis state to the full 2^L basis.
    """
    full = basis_reduced.project_from(
        np.asarray(psi_reduced),
        sparse=False,
        pcon=False,
    )
    full = np.asarray(full).reshape(-1)
    full /= np.linalg.norm(full)
    return full


def validate_small_systems(
    output_directory: Path,
) -> None:
    """
    Compare the optimized symmetry-reduced calculation directly with the
    original full-basis QuSpin Hamiltonian.

    The test compares both energies and full-basis wavefunctions after
    expanding the reduced state.
    """
    validation_directory = (
        output_directory / "validation"
    )
    validation_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []
    maximum_energy_difference = 0.0
    minimum_state_overlap = 1.0

    print("\nRunning small-system validation...")

    for L in VALIDATION_L_VALUES:
        basis_reduced = make_reduced_basis(L)

        for alpha in VALIDATION_ALPHA_VALUES:
            H_param = build_parametric_hamiltonian(
                L=L,
                alpha=float(alpha),
                basis=basis_reduced,
                J_value=J,
            )

            for h in VALIDATION_H_VALUES:
                # Full basis: dense diagonalization is deterministic and
                # inexpensive for the selected validation sizes.
                H_full, _basis_full = (
                    build_original_full_hamiltonian(
                        L=L,
                        alpha=float(alpha),
                        h=float(h),
                        J_value=J,
                    )
                )

                full_eigenvalues, full_eigenvectors = (
                    H_full.eigh()
                )
                E_full = float(full_eigenvalues[0])
                psi_full = np.asarray(
                    full_eigenvectors[:, 0]
                ).reshape(-1)
                psi_full /= np.linalg.norm(psi_full)

                # Reduced basis: use complete diagonalization here to
                # isolate basis construction from Lanczos convergence.
                parameters = {
                    "Hxx": 1.0,
                    "Hz": float(h),
                }
                reduced_eigenvalues, reduced_eigenvectors = (
                    H_param.eigh(pars=parameters)
                )
                E_reduced = float(
                    reduced_eigenvalues[0]
                )
                psi_reduced = np.asarray(
                    reduced_eigenvectors[:, 0]
                ).reshape(-1)

                psi_reduced_full = expand_reduced_state(
                    basis_reduced,
                    psi_reduced,
                )

                energy_difference = abs(
                    E_full - E_reduced
                )
                state_overlap = abs(
                    np.vdot(
                        psi_full,
                        psi_reduced_full,
                    )
                )

                maximum_energy_difference = max(
                    maximum_energy_difference,
                    energy_difference,
                )
                minimum_state_overlap = min(
                    minimum_state_overlap,
                    state_overlap,
                )

                passed = (
                    energy_difference
                    <= VALIDATION_ENERGY_TOL
                    and 1.0 - state_overlap
                    <= VALIDATION_OVERLAP_TOL
                )

                rows.append({
                    "L": L,
                    "alpha": float(alpha),
                    "h": float(h),
                    "full_basis_dimension": 2**L,
                    "reduced_basis_dimension": (
                        basis_reduced.Ns
                    ),
                    "E_original_full": E_full,
                    "E_optimized_reduced": E_reduced,
                    "absolute_energy_difference": (
                        energy_difference
                    ),
                    "full_state_overlap": state_overlap,
                    "passed": bool(passed),
                })

                status = "PASS" if passed else "FAIL"
                print(
                    f"  {status}: L={L:2d}, "
                    f"alpha={alpha:.3f}, h={h:.3f}, "
                    f"|dE|={energy_difference:.3e}, "
                    f"|overlap|={state_overlap:.12f}, "
                    f"dims={2**L}->{basis_reduced.Ns}"
                )

    csv_path = (
        validation_directory
        / "full_vs_reduced_validation.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    if not all(row["passed"] for row in rows):
        raise RuntimeError(
            "Small-system validation failed. "
            f"See {csv_path}"
        )

    print(
        "Validation passed: "
        f"max |dE|={maximum_energy_difference:.3e}, "
        f"min state overlap={minimum_state_overlap:.12f}."
    )
    print(f"Saved validation table: {csv_path}\n")


# =====================================================================
# Output
# =====================================================================
def safe_float_tag(value: float) -> str:
    text = f"{float(value):.{FILENAME_DECIMALS}f}"
    text = text.rstrip("0").rstrip(".")
    return text.replace("-", "m").replace(".", "p")


def save_state(
    directory: Path,
    L: int,
    alpha: float,
    h: float,
    energy: float,
    residual: float,
    variance: float,
    basis_reduced,
    psi_reduced: np.ndarray,
) -> None:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    tag = (
        f"L{L}_alpha{safe_float_tag(alpha)}"
        f"_h{safe_float_tag(h)}"
    )

    data = {
        "L": np.asarray(L, dtype=np.int64),
        "alpha": np.asarray(
            alpha,
            dtype=np.float64,
        ),
        "h": np.asarray(h, dtype=np.float64),
        "J": np.asarray(J, dtype=np.float64),
        "energy": np.asarray(
            energy,
            dtype=np.float64,
        ),
        "residual_norm": np.asarray(
            residual,
            dtype=np.float64,
        ),
        "energy_variance": np.asarray(
            variance,
            dtype=np.float64,
        ),
        "psi_reduced": np.asarray(
            psi_reduced,
            dtype=np.float64,
        ),
        "reduced_basis_dimension": np.asarray(
            basis_reduced.Ns,
            dtype=np.int64,
        ),
        "full_basis_dimension": np.asarray(
            2**L,
            dtype=np.int64,
        ),
        "nup_sectors": np.asarray(
            positive_ising_parity_nup_sectors(L),
            dtype=np.int64,
        ),
        "kblock": np.asarray(0, dtype=np.int64),
        "pblock": np.asarray(1, dtype=np.int64),
        "ising_parity": np.asarray(
            1,
            dtype=np.int64,
        ),
    }

    if SAVE_FULL_STATES:
        if L > MAX_FULL_STATE_L:
            raise MemoryError(
                f"Refusing to expand L={L} to a full state because "
                f"MAX_FULL_STATE_L={MAX_FULL_STATE_L}."
            )

        psi_full = expand_reduced_state(
            basis_reduced,
            psi_reduced,
        )

        if np.max(np.abs(psi_full.imag)) < 1.0e-13:
            psi_full = psi_full.real

        data["psi_full"] = psi_full

    np.savez_compressed(
        directory / f"{tag}.npz",
        **data,
    )


# =====================================================================
# Production scan
# =====================================================================
def run_scan() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for L in L_VALUES:
        L = int(L)
        size_directory = OUTPUT_DIR / f"L_{L}"
        state_directory = size_directory / "states"
        size_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        basis = make_reduced_basis(L)

        print(
            f"\nL={L}: full dimension={2**L}, "
            f"reduced dimension={basis.Ns}, "
            f"reduction factor={2**L / basis.Ns:.2f}"
        )

        records = []

        # One Hamiltonian construction per alpha; h is varied parametrically.
        for alpha in np.asarray(
            ALPHA_VALUES,
            dtype=np.float64,
        ):
            alpha = float(alpha)

            build_start = time.perf_counter()
            H_param = build_parametric_hamiltonian(
                L=L,
                alpha=alpha,
                basis=basis,
                J_value=J,
            )
            build_time = (
                time.perf_counter() - build_start
            )

            print(
                f"  alpha={alpha:.8g}: operator built "
                f"in {build_time:.3f} s"
            )

            previous_psi = None

            for h in np.asarray(
                H_VALUES,
                dtype=np.float64,
            ):
                h = float(h)

                solve_start = time.perf_counter()

                (
                    energy,
                    psi,
                    residual,
                    variance,
                ) = solve_ground_state(
                    H_param=H_param,
                    h=h,
                    v0=previous_psi,
                )

                solve_time = (
                    time.perf_counter() - solve_start
                )
                previous_psi = psi.copy()

                H2_expectation = (
                    energy**2 + variance
                )

                records.append({
                    "L": L,
                    "alpha": alpha,
                    "h": h,
                    "E0": energy,
                    "E0_squared": energy**2,
                    "H2_expectation": H2_expectation,
                    "energy_variance": variance,
                    "residual_norm": residual,
                    "full_basis_dimension": 2**L,
                    "reduced_basis_dimension": basis.Ns,
                    "operator_build_seconds": build_time,
                    "solve_seconds": solve_time,
                })

                if SAVE_REDUCED_STATES:
                    save_state(
                        directory=state_directory,
                        L=L,
                        alpha=alpha,
                        h=h,
                        energy=energy,
                        residual=residual,
                        variance=variance,
                        basis_reduced=basis,
                        psi_reduced=psi,
                    )

                print(
                    f"    h={h:.8g} "
                    f"E0={energy:.16e} "
                    f"res={residual:.3e} "
                    f"var={variance:.3e} "
                    f"time={solve_time:.3f} s"
                )

        table_path = size_directory / "energies.csv"

        with table_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(records[0].keys()),
            )
            writer.writeheader()
            writer.writerows(records)

        print(f"Saved energy table: {table_path}")


# =====================================================================
# Command line
# =====================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Efficient symmetry-reduced ED for the periodic "
            "long-range TFIM."
        )
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Run the small-system full-versus-reduced validation "
            "and skip the production scan."
        ),
    )

    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the small-system validation.",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    should_validate = (
        RUN_SMALL_SYSTEM_VALIDATION
        and not arguments.skip_validation
    )

    if should_validate:
        validate_small_systems(OUTPUT_DIR)

    if not arguments.validate_only:
        run_scan()


if __name__ == "__main__":
    main()
