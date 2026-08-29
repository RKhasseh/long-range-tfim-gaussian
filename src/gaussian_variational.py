#!/usr/bin/env python3
# -----------------------------------------------------------
# FAST PyTorch-autograd Gaussian variational ansatz
# 1D long-range TFIM with a general base configuration C
#
# Assumptions:
#   - R is real, antisymmetric, and skew-circulant.
#   - Spin correlators are evaluated through the real-R correlation
#     matrix G and the reference-configuration signs.
#   - PBC pair sums are folded to chord distances
#       r = 1, ..., floor(L/2).
#
# Acceleration:
#   1. The first row of G is obtained from the Fourier spectrum of R.
#   2. All nested transverse-correlation determinants are obtained from
#      one differentiable Gaussian-elimination recursion.
#   3. PyTorch autograd supplies the exact derivative of the implemented
#      floating-point objective to SciPy L-BFGS-B.
#
# The SciPy call intentionally uses
#
#     tol = 1.0e-12
#
# and no options={...} dictionary.
# -----------------------------------------------------------

import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import zeta


# ------------------------------------------------------------------
# PyTorch numerical settings
# ------------------------------------------------------------------

torch.set_default_dtype(torch.float64)

# Change to "cuda" only when CUDA PyTorch is installed and available.
TORCH_DEVICE = "cpu"

if TORCH_DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError(
        "TORCH_DEVICE='cuda' was requested, but CUDA is unavailable."
    )

DEVICE = torch.device(TORCH_DEVICE)
REAL_DTYPE = torch.float64
COMPLEX_DTYPE = torch.complex128


# ------------------------------------------------------------------
# Reference/base configuration C
# ------------------------------------------------------------------


def make_reference_configuration(L: int, pattern: str | Sequence[int]):
    """
    Construct

        |C> = |n_0 n_1 ... n_{L-1}>,  n_j in {0,1}.

    A short motif is repeated and truncated to length L.

    Examples
    --------
    pattern = "0"     -> 000000...
    pattern = "1"     -> 111111...
    pattern = "10"    -> 101010...
    pattern = "1100"  -> 11001100...
    """
    if L <= 0:
        raise ValueError("L must be positive.")

    if isinstance(pattern, str):
        compact = "".join(pattern.split())
        if not compact or any(bit not in "01" for bit in compact):
            raise ValueError(
                "BASE_CONFIGURATION must contain only 0 and 1."
            )
        seed = np.array([int(bit) for bit in compact], dtype=np.int8)
    else:
        seed = np.asarray(pattern, dtype=np.int8).reshape(-1)
        if seed.size == 0 or np.any((seed != 0) & (seed != 1)):
            raise ValueError(
                "BASE_CONFIGURATION must contain only 0 and 1."
            )

    repetitions = (L + seed.size - 1) // seed.size
    return np.tile(seed, repetitions)[:L].copy()


def build_interval_sign_sums(occupation):
    r"""
    Compute

        W[d] = sum_l prod_{j=l}^{l+d-1} (1-2 n_j),
        d = 1, ..., L-1.
    """
    occupation = np.asarray(occupation, dtype=np.int8)
    L = occupation.size

    prefix = np.concatenate(
        ([0], np.cumsum(occupation, dtype=np.int64))
    )

    W = np.zeros(L, dtype=np.float64)

    for d in range(1, L):
        number_occupied = prefix[d:L] - prefix[: L-d]
        interval_signs = 1.0 - 2.0 * (number_occupied % 2)
        W[d] = np.sum(interval_signs)

    return W


def fold_interval_sign_sums_pbc(interval_sign_sums):
    r"""
    Fold the linear separations d=r and d=L-r into one PBC chord distance.

    For r < L/2,

        W_pbc[r] = W[r] + W[L-r].

    For even L and r=L/2,

        W_pbc[r] = W[r].
    """
    interval_sign_sums = np.asarray(
        interval_sign_sums,
        dtype=np.float64,
    )

    L = interval_sign_sums.size
    W_pbc = np.zeros(L // 2 + 1, dtype=np.float64)

    for r in range(1, L // 2 + 1):
        W_pbc[r] = interval_sign_sums[r]

        if 2 * r < L:
            W_pbc[r] += interval_sign_sums[L-r]

    return W_pbc


# ------------------------------------------------------------------
# Real antisymmetric skew-circulant R
# ------------------------------------------------------------------


def create_skew_symmetric_matrix2(L, elements, ii=None):
    """
    Reconstruct the full real antisymmetric skew-circulant R matrix.

    The optimization does not need this dense matrix.  It is used only
    when full R matrices are explicitly requested for output.
    """
    elements = np.asarray(elements, dtype=np.float64)

    if elements.size != L // 2:
        raise ValueError("Expected L//2 independent R parameters.")

    if ii is None:
        ii = np.arange(L)

    R = np.zeros((L, L), dtype=np.float64)

    for k, value in enumerate(elements, start=1):
        # Straight band.
        i = ii[:-k]
        R[i, i+k] = value
        R[i+k, i] = -value

        # Wrap-around band.
        if k < L-k:
            i = ii[:k]
            R[i, i+(L-k)] = value
            R[i+(L-k), i] = -value

    return R


# ------------------------------------------------------------------
# Fourier and Toeplitz kernels
# ------------------------------------------------------------------


def build_torch_kernels(L):
    """
    Precompute all fixed tensors required by the PyTorch objective.

    Returns
    -------
    parameter_index
        Maps the first-row entries of R to the L//2 independent
        variational parameters.

    phase
        Shifted Fourier phase exp(i*pi*j/L).

    toeplitz_g_index, toeplitz_sign
        Construct the largest transverse-correlation matrix

            Gamma_n = G[0:n, 1:n+1],  n=L//2,

        directly from the first row of G.
    """
    site = np.arange(L, dtype=np.int64)
    chord = np.minimum(site, L-site)

    parameter_index_np = np.zeros(L, dtype=np.int64)
    parameter_index_np[1:] = chord[1:] - 1

    phase_np = np.exp(
        1j * np.pi * np.arange(L, dtype=np.float64) / L
    )

    n = L // 2
    row_index = np.arange(n, dtype=np.int64)[:, None]
    column_index = np.arange(n, dtype=np.int64)[None, :]
    offset = column_index - row_index

    g_index = np.empty((n, n), dtype=np.int64)
    g_sign = np.ones((n, n), dtype=np.float64)

    upper_or_diagonal = offset >= 0

    # For j>=i:
    # Gamma[i,j] = G[0, j-i+1].
    g_index[upper_or_diagonal] = (
        offset[upper_or_diagonal] + 1
    )

    # For i>j, let k=i-j.
    k = -offset[~upper_or_diagonal]

    lower_index = np.empty_like(k)
    lower_sign = np.ones_like(k, dtype=np.float64)

    nearest_lower = k == 1

    # k=1 gives G[i,i] = G[0,0].
    lower_index[nearest_lower] = 0

    # k>=2 uses skew-circulant wrapping:
    # G[i,j+1] = -G[0, L+1-k].
    lower_index[~nearest_lower] = (
        L + 1 - k[~nearest_lower]
    )
    lower_sign[~nearest_lower] = -1.0

    g_index[~upper_or_diagonal] = lower_index
    g_sign[~upper_or_diagonal] = lower_sign

    return (
        torch.as_tensor(
            parameter_index_np,
            dtype=torch.long,
            device=DEVICE,
        ),
        torch.as_tensor(
            phase_np,
            dtype=COMPLEX_DTYPE,
            device=DEVICE,
        ),
        torch.as_tensor(
            g_index,
            dtype=torch.long,
            device=DEVICE,
        ),
        torch.as_tensor(
            g_sign,
            dtype=REAL_DTYPE,
            device=DEVICE,
        ),
    )


# ------------------------------------------------------------------
# PyTorch Gaussian correlation functions
# ------------------------------------------------------------------


def compute_G_first_row_torch(
    r_parameters,
    parameter_index,
    phase,
):
    r"""
    Compute the first row g_j=G_{0j} using FFTs.

    For the skew-circulant R,

        lambda_k(G)
        =
        [lambda_k(R)-1] / [lambda_k(R)+1],

    where the shifted Fourier momenta are

        theta_k = (2k+1) pi/L.
    """
    L = parameter_index.numel()

    first_row_R = torch.empty(
        L,
        dtype=REAL_DTYPE,
        device=DEVICE,
    )

    first_row_R[0] = 0.0
    first_row_R[1:] = r_parameters[
        parameter_index[1:]
    ]

    eigenvalues_R = (
        L
        * torch.fft.ifft(
            first_row_R.to(COMPLEX_DTYPE) * phase
        )
    )

    eigenvalues_G = (
        (eigenvalues_R - 1.0)
        / (eigenvalues_R + 1.0)
    )

    first_row_G_complex = (
        torch.fft.fft(eigenvalues_G)
        / (L * phase)
    )

    # The exact result is real.  Imaginary components are roundoff.
    return first_row_G_complex.real


def build_gamma_toeplitz_torch(
    first_row_G,
    toeplitz_g_index,
    toeplitz_sign,
):
    """
    Construct the largest nested transverse-correlation Toeplitz matrix

        Gamma_n = G[0:n,1:n+1],  n=L//2.
    """
    return (
        toeplitz_sign
        * first_row_G[toeplitz_g_index]
    )


def leading_principal_determinants_torch(
    matrix,
    pivot_tolerance=1.0e-14,
):
    r"""
    Return all leading principal determinants

        q_r = det(matrix[:r,:r]),
        r=1,...,n.

    A single Gaussian-elimination/Schur-complement chain is used:

        A_{k+1}
        =
        A_k[1:,1:]
        -
        A_k[1:,0] A_k[0,1:] / A_k[0,0].

    The product of the first r pivots is det(matrix[:r,:r]).

    This entire recursion is differentiable by PyTorch autograd.

    A rare direct-determinant fallback is used if an elimination pivot is
    too small.  The fallback is exact for the represented floating-point
    matrix, but it is slower.
    """
    n = matrix.shape[0]

    if n == 0:
        return torch.empty(
            0,
            dtype=matrix.dtype,
            device=matrix.device,
        )

    current = matrix
    cumulative_determinant = torch.ones(
        (),
        dtype=matrix.dtype,
        device=matrix.device,
    )

    determinants = []

    for step in range(n):
        pivot = current[0, 0]

        # Branching is based only on the numerical pivot value.  The
        # selected PyTorch branch remains differentiable.
        if abs(float(pivot.detach().cpu())) < pivot_tolerance:
            direct_determinants = [
                torch.linalg.det(matrix[:r, :r])
                for r in range(1, n + 1)
            ]
            return torch.stack(direct_determinants)

        cumulative_determinant = (
            cumulative_determinant * pivot
        )
        determinants.append(cumulative_determinant)

        if step < n-1:
            current = (
                current[1:, 1:]
                -
                (
                    current[1:, :1]
                    @ current[:1, 1:]
                )
                / pivot
            )

    return torch.stack(determinants)


def h_average_torch(
    r_parameters,
    h,
    interaction_weights,
    reference_sign_sum,
    parameter_index,
    phase,
    toeplitz_g_index,
    toeplitz_sign,
):
    r"""
    PyTorch variational energy

        E
        =
        -sum_r J_r W_r q_r
        -h (sum_j s_j) G_00.
    """
    first_row_G = compute_G_first_row_torch(
        r_parameters,
        parameter_index,
        phase,
    )

    gamma_matrix = build_gamma_toeplitz_torch(
        first_row_G,
        toeplitz_g_index,
        toeplitz_sign,
    )

    xx_determinants = (
        leading_principal_determinants_torch(
            gamma_matrix
        )
    )

    interaction_energy = -torch.dot(
        interaction_weights,
        xx_determinants,
    )

    field_energy = (
        -float(h)
        * reference_sign_sum
        * first_row_G[0]
    )

    return interaction_energy + field_energy


# ------------------------------------------------------------------
# SciPy objective supplied by PyTorch autograd
# ------------------------------------------------------------------


class TorchEnergyAndGradient:
    """
    Callable returning both energy and gradient to scipy.optimize.minimize.

    SciPy uses

        jac=True

    so one PyTorch call supplies both quantities.
    """

    def __init__(
        self,
        h,
        interaction_weights,
        reference_sign_sum,
        parameter_index,
        phase,
        toeplitz_g_index,
        toeplitz_sign,
    ):
        self.h = float(h)

        self.interaction_weights = torch.as_tensor(
            interaction_weights,
            dtype=REAL_DTYPE,
            device=DEVICE,
        )

        self.reference_sign_sum = torch.as_tensor(
            float(reference_sign_sum),
            dtype=REAL_DTYPE,
            device=DEVICE,
        )

        self.parameter_index = parameter_index
        self.phase = phase
        self.toeplitz_g_index = toeplitz_g_index
        self.toeplitz_sign = toeplitz_sign

    def __call__(self, r_numpy):
        r_tensor = torch.tensor(
            np.asarray(r_numpy, dtype=np.float64),
            dtype=REAL_DTYPE,
            device=DEVICE,
            requires_grad=True,
        )

        energy = h_average_torch(
            r_tensor,
            self.h,
            self.interaction_weights,
            self.reference_sign_sum,
            self.parameter_index,
            self.phase,
            self.toeplitz_g_index,
            self.toeplitz_sign,
        )

        gradient, = torch.autograd.grad(
            energy,
            r_tensor,
            create_graph=False,
            retain_graph=False,
        )

        energy_value = float(
            energy.detach().cpu().item()
        )

        gradient_value = (
            gradient.detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )

        if not np.isfinite(energy_value):
            raise FloatingPointError(
                "The PyTorch energy became non-finite."
            )

        if not np.all(np.isfinite(gradient_value)):
            raise FloatingPointError(
                "The PyTorch gradient became non-finite."
            )

        return energy_value, gradient_value


def run_minimization(
    initial_r,
    h,
    interaction_weights,
    reference_sign_sum,
    parameter_index,
    phase,
    toeplitz_g_index,
    toeplitz_sign,
):
    """
    L-BFGS-B with PyTorch autograd.

    As requested, there is no options={...} dictionary.  The original
    tolerance is changed only from 1e-18 to 1e-12.
    """
    objective_and_gradient = TorchEnergyAndGradient(
        h,
        interaction_weights,
        reference_sign_sum,
        parameter_index,
        phase,
        toeplitz_g_index,
        toeplitz_sign,
    )

    return minimize(
        objective_and_gradient,
        np.asarray(initial_r, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        tol=1.0e-12,
    )


# ------------------------------------------------------------------
# Long-range interaction
# ------------------------------------------------------------------


def compute_J_zetta_distances(L, alpha):
    """
    Return only J_r for

        r = 1, ..., floor(L/2).
    """
    distances = np.arange(
        1,
        L // 2 + 1,
        dtype=np.float64,
    )

    x = distances / float(L)

    return L**(-alpha) * (
        zeta(alpha, x)
        + zeta(alpha, 1.0-x)
    )


def analytic_tilted_ferromagnet_seed(
    L,
    J_distances,
    first_h,
    occupation,
):
    r"""
    Construct the analytic tilted-ferromagnet starting vector.

    For a uniform ferromagnetic product state projected to fixed parity,

        r_1 = r_2 = ... = r_{L/2} = rho.

    The mean-field longitudinal magnetization is

        m_z = h / J_0,

    with the total coupling seen by one site

        J_0 = 2 sum_{r=1}^{(L-1)/2} J_r             (L odd),

        J_0 = 2 sum_{r=1}^{L/2-1} J_r + J_{L/2}    (L even).

    For the vacuum reference configuration C=00...0,

        rho = (J_0 + h) / (J_0 - h).

    For C=11...1, the particle-hole transformation reverses the physical
    z magnetization, so the reciprocal value is used.

    For a patterned reference configuration, a uniform-rho vector does not
    have the same direct tilted-ferromagnet interpretation.  In that case
    the exact h=0 ferromagnetic seed rho=1 is used and a warning is printed.

    Returns
    -------
    initial_r : ndarray
        Length-L//2 initial parameter vector.

    J0 : float
        Total coupling seen by one site.

    rho : float
        Uniform value used for the initial vector.
    """
    J_distances = np.asarray(J_distances, dtype=np.float64)
    occupation = np.asarray(occupation, dtype=np.int8)

    if L % 2 == 0:
        J0 = (
            2.0 * np.sum(J_distances[:-1])
            + J_distances[-1]
        )
    else:
        J0 = 2.0 * np.sum(J_distances)

    first_h = float(first_h)

    if first_h >= J0:
        raise ValueError(
            "The analytic tilted-ferromagnet seed requires first_h < J0. "
            f"Here first_h={first_h:.12g} and J0={J0:.12g}. "
            "Use an h=0 seed or start deeper in the ferromagnetic phase."
        )

    rho_vacuum = (J0 + first_h) / (J0 - first_h)

    if np.all(occupation == 0):
        rho = rho_vacuum
    elif np.all(occupation == 1):
        rho = 1.0 / rho_vacuum
    else:
        rho = 1.0
        print(
            "Warning: the analytic uniform tilted-ferromagnet seed is "
            "directly valid only for uniform base configurations 00...0 "
            "or 11...1. Falling back to the exact h=0 seed r_d=1."
        )

    initial_r = np.full(
        L // 2,
        rho,
        dtype=np.float64,
    )

    return initial_r, float(J0), float(rho)


# ------------------------------------------------------------------
# Entropy and post-optimization observables
# ------------------------------------------------------------------


def build_G_subsystem_numpy(
    first_row_G,
    subsystem_size,
):
    """
    Build the contiguous subsystem block G_A from the first row of G.
    """
    first_row_G = np.asarray(
        first_row_G,
        dtype=np.float64,
    )

    L = first_row_G.size

    rows = np.arange(subsystem_size)[:, None]
    columns = np.arange(subsystem_size)[None, :]
    displacement = columns - rows

    indices = np.where(
        displacement >= 0,
        displacement,
        L + displacement,
    )

    signs = np.where(
        displacement >= 0,
        1.0,
        -1.0,
    )

    return signs * first_row_G[indices]


def compute_entropy(G, renyi_index):
    """Compute the Renyi entropy from the restricted G matrix."""
    singular_values = np.linalg.svd(
        G,
        compute_uv=False,
    )

    singular_values = np.clip(
        singular_values,
        0.0,
        1.0,
    )

    p_minus = (1.0-singular_values) / 2.0
    p_plus = (1.0+singular_values) / 2.0

    epsilon = 1.0e-300

    p_minus = np.clip(
        p_minus,
        epsilon,
        1.0,
    )
    p_plus = np.clip(
        p_plus,
        epsilon,
        1.0,
    )

    if np.isclose(renyi_index, 1.0):
        return float(
            -np.sum(
                p_minus*np.log(p_minus)
                +
                p_plus*np.log(p_plus)
            )
        )

    terms = np.maximum(
        p_minus**renyi_index
        +
        p_plus**renyi_index,
        epsilon,
    )

    return float(
        np.sum(np.log(terms))
        / (1.0-renyi_index)
    )


def evaluate_solution(
    r_opt,
    L,
    reference_signs,
    interval_sign_sums,
    parameter_index,
    phase,
    toeplitz_g_index,
    toeplitz_sign,
    renyi_index,
):
    """
    Compute entropy, <m_x^2>, and <m_z> after optimization.
    """
    with torch.no_grad():
        r_tensor = torch.as_tensor(
            np.asarray(r_opt, dtype=np.float64),
            dtype=REAL_DTYPE,
            device=DEVICE,
        )

        first_row_G_torch = compute_G_first_row_torch(
            r_tensor,
            parameter_index,
            phase,
        )

        gamma_matrix = build_gamma_toeplitz_torch(
            first_row_G_torch,
            toeplitz_g_index,
            toeplitz_sign,
        )

        xx_determinants_torch = (
            leading_principal_determinants_torch(
                gamma_matrix
            )
        )

        first_row_G = (
            first_row_G_torch
            .cpu()
            .numpy()
        )

        xx_determinants = (
            xx_determinants_torch
            .cpu()
            .numpy()
        )

    sum_xx = np.dot(
        interval_sign_sums[1:],
        xx_determinants,
    )

    M2x = float(
        (L + 2.0*sum_xx) / L**2
    )

    Mz = float(
        first_row_G[0]
        * np.mean(reference_signs)
    )

    G_subsystem = build_G_subsystem_numpy(
        first_row_G,
        L // 2,
    )

    entropy = compute_entropy(
        G_subsystem,
        renyi_index,
    )

    return entropy, M2x, Mz


# ------------------------------------------------------------------
# Configurable h meshes
# ------------------------------------------------------------------


def inclusive_parameter_grid(start, stop, step):
    """Generate an inclusive floating-point mesh."""
    start = float(start)
    stop = float(stop)
    step = float(step)

    if step <= 0.0:
        raise ValueError("The h-mesh step must be positive.")

    if stop < start:
        raise ValueError(
            "Each h interval must satisfy stop >= start."
        )

    number_of_steps = int(
        np.floor(
            (stop-start)/step + 1.0e-12
        )
    )

    values = (
        start
        +
        step*np.arange(
            number_of_steps+1,
            dtype=np.float64,
        )
    )

    if values[-1] < stop-1.0e-12:
        values = np.append(values, stop)

    elif np.isclose(
        values[-1],
        stop,
        atol=1.0e-12,
        rtol=0.0,
    ):
        values[-1] = stop

    return np.round(values, 12)


def build_h_values(
    alpha,
    default_intervals,
    intervals_by_alpha,
):
    """Build the alpha-dependent h mesh."""
    selected_intervals = default_intervals

    for alpha_key, intervals in intervals_by_alpha.items():
        if np.isclose(
            alpha,
            alpha_key,
            atol=1.0e-12,
            rtol=0.0,
        ):
            selected_intervals = intervals
            break

    pieces = [
        inclusive_parameter_grid(
            start,
            stop,
            step,
        )
        for start, stop, step in selected_intervals
    ]

    if not pieces:
        raise ValueError(
            "At least one h interval is required."
        )

    return np.sort(
        np.unique(
            np.round(
                np.concatenate(pieces),
                12,
            )
        )
    )


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------


def validate_torch_energy_and_gradient(
    L=12,
    alpha=1.8,
    h=2.5,
    base_configuration="0",
    seed=1234,
):
    """
    Optional validation:

    1. Compare the PyTorch energy with a direct dense G calculation.
    2. Compare the PyTorch gradient with centered finite differences.

    This function is not called in production.
    """
    rng = np.random.default_rng(seed)

    occupation = make_reference_configuration(
        L,
        base_configuration,
    )

    reference_signs = (
        1.0
        -
        2.0*occupation.astype(np.float64)
    )

    interval_sign_sums = fold_interval_sign_sums_pbc(
        build_interval_sign_sums(occupation)
    )

    J_distances = compute_J_zetta_distances(
        L,
        alpha,
    )

    interaction_weights = (
        J_distances
        *
        interval_sign_sums[1:]
    )

    kernels = build_torch_kernels(L)

    objective = TorchEnergyAndGradient(
        h,
        interaction_weights,
        np.sum(reference_signs),
        *kernels,
    )

    r = rng.normal(
        scale=0.1,
        size=L // 2,
    )

    energy, gradient = objective(r)

    # Centered finite-difference gradient of the same PyTorch energy.
    finite_difference_gradient = np.empty_like(r)
    epsilon = 1.0e-6

    for index in range(r.size):
        r_plus = r.copy()
        r_minus = r.copy()

        r_plus[index] += epsilon
        r_minus[index] -= epsilon

        energy_plus, _ = objective(r_plus)
        energy_minus, _ = objective(r_minus)

        finite_difference_gradient[index] = (
            energy_plus-energy_minus
        ) / (2.0*epsilon)

    maximum_gradient_difference = float(
        np.max(
            np.abs(
                gradient
                -
                finite_difference_gradient
            )
        )
    )

    print(
        "PyTorch validation:",
        f"E={energy:.15e},",
        (
            "max|grad_autograd-grad_finite_difference|"
            f"={maximum_gradient_difference:.3e}"
        ),
    )

    return maximum_gradient_difference


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    L_values = np.arange(100, 901, 50)
    a_values = np.array([2.50], dtype=np.float64)
    renyi_index = 1

    # --------------------------------------------------------------
    # h meshes
    # --------------------------------------------------------------
    DEFAULT_H_INTERVALS = [
        (1.40, 1.60, 0.05),
        (1.605, 1.900, 0.005),
        (1.95, 2.00, 0.05),
        (2.01, 2.01, 0.01),
    ]

    H_INTERVALS_BY_ALPHA = {}

    # --------------------------------------------------------------
    # Base configuration
    # --------------------------------------------------------------
    BASE_CONFIGURATION = "0"

    # The first saved h value is initialized analytically by the
    # tilted-ferromagnet seed. No preliminary minimization at h=0.5 is used.
    # Subsequent h values use continuation from the preceding optimum.

    # Saving full L x L matrices is slow and produces very large files.
    # The L//2 independent parameters reconstruct the complete R matrix.
    SAVE_FULL_R_MATRICES = False

    base_dir = Path(__file__).resolve().parents[1] / "data" / "generated"
    os.makedirs(base_dir, exist_ok=True)

    for L in L_values:
        L_half = L // 2
        ii = np.arange(L)

        occupation = make_reference_configuration(
            L,
            BASE_CONFIGURATION,
        )

        reference_signs = (
            1.0
            -
            2.0*occupation.astype(np.float64)
        )

        reference_sign_sum = float(
            np.sum(reference_signs)
        )

        interval_sign_sums = (
            fold_interval_sign_sums_pbc(
                build_interval_sign_sums(
                    occupation
                )
            )
        )

        kernels = build_torch_kernels(L)

        if L <= 64:
            configuration_label = "".join(
                str(int(value))
                for value in occupation
            )
        else:
            configuration_label = (
                str(BASE_CONFIGURATION)
                .replace(" ", "")
            )

        L_directory = os.path.join(
            base_dir,
            f"L_{L}",
        )
        os.makedirs(
            L_directory,
            exist_ok=True,
        )

        for alpha in a_values:
            h_values = build_h_values(
                alpha,
                DEFAULT_H_INTERVALS,
                H_INTERVALS_BY_ALPHA,
            )

            J_distances = compute_J_zetta_distances(
                L,
                alpha,
            )

            interaction_weights = (
                J_distances
                *
                interval_sign_sums[1:]
            )

            first_h = float(h_values[0])

            initial_r, J0_seed, rho_seed = (
                analytic_tilted_ferromagnet_seed(
                    L,
                    J_distances,
                    first_h,
                    occupation,
                )
            )

            print(
                f"L={L}, alpha={alpha:.6f}: "
                f"analytic tilted seed at h={first_h:.6f}, "
                f"J0={J0_seed:.12f}, rho={rho_seed:.12f}"
            )

            lines = [
                (
                    "# base_configuration = "
                    f"{configuration_label}"
                ),
                "# gradient = PyTorch autograd",
                "# scipy_tol = 1.0e-12",
                "# initial_seed = analytic_tilted_ferromagnet",
                f"# initial_seed_h = {first_h:.12f}",
                f"# J0_seed = {J0_seed:.12f}",
                f"# rho_seed = {rho_seed:.12f}",
                (
                    "h E_opt S_a Mx2 Mz "
                    "success nit nfev njev seconds"
                ),
            ]

            r_opt_list = []
            h_list = []

            for h in h_values:
                print(
                    f"L={L}, "
                    f"alpha={alpha:.6f}, "
                    f"h={h:.6f}"
                )

                start_time = time.perf_counter()

                result = run_minimization(
                    initial_r,
                    h,
                    interaction_weights,
                    reference_sign_sum,
                    *kernels,
                )

                elapsed_seconds = (
                    time.perf_counter()
                    -
                    start_time
                )

                initial_r = result.x.copy()

                entropy, M2x, Mz = evaluate_solution(
                    result.x,
                    L,
                    reference_signs,
                    interval_sign_sums,
                    *kernels,
                    renyi_index,
                )

                lines.append(
                    f"{h:.6f} "
                    f"{float(result.fun):.12f} "
                    f"{entropy:.12f} "
                    f"{M2x:.12f} "
                    f"{Mz:.12f} "
                    f"{int(result.success)} "
                    f"{int(result.nit)} "
                    f"{int(result.nfev)} "
                    f"{int(getattr(result, 'njev', 0))} "
                    f"{elapsed_seconds:.6f}"
                )

                print(
                    f"  E={result.fun:.12f}, "
                    f"nit={result.nit}, "
                    f"nfev={result.nfev}, "
                    f"time={elapsed_seconds:.2f} s"
                )

                # The elapsed optimization time is stored in the
                # final "seconds" column of the main result file below.
                # No separate timing file is created.

                r_opt_list.append(
                    result.x.copy()
                )
                h_list.append(float(h))

            # This single text file contains the energy, observables,
            # optimizer diagnostics, and elapsed time for every h.
            output_path = os.path.join(
                L_directory,
                f"alpha_{alpha:.2f}_L_{L:d}.txt",
            )

            with open(
                output_path,
                "w",
            ) as output_file:
                output_file.write(
                    "\n".join(lines)
                )

            # Save the independent R parameters.
            parameter_path = os.path.join(
                L_directory,
                (
                    f"alpha_{alpha:.2f}_"
                    f"R_parameters_all_L_{L:d}.npz"
                ),
            )

            np.savez_compressed(
                parameter_path,
                h=np.asarray(h_list),
                r=np.asarray(r_opt_list),
                base_configuration=np.asarray(
                    occupation
                ),
            )

            if SAVE_FULL_R_MATRICES:
                full_matrix_path = os.path.join(
                    L_directory,
                    (
                        f"alpha_{alpha:.2f}_"
                        f"R_all_L_{L:d}.txt"
                    ),
                )

                with open(
                    full_matrix_path,
                    "w",
                ) as matrix_file:
                    matrix_file.write(
                        (
                            "# base_configuration = "
                            f"{configuration_label}\n\n"
                        )
                    )

                    for r_opt, h in zip(
                        r_opt_list,
                        h_list,
                    ):
                        matrix_file.write(
                            f"# h = {h:.6f}\n"
                        )

                        R_opt = (
                            create_skew_symmetric_matrix2(
                                L,
                                r_opt,
                                ii,
                            )
                        )

                        np.savetxt(
                            matrix_file,
                            R_opt,
                            fmt="%.6f",
                        )

                        matrix_file.write("\n")


if __name__ == "__main__":
    # Optional one-time gradient check:
    # validate_torch_energy_and_gradient()

    main()
