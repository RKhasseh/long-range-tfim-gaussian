# Reproducibility notes

## Model

The project studies the ferromagnetic one-dimensional long-range transverse-field Ising model

\[
H=-\sum_j\sum_{r\ge1}\frac{J}{r^\alpha}\sigma_j^x\sigma_{j+r}^x-h\sum_j\sigma_j^z.
\]

The numerical workflow restricts the variational state to a pure fermionic Gaussian manifold while retaining the long-range spin interaction in the variational energy.

## Supplied alpha=2.50 workflow

1. `src/gaussian_variational.py` implements the PyTorch-autograd Gaussian variational optimizer. Repository defaults are set to `alpha=2.50`, `L=100..900` in steps of 50, and the same field mesh represented by the supplied tables. Full regeneration is expensive and writes to `data/generated/`.
2. `analysis/validate_data.py` checks that all 17 expected sizes are present, every table contains 68 rows on the same field grid, every optimizer row reports success, and all required observables are finite.
3. `analysis/finite_size_scaling_alpha2p50.py` uses the **full** stored `Mx2 = <m_x^2>` without subtracting `1/L`. It determines the critical field from the maximum cross-size power-law-fit `R^2`, then performs a fixed-`h_c` collapse by optimizing `1/nu` and `beta/nu`.
4. `analysis/half_chain_entropy.py` locates the entropy peak for each size using a three-point quadratic interpolation and fits

   \[
   S_1(L/2)=A\log(L/\pi)+B+\frac{C}{L},\qquad c_{\rm eff}=3A.
   \]

5. `analysis/plot_entropy_vs_field.py` plots representative sizes using the supplied alpha=2.50 publication style and reads the critical field from the generated FSS summary.


## Reproduced values from the supplied data

Using all sizes `L=100,150,...,900`:

- Critical field from the `R^2` diagnostic: `h_c = 1.758561784464`.
- Maximum critical power-law fit quality: `R^2 = 0.999995699491`.
- `beta/nu` from the critical-point power law: `0.170987438467`.
- Best fixed-`h_c` collapse: `beta/nu = 0.166743381058`.
- Collapse exponent: `nu = 1.031332571655`.
- Collapse cost: `3.301832965351e-05`.
- Half-chain entropy fit: `c_eff = 0.462118724000 +/- 0.003030519059`.
- Half-chain entropy fit quality: `R^2 = 0.999935223532`.

## Magnetization convention

The stored quantity is used directly:

\[
\langle m_x^2\rangle
=\frac{1}{L^2}\sum_{i,j}\langle\sigma_i^x\sigma_j^x\rangle.
\]

The analysis does **not** replace this by `Mx2 - 1/L`. This choice matches the squared-magnetization definition used in the manuscript finite-size-scaling equations.

## Plotting

The FSS and entropy-versus-field plots preserve the style of the supplied alpha=2.50 plotting scripts: serif/LaTeX text when a local LaTeX installation is available, bold curves and markers, inward ticks, and the curated warm-orange to plum to blue palette. If LaTeX is unavailable, Matplotlib falls back to serif mathtext without changing the numerical analysis.

## Exact diagonalization

`src/exact_diagonalization.py` uses QuSpin and symmetry reduction. Install the optional ED environment with

```bash
pip install -r requirements-ed.txt
```

The ED solver is intentionally separate because QuSpin is not required for the Gaussian-data analysis.
