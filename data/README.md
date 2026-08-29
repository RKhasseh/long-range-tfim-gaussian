# Data

The tracked reference dataset is in `data/alpha_2p50/` and contains Gaussian-variational observable tables for

- interaction exponent: `alpha = 2.50`;
- system sizes: `L = 100, 150, ..., 900`;
- 68 transverse-field points per size;
- field range: `h = 1.40 ... 2.01`;
- base configuration: `0`;
- gradient: PyTorch autograd;
- SciPy minimization tolerance: `1e-12`.

Each size folder contains

- `alpha_2.50_L_<L>.txt`: optimized energy and observables (`E_opt`, `S_a`, `Mx2`, `Mz`) plus optimizer diagnostics.

The supplied alpha=2.50 reference bundle does **not** contain the matching optimized `R`-parameter NPZ archives. The production solver in `src/gaussian_variational.py` writes regenerated tables and compressed `R` parameters to `data/generated/`.

The finite-size-scaling analysis uses the stored `Mx2` directly as the full

\[
\langle m_x^2\rangle=L^{-2}\sum_{i,j}\langle\sigma_i^x\sigma_j^x\rangle,
\]

with no `1/L` subtraction.

Run

```bash
python run.py validate
```

to verify size coverage, field-grid consistency, successful optimization flags, finite values, and positive `Mx2`.
