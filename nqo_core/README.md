# `nqo_core`: Core Algorithms Package

Clean, standalone, plotting-free implementation of the core continuum Landau-level algorithms for:

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing  
> Preprint: [arXiv:2611.39718](https://arxiv.org/abs/2611.39718)

For the equation-by-equation mathematical map and full coverage table (including lattice and Boltzmann solvers in `src-code/`), see [`../ALGORITHM_GUIDE.md`](../ALGORITHM_GUIDE.md).

## Module Map

| Module | Responsibility |
| :--- | :--- |
| [`operators.py`](operators.py) | Fock ladder $(a, a^\dagger)$, magnetic $(\bm{\Pi}, \bm{\eta})$ algebra for $\pm B_z$, symmetric-gauge wavefunctions $\phi_\nu^{(s_B)}(\bm{r})$, generalized Landau-level parity $\tilde{\mathcal{P}} = U(-1)^{\hat{n}}$ check |
| [`models.py`](models.py) | `LandauSystem` container; warped Dirac surface-state Hamiltonian [Eq. (8), SM Eq. (S62)] and four-band Bernal BLG Hamiltonian [Eq. (C1)] with paired-multiplet UV cutoffs |
| [`quantum_kinetic.py`](quantum_kinetic.py) | Nonperturbative length-gauge master current [Eqs. (1)–(2)], linear Kubo–Ando limit [Eq. (A1)], Term I / II-a / II-b decomposition & compact dipole loop [Eq. (3)], analytic-derivative real-space flank densities [Fig. 4, Fig. S8], single-cell regression [Table II / Table S4], and SI unit conversion helper |
| [`nllk.py`](nllk.py) | Closed-form Nonlinear Lifshitz–Kosevich (NLLK) formula [Eqs. (6), (9)], overflow-safe $R_T(x)$, universal $R_{\mathrm{wash}}$ & $\|\Delta\chi_o/\Delta\chi_e\|$ ratios, constant-current $C_3$ Hall-bar inversion & $\theta_H/3$ node shift [Eq. (7)] |
| [`scba.py`](scba.py) | Retarded scalar SCBA cotangent fixed-point solver, positive-field six-path frozen-vertex triangle loop, and short-range Dirac Bethe–Salpeter angular ladder [Fig. 2(b), Fig. S4] |
| [`examples/quickstart_nqo_demo.py`](examples/quickstart_nqo_demo.py) | Runnable 2-second pedagogical walkthrough of the five core physics pillars |

## Minimal Usage Example

```python
import numpy as np
from nqo_core import (
    build_warped_dirac_system,
    eval_sigma2_terms_eigenbasis,
    dipole_loop_sigma2,
    nllk_broadening_ratios,
)

# 1. Diagonalize warped Dirac Landau levels (e = hbar = v_F = |B_z| = 1)
sys_d = build_warped_dirac_system(n_osc=40, lam_w=0.025, sB=+1, paired_cutoff=True)

# 2. Evaluate exact Term I + Term II-a + Term II-b = Total [Main Text Eq. (3)]
E_probe = np.array([2.5, 3.0, 3.5])
res = eval_sigma2_terms_eigenbasis(sys_d.evals, sys_d.evecs, sys_d.eta_y, E_probe, Gamma=0.15)
assert res["max_identity_err"] < 1e-12

# 3. Cross-check against the compact three-step electric-dipole loop
dl = dipole_loop_sigma2(sys_d.evals, sys_d.eta_eigenbasis(np.pi / 2), B=1.0, energies=E_probe, Gamma=0.15)
assert np.allclose(dl, res["total"] / (2.0 * np.pi), atol=1e-14)

# 4. Universal analytical broadening ratios
R_wash, chi_ratio = nllk_broadening_ratios(tilde_Gamma=0.35)
```

For the SI/eV bilayer model (`build_blg_4band_si`), convert the reduced output `K_red` of `eval_sigma2_terms_eigenbasis` to SI sheet conductivity ($\mathrm{A}\cdot\mathrm{m}/\mathrm{V}^2$ per spin/valley sector) with `reduced_eV_lB_to_si_sigma2(K_red, system.params["lB_m"])`.

## Run Demo & Tests

```bash
python3 nqo_core/examples/quickstart_nqo_demo.py
python3 -m unittest discover -s tests -v
```
