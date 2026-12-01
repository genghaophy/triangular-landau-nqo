# Triangular Landau Orbits & Nonlinear Quantum Oscillations (`triangular-landau-nqo`)

[![arXiv](https://img.shields.io/badge/arXiv-2611.39718-b31b1b.svg)](https://arxiv.org/abs/2611.39718)

Core microscopic algorithms, physical unit tests, figure-reproduction scripts, and processed numerical archives accompanying the manuscript:

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing  
> Preprint: [arXiv:2611.39718](https://arxiv.org/abs/2611.39718) (`cond-mat.mes-hall`)

This repository implements the length-gauge quantum Liouville theory, generalized Landau-level parity selection rules, closed-form nonlinear Lifshitz--Kosevich (NLLK) analytics, self-consistent Born approximation (SCBA) disorder checks, semiclassical Boltzmann benchmarks, and real-space Peierls tight-binding simulations for both warped topological Dirac surface states ($\alpha\text{-Sn}(111)$) and spinless gated Bernal bilayer graphene.

---

## Start Here: Where to Look

- **Want to read or reuse the core continuum physics algorithms?**  
  Start with the clean, plotting-free package **[`nqo_core/`](nqo_core/README.md)** (5 documented modules), the equation-by-equation **[`ALGORITHM_GUIDE.md`](ALGORITHM_GUIDE.md)**, and the 2-second runnable tutorial [`nqo_core/examples/quickstart_nqo_demo.py`](nqo_core/examples/quickstart_nqo_demo.py).
- **Want to verify key algebraic, symmetry, asymptotic, and cross-solver invariants?**  
  Run the automated Physical TDD suite in [`tests/test_nqo_core.py`](tests/test_nqo_core.py).
- **Want to reproduce every figure and table in the manuscript and Supplemental Material?**  
  Use [`src-code/`](src-code/README.md), which preserves every script name listed in Supplemental Material **Table S7** and delegates live core continuum kernels to `nqo_core/`.

---

## Repository Structure

```text
triangular-landau-nqo/
├── README.md                              # High-level overview & quickstart
├── ALGORITHM_GUIDE.md                     # Equation-by-equation mathematical & algorithmic reference
├── requirements.txt                       # Python dependencies
├── nqo_core/                              # ★ Clean, modular, plotting-free core algorithm package ★
│   ├── README.md                          # Module map & minimal API guide
│   ├── __init__.py                        # Unified public API exports
│   ├── operators.py                       # Magnetic (Pi, eta) algebra, symmetric-gauge basis, parity P_tilde
│   ├── models.py                          # Warped Dirac [Eq. (8)] & 4-band Bernal BLG [Eq. (C1)] Hamiltonians
│   ├── quantum_kinetic.py                 # Length-gauge Eqs. (1)-(4), Term I/II-a/II-b, dipole loop, flank rho(r)
│   ├── nllk.py                            # Closed-form NLLK [Eqs. (6), (9)] & Hall-bar theta_H/3 inversion [Eq. (7)]
│   ├── scba.py                            # Retarded scalar SCBA & Dirac Bethe-Salpeter angular ladder
│   └── examples/
│       └── quickstart_nqo_demo.py         # 2-second pedagogical walkthrough of the 5 core pillars
├── tests/
│   └── test_nqo_core.py                   # Physical TDD suite (commutators, parities, Eq. (2)<->(3), NLLK, BLG switch)
└── src-code/                              # ★ Full manuscript reproduction pipeline (SM Table S7 compatible) ★
    ├── README.md                          # Complete script & archive catalog
    ├── reproduce_all_figures.py           # One-command pipeline for all 12 figures
    ├── verify_tableS4_gamma_decomposition.py  # End Matter Table II & SM Table S4 verifier (uses nqo_core)
    ├── plot_fig1_landau_mechanism.py .. plot_fig4_endmatter_rho.py   # Main & End Matter Figs. 1-4
    ├── plot_figS1_S2_boltzmann_bridge.py .. plot_figS8_blg_quantum_rho.py  # SM Figs. S1-S8
    ├── plot_supplemental_figures.py       # Unified SM figure generator + PyMuPDF layout verifier
    ├── compute_fig*.py                    # Standalone heavy-compute archive builders
    ├── solver_*.py                        # Full-scale Boltzmann, SCBA, & Peierls tight-binding solvers
    └── data/                              # Precomputed .npz caches & digitized data (.csv)
```

---

## Requirements

- **Python** $\ge 3.10$
- Install dependencies:

```bash
pip install -r requirements.txt
```

*(Note: `nqo_core/` requires only `numpy` and `scipy`; `matplotlib`, `pymupdf`, `sympy`, and optional `python-pptx` are used by the figure/table reproduction scripts in `src-code/`.)*

---

## Quick Verification & Reproduction

Run from the repository root (`triangular-landau-nqo/`):

### 1. Run the core algorithm tutorial (~2 s) & Physical TDD unit tests
```bash
python3 nqo_core/examples/quickstart_nqo_demo.py
python3 -m unittest discover -s tests -v
```

### 2. Verify End Matter Table II & SM Table S4 (broadening decomposition + SymPy Eq. S43)
```bash
python3 src-code/verify_tableS4_gamma_decomposition.py --symbolic --convergence
```

### 3. Reproduce all 12 main-text, End Matter, and supplemental figures from bundled caches
```bash
python3 src-code/reproduce_all_figures.py
```
Generated PDF/SVG figures are written to `figures/` (excluded from git via `.gitignore`). To regenerate only the 4 main-text / End Matter figures (`Fig. 1`–`Fig. 4`):
```bash
python3 src-code/reproduce_all_figures.py --main
```

### 4. Recomputing caches from scratch
- Supplemental figure caches for `S2`, `S3`, `S6`, and `S7` can be recomputed directly from the microscopic solvers via `python3 src-code/plot_supplemental_figures.py --recompute` (`S1` and `S8` evaluate their active builders live; `S4` computes its Hall-rotation, projected-SCBA, and Dirac-ladder checks live while reading the full multi-level SCBA archive `data/figS4_scba_vertex_cache.npz`).
- Heavy-compute tight-binding disk/torus builders (`compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`) and the full SCBA disorder sweep (`solver_dirac_scba_disorder.py`) are standalone; `compute_fig2_dirac_crossover.py` and `compute_fig2_alpha_sn_envelopes.py` post-process upstream Dirac verification archives whose processed outputs are bundled in `src-code/data/fig2_*.npz`.

---

## Figure-to-Script Map (Matches SM Table S7)

### Main Text & End Matter (`Fig. 1`–`Fig. 4`)

| Figure | Description | Plotting Script (`src-code/`) | Core Modules / Archives |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Guiding-center scattering mechanism (linear SdH, static octupole, $\pm B_z$ chiral circulation) | `plot_fig1_landau_mechanism.py` | Self-contained two-column vector schematic (178 $\times$ 92 mm) |
| **Fig. 2** | Warped Dirac surface crossover, projected SCBA, & $\alpha\text{-Sn}(111)$ comparison | `plot_fig2_dirac_exp.py` | `nqo_core.scba`, `compute_fig2_*.py`, `solver_boltzmann_periodic.py`, `solver_dirac_landau_kubo.py`, `solver_dirac_scba_disorder.py`, `data/fig2_*.npz`, `data/digitized_data/*.csv` |
| **Fig. 3** | Gate-switchable orbital NQOs in Bernal bilayer graphene (disk + disordered torus) | `plot_fig3_bilayer_graphene.py` | `compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`, `solver_blg_continuum_landau.py`, `solver_blg_peierls_torus.py`, `data/fig3_*.npz` |
| **Fig. 4** | End Matter real-space local-filling vs.\ steady-state kernel evolution ($\pm B_z$, $\tilde{\Gamma}$ sweep) | `plot_fig4_endmatter_rho.py` | `nqo_core.models`, `nqo_core.operators`, `nqo_core.quantum_kinetic` ($N_{\mathrm{osc}}=22$, $n=4$) |

### Supplemental Material (`Fig. S1`–`Fig. S8`)

| Figure | Description | Plotting Script (`src-code/`) | Core Modules / Archives |
| :--- | :--- | :--- | :--- |
| **Fig. S1** | Weak-field Boltzmann channels, collocation, & periodic resolvent | `plot_figS1_S2_boltzmann_bridge.py` | `solver_boltzmann_*.py`, `solver_dirac_band_geometry.py`, `data/figS1_boltzmann_channels_cache.npz` |
| **Fig. S2** | Triangular Landau density, parity, & dipole-loop trace identity check | `plot_figS1_S2_boltzmann_bridge.py` | `solver_dirac_symmetric_orbit.py`, `data/figS2_triangular_orbit_cache.npz` |
| **Fig. S3** | Nonlinear Lifshitz--Kosevich benchmark & Zeeman $180^\circ$ phase flip | `plot_figS3_nllk_zeeman_phase.py` | `nqo_core.models`, `nqo_core.quantum_kinetic`, `nqo_core.nllk`, `data/figS3_nllk_zeeman_cache.npz` |
| **Fig. S4** | Hall-angle node rotation ($\theta_H/3$) & SCBA Bethe--Salpeter vertex checks | `plot_figS4_hall_rotation_scba.py` | `nqo_core.nllk`, `nqo_core.scba`, `solver_dirac_scba_disorder.py`, `data/figS4_scba_vertex_cache.npz` |
| **Fig. S5** | Four-sublattice Bernal BLG Peierls lattice, hoppings, & $\Delta n=\pm 3$ orbits | `plot_figS5_blg_lattice_hopping.py` | `solver_blg_continuum_landau.py` |
| **Fig. S6** | Continuum BLG valley-resolved triangular states & gate-parity switching | `plot_figS6_blg_valleys_parity.py` | `solver_blg_continuum_landau.py`, `data/figS6_blg_valleys_cache.npz` |
| **Fig. S7** | Open-disk BLG impurity-pinned triangular LDOS & octupole locking | `plot_figS7_blg_impurity_ldos.py` | Shift-invert Arnoldi tight-binding disk solver, `data/figS7_blg_impurity_ldos_cache.npz` |
| **Fig. S8** | Purely triangular BLG real-space local-filling vs.\ steady-state evolution | `plot_figS8_blg_quantum_rho.py` | `nqo_core.models`, `nqo_core.operators`, `nqo_core.quantum_kinetic` ($N_{\mathrm{osc}}=64$, $E=88.81\;\mathrm{meV}$) |

---

## Citation

If you use this codebase or datasets in your research, please cite:

```bibtex
@misc{Geng2026TriangularNQO,
  title         = {Nonlinear Quantum Oscillations from Triangular {Landau} Orbits},
  author        = {Geng, H. and Qi, G. Y. and Jia, K. X. and Sheng, L. and Xing, D. Y.},
  year          = {2026},
  eprint        = {2611.39718},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mes-hall},
  url           = {https://arxiv.org/abs/2611.39718}
}
```
