# Numerical Simulation and Figure-Reproduction Suite

Code and precomputed numerical archives accompanying the manuscript:

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing  
> Preprint: [arXiv:2611.39718](https://arxiv.org/abs/2611.39718)

> **Looking for clean, standalone core algorithms?**  
> See [`../nqo_core/`](../nqo_core/README.md) and [`../ALGORITHM_GUIDE.md`](../ALGORITHM_GUIDE.md). The live verification, real-space evolution, NLLK, Hall-inversion, and projected SCBA scripts below (`verify_tableS4_gamma_decomposition.py`, `plot_fig4_endmatter_rho.py`, `plot_figS8_blg_quantum_rho.py`, `plot_figS3_nllk_zeeman_phase.py`, `plot_figS4_hall_rotation_scba.py`, `solver_hall_resistivity.py`) delegate their core physics directly to `nqo_core/`, while preserving every script name cited in Supplemental Material Table S7 and every `.npz` cache provenance hash.

## Requirements

Python $\ge 3.10$ with the following scientific packages:
- `numpy >= 2.0`, `scipy >= 1.10`, `matplotlib >= 3.7`, `sympy >= 1.12`
- `pymupdf` (`fitz`, used by the automated PDF glyph/layout verifier in `plot_supplemental_figures.py`)
- `python-pptx` (optional, used only by `export_editable_pptx.py`)

## Quick Reproduction

From the repository root, regenerate all 4 main-text / End Matter figures (`figures/fig1_*.pdf`–`figures/fig4_*.pdf`), all 8 Supplemental Material figures (`figures/figS1_*.pdf`–`figures/figS8_*.pdf`), and (when `python-pptx` is installed) the editable vector PowerPoint deck from the bundled `.npz` caches:

```bash
python3 src-code/reproduce_all_figures.py
```

To regenerate only the 4 main-text / End Matter figures:

```bash
python3 src-code/reproduce_all_figures.py --main
```

To verify End Matter Table II and SM Table S4 (term-by-term broadening decomposition across $\tilde{\Gamma}$ for warped Dirac states and four-band Bernal BLG, plus SymPy verification of SM Eq. (S43)):

```bash
python3 src-code/verify_tableS4_gamma_decomposition.py --symbolic --convergence
```

To recompute Supplemental Material caches (`S2`, `S3`, `S6`, `S7`) from scratch instead of reading the bundled `.npz` archives in `src-code/data/` (`S1` and `S8` evaluate live; `S4` loads the bundled full-SCBA archive while evaluating Hall-rotation, projected-SCBA, and Dirac-ladder checks live):

```bash
python3 src-code/plot_supplemental_figures.py --recompute
```

## Directory and Script Organization

### 1. Pipeline Entry Points & Table Verifiers
| Script | Purpose |
| :--- | :--- |
| `reproduce_all_figures.py` | Master pipeline regenerating all 12 manuscript/End Matter/SM figures from bundled caches |
| `plot_supplemental_figures.py` | Unified generator and PyMuPDF layout verifier for Supplemental Figs. S1–S4, S6, S7, and S8 |
| `verify_tableS4_gamma_decomposition.py` | Standalone verification of End Matter Table II, SM Table S4, and SM Eq. (S43) across $\tilde{\Gamma}$ |
| `export_editable_pptx.py` | Exports editable vector PowerPoint slides (`figures/editable_figures_manuscript_nqo.pptx`) |
| `svg_utils.py` | Portable SVG font and STIX Private Use Area glyph sanitizer |

### 2. Main-Text & End Matter Figure Scripts (`figures/fig1_*.pdf`–`figures/fig4_*.pdf`)
| Figure | Script | Primary Solver / Data Archive |
| :--- | :--- | :--- |
| **Fig. 1** | `plot_fig1_landau_mechanism.py` | Self-contained double-column guiding-center scattering schematic (`178 x 92 mm`) |
| **Fig. 2** | `plot_fig2_dirac_exp.py` | `compute_fig2_dirac_crossover.py`, `compute_fig2_alpha_sn_envelopes.py`, `data/fig2_dirac_crossover_cache.npz`, `data/fig2_alpha_sn_decay_cache.npz`, `data/digitized_data/` |
| **Fig. 3** | `plot_fig3_bilayer_graphene.py` | `compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`, `data/fig3_blg_disk_ldos_cache.npz`, `data/fig3_blg_torus_disorder_cache.npz` |
| **Fig. 4** | `plot_fig4_endmatter_rho.py` | Paired-doublet warped Dirac eigensolver ($N_{\mathrm{osc}}=22$, $n=4$) |

### 3. Supplemental Material Figure Scripts (`figures/figS1_*.pdf`–`figures/figS8_*.pdf`)
| SM Figure | Script | Primary Solver / Data Archive |
| :--- | :--- | :--- |
| **Fig. S1** | `plot_figS1_S2_boltzmann_bridge.py` (`build_figS1`) | `solver_boltzmann_channels.py`, `solver_boltzmann_collocation.py`, `solver_boltzmann_periodic.py`, `data/figS1_boltzmann_channels_cache.npz` |
| **Fig. S2** | `plot_figS1_S2_boltzmann_bridge.py` (`build_figS2`) | `solver_dirac_symmetric_orbit.py`, `data/figS2_triangular_orbit_cache.npz` |
| **Fig. S3** | `plot_figS3_nllk_zeeman_phase.py` (`build_figS3`) | Two-band Dirac electric-dipole loop vs. analytical NLLK formula, `data/figS3_nllk_zeeman_cache.npz` |
| **Fig. S4** | `plot_figS4_hall_rotation_scba.py` (`build_figS4`) | `solver_hall_resistivity.py`, `solver_dirac_scba_disorder.py`, `data/figS4_scba_vertex_cache.npz` |
| **Fig. S5** | `plot_figS5_blg_lattice_hopping.py` | `solver_blg_continuum_landau.py` (Bernal BLG Peierls lattice & $\Delta n=\pm 3$ orbits) |
| **Fig. S6** | `plot_figS6_blg_valleys_parity.py` (`build_figS6`) | `solver_blg_continuum_landau.py`, `data/figS6_blg_valleys_cache.npz` |
| **Fig. S7** | `plot_figS7_blg_impurity_ldos.py` (`build_figS7`) | Symmetric-gauge open-disk BLG LDOS & octupole locking, `data/figS7_blg_impurity_ldos_cache.npz` |
| **Fig. S8** | `plot_figS8_blg_quantum_rho.py` | Direct paired-quadruplet 4-band BLG eigensolver ($N_{\mathrm{osc}}=64$, $E=88.81\;\mathrm{meV}$) |

### 4. Core Physics Solvers (`solver_*.py`)
- `solver_boltzmann_channels.py`: Closed-form rational semiclassical Boltzmann form factors $\mathcal{F}_{m,D,Z}(\beta,\kappa)$.
- `solver_boltzmann_collocation.py`: Finite-temperature angular Fourier-collocation Boltzmann PDE solver.
- `solver_boltzmann_periodic.py` & `solver_dirac_band_geometry.py`: Nonperturbative 2D $(E,\theta)$ periodic-resolvent Boltzmann solver on warped Dirac contours.
- `solver_hall_resistivity.py`: Constant-current Hall-bar tensor inversion and $\theta_H(B_z)/3$ node shift.
- `solver_dirac_symmetric_orbit.py`: Exact symmetric-gauge warped Dirac Landau eigenstate densities, ridges, and local orbital velocity currents.
- `solver_dirac_landau_kubo.py`: Two-band warped Dirac Landau-level electric-dipole-loop solver and sliding-window envelope extractor.
- `solver_dirac_scba_disorder.py`: Self-consistent Born approximation (SCBA) and single-insertion RA current-vertex solver.
- `solver_blg_continuum_landau.py`: Four-band Bernal bilayer graphene continuum Landau-level and electric-dipole-loop solver.
- `solver_blg_peierls_torus.py`: Four-sublattice Peierls tight-binding magnetic-torus sparse-LU Green's-function solver.
