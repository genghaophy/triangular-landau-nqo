# Triangular Landau Orbits & Nonlinear Quantum Oscillations (`triangular-landau-nqo`)

Simulation code, figure-reproduction scripts, and processed numerical datasets accompanying the manuscript:

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

This repository implements the length-gauge quantum Liouville theory, closed-form nonlinear Lifshitz--Kosevich (NLLK) analytics, self-consistent Born approximation (SCBA) disorder checks, semiclassical Boltzmann benchmarks, and real-space Peierls tight-binding simulations for both warped topological Dirac surface states ($\alpha\text{-Sn}(111)$) and spinless gated Bernal bilayer graphene.

---

## Repository Structure

```text
triangular-landau-nqo/
├── README.md
├── requirements.txt
└── src-code/
    ├── README.md                          # Detailed script & solver reference
    ├── reproduce_all_figures.py           # One-command pipeline for all figures
    ├── plot_supplemental_figures.py       # Unified SM figure generator + layout verifier
    ├── export_editable_pptx.py            # Optional editable PowerPoint figure exporter
    ├── svg_utils.py                       # Portable SVG font & STIX PUA sanitizer
    ├── plot_fig1_landau_mechanism.py      # Main Fig. 1 (guiding-center scattering mechanism)
    ├── plot_fig2_dirac_exp.py             # Main Fig. 2
    ├── plot_fig3_bilayer_graphene.py      # Main Fig. 3
    ├── plot_fig4_endmatter_rho.py         # End Matter Fig. 4 (real-space local-filling evolution)
    ├── plot_figS1_S2_boltzmann_bridge.py  # Supplemental Figs. S1 & S2
    ├── plot_figS3_nllk_zeeman_phase.py    # Supplemental Fig. S3
    ├── plot_figS4_hall_rotation_scba.py   # Supplemental Fig. S4
    ├── plot_figS5_blg_lattice_hopping.py  # Supplemental Fig. S5
    ├── plot_figS6_blg_valleys_parity.py   # Supplemental Fig. S6
    ├── plot_figS7_blg_impurity_ldos.py    # Supplemental Fig. S7
    ├── plot_figS8_blg_quantum_rho.py      # Supplemental Fig. S8 (purely triangular BLG local-filling evolution)
    ├── verify_tableS4_gamma_decomposition.py  # Reproduces End Matter Table II & SM Table S4 (all-Gamma breakdown)
    ├── compute_fig*.py                    # Standalone heavy-compute archive builders
    ├── solver_*.py                        # Core physics & tight-binding solver modules
    └── data/                              # Precomputed .npz caches & digitized data (.csv)
```

---

## Requirements

- **Python** $\ge 3.10$
- Core scientific packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

*(Note: `python-pptx` is optional and used only by `export_editable_pptx.py`; all PDF/SVG figure generation works without it.)*

---

## Quick Reproduction

Run from the repository root (`triangular-landau-nqo/`):

### 1. Reproduce all 12 main-text, End Matter, and supplemental figures from bundled caches
```bash
python3 src-code/reproduce_all_figures.py
```
Generated PDF/SVG figures are written to `figures/` (excluded from git via `.gitignore`).

### 2. Reproduce only the 4 main-text / End Matter figures (`Fig. 1`–`Fig. 4`)
```bash
python3 src-code/reproduce_all_figures.py --main
```

### 3. Verify End Matter Table II & SM Table S4 (broadening-regime decomposition across $\tilde{\Gamma}$)
```bash
python3 src-code/verify_tableS4_gamma_decomposition.py --symbolic --convergence
```

### 4. Recomputing caches vs. redrawing from bundled archives
- All 12 manuscript and Supplemental Material figures (`Fig. 1`–`Fig. 4`, `Fig. S1`–`Fig. S8`) reproduce directly from the bundled `.npz` archives and digitized CSVs in `src-code/data/` via `reproduce_all_figures.py`.
- Supplemental figure caches (`S1`–`S4`, `S6`–`S8`) can be recomputed directly from the microscopic solvers via:
```bash
python3 src-code/plot_supplemental_figures.py --recompute
```
- The heavy-compute tight-binding disk/torus builders (`compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`) and SCBA solver (`solver_dirac_scba_disorder.py`) are standalone; `compute_fig2_dirac_crossover.py` and `compute_fig2_alpha_sn_envelopes.py` post-process upstream Dirac verification archives whose processed outputs are already bundled in `src-code/data/fig2_*.npz`.

---

## Figure-to-Script Map

### Main Text & End Matter (`Fig. 1`–`Fig. 4`)

| Figure | Description | Plotting Script (`src-code/`) | Core Solvers & Archives |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Guiding-center scattering mechanism (linear SdH, static octupole, $\pm B_z$ chiral circulation) | `plot_fig1_landau_mechanism.py` | Self-contained double-column vector mechanism schematic (178 $\times$ 92 mm) |
| **Fig. 2** | Warped Dirac surface crossover, projected SCBA, & $\alpha\text{-Sn}(111)$ comparison | `plot_fig2_dirac_exp.py` | `compute_fig2_dirac_crossover.py`, `compute_fig2_alpha_sn_envelopes.py`, `solver_boltzmann_periodic.py`, `solver_dirac_landau_kubo.py`, `solver_dirac_scba_disorder.py`, `data/fig2_*.npz`, `data/digitized_data/*.csv` |
| **Fig. 3** | Gate-switchable orbital NQOs in Bernal bilayer graphene (disk + disordered torus) | `plot_fig3_bilayer_graphene.py` | `compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`, `solver_blg_continuum_landau.py`, `solver_blg_peierls_torus.py`, `data/fig3_*.npz` |
| **Fig. 4** | End Matter real-space local-filling vs.\ steady-state kernel evolution ($\pm B_z$, $\tilde{\Gamma}$ sweep) | `plot_fig4_endmatter_rho.py` | Direct paired-doublet warped Dirac eigensolver ($N_{\mathrm{osc}}=22$, $n=4$) |

### Supplemental Material (`Fig. S1`–`Fig. S8`)

| Figure | Description | Plotting Script (`src-code/`) | Core Solvers & Archives |
| :--- | :--- | :--- | :--- |
| **Fig. S1** | Weak-field Boltzmann channels, collocation, & periodic resolvent | `plot_figS1_S2_boltzmann_bridge.py` | `solver_boltzmann_channels.py`, `solver_boltzmann_collocation.py`, `solver_boltzmann_periodic.py`, `solver_dirac_band_geometry.py`, `data/figS1_boltzmann_channels_cache.npz` |
| **Fig. S2** | Triangular Landau density, parity, & dipole-loop trace identity check | `plot_figS1_S2_boltzmann_bridge.py` | `solver_dirac_symmetric_orbit.py`, `data/figS2_triangular_orbit_cache.npz` |
| **Fig. S3** | Nonlinear Lifshitz--Kosevich benchmark & Zeeman $180^\circ$ phase flip | `plot_figS3_nllk_zeeman_phase.py` | Two-band Dirac dipole-loop solver vs. analytical NLLK, `data/figS3_nllk_zeeman_cache.npz` |
| **Fig. S4** | Hall-angle node rotation ($\theta_H/3$) & SCBA Bethe--Salpeter vertex checks | `plot_figS4_hall_rotation_scba.py` | `solver_hall_resistivity.py`, `solver_dirac_scba_disorder.py`, `data/figS4_scba_vertex_cache.npz` |
| **Fig. S5** | Four-sublattice Bernal BLG Peierls lattice, hoppings, & $\Delta n=\pm 3$ orbits | `plot_figS5_blg_lattice_hopping.py` | `solver_blg_continuum_landau.py` |
| **Fig. S6** | Continuum BLG valley-resolved triangular states & gate-parity switching | `plot_figS6_blg_valleys_parity.py` | `solver_blg_continuum_landau.py`, `data/figS6_blg_valleys_cache.npz` |
| **Fig. S7** | Open-disk BLG impurity-pinned triangular LDOS & octupole locking | `plot_figS7_blg_impurity_ldos.py` | Shift-invert Arnoldi tight-binding disk solver, `data/figS7_blg_impurity_ldos_cache.npz` |
| **Fig. S8** | Purely triangular BLG real-space local-filling vs.\ steady-state evolution | `plot_figS8_blg_quantum_rho.py` | Direct paired-quadruplet 4-band BLG eigensolver ($N_{\mathrm{osc}}=64$, $E=88.81\;\mathrm{meV}$) |
