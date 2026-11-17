# Triangular Landau Orbits & Nonlinear Quantum Oscillations (`triangular-landau-nqo`)

Simulation code, figure-reproduction scripts, and processed numerical datasets accompanying the manuscript:

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, and L. Sheng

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
    ├── plot_fig1_landau_mechanism.py      # Main Fig. 1
    ├── plot_fig2_dirac_exp.py             # Main Fig. 2
    ├── plot_fig3_bilayer_graphene.py      # Main Fig. 3
    ├── plot_figS1_S2_boltzmann_bridge.py  # Supplemental Figs. S1 & S2
    ├── plot_figS3_nllk_zeeman_phase.py    # Supplemental Fig. S3
    ├── plot_figS4_hall_rotation_scba.py   # Supplemental Fig. S4
    ├── plot_figS5_blg_lattice_hopping.py  # Supplemental Fig. S5
    ├── plot_figS6_blg_valleys_parity.py   # Supplemental Fig. S6
    ├── plot_figS7_blg_impurity_ldos.py    # Supplemental Fig. S7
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

### 1. Reproduce all main-text and supplemental figures from cached archives
```bash
python3 src-code/reproduce_all_figures.py
```
Generated PDF/SVG figures are written to `figures/` (excluded from git via `.gitignore`).

### 2. Reproduce only the 3 main-text figures (`Fig. 1`–`Fig. 3`)
```bash
python3 src-code/reproduce_all_figures.py --main
```

### 3. Recompute numerical archives from scratch
To regenerate the `.npz` archives from the microscopic solvers rather than reading cached arrays in `src-code/data/`:

```bash
python3 src-code/plot_supplemental_figures.py --recompute
```
and run the standalone heavy-compute builders for main-text and SCBA datasets (`solver_dirac_landau_kubo.py` followed by `compute_fig2_alpha_sn_envelopes.py`, `compute_fig2_dirac_crossover.py`, `solver_dirac_scba_disorder.py`, `compute_fig3_blg_disk_ldos.py`, and `compute_fig3_blg_torus_disorder.py`).

---

## Figure-to-Script Map

### Main Text (`Fig. 1`–`Fig. 3`)

| Figure | Description | Plotting Script (`src-code/`) | Core Solvers & Archives |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Real-space triangular Landau orbit & 3-step cyclotron-dipole loop | `plot_fig1_landau_mechanism.py` | `solver_dirac_symmetric_orbit.py`, `data/fig1_landau_orbit_cache.npz` |
| **Fig. 2** | Warped Dirac surface crossover, SCBA, & $\alpha\text{-Sn}(111)$ comparison | `plot_fig2_dirac_exp.py` | `compute_fig2_dirac_crossover.py`, `compute_fig2_alpha_sn_envelopes.py`, `solver_boltzmann_periodic.py`, `solver_dirac_landau_kubo.py`, `solver_dirac_scba_disorder.py`, `data/fig2_*.npz`, `data/digitized_data/*.csv` |
| **Fig. 3** | Gate-switchable orbital NQOs in Bernal bilayer graphene (disk + disordered torus) | `plot_fig3_bilayer_graphene.py` | `compute_fig3_blg_disk_ldos.py`, `compute_fig3_blg_torus_disorder.py`, `solver_blg_continuum_landau.py`, `solver_blg_peierls_torus.py`, `data/fig3_*.npz` |

### Supplemental Material (`Fig. S1`–`Fig. S7`)

| Figure | Description | Plotting Script (`src-code/`) | Core Solvers & Archives |
| :--- | :--- | :--- | :--- |
| **Fig. S1** | Weak-field Boltzmann channels, collocation, & periodic resolvent | `plot_figS1_S2_boltzmann_bridge.py` | `solver_boltzmann_channels.py`, `solver_boltzmann_collocation.py`, `solver_boltzmann_periodic.py`, `solver_dirac_band_geometry.py`, `data/figS1_boltzmann_channels_cache.npz` |
| **Fig. S2** | Triangular Landau density, parity, & dipole-loop trace identity check | `plot_figS1_S2_boltzmann_bridge.py` | `solver_dirac_symmetric_orbit.py`, `data/figS2_triangular_orbit_cache.npz` |
| **Fig. S3** | Nonlinear Lifshitz--Kosevich benchmark & Zeeman $180^\circ$ phase flip | `plot_figS3_nllk_zeeman_phase.py` | Two-band Dirac dipole-loop solver vs. analytical NLLK, `data/figS3_nllk_zeeman_cache.npz` |
| **Fig. S4** | Hall-angle node rotation ($\theta_H/3$) & SCBA Bethe--Salpeter vertex checks | `plot_figS4_hall_rotation_scba.py` | `solver_hall_resistivity.py`, `solver_dirac_scba_disorder.py`, `data/figS4_scba_vertex_cache.npz` |
| **Fig. S5** | Four-sublattice Bernal BLG Peierls lattice, hoppings, & $\Delta n=\pm 3$ orbits | `plot_figS5_blg_lattice_hopping.py` | `solver_blg_continuum_landau.py` |
| **Fig. S6** | Continuum BLG valley-resolved triangular states & gate-parity switching | `plot_figS6_blg_valleys_parity.py` | `solver_blg_continuum_landau.py`, `data/figS6_blg_valleys_cache.npz` |
| **Fig. S7** | Open-disk BLG impurity-pinned triangular LDOS & octupole locking | `plot_figS7_blg_impurity_ldos.py` | Shift-invert Arnoldi tight-binding disk solver, `data/figS7_blg_impurity_ldos_cache.npz` |
