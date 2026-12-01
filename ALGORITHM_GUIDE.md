# Algorithm & Equation Guide (`nqo_core`)

This document maps the core theoretical equations in the manuscript

> **Nonlinear Quantum Oscillations from Triangular Landau Orbits**  
> H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing  
> Preprint: [arXiv:2611.39718](https://arxiv.org/abs/2611.39718)

to their modular Python implementations in [`nqo_core/`](nqo_core/) and clarifies which specialized full-scale solvers remain in [`src-code/`](src-code/).

---

## 1. Repository Architecture & Coverage Matrix

The repository separates **clean, reusable core algorithms** from **manuscript figure-reproduction pipelines** while preserving every script path listed in Supplemental Material **Table S7**:

| Theoretical Component | Implementation Location | Status & Role |
| :--- | :--- | :--- |
| Magnetic ladder $(\bm{\Pi}, \bm{\eta})$, symmetric-gauge basis $\phi_\nu^{(s_B)}(\bm{r})$, generalized parity $\tilde{\mathcal{P}} = U(-1)^{\hat{n}}$ | `nqo_core/operators.py` | **Canonical core API** |
| Warped Dirac Landau model [Main Text Eq. (8), SM Eq. (S62)] & 4-band continuum Bernal BLG [End Matter Eq. (C1), SM Eq. (S73)] | `nqo_core/models.py` | **Canonical core API** (used live by `verify_tableS4`, `plot_fig4`, `plot_figS3`, `plot_figS8`) |
| Length-gauge kinetic engine [Main Text Eqs. (1)–(4), End Matter Eq. (A1)]: nonperturbative Eq. (2), Term I/II-a/II-b & dipole loop Eq. (3), real-space flank $\delta\rho^{(2)}(\bm{r})$, cell regression | `nqo_core/quantum_kinetic.py` | **Canonical core API** |
| Closed-form NLLK [Main Text Eqs. (6), (9)], universal broadening ratios [Table II], & $C_3$ Hall-bar inversion [Main Text Eq. (7)] | `nqo_core/nllk.py` | **Canonical core API** (used live by `plot_figS3`, `plot_figS4`, `solver_hall_resistivity.py`) |
| Retarded scalar SCBA cotangent fixed-point solver, positive-field six-path triangle loop, & Dirac angular ladder [Fig. 2(b), Fig. S4] | `nqo_core/scba.py` | **Canonical core API** (used live by `plot_fig2`, `plot_figS4`) |
| Semiclassical periodic-resolvent Boltzmann solver & warped band geometry [Fig. 2(a), Fig. S1] | `src-code/solver_boltzmann_*.py`, `src-code/solver_dirac_band_geometry.py` | **Full-scale legacy solver** (frozen to preserve bundled `.npz` provenance hashes) |
| Multi-level SCBA disorder sweep & velocity-gauge Kubo envelope pipeline [Fig. 2(d), Fig. S4] | `src-code/solver_dirac_scba_disorder.py`, `src-code/solver_dirac_landau_kubo.py` | **Full-scale legacy solver** |
| Real-space Peierls tight-binding Bernal BLG (open-disk LDOS, disordered magnetic torus, velocity-gauge traces) [Main Text Eq. (10), Fig. 3, Fig. S7] | `src-code/solver_blg_peierls_torus.py`, `src-code/compute_fig3_*.py`, `src-code/plot_figS7_blg_impurity_ldos.py` | **Full-scale lattice solver** |
| Unmodified continuum BLG reference [Fig. S5, Fig. S6] | `src-code/solver_blg_continuum_landau.py` | **Frozen regression reference** (SHA-256 checked by `figS6_blg_valleys_cache.npz`; cross-checked against `nqo_core` in `tests/test_nqo_core.py`) |
| Subleading $\mathcal{O}(1/n_0)$ Term I residue identity [SM Eq. (S43)] | `src-code/verify_tableS4_gamma_decomposition.py --symbolic` | **Symbolic SymPy verification** |
| Two-band BLG Schur reduction & two-valley NLLK interference [End Matter Eqs. (C2)–(C3)] | Manuscript End Matter & SM Sec. S5 | **Analytic result** (verified numerically by unprojected 4-band BLG calculations) |

---

## 2. Equation-to-Code Reference Map (`nqo_core`)

| Manuscript / SM Reference | Physical Content | `nqo_core` Function |
| :--- | :--- | :--- |
| Main Text (Sec. II), SM Eqs. (S1)–(S2) | Magnetic algebra $[\Pi_x, \Pi_y] = -\mathrm{i} s_B \hbar^2 / \ell_B^2$, $\bm{\eta} = -s_B(\ell_B^2/\hbar)\bm{e}_z \times \bm{\Pi}$ | `operators.kinetic_and_cyclotron_operators()` |
| Main Text Table I, SM Eq. (S22) | Generalized Landau-level parity $\tilde{\mathcal{P}} = U (-1)^{\hat{n}}$ selection check | `operators.check_generalized_parity()` |
| SM Eq. (S24) | Symmetric-gauge $m = 0$ real-space oscillator basis $\phi_\nu^{(s_B)}(x, y)$ | `operators.symmetric_gauge_basis()` |
| Main Text Eqs. (1)–(2) | Nonperturbative length-gauge stationary kinetic equation & guiding-center master identity $j_\parallel = \frac{e}{2\pi\ell_B^2\tau_q}(\langle\eta_\parallel\rangle_{\mathrm{inj}} - \langle\eta_\parallel\rangle_{\mathcal{F}})$ | `quantum_kinetic.eval_length_gauge_master_current()` |
| End Matter Eq. (A1) | Linear Kubo–Greenwood / guiding-center diffusion limit $\sigma_{\parallel\parallel}^{(1)}$ | `quantum_kinetic.eval_sigma1_kubo_ando()` |
| Main Text Eq. (3), SM Eqs. (S14), (S38)–(S40) | Term (I) orbital deformation + Term (II-a) static octupole + Term (II-b) chiral circulation = Total | `quantum_kinetic.eval_sigma2_terms_eigenbasis()` |
| Main Text Eq. (3), SM Eqs. (S16)–(S18) | Compact three-step electric-dipole loop for $\sigma_\parallel^{(2)}$ | `quantum_kinetic.dipole_loop_sigma2()` |
| Main Text Eq. (4) | $C_{3v}$ / $3m'$ threefold angular law $\sigma_\parallel^{(2)}(\phi) = \chi_e \sin 3\phi + \chi_o \cos 3\phi$ | `quantum_kinetic.c3v_angular_channels()` |
| Main Text Eq. (5) (octupole expectation) | Static orbital octupole $\langle\alpha|\eta_\parallel^3|\alpha\rangle$ (full $M_x\Theta$ channel duality in Appendix A) | `LandauSystem.octupole_moment()` |
| End Matter Appendix B, Fig. 4, SM Fig. S8 | Analytic-derivative real-space local-filling $\delta\rho_{\mathrm{inj,sym}}^{(2)}$ vs. steady-state $\delta\rho_{\mathcal{F}}^{(2)}$ flank kernels | `quantum_kinetic.eval_realspace_flank_densities()` |
| End Matter Table II, SM Table S4 | Broadening-regime decomposition across $\tilde{\Gamma} = \Gamma / (\hbar |\omega_c|)$ over an $E_n$-centered Landau cell | `quantum_kinetic.decompose_landau_cell()` |
| Main Text Eqs. (6), (9), Table II | Closed-form NLLK formula, $R_{\mathrm{wash}}(\tilde{\Gamma})$, and $\|\Delta\chi_o/\Delta\chi_e\|$ | `nllk.nllk_dirac_dimensionless()`, `nllk.nllk_broadening_ratios()` |
| Main Text Eq. (7) | Constant-current $C_3$ Hall-bar inversion & $\Delta\phi_{\mathrm{node}} = \theta_H / 3$ node shift | `nllk.nonlinear_resistivity()`, `nllk.angular_resistivity()` |
| Main Text Eq. (8), SM Eq. (S62) | Warped Dirac surface-state Landau Hamiltonian with exact curvature & paired-doublet cutoff | `models.build_warped_dirac_system()` |
| End Matter Eq. (C1), SM Eq. (S73) | Four-band Bernal BLG Landau Hamiltonian with paired-quadruplet cutoff | `models.build_blg_4band_si()`, `models.build_blg_4band_natural()` |
| Main Text Fig. 2(b), SM Sec. S3 C, Fig. S4 | Retarded scalar SCBA cotangent solver, positive-field six-path triangle loop, & Dirac angular ladder | `scba.solve_scalar_scba_landau()`, `scba.eval_projected_scba_loop()`, `scba.solve_dirac_angular_ladder()` |

---

## 3. Step-by-Step Algorithmic Notes & Unit Conventions

### 3.1 Magnetic Operators & Finite-Cutoff Behavior (`operators.py`, `models.py`)
On a truncated harmonic-oscillator basis $\nu = 0, \dots, N_{\mathrm{osc}} - 1$, the kinetic momentum operators obey
$$[\Pi_x, \Pi_y] = -\frac{\mathrm{i} s_B}{\ell_B^2}\Big(I - N_{\mathrm{osc}}\,|N_{\mathrm{osc}}-1\rangle\langle N_{\mathrm{osc}}-1|\Big),$$
so the continuum algebra $[\Pi_x, \Pi_y] = -\mathrm{i} s_B / \ell_B^2$ and $[\eta_a, \Pi_b] = \mathrm{i}\delta_{ab}$ holds on the interior subspace $0 \le \nu < N_{\mathrm{osc}} - 1$. In `build_warped_dirac_system()`, the band curvature term $\bm{\Pi}^2 / (2 m^*) = (|B|/m^*)(\hat{n} + \tfrac{1}{2})$ is built directly in the number basis [SM Eq. (S62)] rather than by squaring truncated $\Pi_{x,y}$ matrices, avoiding boundary truncation error at $\nu = N_{\mathrm{osc}} - 1$.

**Paired-multiplet truncation (`paired_cutoff=True`)**: Dropping the lone unpaired UV boundary orbital in Dirac (or the 4 unpaired UV boundary orbitals in 4-band BLG) eliminates spurious UV zero modes in the unwarped limit. When warping mixes states across the UV boundary, low-energy eigenstates and conductivities converge systematically with $N_{\mathrm{osc}}$ (see SM Subsec. S4 B and `verify_tableS4_gamma_decomposition.py --convergence`).

### 3.2 Length-Gauge Engine & Unit Conversion (`quantum_kinetic.py`)
- **`eval_length_gauge_master_current()`** directly evaluates Main Text Eqs. (1)–(2) at finite electric field $E_\parallel$ using composite Gauss–Legendre panels anchored around the thermal transition layers at $\mu$ and $\mu \pm |E_\parallel|\max|\eta|$, remaining accurate even at very low temperature $T$. Because $j_\parallel(E_\parallel) = \sigma^{(1)} E_\parallel + \sigma^{(2)} E_\parallel^2 + \cdots$, taking $\frac{1}{2}\partial_{E_\parallel}^2 j_\parallel |_{0}$ recovers Main Text Eq. (3).
- **`eval_sigma2_terms_eigenbasis()`** and **`dipole_loop_sigma2()`** evaluate Main Text Eq. (3) at $T = 0$. The former separates Terms I, II-a, and II-b and returns the live algebraic residual `max_identity_err = max|(I + II-a + II-b) - Total|` (typically $10^{-16}\text{--}10^{-12}$ depending on model scale and conditioning).
- **`eval_realspace_flank_densities()`** defaults to **exact analytical resolvent derivatives** ($\partial_E G_0^{r,a} = -(G_0^{r,a})^2$), ensuring scale-invariant accuracy in both dimensionless and SI/eV units at arbitrarily narrow linewidth $\Gamma$.
- **Recovering SI sheet conductivity from `build_blg_4band_si()`**: Because `build_blg_4band_si()` returns energies in **eV** and dimensionless cyclotron coordinates $\tilde{\bm{\eta}} = \bm{\eta}/\ell_B$ (with physical $\ell_B$ in meters stored in `system.params["lB_m"]`), the reduced loop output $K_{\mathrm{red}}$ from `eval_sigma2_terms_eigenbasis()` has units $\mathrm{eV}^{-1}$. Convert it to SI 2D sheet conductivity $[\mathrm{A}\cdot\mathrm{m}/\mathrm{V}^2]$ per modeled spin/valley sector via `reduced_eV_lB_to_si_sigma2(K_red, lB_m)`:
  $$\sigma_{\mathrm{SI}}^{(2)} = \frac{e^3 \ell_B}{2\pi\hbar \, J_{\mathrm{per\,eV}}} K_{\mathrm{red}} = \frac{e^2 \ell_B}{2\pi\hbar} K_{\mathrm{red}}.$$

---

## 4. Quick Verification Commands

```bash
# 1. Run the 2-second pedagogical walkthrough covering the 5 core pillars
python3 nqo_core/examples/quickstart_nqo_demo.py

# 2. Run the automated Physical TDD unit test suite
python3 -m unittest discover -s tests -v

# 3. Reproduce End Matter Table II, SM Table S4, UV convergence, & SymPy Eq. (S43)
python3 src-code/verify_tableS4_gamma_decomposition.py --symbolic --convergence
```
