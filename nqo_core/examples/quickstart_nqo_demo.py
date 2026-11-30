#!/usr/bin/env python3
"""Quickstart pedagogical walkthrough of the core NQO algorithms in ``nqo_core``.

Runs in ~2 seconds with zero matplotlib dependencies and demonstrates all five
theoretical pillars of:

    Nonlinear Quantum Oscillations from Triangular Landau Orbits
    H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

1. Generalized Landau-level parity selection rules [Main Text Table I]
2. Exact Term I + II-a + II-b = Total decomposition & M_x*Theta mirror vanishing [Eq. (3)]
3. Closed-form NLLK formula vs. exact full-quantum dipole loop [Eqs. (3), (6), (9)]
4. Constant-current C_{3v} Hall-bar theta_H / 3 node rotation [Eq. (7)]
5. Gate-switchable, purely orbital NQOs in Bernal bilayer graphene [End Matter Eq. (C1)]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running directly as `python3 nqo_core/examples/quickstart_nqo_demo.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nqo_core import (
    angular_resistivity,
    build_blg_4band_natural,
    build_warped_dirac_system,
    check_generalized_parity,
    dipole_loop_sigma2,
    eval_sigma2_terms_eigenbasis,
    nllk_broadening_ratios,
    nllk_dirac_dimensionless,
    solve_dirac_angular_ladder,
)


def main() -> None:
    print("=" * 78)
    print("nqo_core Quickstart: Core Algorithms for Nonlinear Quantum Oscillations")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. Generalized Landau-level parity selection rule [Main Text Table I]
    # ------------------------------------------------------------------
    print("\n[1] Generalized Landau-Level Parity Selection Rules (P_tilde = U (-1)^n_hat)")
    sigma_z = np.diag([1.0, -1.0])
    dirac_clean = build_warped_dirac_system(n_osc=16, lam_w=0.0, sB=+1, paired_cutoff=True)
    dirac_warped = build_warped_dirac_system(n_osc=16, lam_w=0.03, sB=+1, paired_cutoff=True)
    chk_clean = check_generalized_parity(
        dirac_clean.H, dirac_clean.eta_y, sigma_z, dirac_clean.n_osc, dirac_clean.keep
    )
    chk_warped = check_generalized_parity(
        dirac_warped.H, dirac_warped.eta_y, sigma_z, dirac_warped.n_osc, dirac_warped.keep
    )
    print(f"  Unwarped Dirac (lam_w = 0.00): ||[P_tilde, H]||/||H|| = {chk_clean['comm_H_rel']:.2e}"
          f" -> forbids sigma^(2): {chk_clean['forbids_sigma2']}")
    print(f"  Warped   Dirac (lam_w = 0.03): ||[P_tilde, H]||/||H|| = {chk_warped['comm_H_rel']:.2e}"
          f" -> forbids sigma^(2): {chk_warped['forbids_sigma2']}")

    # ------------------------------------------------------------------
    # 2. Exact Term I + II-a + II-b = Total decomposition [Main Text Eq. (3)]
    # ------------------------------------------------------------------
    print("\n[2] Exact Eq. (3) Decomposition & M_x*Theta Mirror Symmetry (Warped Dirac)")
    sys_d = build_warped_dirac_system(n_osc=40, lam_w=0.025, sB=+1, paired_cutoff=True)
    pos = sys_d.evals[sys_d.evals > 0.1]
    E_n, hwc = float(pos[4]), float(0.5 * (pos[5] - pos[3]))
    Gamma = 0.35 * hwc
    E_probe = np.array([E_n - 0.20 * hwc])

    res_y = eval_sigma2_terms_eigenbasis(sys_d.evals, sys_d.evecs, sys_d.eta_y, E_probe, Gamma)
    res_x = eval_sigma2_terms_eigenbasis(sys_d.evals, sys_d.evecs, sys_d.eta_x, E_probe, Gamma)
    print(f"  E || y (B_z-even): Term I = {res_y['term_I'][0]:+.5e}, "
          f"II-a = {res_y['term_IIa'][0]:+.5e}, II-b = {res_y['term_IIb'][0]:+.5e}, "
          f"Total = {res_y['total'][0]:+.5e}")
    print(f"    Algebraic identity error |(I + II-a + II-b) - Total| = {res_y['max_identity_err']:.2e}")
    print(f"  E || x (B_z-odd) : Term I = {res_x['term_I'][0]:+.2e}, "
          f"II-a = {res_x['term_IIa'][0]:+.2e} (mirror-forbidden -> 0), "
          f"II-b = {res_x['term_IIb'][0]:+.5e}")

    R_wash, chi_rat = nllk_broadening_ratios(0.35)
    print(f"  Analytical NLLK ratios at tilde_Gamma = 0.35: "
          f"R_wash = {float(R_wash):.4f}, |chi_o / chi_e| = {float(chi_rat):.4f}")

    # ------------------------------------------------------------------
    # 3. Illustrative asymptotic comparison: full quantum loop vs. NLLK [Eqs. (3), (6), (9)]
    # ------------------------------------------------------------------
    print("\n[3] Illustrative Asymptotic Comparison: Full Quantum Loop vs. Closed-Form NLLK")
    mu = float(np.sqrt(80.0))  # F = mu^2 / 2 = 40.0
    invB_flank = 0.95625       # F / B = 38.25 -> sin(2 pi n_F) = +1 (oscillation peak)
    B_val = 1.0 / invB_flank
    sys_s3 = build_warped_dirac_system(n_osc=80, lam_w=2.0e-5, sB=+1, B=B_val, paired_cutoff=False)
    sig2_exact_x = dipole_loop_sigma2(sys_s3.evals, sys_s3.eta_eigenbasis(0.0), B_val, mu, 0.04)
    sig2_nllk_x = float(nllk_dirac_dimensionless(invB_flank, mu=mu, lam_w=2.0e-5, gamma=0.04, phi=0.0))
    print(f"  Full quantum dipole loop (oscillatory + smooth bg)   : {sig2_exact_x:+.6e}")
    print(f"  Asymptotic NLLK oscillatory peak at 1/B = {invB_flank:.5f}    : {sig2_nllk_x:+.6e}")
    print("  (Small ~3.6% offset reflects the smooth p = 0 background included in the raw loop.)")

    # ------------------------------------------------------------------
    # 4. Hall-bar theta_H / 3 angular node rotation [Eq. (7)] & SCBA ladder
    # ------------------------------------------------------------------
    print("\n[4] Hall-Bar Node Rotation [Eq. (7)] & Dirac Angular Ladder [Fig. S4(d)]")
    S, H_hall = 1.0, 0.5
    K = 1.0j  # pure chi_e (B_z-even, sin 3 phi -> nodes at 0, 60, 120 deg in sigma^(2))
    res_hall = angular_resistivity(K, S, H_hall, np.array([0.0, np.arctan2(H_hall, S) / 3.0]))
    theta_H_deg = float(np.rad2deg(res_hall["theta_H"]))
    print(f"  Hall angle theta_H = {theta_H_deg:.2f} deg -> predicted node shift = {theta_H_deg / 3.0:.2f} deg")
    print(f"  rho2_parallel(phi = theta_H / 3) = {res_hall['rho2_parallel'][1]:+.2e} (exact zero!)")

    _, _, _, ladder_rep = solve_dirac_angular_ladder(n_angles=144)
    print(f"  Dirac s-wave ladder: l = 1 enhancement = {ladder_rep['l1_vertex_enhancement']:.4f} (2.0), "
          f"l = 3 enhancement = {ladder_rep['l3_vertex_enhancement']:.6f} (1.0, unrenormalized)")

    # ------------------------------------------------------------------
    # 5. Purely orbital gate-switchable NQOs in Bernal BLG [Eq. (C1)]
    # ------------------------------------------------------------------
    print("\n[5] Purely Orbital Gate-Switchable NQOs in Bernal BLG (Zero SOC, g_s = 0)")
    B_blg, mu_blg, gamma_blg = 0.0035, 0.075, 0.0022
    for U0 in (+0.06, 0.0, -0.06):
        s2_tot = 0.0
        for tau_v in (+1, -1):
            blg_sys, _, _ = build_blg_4band_natural(n_ll=36, B=B_blg, tau_v=tau_v, U0=U0)
            s2_tot += float(
                dipole_loop_sigma2(blg_sys.evals, blg_sys.eta_eigenbasis(0.0), B_blg, mu_blg, gamma_blg)
            )
        print(f"  Gate bias U_0 = {U0:+.2f} eV -> total (+K + -K) sigma_xxx^(2) = {s2_tot:+.6e}")


if __name__ == "__main__":
    main()
