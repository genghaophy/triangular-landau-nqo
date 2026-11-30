#!/usr/bin/env python3
"""Physical Test-Driven Development (TDD) verification suite for ``nqo_core``.

Verifies core algebraic, symmetry, asymptotic, edge-case, and cross-solver
invariants of the manuscript:

    Nonlinear Quantum Oscillations from Triangular Landau Orbits
    H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src-code"
for path in (str(REPO_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from nqo_core import (
    E_CHARGE,
    HBAR,
    angular_resistivity,
    build_blg_4band_natural,
    build_blg_4band_si,
    build_warped_dirac_system,
    c3v_angular_channels,
    check_generalized_parity,
    dipole_loop_sigma2,
    drude_nonlinear_resistivity,
    eval_length_gauge_master_current,
    eval_projected_scba_loop,
    eval_realspace_flank_densities,
    eval_sigma1_kubo_ando,
    eval_sigma2_terms_eigenbasis,
    kinetic_and_cyclotron_operators,
    lifshitz_kosevich_thermal,
    nllk_broadening_ratios,
    nllk_dirac_dimensionless,
    nonlinear_resistivity,
    reduced_eV_lB_to_si_sigma2,
    solve_dirac_angular_ladder,
    solve_scalar_scba_landau,
    symmetric_gauge_basis,
)


class TestOperatorAlgebraAndParity(unittest.TestCase):
    """Verify magnetic commutation relations, cutoffs, analytic spectra, and parity [Table I]."""

    def test_magnetic_commutators_both_field_signs(self):
        n_osc = 18
        inner = slice(0, n_osc - 2)
        for sB in (+1, -1):
            for lB in (1.0, 2.3):
                ops = kinetic_and_cyclotron_operators(n_osc, sB=sB, lB=lB)
                Pi_x, Pi_y = ops["Pi_x"], ops["Pi_y"]
                eta_x, eta_y = ops["eta_x"], ops["eta_y"]

                comm_Pi = (Pi_x @ Pi_y - Pi_y @ Pi_x)[inner, inner]
                comm_eta = (eta_x @ eta_y - eta_y @ eta_x)[inner, inner]
                comm_ex_px = (eta_x @ Pi_x - Pi_x @ eta_x)[inner, inner]
                comm_ey_py = (eta_y @ Pi_y - Pi_y @ eta_y)[inner, inner]
                comm_ex_py = (eta_x @ Pi_y - Pi_y @ eta_x)[inner, inner]

                eye_in = np.eye(n_osc - 2, dtype=np.complex128)
                self.assertLess(np.max(np.abs(comm_Pi - (-1j * sB / lB**2) * eye_in)), 1e-13)
                self.assertLess(np.max(np.abs(comm_eta - (-1j * sB * lB**2) * eye_in)), 1e-13)
                self.assertLess(np.max(np.abs(comm_ex_px - 1j * eye_in)), 1e-13)
                self.assertLess(np.max(np.abs(comm_ey_py - 1j * eye_in)), 1e-13)
                self.assertLess(np.max(np.abs(comm_ex_py)), 1e-13)

    def test_analytic_warped_dirac_curvature_and_zeeman_spectrum_sm_eq_s62(self):
        """Verify exact unwarped Dirac spectrum with curvature 1/m* and Zeeman [SM Eq. (S62)] for +/-B_z."""
        n_osc = 20
        B = 1.7
        inv_mstar = 0.2
        delta_z = 0.13
        omega_D = np.sqrt(2.0 * B)
        omega_M = inv_mstar * B

        for sB in (+1, -1):
            sys_d = build_warped_dirac_system(
                n_osc=n_osc, lam_w=0.0, sB=sB, B=B, delta_z=delta_z, inv_mstar=inv_mstar, paired_cutoff=True
            )
            # SM Eq. (S62): delta_B^(sB) = Delta_Z - (1/2) sB Omega_M
            delta_B = delta_z - 0.5 * sB * omega_M
            expected = [-sB * delta_B]
            for n in range(1, n_osc):
                eps_n = np.sqrt(n * omega_D**2 + delta_B**2)
                expected.append(n * omega_M - eps_n)
                expected.append(n * omega_M + eps_n)
            expected = np.sort(np.array(expected, dtype=float))
            self.assertEqual(len(sys_d.evals), len(expected))
            self.assertLess(np.max(np.abs(sys_d.evals - expected)), 1e-12)

    def test_paired_cutoffs_eliminate_spurious_uv_zero_modes(self):
        # Unwarped Dirac has 1 physical zero mode (|dn, 0> for sB=+1)
        d_paired = build_warped_dirac_system(n_osc=20, lam_w=0.0, sB=+1, paired_cutoff=True)
        d_rect = build_warped_dirac_system(n_osc=20, lam_w=0.0, sB=+1, paired_cutoff=False)
        self.assertEqual(int(np.sum(np.abs(d_paired.evals) < 1e-10)), 1)
        self.assertEqual(int(np.sum(np.abs(d_rect.evals) < 1e-10)), 2)

        # Unbiased unwarped 4-band BLG has 2 physical zero modes (nu=0,1 on A1 for tau*sB=+1).
        # Rectangular cutoff leaves 4 unpaired UV orbitals: B2_{N-2}, B2_{N-1} give 2 spurious
        # zero modes (4 total), while A2_{N-1}, B1_{N-1} pair via gamma_1 at E = +/- gamma_1.
        b_paired = build_blg_4band_si(n_osc=20, v3_ratio=0.0, U0=0.0, tau_v=+1, sB=+1, paired_cutoff=True)
        b_rect = build_blg_4band_si(n_osc=20, v3_ratio=0.0, U0=0.0, tau_v=+1, sB=+1, paired_cutoff=False)
        self.assertEqual(int(np.sum(np.abs(b_paired.evals) < 1e-10)), 2)
        self.assertEqual(int(np.sum(np.abs(b_rect.evals) < 1e-10)), 4)

    def test_generalized_parity_selection_rules_including_paired_offdiagonal_valley_swap(self):
        sigma_z = np.diag([1.0, -1.0])
        sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]])

        # 1. Unwarped Dirac preserves P_tilde = sigma_z (-1)^n_hat -> sigma^(2) = 0
        d0 = build_warped_dirac_system(n_osc=18, lam_w=0.0, sB=+1, paired_cutoff=True)
        chk0 = check_generalized_parity(d0.H, d0.eta_y, sigma_z, d0.n_osc, d0.keep)
        self.assertTrue(chk0["forbids_sigma2"])
        sig2_0 = dipole_loop_sigma2(d0.evals, d0.eta_eigenbasis(np.pi / 2), 1.0, 2.3, 0.12)
        self.assertLess(abs(sig2_0), 1e-14)

        # 2. Warped Dirac breaks sigma_z (-1)^n_hat -> finite sigma^(2)
        dw = build_warped_dirac_system(n_osc=18, lam_w=0.03, sB=+1, paired_cutoff=True)
        chkw = check_generalized_parity(dw.H, dw.eta_y, sigma_z, dw.n_osc, dw.keep)
        self.assertFalse(chkw["forbids_sigma2"])
        sig2_w = dipole_loop_sigma2(dw.evals, dw.eta_eigenbasis(np.pi / 2), 1.0, 2.3, 0.12)
        self.assertGreater(abs(sig2_w), 1e-4)

        # 3. Pure warping on parabolic band (v_F = Delta_Z = 0) preserves spin-swap sigma_x (-1)^n_hat
        ops = kinetic_and_cyclotron_operators(14, sB=+1, lB=1.0)
        Hw_orb = 0.03 * (ops["Pi_p"] @ ops["Pi_p"] @ ops["Pi_p"] + ops["Pi_m"] @ ops["Pi_m"] @ ops["Pi_m"])
        H_para = np.kron(np.eye(2), np.diag(np.arange(14, dtype=float) + 0.5)).astype(np.complex128)
        H_para += np.kron(sigma_z, Hw_orb)
        eta_y_2 = np.kron(np.eye(2), ops["eta_y"])
        chk_swap = check_generalized_parity(H_para, eta_y_2, sigma_x, 14)
        self.assertTrue(chk_swap["forbids_sigma2"])

        # 4. Unbiased two-valley BLG (U_0 = 0) with PAIRED-QUADRUPLET cutoff and off-diagonal
        #    valley-sublattice swap P_BLG = nu_x (x) Sigma_x (x) (-1)^n_hat for BOTH +/-B_z
        n_ll = 14
        nu_x = np.array([[0.0, 1.0], [1.0, 0.0]])
        Sigma_x = np.kron(np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]))  # A1<->B2, A2<->B1
        U_blg = np.kron(nu_x, Sigma_x)
        for sB in (+1, -1):
            b_p = build_blg_4band_si(n_osc=n_ll, U0=0.0, tau_v=+1, sB=sB, paired_cutoff=True)
            b_m = build_blg_4band_si(n_osc=n_ll, U0=0.0, tau_v=-1, sB=sB, paired_cutoff=True)
            Z = np.zeros_like(b_p.H)
            H_2v = np.block([[b_p.H, Z], [Z, b_m.H]])
            eta_y_2v = np.block([[b_p.eta_y, Z], [Z, b_m.eta_y]])
            keep_2v = list(b_p.keep) + [4 * n_ll + idx for idx in b_m.keep]
            chk_blg = check_generalized_parity(H_2v, eta_y_2v, U_blg, n_ll, keep=keep_2v)
            self.assertTrue(chk_blg["forbids_sigma2"])
            self.assertLess(chk_blg["involution_err"], 1e-13)


class TestQuantumKineticEngine(unittest.TestCase):
    """Verify Eqs. (1)-(4), nonperturbative master identity, low-T quadrature, and analytic flank derivatives."""

    def test_nonperturbative_eq2_matches_perturbative_eq3_and_eqA1(self):
        """Differentiate exact finite-field Eq. (2) w.r.t. E_parallel and match Eq. (A1) & Eq. (3)."""
        sys_d = build_warped_dirac_system(n_osc=16, lam_w=0.035, sB=+1, B=1.0, paired_cutoff=True)
        mu, Gamma, T = 2.15, 0.22, 0.12
        E_min, E_max = mu - 22.0 * T, mu + 22.0 * T
        n_quad = 240
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        E_grid = 0.5 * (E_max - E_min) * nodes + 0.5 * (E_max + E_min)
        w_grid = 0.5 * (E_max - E_min) * weights
        x = (E_grid - mu) / T
        minus_df = 1.0 / (4.0 * T * np.cosh(0.5 * np.clip(x, -100.0, 100.0)) ** 2)

        dF = 2.0e-3
        for phi in (0.0, 0.5 * np.pi):
            eta = sys_d.eta_dir(phi)
            eta_eig = sys_d.eta_eigenbasis(phi)

            # Thermal averages of analytical Eq. (A1) and Eq. (3)
            sig1_T = float(np.dot(w_grid * minus_df, eval_sigma1_kubo_ando(sys_d.evals, sys_d.evecs, eta, E_grid, Gamma, 1.0)))
            sig2_T = float(np.dot(w_grid * minus_df, dipole_loop_sigma2(sys_d.evals, eta_eig, 1.0, E_grid, Gamma)))

            # 4th-order central finite differences of nonperturbative Eq. (2)
            j_p1 = eval_length_gauge_master_current(sys_d.H, eta, +dF, mu, Gamma, T, E_min, E_max, n_quad)["j_par"]
            j_m1 = eval_length_gauge_master_current(sys_d.H, eta, -dF, mu, Gamma, T, E_min, E_max, n_quad)["j_par"]
            j_p2 = eval_length_gauge_master_current(sys_d.H, eta, +2 * dF, mu, Gamma, T, E_min, E_max, n_quad)["j_par"]
            j_m2 = eval_length_gauge_master_current(sys_d.H, eta, -2 * dF, mu, Gamma, T, E_min, E_max, n_quad)["j_par"]

            sig1_fd = (-j_p2 + 8.0 * j_p1 - 8.0 * j_m1 + j_m2) / (12.0 * dF)
            sig2_fd = (-j_p2 + 16.0 * j_p1 + 16.0 * j_m1 - j_m2) / (24.0 * dF**2)

            self.assertLess(abs(sig1_fd - sig1_T) / abs(sig1_T), 1e-8)
            self.assertLess(abs(sig2_fd - sig2_T) / abs(sig2_T), 1e-7)

    def test_low_temperature_composite_quadrature_matches_T0_limit_and_large_field(self):
        """Composite thermal quadrature resolves every shifted Fermi edge mu + E eta_k at low T."""
        sys_d = build_warped_dirac_system(n_osc=10, lam_w=0.03, sB=+1, B=1.0, paired_cutoff=True)
        mu, Gamma, E_field = 2.15, 0.22, 1.0e-5
        sig1_T0 = float(eval_sigma1_kubo_ando(sys_d.evals, sys_d.evecs, sys_d.eta_y, np.array([mu]), Gamma, 1.0)[0])
        for T_low in (1.0e-3, 1.0e-5):
            j_val = eval_length_gauge_master_current(
                sys_d.H, sys_d.eta_y, E_field, mu, Gamma, T_low, E_min=mu - 1.0, E_max=mu + 1.0, n_quad=256
            )["j_par"]
            self.assertLess(abs(j_val / E_field - sig1_T0) / abs(sig1_T0), 1e-3)

        # Large finite field E = 0.1 at T = 1e-5 with multiple distinct shifted Fermi edges mu + E eta_k:
        # verify convergence between n_quad=256 and n_quad=1024 to < 1e-10 (no missed interior edges)
        j_256 = eval_length_gauge_master_current(
            sys_d.H, sys_d.eta_y, 0.1, mu, Gamma, 1.0e-5, E_min=mu - 1.0, E_max=mu + 1.0, n_quad=256
        )["j_par"]
        j_1024 = eval_length_gauge_master_current(
            sys_d.H, sys_d.eta_y, 0.1, mu, Gamma, 1.0e-5, E_min=mu - 1.0, E_max=mu + 1.0, n_quad=1024
        )["j_par"]
        self.assertLess(abs(j_256 - j_1024) / abs(j_1024), 1e-10)
        self.assertAlmostEqual(j_256, 0.0186519319180320, places=10)

    def test_term_decomposition_mirror_parity_and_c3v_angular_locking(self):
        sys_p = build_warped_dirac_system(n_osc=32, lam_w=0.025, sB=+1, paired_cutoff=True)
        sys_m = build_warped_dirac_system(n_osc=32, lam_w=0.025, sB=-1, paired_cutoff=True)
        E_arr = np.array([2.2, 3.1, 4.0])
        Gamma = 0.18

        res_py = eval_sigma2_terms_eigenbasis(sys_p.evals, sys_p.evecs, sys_p.eta_y, E_arr, Gamma)
        res_px = eval_sigma2_terms_eigenbasis(sys_p.evals, sys_p.evecs, sys_p.eta_x, E_arr, Gamma)
        res_my = eval_sigma2_terms_eigenbasis(sys_m.evals, sys_m.evecs, sys_m.eta_y, E_arr, Gamma)
        res_mx = eval_sigma2_terms_eigenbasis(sys_m.evals, sys_m.evecs, sys_m.eta_x, E_arr, Gamma)

        # Exact algebraic identity Term I + II-a + II-b = Total
        self.assertLess(res_py["max_identity_err"], 1e-12)
        self.assertLess(res_px["max_identity_err"], 1e-12)

        # Exact mirror vanishing along E || x
        self.assertLess(np.max(np.abs(res_px["term_I"])), 1e-12)
        self.assertLess(np.max(np.abs(res_px["term_IIa"])), 1e-12)

        # Exact B_z parity: E || y even, E || x odd
        self.assertLess(np.max(np.abs(res_py["total"] - res_my["total"])), 1e-12)
        self.assertLess(np.max(np.abs(res_px["total"] + res_mx["total"])), 1e-12)

        # Exact equivalence with dipole_loop_sigma2
        dl_y = dipole_loop_sigma2(sys_p.evals, sys_p.eta_eigenbasis(0.5 * np.pi), 1.0, E_arr, Gamma)
        self.assertLess(np.max(np.abs(dl_y - res_py["total"] / (2.0 * np.pi))), 1e-14)

        # Exact C_{3v} angular locking Eq. (4): chi_e sin(3 phi) + chi_o cos(3 phi)
        chi_e = -float(dl_y[1])
        chi_o = float(dipole_loop_sigma2(sys_p.evals, sys_p.eta_eigenbasis(0.0), 1.0, E_arr[1], Gamma))
        phis = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        direct = np.array([
            dipole_loop_sigma2(sys_p.evals, sys_p.eta_eigenbasis(phi), 1.0, E_arr[1], Gamma)
            for phi in phis
        ])
        expected = c3v_angular_channels(chi_e, chi_o, phis)
        self.assertLess(np.max(np.abs(direct - expected)) / np.max(np.abs(expected)), 1e-12)

    def test_realspace_flank_analytic_derivative_accuracy_in_dirac_and_si_blg(self):
        """Analytic flank derivatives match fine FD across both dimensionless Dirac and narrow-line SI/eV BLG."""
        # 1. Dimensionless Dirac (+/- B_z parity)
        sys_p = build_warped_dirac_system(n_osc=18, lam_w=0.042, sB=+1, paired_cutoff=True)
        sys_m = build_warped_dirac_system(n_osc=18, lam_w=0.042, sB=-1, paired_cutoff=True)
        gx = np.linspace(-4.5, 4.5, 31)
        X, Y = np.meshgrid(gx, gx)
        phis_p = symmetric_gauge_basis(X, Y, sys_p.n_osc, sB=+1)
        phis_m = symmetric_gauge_basis(X, Y, sys_m.n_osc, sB=-1)

        pos = np.where(sys_p.evals > 0.5)[0]
        E4 = float(sys_p.evals[pos[3]])
        hwc = float(0.5 * (sys_p.evals[pos[4]] - sys_p.evals[pos[2]]))

        rx_p = eval_realspace_flank_densities(
            sys_p.evals, sys_p.evecs, sys_p.eta_x, sys_p.keep, phis_p, 2, sys_p.n_osc, E4, hwc, 0.35
        )
        rx_m = eval_realspace_flank_densities(
            sys_m.evals, sys_m.evecs, sys_m.eta_x, sys_m.keep, phis_m, 2, sys_m.n_osc, E4, hwc, 0.35
        )
        rx_p_fd = eval_realspace_flank_densities(
            sys_p.evals, sys_p.evecs, sys_p.eta_x, sys_p.keep, phis_p, 2, sys_p.n_osc, E4, hwc, 0.35, dE=1e-6
        )
        self.assertLess(abs(rx_p["eta_inj"]), 1e-12)
        self.assertGreater(abs(rx_p["eta_F"]), 1e-2)
        self.assertLess(abs(rx_p["eta_F"] + rx_m["eta_F"]), 1e-11)
        self.assertLess(abs(rx_p["eta_F"] - rx_p_fd["eta_F"]) / abs(rx_p["eta_F"]), 1e-8)

        # 2. SI/eV Bernal BLG at narrow linewidth tilde_Gamma = 0.005 (default dE=None analytic vs dE=1e-8)
        blg = build_blg_4band_si(n_osc=28, tau_v=+1, sB=+1, paired_cutoff=True)
        phis_b = symmetric_gauge_basis(X, Y, blg.n_osc, sB=+1)
        pos_b = np.where((blg.evals > 0.032) & (blg.evals < 0.25))[0]
        Eb = float(blg.evals[pos_b[3]])
        hwc_b = float(0.5 * (blg.evals[pos_b[4]] - blg.evals[pos_b[2]]))
        ry_an = eval_realspace_flank_densities(
            blg.evals, blg.evecs, blg.eta_y, blg.keep, phis_b, 4, blg.n_osc, Eb, hwc_b, 0.005
        )
        ry_fd = eval_realspace_flank_densities(
            blg.evals, blg.evecs, blg.eta_y, blg.keep, phis_b, 4, blg.n_osc, Eb, hwc_b, 0.005, dE=1e-8
        )
        self.assertLess(abs(ry_an["eta_inj"] - ry_fd["eta_inj"]) / abs(ry_an["eta_inj"]), 1e-6)
        self.assertLess(abs(ry_an["eta_F"] - ry_fd["eta_F"]) / abs(ry_an["eta_F"]), 1e-5)


class TestBLGGateSwitchAndCrossSolverParity(unittest.TestCase):
    """Verify purely orbital Bernal BLG gate switching, SI conversion, and parity with legacy solvers."""

    def test_blg_exact_gate_polarity_inversion_and_legacy_parity(self):
        import solver_blg_continuum_landau as legacy_blg

        n_ll, B_val, U0, mu, gamma = 32, 0.0035, 0.06, 0.075, 0.0022
        tot_s1 = {}
        tot_s2 = {}
        for u in (+U0, 0.0, -U0):
            s1_sum = 0.0
            s2_sum = 0.0
            for tau in (+1, -1):
                sys_b, _, _ = build_blg_4band_natural(n_ll=n_ll, B=B_val, tau_v=tau, U0=u)
                s1_val = float(eval_sigma1_kubo_ando(sys_b.evals, sys_b.evecs, sys_b.eta_x, np.array([mu]), gamma, B_val)[0])
                s2_val = float(dipole_loop_sigma2(sys_b.evals, sys_b.eta_eigenbasis(0.0), B_val, mu, gamma))
                s1_sum += s1_val
                s2_sum += s2_val

                # Cross-check against untouched legacy src-code/solver_blg_continuum_landau.py
                _, leg_s2, _ = legacy_blg.compute_kubo_1omega_2omega(n_ll, B_val, tau, u, mu, gamma, phi_I=0.0)
                self.assertLess(abs(s2_val - leg_s2), 1e-11 * max(abs(leg_s2), 1.0))

            tot_s1[u] = s1_sum
            tot_s2[u] = s2_sum

        # Linear SdH is blind to +/- U_0; nonlinear NQO vanishes at U_0=0 and flips sign exactly
        self.assertLess(abs(tot_s1[+U0] - tot_s1[-U0]) / abs(tot_s1[+U0]), 1e-12)
        self.assertGreater(abs(tot_s2[+U0]), 1e-4)
        self.assertLess(abs(tot_s2[0.0]) / abs(tot_s2[+U0]), 1e-12)
        self.assertLess(abs(tot_s2[+U0] + tot_s2[-U0]) / abs(tot_s2[+U0]), 1e-12)

    def test_si_sigma2_unit_conversion_matches_natural_unit_scaling(self):
        """Verify reduced_eV_lB_to_si_sigma2 matches build_blg_4band_natural mapped to SI."""
        B_T, U0, mu_eV, gamma_eV = 7.41, 0.060, 0.088, 0.004
        vF = 1.0e6
        blg_si = build_blg_4band_si(n_osc=24, U0=U0, B_T=B_T, vF=vF, tau_v=+1, sB=+1, paired_cutoff=False)
        lB_m = blg_si.params["lB_m"]
        E0_eV = blg_si.params["E0_eV"]
        K_red = float(eval_sigma2_terms_eigenbasis(blg_si.evals, blg_si.evecs, blg_si.eta_x, np.array([mu_eV]), gamma_eV)["total"][0])
        sigma2_si = float(reduced_eV_lB_to_si_sigma2(K_red, lB_m))

        # Equivalent natural-unit call with B_nat = E0_eV^2 (where v_F = 1, lB_nat = 1 / E0_eV)
        B_nat = E0_eV ** 2
        blg_nat, _, _ = build_blg_4band_natural(n_ll=24, B=B_nat, tau_v=+1, U0=U0, vF=1.0, v3=0.12, gamma1=0.40, paired_cutoff=False)
        sig2_nat = float(dipole_loop_sigma2(blg_nat.evals, blg_nat.eta_eigenbasis(0.0), B_nat, mu_eV, gamma_eV))
        # Natural unit conversion: sig2_nat = (B_nat / 2pi) * lB_nat^3 * K_red = (1 / (2pi E0_eV)) * K_red
        # so sigma2_si = sig2_nat * (e^2 * lB_m / hbar) * E0_eV = sig2_nat * (e * v_F)
        sigma2_from_nat = sig2_nat * E_CHARGE * vF
        self.assertLess(abs(sigma2_si - sigma2_from_nat) / abs(sigma2_si), 1e-12)


class TestNLLKHallAndSCBA(unittest.TestCase):
    """Verify NLLK analytics vs. independent quantum loop, Hall-bar rotation, and SCBA contracts."""

    def test_nllk_limits_extreme_thermal_and_quantum_loop_benchmark(self):
        self.assertAlmostEqual(float(lifshitz_kosevich_thermal(0.0)), 1.0, places=15)
        self.assertEqual(float(lifshitz_kosevich_thermal(1e5)), 0.0)
        self.assertEqual(float(lifshitz_kosevich_thermal(-1e5)), 0.0)
        self.assertEqual(float(lifshitz_kosevich_thermal(1e308)), 0.0)
        self.assertEqual(float(lifshitz_kosevich_thermal(-1e308)), 0.0)
        self.assertTrue(np.isnan(float(lifshitz_kosevich_thermal(np.nan))))

        R_wash_small, chi_small = nllk_broadening_ratios(1e-3)
        self.assertAlmostEqual(float(R_wash_small) / (3e-6), 1.0, places=4)
        self.assertAlmostEqual(float(chi_small) / 1e-3, 1.0, places=5)
        _, chi_peak = nllk_broadening_ratios(1.0 / np.sqrt(2.0))
        self.assertAlmostEqual(float(chi_peak), 1.0 / (2.0 * np.sqrt(2.0)), places=15)

        # Independent quantum-loop vs. analytical NLLK benchmark across 1 oscillation period,
        # verifying amplitude + pi/2 phase at zeta = 0 and the 180-deg Zeeman sign flip at zeta = 1.5
        mu = float(np.sqrt(80.0))  # F = 40.0 -> period in 1/B is 0.025
        lam_w, gamma = 2.0e-5, 0.04
        invB = np.linspace(0.95, 0.975, 16, endpoint=False)
        an_z0 = nllk_dirac_dimensionless(invB, mu=mu, lam_w=lam_w, gamma=gamma, zeta=0.0, phi=0.0)
        an_z0 -= np.polyval(np.polyfit(invB, an_z0, 1), invB)

        for zeta in (0.0, 1.5):
            q_vals = []
            for x in invB:
                B = 1.0 / float(x)
                hwc = B / mu
                delta_z = zeta * hwc
                sys_d = build_warped_dirac_system(
                    n_osc=100, lam_w=lam_w, sB=+1, B=B, delta_z=delta_z, paired_cutoff=False
                )
                q_vals.append(float(dipole_loop_sigma2(sys_d.evals, sys_d.eta_eigenbasis(0.0), B, mu, gamma)))
            q_arr = np.array(q_vals)
            q_osc = q_arr - np.polyval(np.polyfit(invB, q_arr, 1), invB)
            an_osc = nllk_dirac_dimensionless(invB, mu=mu, lam_w=lam_w, gamma=gamma, zeta=zeta, phi=0.0)
            an_osc -= np.polyval(np.polyfit(invB, an_osc, 1), invB)
            rel_rms = float(np.linalg.norm(q_osc - an_osc) / np.linalg.norm(an_osc))
            corr = float(np.dot(q_osc, an_osc) / (np.linalg.norm(q_osc) * np.linalg.norm(an_osc)))
            if zeta == 0.0:
                self.assertLess(rel_rms, 0.025)
                self.assertGreater(corr, 0.999)
            else:
                # At finite n_F ~ 38, the Zeeman gap shifts n_F by zeta^2 / (4 n_F) ~ 0.015 cycle
                # (~0.092 rad) plus O(1/n_F) amplitude corrections, while inverting the sign vs zeta = 0.
                corr_vs_z0 = float(np.dot(q_osc, an_z0) / (np.linalg.norm(q_osc) * np.linalg.norm(an_z0)))
                self.assertGreater(corr, 0.98)
                self.assertLess(corr_vs_z0, -0.98)
                self.assertLess(rel_rms, 0.25)

    def test_hall_bar_tensor_inversion_and_node_shift(self):
        S, H = 1.7, 0.9
        K = 0.35 + 1.2j
        R = nonlinear_resistivity(K, S, H)
        beta = H / S
        sigma0 = S * (1.0 + beta**2)
        self.assertLess(abs(R - drude_nonlinear_resistivity(K, sigma0, beta)), 1e-15)

        # Verify against explicit rank-3 tensor contraction rho^(2) = -rho sigma^(2) rho rho
        rho = np.linalg.inv(np.array([[S, -H], [H, S]]))
        co, ce = K.real, K.imag
        sig2 = np.array([[[co, ce], [ce, -co]], [[ce, -co], [-co, -ce]]])
        rho2 = -np.einsum("ad,def,eb,fc->abc", rho, sig2, rho, rho)
        angles = np.linspace(0.0, 2.0 * np.pi, 37)
        vecs = np.column_stack((np.cos(angles), np.sin(angles)))
        direct = np.einsum("pa,abc,pb,pc->p", vecs, rho2, vecs, vecs)
        analytic = angular_resistivity(K, S, H, angles)["rho2_parallel"]
        self.assertLess(np.max(np.abs(direct - analytic)) / np.max(np.abs(analytic)), 1e-14)

        # Verify exact node rotation by theta_H / 3
        theta_H = np.arctan2(H, S)
        node_sigma = (np.angle(K) + 0.5 * np.pi) / 3.0
        node_rho = node_sigma + theta_H / 3.0
        self.assertLess(abs(float(angular_resistivity(K, S, H, node_rho)["rho2_parallel"])), 1e-14)

    def test_scba_domain_validation_and_dirac_angular_ladder(self):
        E = np.array([0.0, 1.5, 3.0])
        hw = np.array([5.0, 5.0, 5.0])
        phase = np.array([0.2, 0.2, 0.2])
        sigma, rep = solve_scalar_scba_landau(E, hw, phase, gamma_mev=1.2)
        self.assertLess(rep["relative_fixed_point_residual"], 1e-9)
        self.assertTrue(np.all(sigma.imag < 0.0))

        # Domain / nonfinite rejections
        with self.assertRaises(ValueError):
            solve_scalar_scba_landau(0.0, 0.0, 0.2, 1.0)
        with self.assertRaises(ValueError):
            solve_scalar_scba_landau(np.nan, 5.0, 0.2, 1.0)
        with self.assertRaises(ValueError):
            solve_scalar_scba_landau(0.0, 5.0, 0.2, -1.0)
        with self.assertRaises(ValueError):
            solve_scalar_scba_landau(0.0, 5.0, 0.2, 1.0, max_iterations=0)
        with self.assertRaises(ValueError):
            eval_projected_scba_loop(np.array([-5.0, -6.0]), np.array([5.0, 5.0]), np.array([0.1, 0.1]), sigma[:2], 1e-3)
        with self.assertRaises(ValueError):
            eval_projected_scba_loop(np.array([5.0, 6.0]), np.array([5.0, 5.0]), np.array([0.1, 0.1]), sigma[:2], 1e-3, half_cutoff=-1)
        with self.assertRaises(ValueError):
            eval_projected_scba_loop(np.array([5.0, 6.0]), np.array([5.0, 5.0]), np.array([0.1, 0.1]), np.array([1j, 1j]), 1e-3)
        with self.assertRaises(ValueError):
            reduced_eV_lB_to_si_sigma2(1.0, np.nan)

        _, _, _, lad = solve_dirac_angular_ladder(n_angles=144)
        self.assertAlmostEqual(float(lad["l1_vertex_enhancement"]), 2.0, places=12)
        self.assertAlmostEqual(float(lad["l3_vertex_enhancement"]), 1.0, places=12)
        self.assertLess(float(lad["l3_kernel_column_max"]), 1e-14)


if __name__ == "__main__":
    unittest.main()
