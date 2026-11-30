#!/usr/bin/env python3
"""Standalone verification of the term-by-term broadening decomposition across
tilde_Gamma = Gamma / (hbar * |omega_c|), reproducing End Matter Table II and
Supplemental Material Subsec. S3 B (Table S4) of:

    Nonlinear Quantum Oscillations from Triangular Landau Orbits
    H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

Checks performed:
  1. Exact algebraic identity Term I + Term II-a + Term II-b = Total [Eq. (3)]
     to machine precision (< 1e-12) at every Fermi energy and broadening.
  2. Exact mirror-symmetry vanishing along E || x: max|sigma_{xxx,I}, sigma_{xxx,IIa}| < 4.2e-13.
  3. Full numerical Table S4 benchmark (N_E = 128, M = 24 alias-free joint harmonic
     regression over the E_n-centered period [E_n - hbar|omega_c|/2, E_n + hbar|omega_c|/2))
     comparing Analytical NLLK, Warped Dirac (n = 10, lambda_w = 0.025, N_cut = 80), and
     Four-band Bernal BLG (K_+, U_0 = +60 meV, B_z = 7.41 T, E_n = 88.81 meV, N_cut = 64)
     across tilde_Gamma = 0.05..2.50. The constant regression term sigma^(0) represents a
     single-cell average at low tilde_Gamma and converges exponentially to the continuum
     Poisson p = 0 smooth background in the overdamped limit (tilde_Gamma = 2.50).
  4. Optional UV cutoff convergence check (--convergence: N_cut = 64 -> 128 for BLG,
     80 -> 128 for Dirac at tilde_Gamma = 2.50) and symbolic O(1/n_0) Term I verification
     (--symbolic, requires sympy).
"""

import argparse
from pathlib import Path
import sys

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nqo_core.models import build_blg_4band_si, build_warped_dirac_system
from nqo_core.quantum_kinetic import decompose_landau_cell, eval_sigma2_terms_eigenbasis


def build_warped_dirac(N_cut: int = 80, lam_w: float = 0.025, sB: int = +1):
    """Warped Dirac Hamiltonian [Main Text Eq. (8)] with paired-doublet cutoff."""
    sys_d = build_warped_dirac_system(n_osc=N_cut, lam_w=lam_w, sB=sB, B=1.0, paired_cutoff=True)
    return sys_d.evals, sys_d.evecs, sys_d.eta_x, sys_d.eta_y


def build_blg_4band(
    N_cut: int = 64,
    v3_ratio: float = 0.12,
    gamma1: float = 0.40,
    U0: float = 0.060,
    B_T: float = 7.41,
    tau_v: int = +1,
    sB: int = +1,
):
    """Four-band Bernal BLG continuum Landau Hamiltonian [End Matter Eq. (C1)]."""
    sys_b = build_blg_4band_si(
        n_osc=N_cut,
        v3_ratio=v3_ratio,
        gamma1=gamma1,
        U0=U0,
        B_T=B_T,
        tau_v=tau_v,
        sB=sB,
        paired_cutoff=True,
    )
    return sys_b.evals, sys_b.evecs, sys_b.eta_x, sys_b.eta_y


def eval_terms_eigenbasis(evals, U, eta_op, E_arr, Gamma):
    """Delegate Term I / II-a / II-b / Total [Main Text Eq. (3)] to ``nqo_core``."""
    res = eval_sigma2_terms_eigenbasis(evals, U, eta_op, E_arr, Gamma)
    return res["term_I"], res["term_IIa"], res["term_IIb"], res["total"], res["max_identity_err"]


def decompose_cell(evals, U, ex, ey, E_prev, E_curr, E_next, tG_list, N_E: int = 128, M_harm: int = 24):
    """Delegate joint Fourier + linear-drift Landau-cell regression to ``nqo_core``."""
    return decompose_landau_cell(
        evals, U, ex, ey, E_prev, E_curr, E_next, tG_list, N_E=N_E, M_harm=M_harm
    )


def verify_symbolic_term_I():
    """Verify the subleading O(1/n_0) Term I oscillatory formula [SM Eq. (S43)] via SymPy."""
    import sympy as sp

    g = sp.Symbol("g", positive=True)
    xi = sp.Symbol("xi", real=True)
    p = sp.Symbol("p", integer=True, positive=True)
    cw, a1, a2, ca, c3, s3, eps = sp.symbols("cw a1 a2 ca c3 s3 eps", real=True)
    u = sp.Symbol("u")

    def G0r(m):
        return -1 / (xi + m - sp.I * g)

    def G0a(m):
        return -1 / (xi + m + sp.I * g)

    def Gr_e(m):
        return G0r(m) + eps * (cw / 2) * (xi + m) ** 2 * G0r(m) ** 2

    def Ga_e(m):
        return G0a(m) + eps * (cw / 2) * (xi + m) ** 2 * G0a(m) ** 2

    def A_e(m):
        return (g / sp.pi) * Gr_e(m) * Ga_e(m)

    def v_amp(a, b):
        al = a1 if abs(a - b) == 1 else a2
        return 1 + eps * al * (xi + sp.Rational(a + b, 2))

    def inv_d(a, b):
        return (1 - eps * cw * (xi + sp.Rational(a + b, 2))) / (a - b)

    def lin(expr):
        return expr.diff(eps).subs(eps, 0)

    def uhp_fourier(term, poles_m):
        exp_ser = 1 + (2 * sp.pi * sp.I * p) * u + (2 * sp.pi * sp.I * p) ** 2 * u**2 / 2 + (2 * sp.pi * sp.I * p) ** 3 * u**3 / 6
        res_sum = sp.Integer(0)
        for m in set(poles_m):
            pole = -m + sp.I * g
            res_sum += sp.residue(term.subs(xi, pole + u) * exp_ser, u, 0)
        return 2 * sp.pi * sp.I * res_sum

    six_paths = [
        (1, 2, c3 + sp.I * s3),
        (1, -1, c3 + sp.I * s3),
        (-2, -1, c3 + sp.I * s3),
        (-1, -2, c3 - sp.I * s3),
        (-1, 1, c3 - sp.I * s3),
        (2, 1, c3 - sp.I * s3),
    ]
    FT_I_1 = sp.Integer(0)
    for r, s, prs in six_paths:
        prs_c = prs.subs(sp.I, -sp.I)
        fI = v_amp(0, r) * v_amp(r, s) * v_amp(s, 0) * inv_d(r, s)
        tIa = lin(A_e(0) * Gr_e(r) * Gr_e(s) * fI) * prs
        tIb = lin(A_e(0) * Ga_e(r) * Ga_e(s) * fI) * prs_c
        FT_I_1 += uhp_fourier(tIa, [0, r, s]) + uhp_fourier(tIb, [0])

    FT_I_1 = sp.simplify(FT_I_1.subs(a2, ca - 2 * a1))
    assert not FT_I_1.has(a1), "Term I must depend only on combined amplitude gradient c_amp = 2*a1 + a2"
    cos_c3 = sp.simplify((2 * sp.re(FT_I_1)).subs({c3: 1, s3: 0}))
    sin_c3 = sp.simplify((-2 * sp.im(FT_I_1)).subs({c3: 1, s3: 0}))
    sin_s3 = sp.simplify((-2 * sp.im(FT_I_1)).subs({c3: 0, s3: 1}))
    cos_s3 = sp.simplify((2 * sp.re(FT_I_1)).subs({c3: 0, s3: 1}))
    expected_cos_s3 = 12 * g / (1 + 4 * g**2) * (ca - 2 * (g**2 + 2) / (1 + g**2) * cw)
    assert cos_c3 == 0 and sin_c3 == 0 and sin_s3 == 0
    assert sp.simplify(cos_s3 - expected_cos_s3) == 0
    print("[Symbolic check PASSED] Subleading O(1/n_0) Term I matches SM Eq. (S43) identically.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbolic", action="store_true", help="Also run SymPy O(1/n_0) Term I derivation check.")
    parser.add_argument("--convergence", action="store_true", help="Also check UV cutoff convergence N_cut -> 128 at tilde_Gamma = 2.50.")
    args = parser.parse_args()

    tG_list = [0.05, 0.20, 0.35, 0.71, 1.20, 2.50]

    ev_d, U_d, ex_d, ey_d = build_warped_dirac(N_cut=80, lam_w=0.025, sB=+1)
    pos_d = ev_d[ev_d > 0.1]
    res_d = decompose_cell(ev_d, U_d, ex_d, ey_d, pos_d[8], pos_d[9], pos_d[10], tG_list, N_E=128, M_harm=24)

    ev_b, U_b, ex_b, ey_b = build_blg_4band(N_cut=64)
    pos_b = ev_b[(ev_b > 0.05) & (ev_b < 0.25)]
    idx0 = int(np.argmin(np.abs(pos_b - 0.090)))
    res_b = decompose_cell(ev_b, U_b, ex_b, ey_b, pos_b[idx0 - 1], pos_b[idx0], pos_b[idx0 + 1], tG_list, N_E=128, M_harm=24)

    max_id_err = max(res_d["max_identity_err"], res_b["max_identity_err"])
    max_x_err = max(res_d["max_x_sym_err"], res_b["max_x_sym_err"])
    assert max_id_err < 1e-12, f"Algebraic decomposition identity residual too large: {max_id_err:.3e}"
    assert max_x_err < 4.2e-13, f"Mirror-symmetry residual along E||x exceeded Table S4 bound: {max_x_err:.3e}"

    print("=" * 106)
    print("TABLE S4 REPRODUCTION: Term-by-term broadening decomposition (N_E=128, M=24)")
    print(f"  Warped Dirac (n=10, N_cut=80): E_n = {res_d['E_n']:.4f}, hbar*w_c = {res_d['hwc']:.4f}")
    print(f"  4-band BLG   (K_+, n=6, N_cut=64): E_n = {1e3*res_b['E_n']:.2f} meV, hbar*w_c = {1e3*res_b['hwc']:.2f} meV")
    print("=" * 106)
    hdr = (
        f"{'tG':>5} | {'R_wash(An)':>10} {'|Xo/Xe|(An)':>11} | "
        f"{'R_wash(D)':>9} {'|Xo/Xe|(D)':>10} {'|dI/dT|(D)':>10} | "
        f"{'R_wash(B)':>9} {'|Xo/Xe|(B)':>10} {'I(0)/Tot':>8} {'II(0)/Tot':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for rd, rb in zip(res_d["rows"], res_b["rows"]):
        g = rd["tG"]
        if g >= 2.50:
            print(
                f"{g:5.2f} | {rd['R_an']:10.4f} {rd['q_an']:11.4f} | "
                f"{'---':>9} {'---':>10} {'---':>10} | "
                f"{'---':>9} {'---':>10} {rb['I_p0_ratio']:+8.2f} {rb['II_p0_ratio']:+9.2f}"
            )
        else:
            print(
                f"{g:5.2f} | {rd['R_an']:10.4f} {rd['q_an']:11.4f} | "
                f"{rd['R_nm']:9.4f} {rd['q_nm']:10.4f} {rd['I_osc_frac']:10.3f} | "
                f"{rb['R_nm']:9.4f} {rb['q_nm']:10.4f} {rb['I_p0_ratio']:+8.2f} {rb['II_p0_ratio']:+9.2f}"
            )
    print("-" * len(hdr))
    print(f"Max algebraic identity error |(I + II-a + II-b) - Total| : {max_id_err:.3e}")
    print(f"Max mirror-symmetry residual along E||x (I, II-a)        : {max_x_err:.3e}")

    if args.convergence:
        print("\n=== UV Cutoff Convergence Check at tilde_Gamma = 2.50 ===")
        for Nc in (64, 128):
            ev2, U2, ex2, ey2 = build_blg_4band(N_cut=Nc)
            p2 = ev2[(ev2 > 0.05) & (ev2 < 0.25)]
            i2 = int(np.argmin(np.abs(p2 - 0.090)))
            r2 = decompose_cell(ev2, U2, ex2, ey2, p2[i2 - 1], p2[i2], p2[i2 + 1], [2.50], N_E=128, M_harm=24)["rows"][0]
            print(f"  BLG   N_cut={Nc:3d}: I(0)/Tot = {r2['I_p0_ratio']:+.3f}, II(0)/Tot = {r2['II_p0_ratio']:+.3f}")
        for Nc in (80, 128):
            ev2, U2, ex2, ey2 = build_warped_dirac(N_cut=Nc, lam_w=0.025, sB=+1)
            p2 = ev2[ev2 > 0.1]
            r2 = decompose_cell(ev2, U2, ex2, ey2, p2[8], p2[9], p2[10], [2.50], N_E=128, M_harm=24)["rows"][0]
            print(f"  Dirac N_cut={Nc:3d}: I(0)/Tot = {r2['I_p0_ratio']:+.3f}, II(0)/Tot = {r2['II_p0_ratio']:+.3f}")

    if args.symbolic:
        verify_symbolic_term_I()


if __name__ == "__main__":
    main()
