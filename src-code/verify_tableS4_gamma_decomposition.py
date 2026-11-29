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
import numpy as np


def build_warped_dirac(N_cut: int = 80, lam_w: float = 0.025, sB: int = +1):
    """Warped Dirac Hamiltonian [Main Text Eq. (8)] with paired-doublet cutoff.

    Dimensionless units: e = hbar = v_F = |B_z| = 1, l_B = 1 (g_z = 0, 1/m* = 0).
    """
    dim = 2 * N_cut
    a = np.zeros((N_cut, N_cut), dtype=complex)
    for nu in range(N_cut - 1):
        a[nu, nu + 1] = np.sqrt(nu + 1.0)
    ad = a.conj().T

    if sB == +1:
        Pi_m = np.sqrt(2.0) * a
        Pi_p = np.sqrt(2.0) * ad
    else:
        Pi_p = np.sqrt(2.0) * a
        Pi_m = np.sqrt(2.0) * ad

    Pi_x = 0.5 * (Pi_p + Pi_m)
    Pi_y = -0.5j * (Pi_p - Pi_m)
    eta_x_orb = +sB * Pi_y
    eta_y_orb = -sB * Pi_x

    H = np.zeros((dim, dim), dtype=complex)
    H[:N_cut, N_cut:] = -1j * Pi_m
    H[N_cut:, :N_cut] = +1j * Pi_p
    Hw_orb = 0.5 * lam_w * (Pi_p @ Pi_p @ Pi_p + Pi_m @ Pi_m @ Pi_m)
    H[:N_cut, :N_cut] += Hw_orb
    H[N_cut:, N_cut:] -= Hw_orb

    # Paired-doublet cutoff eliminating the lone unpaired top oscillator partner.
    drop = (N_cut - 1) if sB == +1 else (2 * N_cut - 1)
    keep = [i for i in range(dim) if i != drop]
    H = H[np.ix_(keep, keep)]
    zero = np.zeros_like(eta_x_orb)
    eta_x = np.block([[eta_x_orb, zero], [zero, eta_x_orb]])[np.ix_(keep, keep)]
    eta_y = np.block([[eta_y_orb, zero], [zero, eta_y_orb]])[np.ix_(keep, keep)]
    evals, U = np.linalg.eigh(H)
    return evals, U, eta_x, eta_y


def build_blg_4band(
    N_cut: int = 64,
    v3_ratio: float = 0.12,
    gamma1: float = 0.40,
    U0: float = 0.060,
    B_T: float = 7.41,
    tau_v: int = +1,
    sB: int = +1,
):
    """Four-band Bernal BLG continuum Landau Hamiltonian [End Matter Eq. (13)]
    with paired-quadruplet cutoff in eV and l_B = 1 units (v_F = 1e6 m/s).
    """
    e_ch = 1.602176634e-19
    hbar = 1.054571817e-34
    vF = 1.0e6
    lB = np.sqrt(hbar / (e_ch * B_T))
    E0_scale = (hbar * vF / lB) / e_ch
    v3_scale = v3_ratio * E0_scale

    a = np.zeros((N_cut, N_cut), dtype=complex)
    for nu in range(N_cut - 1):
        a[nu, nu + 1] = np.sqrt(nu + 1.0)
    ad = a.conj().T

    if sB == +1:
        Pi_m = np.sqrt(2.0) * a
        Pi_p = np.sqrt(2.0) * ad
    else:
        Pi_p = np.sqrt(2.0) * a
        Pi_m = np.sqrt(2.0) * ad

    Pi_x = 0.5 * (Pi_p + Pi_m)
    Pi_y = -0.5j * (Pi_p - Pi_m)
    eta_x_orb = +sB * Pi_y
    eta_y_orb = -sB * Pi_x

    pi_op = tau_v * Pi_x + 1j * Pi_y
    pi_dag = pi_op.conj().T

    Z = np.zeros((N_cut, N_cut), dtype=complex)
    I = np.eye(N_cut, dtype=complex)
    H = np.block([
        [0.5 * U0 * I,     v3_scale * pi_dag, Z,                 E0_scale * pi_op],
        [v3_scale * pi_op, -0.5 * U0 * I,     E0_scale * pi_dag, Z],
        [Z,                E0_scale * pi_op,  -0.5 * U0 * I,     gamma1 * I],
        [E0_scale * pi_dag, Z,                gamma1 * I,        0.5 * U0 * I],
    ])
    eta_x = np.kron(np.eye(4), eta_x_orb)
    eta_y = np.kron(np.eye(4), eta_y_orb)

    # Paired-quadruplet cutoff: keeps complete (A1_nu, B2_{nu-2}, A2_{nu-1}, B1_{nu-1}) multiplets.
    if tau_v * sB == +1:
        keep = (
            list(range(0, N_cut))
            + list(range(N_cut, 2 * N_cut - 2))
            + list(range(2 * N_cut, 3 * N_cut - 1))
            + list(range(3 * N_cut, 4 * N_cut - 1))
        )
    else:
        keep = (
            list(range(0, N_cut - 2))
            + list(range(N_cut, 2 * N_cut))
            + list(range(2 * N_cut, 3 * N_cut - 1))
            + list(range(3 * N_cut, 4 * N_cut - 1))
        )
    H = H[np.ix_(keep, keep)]
    eta_x = eta_x[np.ix_(keep, keep)]
    eta_y = eta_y[np.ix_(keep, keep)]
    evals, U = np.linalg.eigh(H)
    return evals, U, eta_x, eta_y


def eval_terms_eigenbasis(evals, U, eta_op, E_arr, Gamma):
    """Evaluate Term I (deformation), Term II-a (static octupole injection),
    Term II-b (steady-state cyclotron evolution), and Total [Main Text Eq. (3)]
    at T = 0 across E in E_arr (stripping the prefactor e^3 / (2 pi l_B^2), hbar = 1).
    """
    X = U.conj().T @ eta_op @ U
    X2 = X @ X
    X3_diag = np.einsum("ij,ji->i", X, X2).real
    dE_mat = evals[:, None] - evals[None, :]
    V = 1j * dE_mat * X
    W_IIb = X * (X2.T)

    nE = len(E_arr)
    S_I = np.zeros(nE)
    S_IIa = np.zeros(nE)
    S_IIb = np.zeros(nE)
    S_Q = np.zeros(nE)

    for idx, E in enumerate(E_arr):
        z = (E - evals) + 1j * Gamma
        Gr = 1.0 / z
        Ga = Gr.conj()
        A = (Gamma / np.pi) * (Gr * Ga).real
        dA = -(2.0 * Gamma / np.pi) * (E - evals) / (((E - evals) ** 2 + Gamma ** 2) ** 2)

        M1 = (V * Gr[None, :]) @ (X * Gr[None, :])
        diag_I = np.einsum("ac,ca->a", M1, V)
        S_I[idx] = -2.0 * np.imag(np.dot(A, diag_I))

        S_IIa[idx] = Gamma * np.dot(dA, X3_diag)

        Gr2 = Gr * Gr
        Ga2 = Ga * Ga
        val_IIb = np.dot(Ga, W_IIb @ Gr2) + np.dot(Ga2, W_IIb @ Gr)
        S_IIb[idx] = (Gamma ** 2 / np.pi) * np.real(val_IIb)

        t1 = np.dot(Ga, np.einsum("ac,ca->a", M1, X))
        t2 = np.dot(Ga, (V * (X2.T)) @ Gr2)
        S_Q[idx] = -(2.0 * Gamma / np.pi) * np.real(t1 - 0.5 * t2)

    max_err = float(np.max(np.abs((S_I + S_IIa + S_IIb) - S_Q)))
    return S_I, S_IIa, S_IIb, S_Q, max_err


def decompose_cell(evals, U, ex, ey, E_prev, E_curr, E_next, tG_list, N_E: int = 128, M_harm: int = 24):
    """Joint Fourier + linear-drift regression over the E_n-centered Landau period
    [E_n - hbar|omega_c|/2, E_n + hbar|omega_c|/2) with hbar|omega_c| = (E_{n+1} - E_{n-1})/2.
    """
    E_lo = 0.5 * (E_prev + E_curr)
    E_hi = 0.5 * (E_curr + E_next)
    hwc = E_hi - E_lo
    theta = np.linspace(-np.pi, np.pi, N_E, endpoint=False)
    E_arr = E_curr + (theta / (2.0 * np.pi)) * hwc

    cols = [np.ones_like(theta), theta]
    for m in range(1, M_harm + 1):
        cols.append(np.cos(m * theta))
        cols.append(np.sin(m * theta))
    Xmat = np.column_stack(cols)

    def fit(arr):
        c, *_ = np.linalg.lstsq(Xmat, arr, rcond=None)
        return float(c[0]), float(c[2]), float(c[3])  # p=0, cos(theta), sin(theta)

    rows = []
    max_identity_err = 0.0
    max_x_sym_err = 0.0
    for g_val in tG_list:
        Gamma = g_val * hwc
        Iy, IIay, IIby, Qy, err_y = eval_terms_eigenbasis(evals, U, ey, E_arr, Gamma)
        Ix, IIax, IIbx, Qx, err_x = eval_terms_eigenbasis(evals, U, ex, E_arr, Gamma)
        max_identity_err = max(max_identity_err, err_y, err_x)
        x_sym = float(max(np.max(np.abs(Ix)), np.max(np.abs(IIax))))
        max_x_sym_err = max(max_x_sym_err, x_sym)

        p0_I, c1_I, s1_I = fit(Iy)
        _, _, s1_IIa = fit(IIay)
        _, _, s1_IIb = fit(IIby)
        p0_II, _, _ = fit(IIay + IIby)
        p0_Qy, c1_Qy, s1_Qy = fit(Qy)
        _, _, s1_Qx = fit(Qx)

        R_an = g_val**2 * (3.0 + 4.0 * g_val**2) / ((1.0 + g_val**2) * (1.0 + 4.0 * g_val**2))
        q_an = g_val / (1.0 + 2.0 * g_val**2)
        rows.append(
            dict(
                tG=g_val,
                R_an=R_an,
                q_an=q_an,
                R_nm=-s1_IIb / s1_IIa,
                q_nm=abs(s1_Qx / s1_Qy),
                I_osc_frac=float(np.hypot(c1_I, s1_I) / np.hypot(c1_Qy, s1_Qy)),
                I_p0_ratio=p0_I / p0_Qy,
                II_p0_ratio=p0_II / p0_Qy,
                x_sym=x_sym,
            )
        )
    return dict(E_n=float(E_curr), hwc=float(hwc), rows=rows,
                max_identity_err=max_identity_err, max_x_sym_err=max_x_sym_err)


def verify_symbolic_term_I():
    """Verify the subleading O(1/n_0) Term I oscillatory formula [SM Eq. (S51)] via SymPy."""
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
    print("[Symbolic check PASSED] Subleading O(1/n_0) Term I matches SM Eq. (S51) identically.")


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
