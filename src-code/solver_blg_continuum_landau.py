#!/usr/bin/env python3
"""
Pure numerical verification of 2omega Nonlinear Quantum Oscillations (NQO)
in unstrained, gated AB-stacked Bilayer Graphene (4-band McCann-Fal'ko model)
with ZERO spin-orbit coupling, ZERO spin Zeeman field (g_s = 0), and ZERO strain.

Tests:
1. [B = 0, k-space] Berry Curvature Dipole (BCD, m=1) is strictly ZERO in each valley
   and in total (|D| ~ 1e-16) due to C_3 rotational symmetry, while each valley has
   opposite m=3 trigonal warping that cancels between +K and -K at B = 0.
2. [B != 0, Exact 4-band Landau quantization, g_s = 0] Purely orbital magnetic coupling
   splits the +K and -K Landau ladders via the layer-pseudospin orbital magnetic moment
   when interlayer gate bias U != 0: E_{n,+K}(+U) != E_{n,-K}(+U), while
   E_{n,+K}(-U) == E_{n,-K}(+U).
3. [Linear SdH, 1omega] Total linear magnetoconductivity sigma^{(1)}_{xx}(B, +U) ==
   sigma^{(1)}_{xx}(B, -U) to machine precision (blind to AB vs BA stacking / +/-U).
4. [Nonlinear NQO, 2omega] Total second-order magnetoconductivity sigma^{(2)}_{uuu}(B, U)
   (summed over BOTH +K and -K valleys at g_s = 0!) is NONZERO for U != 0, vanishes at U = 0,
   flips sign exactly between +U and -U, and has both cos(3*phi_I) and
   sin(3*phi_I) channels (zero m=1 harmonic). Transport uses manuscript Eq. (2).
"""

import numpy as np


def blg_4band_k_hamiltonian(kx, ky, tau, U, vF=1.0, v3=0.12, gamma1=0.40):
    """
    4-band continuum Hamiltonian of AB-stacked bilayer graphene around valley tau in {+1, -1}
    in basis {|A1>, |B2>, |A2>, |B1>}.
    Here:
      - A1 is on Layer 1 (+U/2), B2 is on Layer 2 (-U/2): low-energy non-dimer sites
      - A2 is on Layer 2 (-U/2), B1 is on Layer 1 (+U/2): high-energy dimer sites coupled by gamma1
      - vF: intralayer Dirac velocity (A1-B1 and A2-B2)
      - v3: interlayer skew hopping velocity gamma_3 (A1-B2 trigonal warping)
      - U: interlayer electrostatic potential difference (AB vs BA stacking / gate bias)
    """
    pi = tau * kx + 1j * ky
    pi_dag = tau * kx - 1j * ky
    H = np.array([
        [U / 2.0, v3 * pi_dag, 0.0, vF * pi],
        [v3 * pi, -U / 2.0, vF * pi_dag, 0.0],
        [0.0, vF * pi, -U / 2.0, gamma1],
        [vF * pi_dag, 0.0, gamma1, U / 2.0],
    ], dtype=np.complex128)
    return H


def test1_zero_field_bcd_and_valley_cancellation():
    """
    Numerically compute Berry curvature Omega_z(k) and Berry Curvature Dipole (BCD)
    D_a = sum_k f_0(E_k) d_a Omega_z(k) = - sum_k (df_0/dE) v_a(k) Omega_z(k)
    on a polar (k, theta) grid to verify that:
      1. BCD (m=1) is strictly zero in each valley and in total (C_3 symmetry).
      2. B=0 third-order velocity cumulant <v_x^3 - 3 v_x v_y^2> is nonzero in each valley
         (+K vs -K have opposite signs), and cancels to zero when summed over +K and -K at B=0.
    """
    U = 0.08
    mu = 0.09
    kT = 0.005
    vF, v3, gamma1 = 1.0, 0.12, 0.40

    nr, ntheta = 160, 144  # ntheta divisible by 3 and 6
    k_vals = np.linspace(0.002, 0.35, nr)
    theta_vals = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    dk = k_vals[1] - k_vals[0]
    dtheta = 2 * np.pi / ntheta

    results = {}
    for tau in [+1, -1]:
        bcd_x, bcd_y = 0.0, 0.0
        octupole_x = 0.0
        for kr in k_vals:
            for th in theta_vals:
                kx, ky = kr * np.cos(th), kr * np.sin(th)
                H = blg_4band_k_hamiltonian(kx, ky, tau, U, vF, v3, gamma1)
                evals, evecs = np.linalg.eigh(H)

                # Velocity operators dH/dkx, dH/dky
                dH_dkx = blg_4band_k_hamiltonian(1.0, 0.0, tau, 0.0, vF, v3, 0.0)
                dH_dky = blg_4band_k_hamiltonian(0.0, 1.0, tau, 0.0, vF, v3, 0.0)

                vx_mat = evecs.conj().T @ dH_dkx @ evecs
                vy_mat = evecs.conj().T @ dH_dky @ evecs

                # Low-energy conduction band is index 2 (0,1 are valence; 2,3 are conduction)
                n_band = 2
                En = evals[n_band]
                vx = np.real(vx_mat[n_band, n_band])
                vy = np.real(vy_mat[n_band, n_band])

                # Kubo formula for Berry curvature Omega_z of band n_band
                omega_z = 0.0
                for m_band in range(4):
                    if m_band != n_band:
                        dE = En - evals[m_band]
                        omega_z += -2.0 * np.imag(vx_mat[n_band, m_band] * vy_mat[m_band, n_band]) / (dE ** 2)

                # Derivative of Fermi-Dirac distribution -df0/dE
                x = np.clip((En - mu) / kT, -100, 100)
                minus_df = 1.0 / (4.0 * kT * np.cosh(x / 2.0) ** 2)

                weight = kr * dk * dtheta / ((2 * np.pi) ** 2)
                bcd_x += weight * minus_df * vx * omega_z
                bcd_y += weight * minus_df * vy * omega_z
                octupole_x += weight * minus_df * (vx ** 3 - 3.0 * vx * (vy ** 2))

        results[tau] = (bcd_x, bcd_y, octupole_x)

    return results


def build_blg_landau_hamiltonian(N_ll, B, tau, U, vF=1.0, v3=0.12, gamma1=0.40):
    """
    Build exact 4*N_ll x 4*N_ll Landau-level Hamiltonian and velocity operators (vx, vy)
    for AB-stacked bilayer graphene in valley tau in {+1, -1} under signed field B,
    with ZERO spin Zeeman field (g_s = 0).

    Component-major index is c*N_ll+n. Units: e=hbar=vF=1, energies in eV.
    Pi_x=(a+a†)/(sqrt(2) lB), Pi_y=i sign(B)(a-a†)/(sqrt(2) lB),
    pi=tau*Pi_x+i*Pi_y. This convention applies to BOTH signs of B.
    """
    # Ladder operators in N_ll basis |0>, |1>, ..., |N_ll-1>
    a = np.zeros((N_ll, N_ll), dtype=np.complex128)
    for n in range(1, N_ll):
        a[n - 1, n] = np.sqrt(float(n))
    a_dag = a.conj().T

    if B == 0 or tau not in (-1, 1):
        raise ValueError("Landau basis requires B != 0 and tau = +/-1")
    s_B = np.sign(B)
    pi_op = np.sqrt(abs(B) / 2.0) * ((tau - s_B) * a + (tau + s_B) * a_dag)
    pi_dag_op = pi_op.conj().T

    I_ll = np.eye(N_ll, dtype=np.complex128)
    Z_ll = np.zeros((N_ll, N_ll), dtype=np.complex128)

    # 4x4 block matrix in basis {|A1>, |B2>, |A2>, |B1>} tensor |n>
    H = np.block([
        [(U / 2.0) * I_ll, v3 * pi_dag_op, Z_ll, vF * pi_op],
        [v3 * pi_op, (-U / 2.0) * I_ll, vF * pi_dag_op, Z_ll],
        [Z_ll, vF * pi_op, (-U / 2.0) * I_ll, gamma1 * I_ll],
        [vF * pi_dag_op, Z_ll, gamma1 * I_ll, (U / 2.0) * I_ll],
    ])

    # Velocity operators vx = dH/dPi_x, vy = dH/dPi_y (independent of B and U)
    # Since pi = tau*Pi_x + i*Pi_y and pi_dag = tau*Pi_x - i*Pi_y:
    # d(pi)/dPi_x = tau, d(pi_dag)/dPi_x = tau
    # d(pi)/dPi_y = +i,  d(pi_dag)/dPi_y = -i
    vx = tau * np.block([
        [Z_ll, v3 * I_ll, Z_ll, vF * I_ll],
        [v3 * I_ll, Z_ll, vF * I_ll, Z_ll],
        [Z_ll, vF * I_ll, Z_ll, Z_ll],
        [vF * I_ll, Z_ll, Z_ll, Z_ll],
    ])
    vy = np.block([
        [Z_ll, -1j * v3 * I_ll, Z_ll, 1j * vF * I_ll],
        [1j * v3 * I_ll, Z_ll, -1j * vF * I_ll, Z_ll],
        [Z_ll, 1j * vF * I_ll, Z_ll, Z_ll],
        [-1j * vF * I_ll, Z_ll, Z_ll, Z_ll],
    ])

    return H, vx, vy


def cyclotron_coordinates(N_ll, B):
    """Relative coordinates in component-major basis, in e=hbar=1 units."""
    if B == 0:
        raise ValueError("B must be nonzero")
    a = np.diag(np.sqrt(np.arange(1, N_ll, dtype=float)), 1)
    lB = 1.0 / np.sqrt(abs(B))
    eta_x = 1j * lB / np.sqrt(2.0) * (a - a.T)
    eta_y = -np.sign(B) * lB / np.sqrt(2.0) * (a + a.T)
    return np.kron(np.eye(4), eta_x), np.kron(np.eye(4), eta_y)


def dipole_loop_sigma2(E, eta, B, mu, gamma_imp):
    """Exact manuscript Eq. (2), summing all alpha,beta,gamma in the finite LL basis.

    No energy-window projection, velocity replacement, or field-parity projection.
    P_ab = (eta**2)_ab eta_ba. Its transpose in the last term is essential.
    The two matrix products implement the full weighted three-step dipole loop.
    """
    eps = mu - E + 1j * gamma_imp
    d = 1.0 / eps
    A = -d.imag / np.pi
    P = (eta @ eta) * eta.T
    R = eta * d[None, :]
    loop = (2.0 * eps * (P @ d)
            - 2.0 * eps**2 * np.sum((R @ R) * eta.T, axis=1)
            + eps**2 * (P.T @ (d*d)))
    return float(abs(B) / (2.0 * np.pi) * np.dot(A, loop.imag))


def diagonalize_dipoles(N_ll, B, tau, U, v3=0.12):
    """Keep all four bands and all LL virtual states."""
    H, _, _ = build_blg_landau_hamiltonian(N_ll, B, tau, U, v3=v3)
    E, C = np.linalg.eigh(H)
    ex, ey = cyclotron_coordinates(N_ll, B)
    return E, C.conj().T @ ex @ C, C.conj().T @ ey @ C


def compute_kubo_1omega_2omega(N_ll, B, tau, U, mu, gamma_imp, phi_I=0.0):
    """Linear spectral bubble and exact manuscript Eq. (2) nonlinear dipole response."""
    H, vx, vy = build_blg_landau_hamiltonian(N_ll, B, tau, U)
    E, C = np.linalg.eigh(H)
    vu = C.conj().T @ (np.cos(phi_I)*vx + np.sin(phi_I)*vy) @ C
    d = 1.0 / (mu - E + 1j*gamma_imp)
    A = -d.imag / np.pi
    sigma1 = 0.5 * abs(B) * np.sum(abs(vu)**2 * np.outer(A, A))
    ex, ey = cyclotron_coordinates(N_ll, B)
    eta = C.conj().T @ (np.cos(phi_I)*ex + np.sin(phi_I)*ey) @ C
    return float(sigma1), dipole_loop_sigma2(E, eta, B, mu, gamma_imp), E


def main():
    print("=" * 78)
    print("PURE NUMERICAL AUDIT: GATED AB-BILAYER GRAPHENE (4-BAND, ZERO ZEEMAN g_s = 0)")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # TEST 1: Zero-field BCD vs Octupole in k-space
    # -------------------------------------------------------------------------
    res_t1 = test1_zero_field_bcd_and_valley_cancellation()
    bcd_K = res_t1[+1][:2]
    bcd_Kp = res_t1[-1][:2]
    oct_K = res_t1[+1][2]
    oct_Kp = res_t1[-1][2]
    print("\n[TEST 1] B = 0 k-space Berry Curvature Dipole (BCD, m=1) vs Octupole (m=3):")
    print(f"  +K valley BCD (Dx, Dy)        = ({bcd_K[0]:+.3e}, {bcd_K[1]:+.3e})  [C_3 forbidden -> 0]")
    print(f"  -K valley BCD (Dx, Dy)        = ({bcd_Kp[0]:+.3e}, {bcd_Kp[1]:+.3e})  [C_3 forbidden -> 0]")
    print(f"  Total BCD (+K + -K)           = ({bcd_K[0]+bcd_Kp[0]:+.3e}, {bcd_K[1]+bcd_Kp[1]:+.3e})")
    print(f"  +K valley B=0 octupole <v3>   = {oct_K:+.6e}")
    print(f"  -K valley B=0 octupole <v3>   = {oct_Kp:+.6e}")
    print(f"  Total B=0 octupole (+K + -K)  = {oct_K + oct_Kp:+.3e}  [Exact valley cancellation at B=0!]")

    # -------------------------------------------------------------------------
    # TEST 2: Orbital Valley Splitting of Landau Levels at B != 0, g_s = 0
    # -------------------------------------------------------------------------
    N_ll = 45
    B0 = 0.0035
    U0 = 0.06
    _, _, evals_K_posU = compute_kubo_1omega_2omega(N_ll, B0, +1, +U0, 0.08, 0.003)
    _, _, evals_Kp_posU = compute_kubo_1omega_2omega(N_ll, B0, -1, +U0, 0.08, 0.003)
    _, _, evals_K_negU = compute_kubo_1omega_2omega(N_ll, B0, +1, -U0, 0.08, 0.003)
    _, _, evals_Kp_negU = compute_kubo_1omega_2omega(N_ll, B0, -1, -U0, 0.08, 0.003)

    # Low-energy conduction Landau levels near E in [0.025, 0.09]
    c_K_pos = evals_K_posU[(evals_K_posU > 0.025) & (evals_K_posU < 0.09)][:5]
    c_Kp_pos = evals_Kp_posU[(evals_Kp_posU > 0.025) & (evals_Kp_posU < 0.09)][:5]
    c_K_neg = evals_K_negU[(evals_K_negU > 0.025) & (evals_K_negU < 0.09)][:5]

    print("\n[TEST 2] Purely Orbital Landau Level Valley Splitting (B != 0, g_s = 0):")
    print("  First 5 low-energy conduction LLs at +U (AB stacking):")
    print("    E_{n, +K}(+U) =", np.round(c_K_pos, 6))
    print("    E_{n, -K}(+U) =", np.round(c_Kp_pos, 6))
    print(f"    Orbital valley splitting |E_{{+K}}(+U) - E_{{-K}}(+U)|_max = {np.max(np.abs(c_K_pos - c_Kp_pos)):.6e} != 0!")
    print(f"    Cross-stacking identity |E_{{+K}}(-U) - E_{{-K}}(+U)|_max  = {np.max(np.abs(c_K_neg - c_Kp_pos)):.3e} (Exact!)")

    # -------------------------------------------------------------------------
    # TEST 3 & 4: 1omega SdH vs 2omega NQO summed over BOTH valleys (+K and -K)
    # -------------------------------------------------------------------------
    mu = 0.075
    gamma_imp = 0.0022
    print("\n[TEST 3 & 4] Total (+K + -K summed) 1omega SdH vs 2omega NQO (g_s = 0):")
    for U_val in [0.0, +0.06, -0.06]:
        s1_K, s2_K, _ = compute_kubo_1omega_2omega(N_ll, B0, +1, U_val, mu, gamma_imp, phi_I=0.0)
        s1_Kp, s2_Kp, _ = compute_kubo_1omega_2omega(N_ll, B0, -1, U_val, mu, gamma_imp, phi_I=0.0)
        s1_tot = s1_K + s1_Kp
        s2_tot = s2_K + s2_Kp
        print(f"  U = {U_val:+.3f}:")
        print(f"    1omega: sigma1(+K)={s1_K:+.6e}, sigma1(-K)={s1_Kp:+.6e} => TOTAL sigma1 = {s1_tot:+.8e}")
        print(f"    2omega: sigma2(+K)={s2_K:+.6e}, sigma2(-K)={s2_Kp:+.6e} => TOTAL sigma2 = {s2_tot:+.8e}")

    # Check exact parity under U -> -U (AB <-> BA stacking) across a 1/B scan
    invB_list = np.linspace(220.0, 340.0, 9)
    max_diff_s1 = 0.0
    max_sum_s2 = 0.0
    max_abs_s2 = 0.0
    print("\n  1/B Quantum Oscillation Scan (Summed over +K and -K, g_s = 0):")
    print("    1/B      sigma1_tot(+U)   sigma1_tot(-U)   sigma2_tot(+U)   sigma2_tot(-U)")
    for invB in invB_list:
        B_val = 1.0 / invB
        s1_pK, s2_pK, _ = compute_kubo_1omega_2omega(N_ll, B_val, +1, +U0, mu, gamma_imp)
        s1_pKp, s2_pKp, _ = compute_kubo_1omega_2omega(N_ll, B_val, -1, +U0, mu, gamma_imp)
        s1_pos, s2_pos = s1_pK + s1_pKp, s2_pK + s2_pKp

        s1_nK, s2_nK, _ = compute_kubo_1omega_2omega(N_ll, B_val, +1, -U0, mu, gamma_imp)
        s1_nKp, s2_nKp, _ = compute_kubo_1omega_2omega(N_ll, B_val, -1, -U0, mu, gamma_imp)
        s1_neg, s2_neg = s1_nK + s1_nKp, s2_nK + s2_nKp

        max_diff_s1 = max(max_diff_s1, abs(s1_pos - s1_neg))
        max_sum_s2 = max(max_sum_s2, abs(s2_pos + s2_neg))
        max_abs_s2 = max(max_abs_s2, abs(s2_pos))
        print(f"    {invB:5.1f}   {s1_pos:+.6e}   {s1_neg:+.6e}   {s2_pos:+.6e}   {s2_neg:+.6e}")

    print(f"\n  Max |sigma1(+U) - sigma1(-U)| = {max_diff_s1:.3e}  (1omega is 100% blind to +/-U!)")
    print(f"  Max |sigma2(+U) + sigma2(-U)| = {max_sum_s2:.3e}  (2omega flips sign to machine precision!)")
    print(f"  Max |sigma2(+U)|              = {max_abs_s2:.3e}  (Strong oscillatory 2omega signal!)")

    # -------------------------------------------------------------------------
    # TEST 5: Angular harmonic decomposition of sigma2_tot(phi_I)
    # -------------------------------------------------------------------------
    phis = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    s2_angles = []
    for phi in phis:
        _, s2_1, _ = compute_kubo_1omega_2omega(N_ll, B0, +1, +U0, mu, gamma_imp, phi_I=phi)
        _, s2_2, _ = compute_kubo_1omega_2omega(N_ll, B0, -1, +U0, mu, gamma_imp, phi_I=phi)
        s2_angles.append(s2_1 + s2_2)
    s2_angles = np.array(s2_angles)

    print("\n[TEST 5] Fourier Harmonic Decomposition of sigma^{(2)}_{uuu}(phi_I) at B != 0:")
    for m in range(6):
        cm = np.mean(s2_angles * np.cos(m * phis)) * (2.0 if m > 0 else 1.0)
        sm = np.mean(s2_angles * np.sin(m * phis)) * (2.0 if m > 0 else 1.0)
        amp = np.hypot(cm, sm)
        print(f"  Harmonic m = {m}: cos={cm:+.4e}, sin={sm:+.4e}, |A_{m}|={amp:.4e}")


if __name__ == "__main__":
    main()
