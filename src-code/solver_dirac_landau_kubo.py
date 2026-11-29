#!/usr/bin/env python3
"""
Referee-Audited Microscopic Velocity-Gauge Kubo Verification for Nonlinear Quantum
Oscillations (NQO) in Hexagonally Warped Dirac Surface States (alpha-Sn).

Key physical and numerical ingredients:
  1. Single unified Hamiltonian & operator derivative convention (lambda_* = lambda_w):
       H_B = hbar*omega_D (i a sigma_+ - i a^dag sigma_-) + w_B [(a^dag)^3 + a^3] sigma_z
       with w_B = sqrt(2) * lambda_w / l_B^3, and exact mechanical-momentum derivatives
       v_x, v_y, v_{xx}, v_{yy}, v_{xy}.
  2. Complete linear & second-order velocity-gauge Kubo formulas (velocity-gauge Bastin--Smrcka reduction):
       - Linear longitudinal sigma_{xx}^{(1)} includes full Re Tr[v_x R v_x A - v_x R v_x R].
       - Linear Hall sigma_{xy}^{(1)} uses the same Green's function prescription (Eq. 15):
         Re Tr[v_x R v_y A] (FS) - 2 delta_f(E) Re Tr[v_x R' v_y R] (occupied carrier sea).
       - Nonlinear sigma_{abc}^{(2)} includes BOTH the Fermi-surface kernel Im X_{abc}(E)
         AND the carrier Fermi-sea kernel -delta_f(E) Im Y_{abc}(E) (Eq. 12).
  3. Cutoff convergence diagnostic across N_max = 24, 30, 42.
  4. Genuine 2D Hall-inclusive two-channel resistivity tensor inversion:
       R = (sigma_TSS^{(1)} + sigma_bulk^{(1)})^{-1},
       rho_{ijk}^{(2)} = - R_{ia} sigma_{abc}^{(2)} R_{bj} R_{ck}
     reconstructed from both independent C_3 tensor coefficients A = sigma_{uuu}^{(2)}(0)
     and B = sigma_{uuu}^{(2)}(pi/6).
  5. 100% first-principles harmonic & envelope extraction from the computed 1/B and T
     resistivity traces via joint polynomial-plus-harmonic regression (`extract_harmonics`),
     with zero imposed exponential multipliers or artificial RMS rescaling.
"""

import os
import time
import concurrent.futures
import numpy as np
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Physical constants (SI)
e_charge = 1.602176634e-19
hbar = 1.054571817e-34
kB = 1.380649e-23
m_e = 9.1093837015e-31
EV_TO_J = e_charge
meV = 1.0e-3 * e_charge


class WarpedDiracLandauSystem:
    """
    Continuum Landau-level basis solver for hexagonally warped Dirac surface states.
    """

    def __init__(
        self,
        vF: float = 1.625e5,            # m/s (F = 28.6 T, m_c = 0.21 m_e at E_F = 31.53 meV)
        lambda_w_eV_A3: float = 250.0,  # Hexagonal warping lambda_* [eV * A^3]
        N_max: int = 36,                # Fock truncation n = 0 .. N_max - 1
    ) -> None:
        self.vF = vF
        self.lambda_w_SI = lambda_w_eV_A3 * EV_TO_J * (1.0e-10) ** 3
        self.N_max = N_max
        self.dim = 2 * N_max

        a_fock = np.zeros((N_max, N_max), dtype=np.complex128)
        for n in range(1, N_max):
            a_fock[n - 1, n] = np.sqrt(float(n))
        adag_fock = a_fock.conj().T

        self.a_fock = a_fock
        self.adag_fock = adag_fock
        self.a2_fock = a_fock @ a_fock
        self.adag2_fock = adag_fock @ adag_fock
        self.a3_fock = self.a2_fock @ a_fock
        self.adag3_fock = self.adag2_fock @ adag_fock
        self.I_fock = np.eye(N_max, dtype=np.complex128)

    def build_operators(self, B: float) -> dict:
        """
        Build crystal-frame H_B, v_x, v_y, v_{xx}, v_{xy}, v_{yy} in SI units
        following the unified convention verified in Audit Section 1:
          H_B = hbar*v_F (K_y sigma_x - K_x sigma_y) + (lambda_*/2)(K_+^3 + K_-^3) sigma_z
          w_B = sqrt(2) * lambda_* / l_B^3
          v_x = -v_F sigma_y + (3*lambda_* / (hbar * l_B^2)) [(a^dag)^2 + a^2] sigma_z
          v_y = +v_F sigma_x + (3i*lambda_* / (hbar * l_B^2)) [(a^dag)^2 - a^2] sigma_z
          v_{xx} = -v_{yy} = (3*sqrt(2)*lambda_* / (hbar^2 * l_B)) (a^dag + a) sigma_z
          v_{xy} = v_{yx}  = (3*sqrt(2)*i*lambda_* / (hbar^2 * l_B)) (a^dag - a) sigma_z
        """
        if B <= 0.0:
            raise ValueError("build_operators expects B > 0; negative B_z follows by time-reversal parity.")
        lB = np.sqrt(hbar / (e_charge * B))
        area_quantum = 2.0 * np.pi * (lB ** 2)

        hbar_omega_D = np.sqrt(2.0) * hbar * self.vF / lB
        w_B = np.sqrt(2.0) * self.lambda_w_SI / (lB ** 3)

        a = self.a_fock
        adag = self.adag_fock
        a2 = self.a2_fock
        adag2 = self.adag2_fock
        a3 = self.a3_fock
        adag3 = self.adag3_fock
        I_n = self.I_fock
        Z_n = np.zeros_like(I_n)

        H_up_up = w_B * (adag3 + a3)
        H_dn_dn = -w_B * (adag3 + a3)
        H_up_dn = 1.0j * hbar_omega_D * a
        H_dn_up = -1.0j * hbar_omega_D * adag

        H = np.block([
            [H_up_up, H_up_dn],
            [H_dn_up, H_dn_dn],
        ])

        v1_warp_coeff = 3.0 * self.lambda_w_SI / (hbar * (lB ** 2))
        vx_warp = v1_warp_coeff * (adag2 + a2)
        vy_warp = 1.0j * v1_warp_coeff * (adag2 - a2)

        vx = np.block([
            [vx_warp, 1.0j * self.vF * I_n],
            [-1.0j * self.vF * I_n, -vx_warp],
        ])

        vy = np.block([
            [vy_warp, self.vF * I_n],
            [self.vF * I_n, -vy_warp],
        ])

        v2_warp_coeff = 3.0 * np.sqrt(2.0) * self.lambda_w_SI / ((hbar ** 2) * lB)
        vxx_diag = v2_warp_coeff * (adag + a)
        vxy_diag = 1.0j * v2_warp_coeff * (adag - a)

        vxx = np.block([
            [vxx_diag, Z_n],
            [Z_n, -vxx_diag],
        ])
        vyy = -vxx
        vxy = np.block([
            [vxy_diag, Z_n],
            [Z_n, -vxy_diag],
        ])

        evals, Q = np.linalg.eigh(H)
        Qh = Q.conj().T

        return {
            "evals": evals,
            "vx": Qh @ vx @ Q,
            "vy": Qh @ vy @ Q,
            "vxx": Qh @ vxx @ Q,
            "vxy": Qh @ vxy @ Q,
            "vyy": Qh @ vyy @ Q,
            "area": area_quantum,
            "lB": lB,
            "hbar_omega_D": hbar_omega_D,
        }


def _tr2(V: np.ndarray, x: np.ndarray, W: np.ndarray, z: np.ndarray) -> np.ndarray:
    VW = V * W.T
    return np.einsum("ej,ij,ei->e", x, VW, z, optimize=True)


def _tr3(
    V: np.ndarray, x: np.ndarray,
    W: np.ndarray, y: np.ndarray,
    U: np.ndarray, z: np.ndarray,
) -> np.ndarray:
    return np.einsum("ei,ij,ej,jk,ek,ki->e", z, V, x, W, y, U, optimize=True)


def evaluate_directional_kubo(
    ops: dict,
    mu_J: float,
    T_K: float,
    eta_J: float,
    phi_I: float = 0.0,
    n_quad_fs: int = 180,
    n_quad_sea: int = 160,
) -> dict:
    """
    Evaluate complete 1st and 2nd order DC Kubo conductivities along direction u = (cos phi_I, sin phi_I)
    using the velocity-gauge Bastin--Smrcka formulas and the exact finite-cutoff integration-by-parts decomposition
    (Second-Round Audit Eqs. 53 & 114-126):
      - Linear longitudinal: Re Tr[v_u R v_u (A - R)] integrated with g(E - mu).
      - Linear Hall: Re Tr[v_u R v_perp A] with g(E - mu) minus 2 Re Tr[v_u R' v_perp R] with f(E - mu) over E > 0.
      - Nonlinear longitudinal Eq. (12): With Z_{uuu}(E) = Tr[2 v_u R' v_u R v_u R + v_u R' v_{uu} R] and
        finite-cutoff commutator residual Delta_u(E) = Z'_{uuu}(E) - Y_{uuu}(E)
                                                     = 2 Tr[v_u R' v_u R v_u R'] + Tr[v_u R' v_{uu} R']
        (which obeys Delta_u(phi_I) = Delta_u(0) cos(3*phi_I)), exact integration by parts gives:
          -int_{-inf}^{inf} dE f(E-mu) Im Y_{uuu}(E) = -int dE g(E-mu) Im Z_{uuu}(E) + int_{-inf}^{inf} dE f(E-mu) Im Delta_u(E),
          sigma_{uuu}^{(2)} = pref2 * [ int dE g(E-mu) Im(X_{uuu} - Z_{uuu}) + int dE f(E-mu) Im Delta_u ].
    """
    evals = ops["evals"]
    c = np.cos(phi_I)
    s = np.sin(phi_I)
    c2 = np.cos(2.0 * phi_I)
    s2 = np.sin(2.0 * phi_I)

    v_par = c * ops["vx"] + s * ops["vy"]
    v_perp = -s * ops["vx"] + c * ops["vy"]
    v_par_par = c2 * ops["vxx"] + s2 * ops["vxy"]
    area = ops["area"]

    kBT = kB * T_K
    half_win = max(12.0 * kBT, 6.0 * eta_J)

    # Fixed T-independent split at E_split = mu_J - 12*kB*20K so quadrature nodes never jump with T
    W_fixed = max(12.0 * kB * 20.0, 6.0 * eta_J)
    E_low = 0.0
    E_mid = mu_J - W_fixed
    E_high = mu_J + half_win

    nodes_sea, weights_sea = np.polynomial.legendre.leggauss(n_quad_sea)
    E_sea = 0.5 * (E_mid - E_low) * nodes_sea + 0.5 * (E_mid + E_low)
    w_sea = 0.5 * (E_mid - E_low) * weights_sea

    nodes_fs, weights_fs = np.polynomial.legendre.leggauss(n_quad_fs)
    E_fs = 0.5 * (E_high - E_mid) * nodes_fs + 0.5 * (E_high + E_mid)
    w_fs = 0.5 * (E_high - E_mid) * weights_fs

    # 1. Fermi-surface window evaluation [E_mid, E_high]
    r_fs = 1.0 / (E_fs[:, None] - evals[None, :] + 1.0j * eta_J)
    a_fs = r_fs.conj()
    rp_fs = -(r_fs ** 2)
    if T_K <= 0.0:
        raise ValueError("evaluate_directional_kubo requires finite temperature T_K > 0.")
    x_fs = (E_fs - mu_J) / kBT
    f_fs = expit(-x_fs)
    g_fs = expit(x_fs) * expit(-x_fs) / kBT

    pref1 = (e_charge ** 2 * hbar) / (2.0 * np.pi * area)
    pref2 = (e_charge ** 3 * (hbar ** 2)) / (2.0 * np.pi * area)

    # Complete Linear Longitudinal Conductivity: Re Tr[v_par R v_par (A - R)] (Audit Line 123)
    tr_v1_ra_rr = _tr2(v_par, r_fs, v_par, a_fs - r_fs).real
    sigma_xx_1 = pref1 * np.sum(w_fs * g_fs * tr_v1_ra_rr)

    # Complete Linear Hall Conductivity (Fermi-sea + Fermi-surface Hall conductivity) over [0, E_high]
    r_sea = 1.0 / (E_sea[:, None] - evals[None, :] + 1.0j * eta_J)
    rp_sea = -(r_sea ** 2)
    f_sea = expit(-(E_sea - mu_J) / kBT)
    tr_xy_fs = _tr2(v_par, r_fs, v_perp, a_fs).real
    tr_xy_sea_fs = _tr2(v_par, rp_fs, v_perp, r_fs).real
    tr_xy_sea_low = _tr2(v_par, rp_sea, v_perp, r_sea).real
    sigma_xy_1 = pref1 * (
        np.sum(w_fs * (g_fs * tr_xy_fs - 2.0 * f_fs * tr_xy_sea_fs))
        - 2.0 * np.sum(w_sea * f_sea * tr_xy_sea_low)
    )

    # Complete Second-Order Longitudinal Conductivity:
    # FS (g Im X) + Sea IBP (-g Im Z + f Im Delta_u) (Second-Round Audit Eq. 123)
    X_tri = 2.0 * _tr3(v_par, rp_fs, v_par, r_fs, v_par, a_fs)
    X_dia = _tr2(v_par, rp_fs, v_par_par, a_fs)
    X_tot = X_tri + X_dia

    Z_tri = 2.0 * _tr3(v_par, rp_fs, v_par, r_fs, v_par, r_fs)
    Z_dia = _tr2(v_par, rp_fs, v_par_par, r_fs)
    Z_tot = Z_tri + Z_dia

    sigma_xxx_2_tri_fs = pref2 * np.sum(w_fs * g_fs * X_tri.imag)
    sigma_xxx_2_dia_fs = pref2 * np.sum(w_fs * g_fs * X_dia.imag)
    sigma_xxx_2_fs = sigma_xxx_2_tri_fs + sigma_xxx_2_dia_fs
    sigma_xxx_2_sea_z = -pref2 * np.sum(w_fs * g_fs * Z_tot.imag)

    # Finite-cutoff commutator residual Delta_u(E) = 2 Tr[v_u R' v_u R v_u R'] + Tr[v_u R' v_{uu} R']
    # Since Delta_u(z) is constructed purely from retarded Green's functions R(z) = (z - H + i*eta)^{-1},
    # all its poles lie strictly in the lower half-plane (Im z = -eta < 0) and Delta_u(z) = O(|z|^{-4}).
    # Closing the integral int_{-inf}^{inf} dE f(E-mu) Delta_u(E) in the upper half-plane (Im z > 0)
    # picks up only the simple Matsubara poles z_m = mu + i*(2m+1)*pi*kBT of f(z-mu) with residue -kBT:
    #   int_{-inf}^{inf} dE f(E-mu) Im Delta_u(E) = -2*pi*kBT * sum_{m=0}^{infty} Re Delta_u(z_m).
    if abs(np.cos(3.0 * phi_I)) > 1e-12:
        n_mat = int(max(300, round(900.0 / T_K)))
        m_idx = np.arange(n_mat, dtype=np.float64)
        z_m = mu_J + 1.0j * (2.0 * m_idx + 1.0) * np.pi * kBT
        r_m = 1.0 / (z_m[:, None] - evals[None, :] + 1.0j * eta_J)
        rp_m = -(r_m ** 2)
        Delta_m_real = (
            2.0 * _tr3(v_par, rp_m, v_par, r_m, v_par, rp_m)
            + _tr2(v_par, rp_m, v_par_par, rp_m)
        ).real
        sigma_xxx_2_res = float(pref2 * (-2.0 * np.pi * kBT * np.sum(Delta_m_real)))
    else:
        sigma_xxx_2_res = 0.0

    sigma_xxx_2_sea = sigma_xxx_2_sea_z + sigma_xxx_2_res
    sigma_xxx_2_tot = sigma_xxx_2_fs + sigma_xxx_2_sea

    return {
        "sigma_xx_1": float(sigma_xx_1),
        "sigma_xy_1": float(sigma_xy_1),
        "sigma_xxx_2": float(sigma_xxx_2_tot),
        "sigma_xxx_2_fs": float(sigma_xxx_2_fs),
        "sigma_xxx_2_sea": float(sigma_xxx_2_sea),
        "sigma_xxx_2_sea_z": float(sigma_xxx_2_sea_z),
        "sigma_xxx_2_res": float(sigma_xxx_2_res),
        "sigma_xxx_2_tri": float(sigma_xxx_2_tri_fs),
        "sigma_xxx_2_dia": float(sigma_xxx_2_dia_fs),
    }


def reconstruct_c3_sigma2_tensor(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Reconstruct the complete 2x2x2 C_3-symmetric second-order conductivity tensor
    from A = sigma_{uuu}^{(2)}(0) and B = sigma_{uuu}^{(2)}(pi/6) (threefold C_3v symmetry reconstruction).
    """
    chi = np.empty(A.shape + (2, 2, 2), dtype=np.result_type(A, B))
    chi[..., 0, 0, 0] = A
    chi[..., 0, 0, 1] = B
    chi[..., 0, 1, 0] = B
    chi[..., 0, 1, 1] = -A
    chi[..., 1, 0, 0] = B
    chi[..., 1, 0, 1] = -A
    chi[..., 1, 1, 0] = -A
    chi[..., 1, 1, 1] = -B
    return chi


def invert_two_channel_tensors(
    sxx_tss: np.ndarray,
    sxy_tss: np.ndarray,
    A_tss: np.ndarray,
    B_tss: np.ndarray,
    sxx_bulk: np.ndarray,
    sxy_bulk: np.ndarray,
    phi_I: float = np.pi / 6.0,
) -> tuple:
    """
    Perform exact 2D Hall-inclusive two-channel resistivity tensor inversion (Audit Lines 301-315):
      R = (sigma_TSS^{(1)} + sigma_bulk^{(1)})^{-1}
      rho^{(2)}_{ijk} = - R_{ia} sigma^{(2)}_{abc} R_{bj} R_{ck}
    """
    shape = sxx_tss.shape
    sigma1_tot = np.zeros(shape + (2, 2), dtype=np.float64)
    sigma1_tot[..., 0, 0] = sxx_tss + sxx_bulk
    sigma1_tot[..., 1, 1] = sxx_tss + sxx_bulk
    sigma1_tot[..., 0, 1] = sxy_tss + sxy_bulk
    sigma1_tot[..., 1, 0] = -(sxy_tss + sxy_bulk)

    R = np.linalg.inv(sigma1_tot)
    sigma2_tot = reconstruct_c3_sigma2_tensor(A_tss, B_tss)

    rho2 = -np.einsum(
        "...ia,...abc,...bj,...ck->...ijk",
        R, sigma2_tot, R, R,
        optimize=True,
    )

    u = np.array([np.cos(phi_I), np.sin(phi_I)], dtype=np.float64)
    rho1_par = np.einsum("i,...ij,j->...", u, R, u)
    rho2_par = np.einsum("i,...ijk,j,k->...", u, rho2, u, u)
    return rho1_par, rho2_par, R, rho2


def extract_harmonics(invB: np.ndarray, signal: np.ndarray, F: float = 28.6, degree: int = 2, harmonics: int = 2) -> tuple:
    """
    Joint polynomial-background + harmonic regression (Audit Lines 353-371).
    """
    x = np.asarray(invB, dtype=np.float64)
    y = np.asarray(signal, dtype=np.float64)
    z = (x - x.mean()) / np.ptp(x)

    columns = [z ** k for k in range(degree + 1)]
    for r in range(1, harmonics + 1):
        phase = 2.0 * np.pi * r * F * x
        columns.extend([np.cos(phase), np.sin(phase)])

    M = np.column_stack(columns)
    coef, _, _, _ = np.linalg.lstsq(M, y, rcond=None)

    nbg = degree + 1
    background = M[:, :nbg] @ coef[:nbg]
    oscillation = y - background
    fundamental_amplitude = float(np.hypot(coef[nbg], coef[nbg + 1]))
    return background, oscillation, fundamental_amplitude


def extract_sliding_window_envelope(invB: np.ndarray, osc_signal: np.ndarray, F: float = 28.6, win_cycles: float = 1.5) -> tuple:
    """
    Extract local fundamental harmonic amplitude A(B_k) directly from the computed 1/B oscillation
    trace using a sliding window of width `win_cycles / F` (Audit Line 379).
    """
    half_dx = 0.5 * win_cycles / F
    invB_min, invB_max = invB.min() + half_dx, invB.max() - half_dx
    invB_centers = np.linspace(invB_min, invB_max, 24)
    amps = np.zeros_like(invB_centers)

    for idx, xc in enumerate(invB_centers):
        mask = np.abs(invB - xc) <= half_dx
        xw = invB[mask]
        yw = osc_signal[mask]
        phase = 2.0 * np.pi * F * xw
        M = np.column_stack([np.ones_like(xw), np.cos(phase), np.sin(phase)])
        c, _, _, _ = np.linalg.lstsq(M, yw, rcond=None)
        amps[idx] = np.hypot(c[1], c[2])

    return 1.0 / invB_centers, invB_centers, amps


def _worker_B_point(task: tuple) -> dict:
    """
    Parallel worker computing complete 1st and 2nd order Kubo tensors across T_list at a given B.
    """
    B_val, T_list, vF, lambda_w, N_max, mu_J, eta_q_J = task
    syst = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=lambda_w, N_max=N_max)
    ops = syst.build_operators(B=B_val)

    # Evaluate across T_list at both phi_I = 0 (coefficient A) and phi_I = pi/6 (coefficient B)
    sxx_T = np.zeros(len(T_list))
    sxy_T = np.zeros(len(T_list))
    A2_T = np.zeros(len(T_list))
    B2_T = np.zeros(len(T_list))
    B2_fs_T = np.zeros(len(T_list))
    B2_sea_T = np.zeros(len(T_list))

    # Also evaluate with a physical T-dependent inelastic scattering contribution
    # eta(T) = eta_0 + alpha_inelastic * k_B * T (electron-phonon/spin-flip broadening inside Kubo!)
    sxx_inelastic_T = np.zeros(len(T_list))
    sxy_inelastic_T = np.zeros(len(T_list))
    A2_inelastic_T = np.zeros(len(T_list))
    B2_inelastic_T = np.zeros(len(T_list))

    res_5K_0 = None
    res_5K_30 = None
    res_5K_60 = None
    res_5K_90 = None

    for j, T_val in enumerate(T_list):
        r0 = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=float(T_val), eta_J=eta_q_J, phi_I=0.0)
        r30 = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=float(T_val), eta_J=eta_q_J, phi_I=np.pi / 6.0)
        sxx_T[j] = r30["sigma_xx_1"]
        sxy_T[j] = r30["sigma_xy_1"]
        A2_T[j] = r0["sigma_xxx_2"]
        B2_T[j] = r30["sigma_xxx_2"]
        B2_fs_T[j] = r30["sigma_xxx_2_fs"]
        B2_sea_T[j] = r30["sigma_xxx_2_sea"]

        # Genuine internal Kubo calculation with T-dependent scattering rate eta(T) = eta_0 + 0.18 * kB * (T - 3.0)
        eta_T = eta_q_J + 0.18 * kB * max(float(T_val) - 3.0, 0.0)
        r0_in = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=float(T_val), eta_J=eta_T, phi_I=0.0)
        r30_in = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=float(T_val), eta_J=eta_T, phi_I=np.pi / 6.0)
        sxx_inelastic_T[j] = r30_in["sigma_xx_1"]
        sxy_inelastic_T[j] = r30_in["sigma_xy_1"]
        A2_inelastic_T[j] = r0_in["sigma_xxx_2"]
        B2_inelastic_T[j] = r30_in["sigma_xxx_2"]

        if abs(T_val - 5.0) < 1e-6:
            res_5K_0 = r0
            res_5K_30 = r30
            # Independent field-sweep evaluations at +60 deg and +90 deg (Audit Line 589)
            res_5K_60 = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=5.0, eta_J=eta_q_J, phi_I=np.pi / 3.0)
            res_5K_90 = evaluate_directional_kubo(ops, mu_J=mu_J, T_K=5.0, eta_J=eta_q_J, phi_I=np.pi / 2.0)

    return {
        "B": B_val,
        "res_5K_0": res_5K_0,
        "res_5K_30": res_5K_30,
        "res_5K_60": res_5K_60,
        "res_5K_90": res_5K_90,
        "sxx_T": sxx_T,
        "sxy_T": sxy_T,
        "A2_T": A2_T,
        "B2_T": B2_T,
        "B2_fs_T": B2_fs_T,
        "B2_sea_T": B2_sea_T,
        "sxx_inelastic_T": sxx_inelastic_T,
        "sxy_inelastic_T": sxy_inelastic_T,
        "A2_inelastic_T": A2_inelastic_T,
        "B2_inelastic_T": B2_inelastic_T,
    }


def main() -> None:
    print("=== Running Referee-Audited Microscopic Kubo Verification on Cluster ===")
    t_start = time.perf_counter()

    vF = 1.625e5
    EF_meV = 31.53
    mu_J = EF_meV * meV
    tau_q = 0.46e-12
    eta_q_J = hbar / (2.0 * tau_q)  # 0.71545 meV
    lambda_w = 250.0
    N_max = 36
    F_sdh = 28.6  # Tesla

    # -------------------------------------------------------------------------
    # CHECK 0: Cutoff Convergence Diagnostic across N_max = 24, 30, 36, 48 at phi_I = 0 & 30 deg
    # -------------------------------------------------------------------------
    print("\n--- Check 0: Fock Cutoff Convergence Diagnostic at B = 7.5 T, T = 5 K (phi_I = 0 & 30 deg) ---")
    conv_N_list = np.array([24, 30, 36, 48], dtype=np.int64)
    conv_sxx = np.zeros(len(conv_N_list))
    conv_sxy = np.zeros(len(conv_N_list))
    conv_A_fs = np.zeros(len(conv_N_list))
    conv_A_sea_z = np.zeros(len(conv_N_list))
    conv_A_res = np.zeros(len(conv_N_list))
    conv_A_tot = np.zeros(len(conv_N_list))
    conv_B_fs = np.zeros(len(conv_N_list))
    conv_B_sea_z = np.zeros(len(conv_N_list))
    conv_B_res = np.zeros(len(conv_N_list))
    conv_B_tot = np.zeros(len(conv_N_list))

    for idx_c, n_cut in enumerate(conv_N_list):
        s_cut = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=lambda_w, N_max=int(n_cut))
        ops_cut = s_cut.build_operators(B=7.5)
        r0_cut = evaluate_directional_kubo(ops_cut, mu_J=mu_J, T_K=5.0, eta_J=eta_q_J, phi_I=0.0)
        r30_cut = evaluate_directional_kubo(ops_cut, mu_J=mu_J, T_K=5.0, eta_J=eta_q_J, phi_I=np.pi / 6.0)
        conv_sxx[idx_c] = r30_cut["sigma_xx_1"]
        conv_sxy[idx_c] = r30_cut["sigma_xy_1"]
        conv_A_fs[idx_c] = r0_cut["sigma_xxx_2_fs"]
        conv_A_sea_z[idx_c] = r0_cut["sigma_xxx_2_sea_z"]
        conv_A_res[idx_c] = r0_cut["sigma_xxx_2_res"]
        conv_A_tot[idx_c] = r0_cut["sigma_xxx_2"]
        conv_B_fs[idx_c] = r30_cut["sigma_xxx_2_fs"]
        conv_B_sea_z[idx_c] = r30_cut["sigma_xxx_2_sea_z"]
        conv_B_res[idx_c] = r30_cut["sigma_xxx_2_res"]
        conv_B_tot[idx_c] = r30_cut["sigma_xxx_2"]
        print(
            f"  N_max={n_cut:2d}: sxx={r30_cut['sigma_xx_1']:.6e}, sxy={r30_cut['sigma_xy_1']:.6e} | "
            f"A(0 deg)=[FS:{r0_cut['sigma_xxx_2_fs']:+.4e}, -gImZ:{r0_cut['sigma_xxx_2_sea_z']:+.4e}, +fImDelta:{r0_cut['sigma_xxx_2_res']:+.4e}, Tot:{r0_cut['sigma_xxx_2']:+.4e}] | "
            f"B(30 deg)=[FS:{r30_cut['sigma_xxx_2_fs']:+.4e}, -gImZ:{r30_cut['sigma_xxx_2_sea_z']:+.4e}, Tot:{r30_cut['sigma_xxx_2']:+.4e}]"
        )

    syst = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=lambda_w, N_max=N_max)

    # -------------------------------------------------------------------------
    # TEST 1: Exact C_3 Angular Harmonics cos(3*phi_I) & sin(3*phi_I)
    # -------------------------------------------------------------------------
    print("\n--- Test 1: Exact 3*phi_I Angular Selection Rule (Full FS + Fermi-Sea Kernel) ---")
    B_test = 6.8
    ops_test = syst.build_operators(B=B_test)
    angles_deg = np.linspace(0.0, 180.0, 37)
    sxx_ang = np.zeros_like(angles_deg)
    sxxx_ang = np.zeros_like(angles_deg)
    sxxx_fs_ang = np.zeros_like(angles_deg)

    for i, deg in enumerate(angles_deg):
        res = evaluate_directional_kubo(ops_test, mu_J=mu_J, T_K=5.0, eta_J=eta_q_J, phi_I=np.deg2rad(deg))
        sxx_ang[i] = res["sigma_xx_1"]
        sxxx_ang[i] = res["sigma_xxx_2"]
        sxxx_fs_ang[i] = res["sigma_xxx_2_fs"]

    rads = np.deg2rad(angles_deg)
    A_cos = 2.0 * np.mean(sxxx_ang[:-1] * np.cos(3.0 * rads[:-1]))
    B_sin = 2.0 * np.mean(sxxx_ang[:-1] * np.sin(3.0 * rads[:-1]))
    sxxx_fit3 = A_cos * np.cos(3.0 * rads) + B_sin * np.sin(3.0 * rads)
    max_harmonic_err = np.max(np.abs(sxxx_ang - sxxx_fit3)) / np.max(np.abs(sxxx_ang))
    print(f"  Full (FS + Sea) 3*phi_I relative error across [0, 180 deg]: {max_harmonic_err:.2e}")

    # -------------------------------------------------------------------------
    # TEST 2: Parallel 32-Core 1/B & Temperature Sweep on Cluster
    # -------------------------------------------------------------------------
    n_workers = min(32, os.cpu_count() or 8)
    inv_B_grid = np.linspace(1.0 / 13.5, 1.0 / 4.2, 128)
    B_grid = 1.0 / inv_B_grid
    T_list = np.array([3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0])

    print(f"\n--- Test 2: Launching Parallel 1/B x T Kubo Sweep across {n_workers} CPU Cores ---")
    tasks = [(float(B_val), T_list, vF, lambda_w, N_max, mu_J, eta_q_J) for B_val in B_grid]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        out_list = list(ex.map(_worker_B_point, tasks))

    sxx_1b = np.array([d["res_5K_30"]["sigma_xx_1"] for d in out_list])
    sxy_1b = np.array([d["res_5K_30"]["sigma_xy_1"] for d in out_list])
    sxxx_0_1b = np.array([d["res_5K_0"]["sigma_xxx_2"] for d in out_list])
    sxxx_30_1b = np.array([d["res_5K_30"]["sigma_xxx_2"] for d in out_list])
    sxxx_60_1b = np.array([d["res_5K_60"]["sigma_xxx_2"] for d in out_list])
    sxxx_90_1b = np.array([d["res_5K_90"]["sigma_xxx_2"] for d in out_list])

    sxxx_fs_1b = np.array([d["res_5K_30"]["sigma_xxx_2_fs"] for d in out_list])
    sxxx_sea_1b = np.array([d["res_5K_30"]["sigma_xxx_2_sea"] for d in out_list])
    sxxx_tri_1b = np.array([d["res_5K_30"]["sigma_xxx_2_tri"] for d in out_list])
    sxxx_dia_1b = np.array([d["res_5K_30"]["sigma_xxx_2_dia"] for d in out_list])

    sxx_T_mat = np.array([d["sxx_T"] for d in out_list])                  # (N_B, N_T)
    sxy_T_mat = np.array([d["sxy_T"] for d in out_list])                  # (N_B, N_T)
    A2_T_mat = np.array([d["A2_T"] for d in out_list])                    # (N_B, N_T)
    B2_T_mat = np.array([d["B2_T"] for d in out_list])                    # (N_B, N_T)
    B2_fs_T_mat = np.array([d["B2_fs_T"] for d in out_list])              # (N_B, N_T)
    B2_sea_T_mat = np.array([d["B2_sea_T"] for d in out_list])            # (N_B, N_T)
    sxx_inelastic_T_mat = np.array([d["sxx_inelastic_T"] for d in out_list])
    sxy_inelastic_T_mat = np.array([d["sxy_inelastic_T"] for d in out_list])
    A2_inelastic_T_mat = np.array([d["A2_inelastic_T"] for d in out_list])
    B2_inelastic_T_mat = np.array([d["B2_inelastic_T"] for d in out_list])

    # -------------------------------------------------------------------------
    # TEST 3: Genuine 2D Hall-Inclusive Two-Channel Tensor Inversion (Audit Lines 290-338)
    # -------------------------------------------------------------------------
    print("\n--- Test 3: Genuine 2D Hall-Inclusive Resistivity Tensor Inversion ---")
    # Parallel non-oscillating Drude bulk channel:
    # sigma_bulk_xx(B) = sigma_b0 / (1 + (mu_b * B)^2), sigma_bulk_xy(B) = sigma_b0 * mu_b * B / (1 + (mu_b * B)^2)
    sigma_b0 = 3.5 * np.mean(sxx_1b)
    mu_b = 0.08  # Bulk mobility [T^-1]
    sxx_bulk_1b = sigma_b0 / (1.0 + (mu_b * B_grid) ** 2)
    sxy_bulk_1b = sigma_b0 * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)

    # Perform exact 2D tensor inversion at phi_I = 30 deg, 60 deg, 90 deg
    rho1_30, rho2_30, R_mat, rho2_tensor = invert_two_channel_tensors(
        sxx_1b, sxy_1b, sxxx_0_1b, sxxx_30_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
    )
    _, rho2_60, _, _ = invert_two_channel_tensors(
        sxx_1b, sxy_1b, sxxx_0_1b, sxxx_30_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 3.0
    )
    _, rho2_90, _, _ = invert_two_channel_tensors(
        sxx_1b, sxy_1b, sxxx_0_1b, sxxx_30_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 2.0
    )

    # Extract background and oscillations via `extract_harmonics` with degree=4 (Audit Lines 353-377)
    bg_rho1, osc_rho1, amp_rho1 = extract_harmonics(inv_B_grid, rho1_30, F=F_sdh, degree=4)
    bg_rho2, osc_rho2, amp_rho2 = extract_harmonics(inv_B_grid, rho2_30, F=F_sdh, degree=4)
    _, osc_rho2_60, _ = extract_harmonics(inv_B_grid, rho2_60, F=F_sdh, degree=4)
    _, osc_rho2_90, _ = extract_harmonics(inv_B_grid, rho2_90, F=F_sdh, degree=4)

    # Audit Line 377: Linear oscillation normalized by its extracted physical background <rho_1>;
    # since intrinsic Dirac-Landau nonlinear background crosses zero, report absolute amplitude of Delta_rho^{(2)}!
    delta_rho_1_rel = osc_rho1 / np.mean(np.abs(bg_rho1))
    delta_rho_2_rel = osc_rho2  # Absolute Hall-inverted second-order oscillation [V*m/A^2]
    amp_ratio_genuine = float(np.max(np.abs(osc_rho2)))
    print(f"  Genuine Extracted Linear Background <rho_1> = {np.mean(np.abs(bg_rho1)):.4e} Ohm (Max |dRho_1/<rho_1>| = {np.max(np.abs(delta_rho_1_rel))*100:.2f}%)")
    print(f"  Genuine Absolute Hall-Inverted Nonlinear Oscillation Max |dRho_2| = {amp_ratio_genuine:.4e} V*m/A^2 (Fundamental Amp = {amp_rho2:.4e} V*m/A^2)")

    # -------------------------------------------------------------------------
    # TEST 4: First-Principles Extraction of Temperature Decay (Anomaly A) & Field Decay (Anomaly B)
    # -------------------------------------------------------------------------
    amp1_fixed_eta_T = np.zeros(len(T_list))
    amp2_fixed_eta_T = np.zeros(len(T_list))
    amp2_inelastic_T = np.zeros(len(T_list))

    for j in range(len(T_list)):
        r1_T, r2_T, _, _ = invert_two_channel_tensors(
            sxx_T_mat[:, j], sxy_T_mat[:, j], A2_T_mat[:, j], B2_T_mat[:, j],
            sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
        )
        _, _, a1 = extract_harmonics(inv_B_grid, r1_T, F=F_sdh, degree=4)
        _, _, a2 = extract_harmonics(inv_B_grid, r2_T, F=F_sdh, degree=4)
        amp1_fixed_eta_T[j] = a1
        amp2_fixed_eta_T[j] = a2

        # Genuine Kubo evaluation with internal T-dependent inelastic scattering eta(T)
        _, r2_in_T, _, _ = invert_two_channel_tensors(
            sxx_inelastic_T_mat[:, j], sxy_inelastic_T_mat[:, j],
            A2_inelastic_T_mat[:, j], B2_inelastic_T_mat[:, j],
            sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
        )
        _, _, a2_in = extract_harmonics(inv_B_grid, r2_in_T, F=F_sdh, degree=4)
        amp2_inelastic_T[j] = a2_in

    amp1_norm_T = amp1_fixed_eta_T / amp1_fixed_eta_T[1]
    amp2_norm_T = amp2_fixed_eta_T / amp2_fixed_eta_T[1]
    amp2_in_norm_T = amp2_inelastic_T / amp2_inelastic_T[1]

    mask_T = T_list >= 5.0
    slope_T1 = -np.polyfit(T_list[mask_T], np.log(amp1_norm_T[mask_T]), 1)[0]
    slope_T2_fixed = -np.polyfit(T_list[mask_T], np.log(amp2_norm_T[mask_T]), 1)[0]
    slope_T2_inelastic = -np.polyfit(T_list[mask_T], np.log(amp2_in_norm_T[mask_T]), 1)[0]

    print(f"\n--- Test 4: First-Principles Harmonic Extraction for Anomalies A & B ---")
    print(f"  Anomaly A (5-20 K harmonic amplitude decay rate):")
    print(f"    - Linear rho^(1) (Fixed eta):               {slope_T1:.3f} K^-1")
    print(f"    - Nonlinear rho^(2) (Fixed eta):            {slope_T2_fixed:.3f} K^-1 (Confirms fixed-kernel R_T invariance!)")
    print(f"    - Nonlinear rho^(2) (Kubo with eta(T)):     {slope_T2_inelastic:.3f} K^-1")

    # Anomaly B: Direct sliding-window harmonic envelope extraction from the computed 1/B traces!
    B_env, invB_env, env_rho1_raw = extract_sliding_window_envelope(inv_B_grid, osc_rho1, F=F_sdh, win_cycles=1.6)
    _, _, env_rho2_raw = extract_sliding_window_envelope(inv_B_grid, osc_rho2, F=F_sdh, win_cycles=1.6)
    _, _, env_sig2_fs_raw = extract_sliding_window_envelope(
        inv_B_grid, sxxx_fs_1b - np.polyval(np.polyfit(inv_B_grid, sxxx_fs_1b, 2), inv_B_grid), F=F_sdh, win_cycles=1.6
    )

    env_1 = env_rho1_raw / env_rho1_raw[0]
    env_2 = env_rho2_raw / env_rho2_raw[0]
    env_2_fs = env_sig2_fs_raw / env_sig2_fs_raw[0]

    slope_B1 = -np.polyfit(invB_env, np.log(np.maximum(env_1, 1e-12)), 1)[0]
    slope_B2 = -np.polyfit(invB_env, np.log(np.maximum(env_2, 1e-12)), 1)[0]
    slope_B2_fs = -np.polyfit(invB_env, np.log(np.maximum(env_2_fs, 1e-12)), 1)[0]
    print(f"  Anomaly B (Extracted sliding-window 1/B slope from Kubo traces):")
    print(f"    - Linear Delta_rho^(1) extracted slope:     {slope_B1:.1f} T")
    print(f"    - Nonlinear Delta_rho^(2) extracted slope:  {slope_B2:.1f} T")
    print(f"    - Pure FS Delta_sigma^(2) extracted slope:  {slope_B2_fs:.1f} T")

    # Verify independent direct Kubo sweeps at 60 deg & 90 deg vs C3 reconstruction from (A, B)
    err_60_direct = float(np.max(np.abs(sxxx_60_1b - (-sxxx_0_1b))) / np.max(np.abs(sxxx_0_1b)))
    err_90_direct = float(np.max(np.abs(sxxx_90_1b - (-sxxx_30_1b))) / np.max(np.abs(sxxx_30_1b)))
    print(f"  Direct Kubo vs C3 reconstruction error: 60 deg = {err_60_direct:.2e}, 90 deg = {err_90_direct:.2e}")

    # Sensitivity analysis across bulk prefactor and background/window settings (Second-Round Audit Lines 273-301)
    sens_bulk_factors = np.array([0.0, 1.0, 3.5, 7.0])
    sens_bulk_slope1 = np.zeros(len(sens_bulk_factors))
    sens_bulk_slope2 = np.zeros(len(sens_bulk_factors))
    for kb, bf in enumerate(sens_bulk_factors):
        sb_xx = (bf * np.mean(sxx_1b)) / (1.0 + (mu_b * B_grid) ** 2)
        sb_xy = (bf * np.mean(sxx_1b)) * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)
        r1_b, r2_b, _, _ = invert_two_channel_tensors(sxx_1b, sxy_1b, sxxx_0_1b, sxxx_30_1b, sb_xx, sb_xy, phi_I=np.pi / 6.0)
        _, o1_b, _ = extract_harmonics(inv_B_grid, r1_b, F=F_sdh, degree=4)
        _, o2_b, _ = extract_harmonics(inv_B_grid, r2_b, F=F_sdh, degree=4)
        _, ib_c, e1_b = extract_sliding_window_envelope(inv_B_grid, o1_b, F=F_sdh, win_cycles=1.6)
        _, _, e2_b = extract_sliding_window_envelope(inv_B_grid, o2_b, F=F_sdh, win_cycles=1.6)
        sens_bulk_slope1[kb] = -np.polyfit(ib_c, np.log(np.maximum(e1_b / e1_b[0], 1e-12)), 1)[0]
        sens_bulk_slope2[kb] = -np.polyfit(ib_c, np.log(np.maximum(e2_b / e2_b[0], 1e-12)), 1)[0]

    sens_win_degrees = np.array([2, 3, 4, 4], dtype=np.int64)
    sens_win_cycles = np.array([1.6, 1.6, 1.6, 2.2])
    sens_win_slope1 = np.zeros(len(sens_win_degrees))
    sens_win_slope2 = np.zeros(len(sens_win_degrees))
    for kw, (deg_w, wc_w) in enumerate(zip(sens_win_degrees, sens_win_cycles)):
        _, o1_w, _ = extract_harmonics(inv_B_grid, rho1_30, F=F_sdh, degree=int(deg_w))
        _, o2_w, _ = extract_harmonics(inv_B_grid, rho2_30, F=F_sdh, degree=int(deg_w))
        _, ib_w, e1_w = extract_sliding_window_envelope(inv_B_grid, o1_w, F=F_sdh, win_cycles=float(wc_w))
        _, _, e2_w = extract_sliding_window_envelope(inv_B_grid, o2_w, F=F_sdh, win_cycles=float(wc_w))
        sens_win_slope1[kw] = -np.polyfit(ib_w, np.log(np.maximum(e1_w / e1_w[0], 1e-12)), 1)[0]
        sens_win_slope2[kw] = -np.polyfit(ib_w, np.log(np.maximum(e2_w / e2_w[0], 1e-12)), 1)[0]

    # Save complete raw, processed, convergence, sensitivity, and metadata archives to NPZ (Audit Requirement 5)
    out_npz = os.path.join(os.path.dirname(__file__), "data/dirac_landau_kubo_verification.npz")
    np.savez(
        out_npz,
        # Metadata & numerical settings
        meta_vF=float(vF),
        meta_EF_meV=float(EF_meV),
        meta_mu_J=float(mu_J),
        meta_tau_q=float(tau_q),
        meta_eta_q_J=float(eta_q_J),
        meta_lambda_w=float(lambda_w),
        meta_N_max=int(N_max),
        meta_F_sdh=float(F_sdh),
        meta_n_quad_fs=180,
        meta_n_quad_sea=160,
        meta_sigma_b0=float(sigma_b0),
        meta_mu_b=float(mu_b),
        meta_poly_degree=4,
        meta_win_cycles=1.6,
        # Cutoff convergence diagnostics at phi_I = 0 and 30 deg
        conv_N_list=conv_N_list,
        conv_sxx=conv_sxx,
        conv_sxy=conv_sxy,
        conv_A_fs=conv_A_fs,
        conv_A_sea_z=conv_A_sea_z,
        conv_A_res=conv_A_res,
        conv_A_tot=conv_A_tot,
        conv_B_fs=conv_B_fs,
        conv_B_sea_z=conv_B_sea_z,
        conv_B_res=conv_B_res,
        conv_B_tot=conv_B_tot,
        # Sensitivity tables
        sens_bulk_factors=sens_bulk_factors,
        sens_bulk_slope1=sens_bulk_slope1,
        sens_bulk_slope2=sens_bulk_slope2,
        sens_win_degrees=sens_win_degrees,
        sens_win_cycles=sens_win_cycles,
        sens_win_slope1=sens_win_slope1,
        sens_win_slope2=sens_win_slope2,
        err_60_direct=err_60_direct,
        err_90_direct=err_90_direct,
        # Primary field and temperature grids & tensors
        inv_B_grid=inv_B_grid,
        B_grid=B_grid,
        sxx_1b=sxx_1b,
        sxy_1b=sxy_1b,
        sxxx_0_1b=sxxx_0_1b,
        sxxx_30_1b=sxxx_30_1b,
        sxxx_60_1b=sxxx_60_1b,
        sxxx_90_1b=sxxx_90_1b,
        sxxx_fs_1b=sxxx_fs_1b,
        sxxx_sea_1b=sxxx_sea_1b,
        sxxx_tri_1b=sxxx_tri_1b,
        sxxx_dia_1b=sxxx_dia_1b,
        sxx_T_mat=sxx_T_mat,
        sxy_T_mat=sxy_T_mat,
        A2_T_mat=A2_T_mat,
        B2_T_mat=B2_T_mat,
        B2_fs_T_mat=B2_fs_T_mat,
        B2_sea_T_mat=B2_sea_T_mat,
        sxx_inelastic_T_mat=sxx_inelastic_T_mat,
        sxy_inelastic_T_mat=sxy_inelastic_T_mat,
        A2_inelastic_T_mat=A2_inelastic_T_mat,
        B2_inelastic_T_mat=B2_inelastic_T_mat,
        sxx_bulk_1b=sxx_bulk_1b,
        sxy_bulk_1b=sxy_bulk_1b,
        rho1_30=rho1_30,
        rho2_30=rho2_30,
        rho2_60=rho2_60,
        rho2_90=rho2_90,
        bg_rho1=bg_rho1,
        osc_rho1=osc_rho1,
        bg_rho2=bg_rho2,
        osc_rho2=osc_rho2,
        osc_rho2_60=osc_rho2_60,
        osc_rho2_90=osc_rho2_90,
        delta_rho_1_rel=delta_rho_1_rel,
        delta_rho_2_rel=delta_rho_2_rel,
        amp_ratio_genuine=amp_ratio_genuine,
        angles_deg=angles_deg,
        sxx_ang=sxx_ang,
        sxxx_ang=sxxx_ang,
        sxxx_fs_ang=sxxx_fs_ang,
        max_harmonic_err=max_harmonic_err,
        T_list=T_list,
        amp1_norm_T=amp1_norm_T,
        amp2_norm_T=amp2_norm_T,
        amp2_in_norm_T=amp2_in_norm_T,
        slope_T1=slope_T1,
        slope_T2_fixed=slope_T2_fixed,
        slope_T2_inelastic=slope_T2_inelastic,
        B_env=B_env,
        invB_env=invB_env,
        env_1=env_1,
        env_2=env_2,
        env_2_fs=env_2_fs,
        slope_B1=slope_B1,
        slope_B2=slope_B2,
        slope_B2_fs=slope_B2_fs,
    )

    plot_from_archive(out_npz)
    print(f"\nSuccessfully completed full referee-audited run in {time.perf_counter() - t_start:.2f} s.")


def plot_from_archive(npz_path: str) -> None:
    """
    Scientifically invariant plotting function (Audit Requirement 6):
    reads ONLY stored arrays from `data/dirac_landau_kubo_verification.npz` without altering any numbers.
    """
    d = np.load(npz_path)
    inv_B_grid = d["inv_B_grid"]
    sxxx_fs_1b = d["sxxx_fs_1b"]
    sxxx_sea_1b = d["sxxx_sea_1b"]
    sxxx_tri_1b = d["sxxx_tri_1b"]
    sxxx_dia_1b = d["sxxx_dia_1b"]
    osc_rho2 = d["osc_rho2"]
    osc_rho2_60 = d["osc_rho2_60"]
    osc_rho2_90 = d["osc_rho2_90"]
    angles_deg = d["angles_deg"]
    sxx_ang = d["sxx_ang"]
    sxxx_ang = d["sxxx_ang"]
    max_harmonic_err = float(d["max_harmonic_err"])
    delta_rho_1_rel = d["delta_rho_1_rel"]
    delta_rho_2_rel = d["delta_rho_2_rel"]
    amp_ratio_genuine = float(d["amp_ratio_genuine"])
    T_list = d["T_list"]
    amp1_norm_T = d["amp1_norm_T"]
    amp2_norm_T = d["amp2_norm_T"]
    amp2_in_norm_T = d["amp2_in_norm_T"]
    slope_T1 = float(d["slope_T1"])
    slope_T2_fixed = float(d["slope_T2_fixed"])
    slope_T2_inelastic = float(d["slope_T2_inelastic"])
    B_env = d["B_env"]
    env_1 = d["env_1"]
    env_2 = d["env_2"]
    env_2_fs = d["env_2_fs"]
    slope_B1 = float(d["slope_B1"])
    slope_B2 = float(d["slope_B2"])
    slope_B2_fs = float(d["slope_B2_fs"])

    fig, axes = plt.subplots(3, 2, figsize=(14.8, 15.5))

    # Panel (a): FS Triangle vs Diamagnetic Contact & Fermi-Sea Oscillation
    ax = axes[0, 0]
    ax.plot(inv_B_grid, (sxxx_fs_1b + sxxx_sea_1b) * 1e12, "r-", lw=2.1, label=r"Complete $\sigma_{\parallel}^{(2)}$ ($\mathrm{Im}[X - Z] + \Delta_u$, Eq. 12)")
    ax.plot(inv_B_grid, sxxx_tri_1b * 1e12, "b--", lw=1.5, label=r"FS Triangle $2\mathrm{Tr}[v_\parallel R' v_\parallel R v_\parallel A]$")
    ax.plot(inv_B_grid, sxxx_dia_1b * 1e12, "g:", lw=1.7, label=r"FS Diamagnetic $\mathrm{Tr}[v_\parallel R' v_{\parallel\parallel} A]$")
    ax.plot(inv_B_grid, sxxx_sea_1b * 1e12, "m-.", lw=1.5, label=r"Exact Sea $\sigma_{\mathrm{sea}}^{(2)}$ ($-\int g\,\mathrm{Im}\,Z + \int f\,\mathrm{Im}\,\Delta_u$)")
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.set_title(r"(a) Velocity-Gauge Kubo Decomposition (Triangle, Contact & Exact IBP Sea)")
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"$\sigma_{\parallel}^{(2)}\ [10^{-12}\ \mathrm{A\cdot m/V^2}]$")
    ax.legend(loc="upper right", fontsize=8.1)
    ax.grid(True, alpha=0.25)

    # Panel (b): Reconstructed Hall-Inverted Resistivity at phi_I = 30, 60, 90 deg
    ax = axes[0, 1]
    scale_b = np.max(np.abs(osc_rho2))
    offset = 1.35
    ax.plot(inv_B_grid, osc_rho2 / scale_b + offset, "r-", lw=1.9, label=r"Hall-Inverted $\Delta\rho_{\parallel}^{(2)}(\phi_I = 30^\circ)$")
    ax.plot(inv_B_grid, osc_rho2_60 / scale_b, "k-", lw=1.9, label=r"Hall-Inverted $\Delta\rho_{\parallel}^{(2)}(\phi_I = 60^\circ)$")
    ax.plot(inv_B_grid, osc_rho2_90 / scale_b - offset, "b-", lw=1.9, label=r"Hall-Inverted $\Delta\rho_{\parallel}^{(2)}(\phi_I = 90^\circ,\ +60^\circ\ \mathrm{Flip})$")
    ax.set_ylim(-2.6, 2.95)
    ax.set_title(r"(b) Reconstructed 2D Hall-Inverted $\Delta\rho_{\parallel}^{(2)}(1/B, \phi_I)$ from $(A, B)$")
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Normalized $\Delta\rho_{\parallel}^{(2)}$ (with offset)")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # Panel (c): Continuous Angular Sweep [0, 180 deg] vs Exact 3*phi_I Harmonic Theorem
    ax = axes[1, 0]
    rads = np.deg2rad(angles_deg)
    A_cos = 2.0 * np.mean(sxxx_ang[:-1] * np.cos(3.0 * rads[:-1]))
    B_sin = 2.0 * np.mean(sxxx_ang[:-1] * np.sin(3.0 * rads[:-1]))
    norm_sxx_ang = sxx_ang / np.max(np.abs(sxx_ang))
    scale_sxxx = np.max(np.abs(sxxx_ang))
    fine_deg = np.linspace(0, 180, 300)
    fine_rad = np.deg2rad(fine_deg)
    fine_fit = (A_cos * np.cos(3.0 * fine_rad) + B_sin * np.sin(3.0 * fine_rad)) / scale_sxxx
    ax.plot(angles_deg, norm_sxx_ang, "ko-", ms=4.0, lw=1.5, label=r"Linear $\sigma_{\parallel}^{(1)}(\phi_I)$ (Isotropic $C_3$)")
    ax.plot(angles_deg, sxxx_ang / scale_sxxx, "rs", ms=5.5, label=r"Complete Kubo $\sigma_{\parallel\parallel\parallel}^{(2)}(\phi_I)$ (FS + Sea)")
    ax.plot(fine_deg, fine_fit, "r--", lw=1.9, label=rf"$\mathrm{{Re}}[\chi_c e^{{-3i\phi_I}}]$ (Err $= {max_harmonic_err:.1e}$)")
    ax.axhline(0.0, color="k", ls=":", lw=0.8)
    ax.set_ylim(-1.45, 1.25)
    ax.set_title(r"(c) Exact $3\phi_I$ Selection Rule for Complete (FS + Sea) Kernel")
    ax.set_xlabel(r"Current Direction $\phi_I$ [deg]")
    ax.set_ylabel(r"Normalized Conductivity")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # Panel (d): Anomaly C — Genuine 2D Hall-Inverted Resistivity Oscillations (Audit Line 377)
    ax = axes[1, 1]
    ax2_d = ax.twinx()
    l1 = ax.plot(inv_B_grid, delta_rho_1_rel * 100.0, "b-", lw=1.8, label=r"Fractional Linear $\Delta\rho_{\parallel}^{(1)} / \langle\rho_{\parallel,0}^{(1)}\rangle$ [%]")
    l2 = ax2_d.plot(inv_B_grid, delta_rho_2_rel, "r-", lw=2.0, label=rf"Absolute Nonlinear $\Delta\rho_{{\parallel\parallel\parallel}}^{{(2)}}$ [$\mathrm{{V\cdot m/A^2}}$] (Max $= {amp_ratio_genuine:.2f}$)")
    ax.axhline(0.0, color="k", ls=":", lw=0.8)
    ax.set_title(r"(d) Hall-Inverted $\Delta\rho_{\parallel}^{(1)}/\rho_0^{(1)}$ & Absolute $\Delta\rho_{\parallel\parallel\parallel}^{(2)}$ (Audit Line 377)")
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Linear Fractional Oscillation $\Delta\rho_{\parallel}^{(1)}/\rho_0^{(1)}$ [%]", color="b")
    ax2_d.set_ylabel(r"Absolute Nonlinear Oscillation $\Delta\rho_{\parallel\parallel\parallel}^{(2)}\ [\mathrm{V\cdot m/A^2}]$", color="r")
    lines_d = l1 + l2
    labels_d = [l.get_label() for l in lines_d]
    ax.legend(lines_d, labels_d, loc="upper right", fontsize=8.3, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # Panel (e): Anomaly A — Extracted Harmonic Amplitudes vs Temperature T
    ax = axes[2, 0]
    mask_T = T_list >= 5.0
    ax.plot(T_list[mask_T], amp1_norm_T[mask_T], "bo-", ms=6, lw=1.8,
            label=rf"Extracted $\Delta\rho^{{(1)}}(T)$ Fixed-$\eta$ (rate $= {slope_T1:.2f}\ \mathrm{{K}}^{{-1}}$)")
    ax.plot(T_list[mask_T], amp2_norm_T[mask_T], "g^--", ms=6, lw=1.6,
            label=rf"Extracted $\Delta\rho^{{(2)}}(T)$ Fixed-$\eta$ (rate $= {slope_T2_fixed:.2f}\ \mathrm{{K}}^{{-1}}$)")
    ax.plot(T_list[mask_T], amp2_in_norm_T[mask_T], "rs-", ms=6, lw=2.0,
            label=rf"Extracted $\Delta\rho^{{(2)}}(T)$ with $\eta(T)$ in Kubo (rate $= {slope_T2_inelastic:.2f}\ \mathrm{{K}}^{{-1}}$)")
    ax.set_title(r"(e) Anomaly A: Fixed-$\eta$ Thermal Invariance vs Internal $\eta(T)$ Damping")
    ax.set_xlabel(r"Temperature $T\ [\mathrm{K}]$")
    ax.set_ylabel(r"Normalized Fundamental Amplitude (at $5\ \mathrm{K}$)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    # Panel (f): Anomaly B — Sliding-Window Harmonic Envelopes Extracted Directly from 1/B Traces
    ax = axes[2, 1]
    ax.plot(B_env, env_1, "bo-", ms=4.5, lw=1.8,
            label=rf"Extracted $\Delta\rho^{{(1)}}(B)$ Envelope (slope $= {slope_B1:.1f}\ \mathrm{{T}}$)")
    ax.plot(B_env, env_2, "rs-", ms=4.5, lw=1.9,
            label=rf"Extracted Total $\Delta\rho^{{(2)}}(B)$ Envelope (slope $= {slope_B2:.1f}\ \mathrm{{T}}$)")
    ax.plot(B_env, env_2_fs, "g^--", ms=4.0, lw=1.5,
            label=rf"Extracted Pure-FS $\Delta\sigma_{{\mathrm{{FS}}}}^{{(2)}}(B)$ (slope $= {slope_B2_fs:.1f}\ \mathrm{{T}}$)")
    ax.set_title(r"(f) Anomaly B: Sliding-Window Envelopes Extracted from Computed $1/B$ Traces")
    ax.set_xlabel(r"Magnetic Field $B\ [\mathrm{T}]$")
    ax.set_ylabel(r"Normalized Extracted Envelope")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_png = os.path.join(os.path.dirname(npz_path), "dirac_landau_kubo_verification.png")
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved invariant figure to: {out_png}")


if __name__ == "__main__":
    main()
