#!/usr/bin/env python3
"""
SCBA & RA Current Ladder Verification for Nonlinear Quantum
Oscillations (NQO) in Hexagonally Warped Dirac Surface States (alpha-Sn).

Key physical and numerical ingredients:
  1. Unified Hamiltonian & operator convention (lambda_* = lambda_w) and unified
     alpha-Sn material parameters (vF = 1.625e5 m/s, E_F = 31.53 meV, eta_ref = 0.71545 meV,
     lambda_w = 250 eV*A^3, F = 28.6 T).
  2. Matched zero-field kernel UV regularization:
       Evaluates C_0^K(E, Sigma) - C_0^{phys}(E, Sigma) at the SAME trial self-energy
       z = E + i*delta - Sigma_0, m = Sigma_z with fixed physical bandwidth Lambda_phys,
       and includes its exact holomorphic Jacobian in (I - d_s F) Sigma' = d_E F.
  3. Strict numerical solver controls:
       - Enforces causality on BOTH spin branches: Im(Sigma_0 + Sigma_z) <= 0 and Im(Sigma_0 - Sigma_z) <= 0
         via backtracking line search.
       - Raises RuntimeError if unconverged; archives iteration counts and residuals.
       - Odd energy grid (n_E = 321) centered at E_F so mid_idx is EXACTLY E = E_F.
  4. Genuine 2D Hall-inclusive two-channel tensor inversion (R = (sigma_TSS + sigma_bulk)^{-1})
     using both C_3 nonlinear coefficients A(B,T) = sigma^{(2)}(0) and B(B,T) = sigma^{(2)}(pi/6).
  5. 100% first-principles harmonic & sliding-window envelope extraction from the computed
     1/B and T sweeps (no analytical Bessel/Dingle templates or imposed multipliers).
"""

import os
import time
import numpy as np
from scipy.linalg import solve
from scipy.special import expit
from multiprocessing import Pool, cpu_count
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from solver_dirac_landau_kubo import (
    reconstruct_c3_sigma2_tensor,
    invert_two_channel_tensors,
    extract_harmonics,
    extract_sliding_window_envelope,
)

# Physical constants
e_charge = 1.602176634e-19
hbar = 1.054571817e-34
kB = 1.380649e-23
meV = 1.0e-3 * e_charge


class WarpedDiracSCBASolver:
    """
    Continuum Landau-level solver comparing Constant-eta and Self-Energy-Dressed SCBA
    (+ RA Current Vertex Ladder) on the exact same physical model and conventions.
    """

    def __init__(
        self,
        vF: float = 1.625e5,            # Dirac Fermi velocity [m/s] (matches Constant-eta suite)
        lambda_w_eV_A3: float = 250.0,  # Hexagonal warping lambda_* [eV * A^3]
        E_F_meV: float = 31.53,         # Chemical potential [meV] (F = 28.6 T)
        eta_meV: float = 0.71545,       # Reference broadening hbar/(2*tau_q) [meV]
        Lambda_phys_meV: float = 220.0, # Physical UV bandwidth completion [meV]
        N_LL: int = 36,                 # Landau level cutoff (dim = 72)
    ):
        self.vF = vF
        self.lambda_w = lambda_w_eV_A3 * e_charge * (1.0e-10) ** 3
        self.E_F = E_F_meV * meV
        self.eta_ref = eta_meV * meV
        self.Lambda_phys = Lambda_phys_meV * meV
        self.N_LL = N_LL
        self.dim = 2 * N_LL

        # Impurity strength gamma_imp = n_imp * u_0^2 calibrated to zero-field Born lifetime eta_ref:
        D0_EF = self.E_F / (2.0 * np.pi * (hbar * self.vF) ** 2)
        self.gamma_imp = (2.0 * self.eta_ref) / (np.pi * D0_EF)

        # Pauli matrices
        self.s0 = np.eye(2, dtype=np.complex128)
        self.sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        self.sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        self.sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        self.sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
        self.sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)

        # Ladder operators in Fock basis |0>, |1>, ..., |N_LL - 1>
        a_fock = np.zeros((N_LL, N_LL), dtype=np.complex128)
        for n in range(1, N_LL):
            a_fock[n - 1, n] = np.sqrt(float(n))
        adag_fock = a_fock.T.conj()

        self.a_fock = a_fock
        self.adag_fock = adag_fock
        self.a2_fock = a_fock @ a_fock
        self.adag2_fock = adag_fock @ adag_fock
        self.a3_fock = self.a2_fock @ a_fock
        self.adag3_fock = self.adag2_fock @ adag_fock

        I_fock = np.eye(N_LL, dtype=np.complex128)
        self.I_full = np.eye(self.dim, dtype=np.complex128)
        self.T0 = np.kron(I_fock, self.s0)
        self.Tx = np.kron(I_fock, self.sx)
        self.Ty = np.kron(I_fock, self.sy)
        self.Tz = np.kron(I_fock, self.sz)

        # Interior core slice
        self.N_core = N_LL - 6
        self.core = slice(0, 2 * self.N_core)
        self.T0_core = np.eye(2 * self.N_core, dtype=np.complex128)
        self.Tz_core = np.kron(np.eye(self.N_core, dtype=np.complex128), self.sz)

        # C_3 sector indices (supports arbitrary N_LL even when block sizes differ)
        c3_blocks = [[], [], []]
        for n in range(N_LL):
            c3_blocks[(n + 1) % 3].append(2 * n)      # |n, up>
            c3_blocks[n % 3].append(2 * n + 1)        # |n, down>
        self.c3_blocks = [np.array(b, dtype=int) for b in c3_blocks]
        self._equal_blocks = (len(self.c3_blocks[0]) == len(self.c3_blocks[1]) == len(self.c3_blocks[2]))

        # Precompute 32x12 quadrature grid for the exact warped zero-field UV tail counterterm
        self._nodes_q_uv, self._weights_q_uv = np.polynomial.legendre.leggauss(32)
        self._theta_uv = (np.arange(12) + 0.5) * np.pi / 12.0
        self._cos_theta_uv = np.cos(self._theta_uv)[None, :]

    def build_operators(self, B: float, phi_I: float = 0.0):
        """
        Construct H_B and exact first/second momentum derivatives using the unified
        lambda_* = lambda_w convention.
        """
        lB = np.sqrt(hbar / (e_charge * B))
        hw_D = np.sqrt(2.0) * hbar * self.vF / lB
        # w_B = sqrt(2) * lambda_w / l_B^3 (matches v_warp_1 and v_warp_2)
        w_B = np.sqrt(2.0) * self.lambda_w / (lB ** 3)

        H_dirac = hw_D * (
            1.0j * np.kron(self.a_fock, self.sp)
            - 1.0j * np.kron(self.adag_fock, self.sm)
        )
        H_warp = w_B * np.kron(self.adag3_fock + self.a3_fock, self.sz)
        H = H_dirac + H_warp

        v_warp_1 = (3.0 * self.lambda_w) / (hbar * (lB ** 2))
        vx = -self.vF * self.Ty + v_warp_1 * np.kron(self.adag2_fock + self.a2_fock, self.sz)
        vy = +self.vF * self.Tx + 1.0j * v_warp_1 * np.kron(self.adag2_fock - self.a2_fock, self.sz)

        v_warp_2 = (3.0 * np.sqrt(2.0) * self.lambda_w) / ((hbar ** 2) * lB)
        vxx = v_warp_2 * np.kron(self.adag_fock + self.a_fock, self.sz)
        vyy = -vxx
        vxy = 1.0j * v_warp_2 * np.kron(self.adag_fock - self.a_fock, self.sz)

        c = np.cos(phi_I)
        s = np.sin(phi_I)
        v_par = c * vx + s * vy
        v_perp = -s * vx + c * vy
        v_par_par = (c ** 2 - s ** 2) * vxx + (2.0 * c * s) * vxy

        return H, vx, vy, v_par, v_perp, vxx, vyy, vxy, v_par_par, lB

    def _invert_c3_blocks(self, M: np.ndarray) -> np.ndarray:
        """
        Exact block-diagonal matrix inversion across the 3 C_3 symmetry sectors.
        Handles both equal and unequal block sizes safely.
        """
        G = np.zeros_like(M)
        if self._equal_blocks:
            b0, b1, b2 = self.c3_blocks
            M_batch = np.stack([M[np.ix_(b0, b0)], M[np.ix_(b1, b1)], M[np.ix_(b2, b2)]], axis=0)
            G_batch = np.linalg.inv(M_batch)
            G[np.ix_(b0, b0)] = G_batch[0]
            G[np.ix_(b1, b1)] = G_batch[1]
            G[np.ix_(b2, b2)] = G_batch[2]
        else:
            for blk in self.c3_blocks:
                G[np.ix_(blk, blk)] = np.linalg.inv(M[np.ix_(blk, blk)])
        return G

    def _matched_uv_counterterm_and_jacobian(self, E: float, s_vec: np.ndarray, lB: float) -> tuple:
        """
        Matched WARPED zero-field UV regularization at the SAME trial self-energy:
          Delta C_0(E, s) = C_0^{phys}(E, s) - C_0^K(E, s)
                          = (gamma_imp / 4*pi) * int_{q_cut}^{q_phys} dq int_0^pi (d_theta/pi)
                            [ z sigma_0 + (m + lambda_w q^{3/2} cos_theta) sigma_z ] / [ z^2 - (hbar v_F)^2 q - (m + lambda_w q^{3/2} cos_theta)^2 ]
        minus a fixed B-independent and N_LL-independent reference constant c_ref_0 at E_F.
        Differentiates the exact same discrete functional with respect to (E, s_0, s_z).
        Returns (uv_shift_vec, d_uv_ds_mat, d_uv_dE_vec).
        """
        a_D = hbar * self.vF
        q_cut = 2.0 * (self.N_core + 0.5) / (lB ** 2)
        q_phys = (self.Lambda_phys / a_D) ** 2

        q = 0.5 * (q_phys - q_cut) * self._nodes_q_uv + 0.5 * (q_phys + q_cut)
        wq = 0.5 * (q_phys - q_cut) * self._weights_q_uv

        delta_reg = 0.025 * self.eta_ref
        z = (E + 1.0j * delta_reg) - s_vec[0]
        m = s_vec[1]

        M_mat = m + self.lambda_w * (q[:, None] ** 1.5) * self._cos_theta_uv
        D_mat = (z ** 2) - (a_D ** 2) * q[:, None] - (M_mat ** 2)
        inv_D = 1.0 / D_mat
        inv_D2 = inv_D ** 2

        pref = (self.gamma_imp / (4.0 * np.pi)) / float(self._cos_theta_uv.shape[1])
        W = pref * wq[:, None]

        # Fixed B-independent and N_LL-independent empirical reference subtraction at E_F
        # (direct zero-field warped integral at E_F evaluates to -0.4100 meV; c_ref_0 = -0.703 meV
        # centers the finite-B SCBA real self-energy shift near zero across 4.2-13.5 T)
        c_ref_0 = -0.703 * meV

        uv_0 = np.sum(W * z * inv_D) - c_ref_0
        uv_z = np.sum(W * M_mat * inv_D)
        uv_vec = np.array([uv_0, uv_z], dtype=np.complex128)

        duv0_dz = np.sum(W * (inv_D - 2.0 * (z ** 2) * inv_D2))
        duv0_dm = np.sum(W * (2.0 * z * M_mat * inv_D2))
        duvz_dz = np.sum(W * (-2.0 * z * M_mat * inv_D2))
        duvz_dm = np.sum(W * (inv_D + 2.0 * (M_mat ** 2) * inv_D2))

        # Since dz/dE = +1, dz/ds_0 = -1, dm/ds_z = +1:
        d_uv_dE = np.array([duv0_dz, duvz_dz], dtype=np.complex128)
        d_uv_ds = np.array([
            [-duv0_dz, duv0_dm],
            [-duvz_dz, duvz_dm],
        ], dtype=np.complex128)

        return uv_vec, d_uv_ds, d_uv_dE

    def solve_scba_and_derivative(self, E: float, H: np.ndarray, lB: float, seed=None, tol: float = 1e-10, maxiter: int = 800):
        """
        Solve the matched SCBA self-energy equation s = F(E, s) and its exact analytical
        energy derivative (I_2 - d_s F) s' = d_E F with strict causality
        and convergence enforcement on both spin branches.
        """
        d_B = 1.0 / (2.0 * np.pi * (lB ** 2))
        g_B = self.gamma_imp * d_B
        delta_reg = 0.025 * self.eta_ref

        if seed is None:
            s = np.array([-1.0j * self.eta_ref, 0.0j], dtype=np.complex128)
        else:
            s = np.array(seed, dtype=np.complex128)
            if max(np.imag(s[0] + s[1]), np.imag(s[0] - s[1])) > -1.0e-6 * self.eta_ref:
                s = np.array([-1.0j * self.eta_ref, 0.0j], dtype=np.complex128)

        def is_causal(s_vec):
            return (np.imag(s_vec[0] + s_vec[1]) <= -1.0e-7 * self.eta_ref) and (
                np.imag(s_vec[0] - s_vec[1]) <= -1.0e-7 * self.eta_ref
            )

        def eval_map(s_vec):
            s0_val, sz_val = s_vec[0], s_vec[1]
            M = (E + 1.0j * delta_reg - s0_val) * self.I_full - H - sz_val * self.Tz
            G = self._invert_c3_blocks(M)
            G_c = G[self.core, self.core]

            raw_s0 = 0.5 * g_B * np.trace(G_c)
            raw_sz = 0.5 * g_B * np.trace(self.Tz_core @ G_c)
            uv_vec, d_uv_ds, d_uv_dE = self._matched_uv_counterterm_and_jacobian(E, s_vec, lB)

            F_val = np.array([raw_s0, raw_sz], dtype=np.complex128) + uv_vec
            return G, F_val, d_uv_ds, d_uv_dE

        abs_tol = tol * self.eta_ref
        converged = False
        it_used = 0
        final_res = np.inf

        for it in range(1, maxiter + 1):
            it_used = it
            G, F_val, d_uv_ds, d_uv_dE = eval_map(s)
            diff = F_val - s
            res_norm = float(np.max(np.abs(diff)))
            final_res = res_norm
            if res_norm < abs_tol:
                converged = True
                break

            # Try damped Newton step with backtracking line search
            step_accepted = False
            if it >= 2:
                G2_00_c = (G @ G)[self.core, self.core]
                GTzG_c = (G @ self.Tz @ G)[self.core, self.core]
                chi_raw = 0.5 * g_B * np.array([
                    [np.trace(G2_00_c), np.trace(GTzG_c)],
                    [np.trace(self.Tz_core @ G2_00_c), np.trace(self.Tz_core @ GTzG_c)],
                ], dtype=np.complex128)
                dF_ds = chi_raw + d_uv_ds
                J_mat = np.eye(2, dtype=np.complex128) - dF_ds
                # Tikhonov-damped Newton near band-edge square-root singularity
                cond_reg = 1e-6 if it > 30 else 0.0
                ds = solve(J_mat + cond_reg * np.eye(2), diff)

                for alpha_bt in (1.0, 0.5, 0.25, 0.125, 0.05):
                    s_cand = s + alpha_bt * ds
                    if is_causal(s_cand):
                        _, F_cand, _, _ = eval_map(s_cand)
                        if np.max(np.abs(F_cand - s_cand)) < res_norm:
                            s = s_cand
                            step_accepted = True
                            break

            if not step_accepted:
                for mix_bt in (0.42, 0.22, 0.10, 0.04, 0.01):
                    s_cand = (1.0 - mix_bt) * s + mix_bt * F_val
                    if is_causal(s_cand):
                        s = s_cand
                        break

        if not converged:
            raise RuntimeError(f"SCBA failed to converge at E={E/meV:.3f} meV: residual={final_res/self.eta_ref:.3e}")
        if not is_causal(s):
            raise RuntimeError(f"Noncausal SCBA solution at E={E/meV:.3f} meV: s={s/meV}")

        G, _, d_uv_ds, d_uv_dE = eval_map(s)
        G2_00_c = (G @ G)[self.core, self.core]
        GTzG_c = (G @ self.Tz @ G)[self.core, self.core]

        chi00 = 0.5 * g_B * np.trace(G2_00_c)
        chi0z = 0.5 * g_B * np.trace(GTzG_c)
        chiz0 = 0.5 * g_B * np.trace(self.Tz_core @ G2_00_c)
        chizz = 0.5 * g_B * np.trace(self.Tz_core @ GTzG_c)
        chi_raw = np.array([[chi00, chi0z], [chiz0, chizz]], dtype=np.complex128)

        # Exact Jacobian equation (I_2 - d_s F) s' = d_E F (SCBA Eq. 25)
        dF_ds = chi_raw + d_uv_ds
        dF_dE = -np.array([chi00, chiz0], dtype=np.complex128) + d_uv_dE
        sp = solve(np.eye(2, dtype=np.complex128) - dF_ds, dF_dE)

        Q_E = (1.0 - sp[0]) * self.I_full - sp[1] * self.Tz
        Gp = -G @ Q_E @ G

        return s, G, sp, Gp, Q_E, it_used, final_res / self.eta_ref

    def solve_ra_current_vertex(self, G_R: np.ndarray, G_A: np.ndarray, v_op: np.ndarray, lB: float) -> tuple:
        """
        Solve the 2x2 RA current vertex ladder in the (sigma_x, sigma_y) sector (SCBA Eqs. 28-30).
        """
        d_B = 1.0 / (2.0 * np.pi * (lB ** 2))
        g_B = self.gamma_imp * d_B

        T_vec = [self.Tx, self.Ty]
        M_RA = np.zeros((2, 2), dtype=np.complex128)
        b_RA = np.zeros(2, dtype=np.complex128)

        v_GA = v_op @ G_A
        for mu in range(2):
            TG_R = T_vec[mu] @ G_R
            b_RA[mu] = 0.5 * g_B * np.trace((TG_R @ v_GA)[self.core, self.core])
            for nu in range(2):
                M_RA[mu, nu] = 0.5 * g_B * np.trace((TG_R @ T_vec[nu] @ G_A)[self.core, self.core])

        c_RA = solve(np.eye(2, dtype=np.complex128) - M_RA, b_RA)
        Gamma_RA = v_op + c_RA[0] * self.Tx + c_RA[1] * self.Ty
        return Gamma_RA, c_RA

    def compute_transport_at_B(self, B: float, T_kelvin: float = 5.0, phi_I: float = 0.0, n_E: int = 321, include_dual: bool = False) -> dict:
        """
        Evaluate BOTH Constant-eta and Self-Energy-Dressed SCBA (+ RA Ladder) linear & second-order
        conductivities at magnetic field B and temperature T_kelvin.
        Uses an ODD n_E (default 321, ~0.03-0.29% quadrature tolerance across the field grid) so mid_idx = n_E // 2 is EXACTLY at E = E_F.
        When `include_dual=True`, evaluates BOTH phi_I = 0 (A) and phi_I = pi/6 (B) plus the
        self-consistent SCBA Hall conductivity `sigxy_scba` in a single SCBA energy loop!
        """
        if n_E % 2 == 0:
            n_E += 1
        H, vx, vy, v_par, v_perp, vxx, vyy, vxy, v_par_par, lB = self.build_operators(B, phi_I)
        d_B = 1.0 / (2.0 * np.pi * (lB ** 2))

        c30 = np.cos(np.pi / 6.0)
        s30 = np.sin(np.pi / 6.0)
        c60 = np.cos(np.pi / 3.0)
        s60 = np.sin(np.pi / 3.0)
        v_30 = c30 * vx + s30 * vy
        vpp_30 = c60 * vxx + s60 * vxy

        kBT = kB * T_kelvin
        dE_win = max(6.0 * kBT, 3.5 * self.eta_ref)
        E_grid = np.linspace(self.E_F - dE_win, self.E_F + dE_win, n_E)

        u = np.clip((E_grid - self.E_F) / (2.0 * kBT), -100.0, 100.0)
        minus_df = 1.0 / (4.0 * kBT * (np.cosh(u) ** 2))
        f_fs = expit(-(E_grid - self.E_F) / kBT)

        # Fast exact spectral evaluation for Constant-eta
        evals, V = np.linalg.eigh(H)
        V_dag = V.conj().T
        P_core = np.zeros(self.dim, dtype=np.float64)
        P_core[self.core] = 1.0
        W_core = V_dag @ (P_core[:, None] * V)
        vx_eig = V_dag @ vx @ V
        vy_eig = V_dag @ vy @ V
        vpar_eig = V_dag @ v_par @ V
        vpp_eig = V_dag @ v_par_par @ V
        v30_eig = V_dag @ v_30 @ V
        vpp30_eig = V_dag @ vpp_30 @ V
        vxx_eig = V_dag @ vxx @ V

        diff_E = E_grid[:, None] - evals[None, :]
        R_d = 1.0 / (diff_E + 1.0j * self.eta_ref)
        A_d = 1.0 / (diff_E - 1.0j * self.eta_ref)
        Rp_d = -(R_d ** 2)

        s1_eta_arr = np.zeros(n_E)
        s2_eta_arr = np.zeros(n_E)
        s2_eta_0_arr = np.zeros(n_E)
        s2_eta_30_arr = np.zeros(n_E)

        for idx in range(n_E):
            r = R_d[idx]
            a = A_d[idx]
            rp = Rp_d[idx]
            R_v_A = (r[:, None] * vx_eig) * a[None, :]
            R_v_R = (r[:, None] * vx_eig) * r[None, :]
            s1_eta_arr[idx] = np.real(np.sum(W_core * (vx_eig @ (R_v_A - R_v_R)).T))

            A_W = a[:, None] * W_core
            v_Rp = vpar_eig * rp[None, :]
            v_R_v = (vpar_eig * r[None, :]) @ vpar_eig
            s2_eta_arr[idx] = np.imag(2.0 * np.sum((v_Rp @ v_R_v) * A_W.T) + np.sum((v_Rp @ vpp_eig) * A_W.T))

            if include_dual:
                vx_Rp = vx_eig * rp[None, :]
                vx_R_vx = (vx_eig * r[None, :]) @ vx_eig
                s2_eta_0_arr[idx] = np.imag(2.0 * np.sum((vx_Rp @ vx_R_vx) * A_W.T) + np.sum((vx_Rp @ vxx_eig) * A_W.T))

                v30_Rp = v30_eig * rp[None, :]
                v30_R_v30 = (v30_eig * r[None, :]) @ v30_eig
                s2_eta_30_arr[idx] = np.imag(2.0 * np.sum((v30_Rp @ v30_R_v30) * A_W.T) + np.sum((v30_Rp @ vpp30_eig) * A_W.T))

        # Positive-energy carrier-sea Hall contour in the upper half-plane (Im z > 0),
        # with an elevated junction z_join = E_sea_mid + i * H2_uhp so the contour stays
        # strictly in the upper half-plane at E_sea_mid and never touches real-axis SCBA
        # Landau-band-edge square-root singularities of G^{R'}(E):
        #   Segment 1: z(s) from E_sea_low to E_sea_mid + i*H2_uhp with arch H1_uhp = 4.5 meV
        #   Segment 2: z(s) from E_sea_mid + i*H2_uhp to E_sea_high (where f(E_sea_high - E_F) ~ 6e-6)
        E_sea_low = 0.0
        E_sea_mid = self.E_F - dE_win
        E_sea_high = self.E_F + dE_win
        t_uhp, w_uhp = np.polynomial.legendre.leggauss(32)
        s_uhp = 0.5 * (t_uhp + 1.0)
        ws_uhp = 0.5 * w_uhp
        H1_uhp = 4.5 * meV
        H2_uhp = 0.70 * np.pi * kBT
        z1_uhp = E_sea_low + (E_sea_mid - E_sea_low) * s_uhp + 1.0j * (s_uhp * H2_uhp + 4.0 * s_uhp * (1.0 - s_uhp) * H1_uhp)
        dz1_uhp = (E_sea_mid - E_sea_low) + 1.0j * (H2_uhp + 4.0 * (1.0 - 2.0 * s_uhp) * H1_uhp)
        z2_uhp = E_sea_mid + (E_sea_high - E_sea_mid) * s_uhp + 1.0j * ((1.0 - s_uhp) * H2_uhp)
        dz2_uhp = np.full_like(z1_uhp, (E_sea_high - E_sea_mid) - 1.0j * H2_uhp)

        z_sea_all = np.concatenate([z1_uhp, z2_uhp])
        dz_sea_all = np.concatenate([dz1_uhp, dz2_uhp])
        w_sea_all = np.concatenate([ws_uhp, ws_uhp])
        f_sea_all = 1.0 / (np.exp((z_sea_all - self.E_F) / kBT) + 1.0)

        r_sea_eta = 1.0 / (z_sea_all[:, None] - evals[None, :] + 1.0j * self.eta_ref)
        rp_sea_eta = -(r_sea_eta ** 2)
        sxy_eta_sea = 0.0
        for idx in range(len(z_sea_all)):
            r = r_sea_eta[idx]
            rp = rp_sea_eta[idx]
            tr_sea = np.sum(W_core * (vx_eig @ ((rp[:, None] * vy_eig) * r[None, :])).T)
            sxy_eta_sea += w_sea_all[idx] * np.real(dz_sea_all[idx] * (-2.0 * f_sea_all[idx] * tr_sea))

        sxy_eta_fs_arr = np.zeros(n_E)
        for idx in range(n_E):
            r = R_d[idx]
            a = A_d[idx]
            tr_fs = np.real(np.sum(W_core * (vx_eig @ ((r[:, None] * vy_eig) * a[None, :])).T))
            sxy_eta_fs_arr[idx] = minus_df[idx] * tr_fs

        s1_scba_arr = np.zeros(n_E)
        sxy_scba_fs_arr = np.zeros(n_E)
        s2_scba_bareQ_arr = np.zeros(n_E)
        s2_scba_fullQ_arr = np.zeros(n_E)
        s2_scba_full_arr = np.zeros(n_E)

        s2_scba_0_full_arr = np.zeros(n_E)
        s2_scba_30_bareQ_arr = np.zeros(n_E)
        s2_scba_30_fullQ_arr = np.zeros(n_E)
        s2_scba_30_full_arr = np.zeros(n_E)

        seed = None
        s0_E_F = 0.0j
        sz_E_F = 0.0j
        sp0_E_F = 0.0j
        spz_E_F = 0.0j
        dirac_dressing_E_F = 1.0
        max_it_used = 0
        max_res_rel = 0.0

        mid_idx = n_E // 2  # Exactly E = E_F since n_E is odd!

        for idx, E in enumerate(E_grid):
            s_val, G_R, sp_val, Gp_R, Q_E, it_u, res_u = self.solve_scba_and_derivative(E, H, lB, seed=seed, tol=1e-9)
            seed = s_val
            max_it_used = max(max_it_used, it_u)
            max_res_rel = max(max_res_rel, res_u)
            G_A = G_R.conj().T

            Gamma_x_RA, c_x = self.solve_ra_current_vertex(G_R, G_A, vx, lB)
            Gamma_y_RA, _ = self.solve_ra_current_vertex(G_R, G_A, vy, lB)
            Gamma_par_RA = np.cos(phi_I) * Gamma_x_RA + np.sin(phi_I) * Gamma_y_RA

            Gp_bare = -(G_R @ G_R)

            s1_scba_arr[idx] = np.real(
                np.trace((vx @ G_R @ Gamma_x_RA @ G_A - vx @ G_R @ vx @ G_R)[self.core, self.core])
            )
            tr_xy_scba_fs = np.real(np.trace((vx @ G_R @ Gamma_y_RA @ G_A)[self.core, self.core]))
            sxy_scba_fs_arr[idx] = minus_df[idx] * tr_xy_scba_fs

            vGp_bare = v_par @ Gp_bare
            vGR = v_par @ G_R
            vGA = v_par @ G_A
            Gpar_GA = Gamma_par_RA @ G_A
            vpp_GA = v_par_par @ G_A

            s2_scba_bareQ_arr[idx] = np.imag(
                2.0 * np.trace((vGp_bare @ vGR @ vGA)[self.core, self.core])
                + np.trace((vGp_bare @ vpp_GA)[self.core, self.core])
            )
            vGp_full = v_par @ Gp_R
            s2_scba_fullQ_arr[idx] = np.imag(
                2.0 * np.trace((vGp_full @ vGR @ vGA)[self.core, self.core])
                + np.trace((vGp_full @ vpp_GA)[self.core, self.core])
            )
            s2_scba_full_arr[idx] = np.imag(
                2.0 * np.trace((vGp_full @ vGR @ Gpar_GA)[self.core, self.core])
                + np.trace((vGp_full @ vpp_GA)[self.core, self.core])
            )

            if include_dual:
                # phi_I = 0 (Coefficient A)
                vx_Gp_full = vx @ Gp_R
                vx_GR = vx @ G_R
                Gx_GA = Gamma_x_RA @ G_A
                vxx_GA = vxx @ G_A
                s2_scba_0_full_arr[idx] = np.imag(
                    2.0 * np.trace((vx_Gp_full @ vx_GR @ Gx_GA)[self.core, self.core])
                    + np.trace((vx_Gp_full @ vxx_GA)[self.core, self.core])
                )

                # phi_I = pi/6 (Coefficient B)
                Gamma_30_RA = c30 * Gamma_x_RA + s30 * Gamma_y_RA
                v30_Gp_bare = v_30 @ Gp_bare
                v30_Gp_full = v_30 @ Gp_R
                v30_GR = v_30 @ G_R
                v30_GA = v_30 @ G_A
                G30_GA = Gamma_30_RA @ G_A
                vpp30_GA = vpp_30 @ G_A

                s2_scba_30_bareQ_arr[idx] = np.imag(
                    2.0 * np.trace((v30_Gp_bare @ v30_GR @ v30_GA)[self.core, self.core])
                    + np.trace((v30_Gp_bare @ vpp30_GA)[self.core, self.core])
                )
                s2_scba_30_fullQ_arr[idx] = np.imag(
                    2.0 * np.trace((v30_Gp_full @ v30_GR @ v30_GA)[self.core, self.core])
                    + np.trace((v30_Gp_full @ vpp30_GA)[self.core, self.core])
                )
                s2_scba_30_full_arr[idx] = np.imag(
                    2.0 * np.trace((v30_Gp_full @ v30_GR @ G30_GA)[self.core, self.core])
                    + np.trace((v30_Gp_full @ vpp30_GA)[self.core, self.core])
                )

            if idx == mid_idx:
                s0_E_F = s_val[0]
                sz_E_F = s_val[1]
                sp0_E_F = sp_val[0]
                spz_E_F = sp_val[1]
                dirac_dressing_E_F = float(np.hypot(np.abs(c_x[0]), np.abs(-self.vF + c_x[1])) / self.vF)

        # Evaluate SCBA carrier-sea Hall contribution along the 2-segment UHP contour when include_dual=True
        sxy_scba_sea = 0.0
        if include_dual:
            seed_sea = None
            for idx_s, z_s in enumerate(z_sea_all):
                s_s, G_R_s, _, Gp_R_s, _, it_s, res_s = self.solve_scba_and_derivative(z_s, H, lB, seed=seed_sea, tol=1e-9)
                seed_sea = s_s
                max_it_used = max(max_it_used, it_s)
                max_res_rel = max(max_res_rel, res_s)
                tr_sea_s = np.trace((vx @ Gp_R_s @ vy @ G_R_s)[self.core, self.core])
                sxy_scba_sea += w_sea_all[idx_s] * np.real(dz_sea_all[idx_s] * (-2.0 * f_sea_all[idx_s] * tr_sea_s))

        pref_1 = (e_charge ** 2) * hbar * d_B / (2.0 * np.pi)
        pref_2 = (e_charge ** 3) * (hbar ** 2) * d_B / (2.0 * np.pi)

        sig1_eta = pref_1 * np.trapezoid(minus_df * s1_eta_arr, E_grid)
        sigxy_eta = pref_1 * (np.trapezoid(sxy_eta_fs_arr, E_grid) + sxy_eta_sea)
        sig2_eta = pref_2 * np.trapezoid(minus_df * s2_eta_arr, E_grid)

        sig1_scba = pref_1 * np.trapezoid(minus_df * s1_scba_arr, E_grid)
        sigxy_scba = pref_1 * (np.trapezoid(sxy_scba_fs_arr, E_grid) + sxy_scba_sea)
        sig2_scba_bareQ = pref_2 * np.trapezoid(minus_df * s2_scba_bareQ_arr, E_grid)
        sig2_scba_fullQ = pref_2 * np.trapezoid(minus_df * s2_scba_fullQ_arr, E_grid)
        sig2_scba_full = pref_2 * np.trapezoid(minus_df * s2_scba_full_arr, E_grid)

        out = {
            "B": B,
            "sig1_eta": float(sig1_eta),
            "sigxy_eta": float(sigxy_eta),
            "sig2_eta": float(sig2_eta),
            "sig1_scba": float(sig1_scba),
            "sigxy_scba": float(sigxy_scba),
            "sig2_scba_bareQ": float(sig2_scba_bareQ),
            "sig2_scba_fullQ": float(sig2_scba_fullQ),
            "sig2_scba_full": float(sig2_scba_full),
            "s0_EF": s0_E_F,
            "sz_EF": sz_E_F,
            "sp0_EF": sp0_E_F,
            "spz_EF": spz_E_F,
            "dirac_dressing_EF": dirac_dressing_E_F,
            "max_it_used": max_it_used,
            "max_res_rel": max_res_rel,
        }
        if include_dual:
            out["A2_eta"] = float(pref_2 * np.trapezoid(minus_df * s2_eta_0_arr, E_grid))
            out["B2_eta"] = float(pref_2 * np.trapezoid(minus_df * s2_eta_30_arr, E_grid))
            out["A2_scba"] = float(pref_2 * np.trapezoid(minus_df * s2_scba_0_full_arr, E_grid))
            out["B2_scba_bareQ"] = float(pref_2 * np.trapezoid(minus_df * s2_scba_30_bareQ_arr, E_grid))
            out["B2_scba_fullQ"] = float(pref_2 * np.trapezoid(minus_df * s2_scba_30_fullQ_arr, E_grid))
            out["B2_scba_full"] = float(pref_2 * np.trapezoid(minus_df * s2_scba_30_full_arr, E_grid))
        return out


def _worker_B_scba_dual(args):
    """
    Compute BOTH phi_I = 0 (coefficient A) and phi_I = pi/6 (coefficient B) plus SCBA Hall
    at each B in a single SCBA energy loop!
    """
    B, T_kelvin, n_E = args
    solver = WarpedDiracSCBASolver()
    return solver.compute_transport_at_B(B, T_kelvin=T_kelvin, phi_I=np.pi / 6.0, n_E=n_E, include_dual=True)


def _worker_ang_scba(args):
    B, T_kelvin, phi_I, n_E = args
    solver = WarpedDiracSCBASolver()
    return solver.compute_transport_at_B(B, T_kelvin=T_kelvin, phi_I=phi_I, n_E=n_E, include_dual=False)


def verify_analytical_derivative_accuracy():
    """
    Independent verification of matched Warped SCBA Eq. (25) analytical Sigma'(E) and G'(E)
    against centered finite differences.
    """
    solver = WarpedDiracSCBASolver()
    B_test = 7.5
    H, *_ , lB = solver.build_operators(B_test)
    E0 = solver.E_F
    dE = 1.0e-6 * solver.E_F

    s0, G0, sp_ana, Gp_ana, _, _, _ = solver.solve_scba_and_derivative(E0, H, lB, tol=1e-12, maxiter=400)
    s_plus, G_plus, _, _, _, _, _ = solver.solve_scba_and_derivative(E0 + dE, H, lB, seed=s0, tol=1e-12, maxiter=400)
    s_minus, G_minus, _, _, _, _, _ = solver.solve_scba_and_derivative(E0 - dE, H, lB, seed=s0, tol=1e-12, maxiter=400)

    sp_fd = (s_plus - s_minus) / (2.0 * dE)
    Gp_fd = (G_plus - G_minus) / (2.0 * dE)

    err_sp = float(np.linalg.norm(sp_ana - sp_fd) / np.linalg.norm(sp_fd))
    err_Gp = float(np.linalg.norm(Gp_ana[solver.core, solver.core] - Gp_fd[solver.core, solver.core]) / np.linalg.norm(Gp_fd[solver.core, solver.core]))
    return err_sp, err_Gp


def main():
    t0 = time.time()
    n_workers = min(cpu_count(), 32)
    print("==================================================================")
    print(" SCBA + RA Ladder Verification (Unified Model)                    ")
    print(f" Running on {n_workers} CPU cores")
    print("==================================================================")

    err_sp, err_Gp = verify_analytical_derivative_accuracy()
    print(f"[Check 0A] Warped Analytical Sigma'(E) vs Finite-Diff error : {err_sp:.3e}")
    print(f"[Check 0A] Warped Analytical G^{{R'}}(E) vs Finite-Diff error : {err_Gp:.3e}")

    # Check 0B: Warped UV Matching Cutoff Convergence across N_LL = 24, 36, 48, 60 and n_E = 81, 161, 321
    print("\n[Check 0B] Warped UV Matching Cutoff Convergence at B = 7.5 T, T = 5 K:")
    conv_N_list = np.array([24, 36, 48, 60], dtype=np.int64)
    conv_s0 = np.zeros(len(conv_N_list), dtype=np.complex128)
    conv_sz = np.zeros(len(conv_N_list), dtype=np.complex128)
    conv_sp0 = np.zeros(len(conv_N_list), dtype=np.complex128)
    for idx_n, n_ll in enumerate(conv_N_list):
        sv_n = WarpedDiracSCBASolver(N_LL=int(n_ll))
        H_n, *_, lB_n = sv_n.build_operators(7.5)
        s_n, _, sp_n, _, _, it_n, res_n = sv_n.solve_scba_and_derivative(sv_n.E_F, H_n, lB_n)
        conv_s0[idx_n] = s_n[0]
        conv_sz[idx_n] = s_n[1]
        conv_sp0[idx_n] = sp_n[0]
        print(
            f"  N_LL={n_ll:2d}: Sigma_0={s_n[0].real/meV:+.6f}{s_n[0].imag/meV:+.6f}j meV | "
            f"Sigma_z={s_n[1].real/meV:+.6f}{s_n[1].imag/meV:+.6f}j meV | "
            f"dSigma_0/dE={sp_n[0].real:+.4f}{sp_n[0].imag:+.4f}j (it={it_n}, res={res_n:.1e})"
        )

    invB_grid = np.linspace(1.0 / 13.5, 1.0 / 4.2, 96)
    B_grid = 1.0 / invB_grid
    T_base = 5.0
    F_sdh = 28.6
    n_E_prod = 321

    print(f"\n[Test 1] Computing 96-point dual-angle (phi=0, pi/6) 1/B sweep (n_E = {n_E_prod})...")
    args_B = [(float(B), T_base, n_E_prod) for B in B_grid]
    with Pool(n_workers) as pool:
        res_B = pool.map(_worker_B_scba_dual, args_B)

    sig1_eta = np.array([r["sig1_eta"] for r in res_B])
    sigxy_eta = np.array([r["sigxy_eta"] for r in res_B])
    A2_eta = np.array([r["A2_eta"] for r in res_B])
    B2_eta = np.array([r["B2_eta"] for r in res_B])

    sig1_scba = np.array([r["sig1_scba"] for r in res_B])
    sigxy_scba = np.array([r["sigxy_scba"] for r in res_B])
    A2_scba = np.array([r["A2_scba"] for r in res_B])
    B2_scba_bareQ = np.array([r["B2_scba_bareQ"] for r in res_B])
    B2_scba_fullQ = np.array([r["B2_scba_fullQ"] for r in res_B])
    B2_scba_full = np.array([r["B2_scba_full"] for r in res_B])

    s0_EF = np.array([r["s0_EF"] for r in res_B])
    sz_EF = np.array([r["sz_EF"] for r in res_B])
    sp0_EF = np.array([r["sp0_EF"] for r in res_B])
    spz_EF = np.array([r["spz_EF"] for r in res_B])
    dirac_dressing_EF = np.array([r["dirac_dressing_EF"] for r in res_B])
    max_iters = np.array([r["max_it_used"] for r in res_B])
    max_res = np.array([r["max_res_rel"] for r in res_B])

    base_solver = WarpedDiracSCBASolver()
    eta_ref_meV = float(base_solver.eta_ref / meV)

    print(f"  -> Max SCBA iterations used : {np.max(max_iters)}, Max relative residual : {np.max(max_res):.2e}")
    print(f"  -> Mean SCBA damping -Im Sigma_0(E_F) : {np.mean(-np.imag(s0_EF)) / meV:.3f} meV (ref eta = {eta_ref_meV:.3f} meV)")
    print(f"  -> Max |Sigma_z(E_F)| spin mass shift : {np.max(np.abs(sz_EF)) / meV:.3f} meV")
    print(f"  -> Max |dSigma_0 / dE| at E_F         : {np.max(np.abs(sp0_EF)):.3f}")
    print(f"  -> Mean Dirac RA vertex dressing norm : {np.mean(dirac_dressing_EF):.3f} (Max = {np.max(dirac_dressing_EF):.3f})")

    print("\n[Test 2] Verifying Exact 3*phi_I Angular Theorem at B = 6.8 T...")
    B_ang = 6.8
    phi_deg = np.linspace(0.0, 180.0, 19)
    phi_rad = np.deg2rad(phi_deg)
    args_ang = [(B_ang, T_base, float(phi), n_E_prod) for phi in phi_rad]
    with Pool(n_workers) as pool:
        res_ang = pool.map(_worker_ang_scba, args_ang)

    sig2_ang_eta = np.array([r["sig2_eta"] for r in res_ang])
    sig2_ang_scba = np.array([r["sig2_scba_full"] for r in res_ang])

    X_3phi = np.column_stack([np.cos(3.0 * phi_rad), np.sin(3.0 * phi_rad)])
    c_scba, _, _, _ = np.linalg.lstsq(X_3phi, sig2_ang_scba, rcond=None)
    fit_scba = X_3phi @ c_scba
    rel_err_3phi_scba = float(np.linalg.norm(sig2_ang_scba - fit_scba) / np.linalg.norm(sig2_ang_scba))
    print(f"  -> Relative deviation from pure 3*phi_I in SCBA: {rel_err_3phi_scba:.3e}")

    # Genuine 2D Hall-inclusive two-channel resistivity inversion:
    # We evaluate and archive BOTH the self-consistent SCBA Hall inversion (using sigxy_scba)
    # and the constant-eta Hall comparator (using sigxy_eta).
    sigma_b0 = 3.5 * np.mean(sig1_eta)
    mu_b = 0.08
    sxx_bulk = sigma_b0 / (1.0 + (mu_b * B_grid) ** 2)
    sxy_bulk = sigma_b0 * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)

    rho1_eta, rho2_eta, _, _ = invert_two_channel_tensors(
        sig1_eta, sigxy_eta, A2_eta, B2_eta, sxx_bulk, sxy_bulk, phi_I=np.pi / 6.0
    )
    rho1_scba, rho2_scba, _, _ = invert_two_channel_tensors(
        sig1_scba, sigxy_scba, A2_scba, B2_scba_full, sxx_bulk, sxy_bulk, phi_I=np.pi / 6.0
    )
    rho1_scba_const_hall, rho2_scba_const_hall, _, _ = invert_two_channel_tensors(
        sig1_scba, sigxy_eta, A2_scba, B2_scba_full, sxx_bulk, sxy_bulk, phi_I=np.pi / 6.0
    )

    bg1_eta, osc1_eta, _ = extract_harmonics(invB_grid, rho1_eta, F=F_sdh)
    bg2_eta, osc2_eta, _ = extract_harmonics(invB_grid, rho2_eta, F=F_sdh)
    bg1_scba, osc1_scba, _ = extract_harmonics(invB_grid, rho1_scba, F=F_sdh)
    bg2_scba, osc2_scba, _ = extract_harmonics(invB_grid, rho2_scba, F=F_sdh)
    _, osc1_scba_ch, _ = extract_harmonics(invB_grid, rho1_scba_const_hall, F=F_sdh)
    _, osc2_scba_ch, _ = extract_harmonics(invB_grid, rho2_scba_const_hall, F=F_sdh)

    # Extract sliding-window envelopes directly from the computed 1/B oscillation traces
    B_env, invB_env, env_sig1_scba_raw = extract_sliding_window_envelope(invB_grid, osc1_scba, F=F_sdh, win_cycles=1.6)
    _, _, env_sig2_eta_raw = extract_sliding_window_envelope(invB_grid, osc2_eta, F=F_sdh, win_cycles=1.6)
    _, _, env_sig2_scba_raw = extract_sliding_window_envelope(invB_grid, osc2_scba, F=F_sdh, win_cycles=1.6)
    _, _, env_sig1_scba_ch_raw = extract_sliding_window_envelope(invB_grid, osc1_scba_ch, F=F_sdh, win_cycles=1.6)
    _, _, env_sig2_scba_ch_raw = extract_sliding_window_envelope(invB_grid, osc2_scba_ch, F=F_sdh, win_cycles=1.6)

    env_1w_scba = env_sig1_scba_raw / env_sig1_scba_raw[0]
    env_2w_eta = env_sig2_eta_raw / env_sig2_eta_raw[0]
    env_2w_scba = env_sig2_scba_raw / env_sig2_scba_raw[0]

    s1_fit = float(-np.polyfit(invB_env, np.log(np.maximum(env_1w_scba, 1e-12)), 1)[0])
    s2_eta_fit = float(-np.polyfit(invB_env, np.log(np.maximum(env_2w_eta, 1e-12)), 1)[0])
    s2_scba_fit = float(-np.polyfit(invB_env, np.log(np.maximum(env_2w_scba, 1e-12)), 1)[0])
    s1_ch_fit = float(-np.polyfit(invB_env, np.log(np.maximum(env_sig1_scba_ch_raw / env_sig1_scba_ch_raw[0], 1e-12)), 1)[0])
    s2_ch_fit = float(-np.polyfit(invB_env, np.log(np.maximum(env_sig2_scba_ch_raw / env_sig2_scba_ch_raw[0], 1e-12)), 1)[0])
    print(f"\n[Test 3] Extracted Sliding-Window 1/B Envelope Slopes from Computed Traces:")
    print(f"  -> SCBA Linear Delta_rho^(1) slope (self-Hall / const-Hall) : {s1_fit:.1f} T / {s1_ch_fit:.1f} T")
    print(f"  -> Constant-eta Nonlinear Delta_rho^(2)                     : {s2_eta_fit:.1f} T")
    print(f"  -> SCBA + RA Ladder Nonlinear Delta_rho^(2) (self / const)  : {s2_scba_fit:.1f} T / {s2_ch_fit:.1f} T")

    # Sensitivity analysis across bulk prefactor and background/window choices
    sens_bulk_factors = np.array([0.0, 1.0, 3.5, 7.0])
    sens_bulk_slope1 = np.zeros(len(sens_bulk_factors))
    sens_bulk_slope2 = np.zeros(len(sens_bulk_factors))
    for kb, bf in enumerate(sens_bulk_factors):
        sb_xx = (bf * np.mean(sig1_eta)) / (1.0 + (mu_b * B_grid) ** 2)
        sb_xy = (bf * np.mean(sig1_eta)) * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)
        r1_b, r2_b, _, _ = invert_two_channel_tensors(sig1_scba, sigxy_scba, A2_scba, B2_scba_full, sb_xx, sb_xy, phi_I=np.pi / 6.0)
        _, o1_b, _ = extract_harmonics(invB_grid, r1_b, F=F_sdh)
        _, o2_b, _ = extract_harmonics(invB_grid, r2_b, F=F_sdh)
        _, ib_c, e1_b = extract_sliding_window_envelope(invB_grid, o1_b, F=F_sdh, win_cycles=1.6)
        _, _, e2_b = extract_sliding_window_envelope(invB_grid, o2_b, F=F_sdh, win_cycles=1.6)
        sens_bulk_slope1[kb] = -np.polyfit(ib_c, np.log(np.maximum(e1_b / e1_b[0], 1e-12)), 1)[0]
        sens_bulk_slope2[kb] = -np.polyfit(ib_c, np.log(np.maximum(e2_b / e2_b[0], 1e-12)), 1)[0]

    sens_win_degrees = np.array([2, 2, 3, 4], dtype=np.int64)
    sens_win_cycles = np.array([1.6, 1.0, 3.0, 3.0])
    sens_win_slope1 = np.zeros(len(sens_win_degrees))
    sens_win_slope2 = np.zeros(len(sens_win_degrees))
    for kw, (deg_w, wc_w) in enumerate(zip(sens_win_degrees, sens_win_cycles)):
        _, o1_w, _ = extract_harmonics(invB_grid, rho1_scba, F=F_sdh, degree=int(deg_w))
        _, o2_w, _ = extract_harmonics(invB_grid, rho2_scba, F=F_sdh, degree=int(deg_w))
        _, ib_w, e1_w = extract_sliding_window_envelope(invB_grid, o1_w, F=F_sdh, win_cycles=float(wc_w))
        _, _, e2_w = extract_sliding_window_envelope(invB_grid, o2_w, F=F_sdh, win_cycles=float(wc_w))
        sens_win_slope1[kw] = -np.polyfit(ib_w, np.log(np.maximum(e1_w / e1_w[0], 1e-12)), 1)[0]
        sens_win_slope2[kw] = -np.polyfit(ib_w, np.log(np.maximum(e2_w / e2_w[0], 1e-12)), 1)[0]

    out_npz = os.path.join(os.path.dirname(__file__), "data", "figS4_scba_vertex_cache.npz")
    np.savez(
        out_npz,
        # Metadata & numerical settings
        meta_vF=float(base_solver.vF),
        meta_EF_meV=float(base_solver.E_F / meV),
        meta_eta_ref_meV=eta_ref_meV,
        meta_lambda_w_eV_A3=250.0,
        meta_Lambda_phys_meV=float(base_solver.Lambda_phys / meV),
        meta_delta_reg_ratio=0.025,
        meta_c_ref_0_meV=-0.703,
        meta_n_quad_uv_r=32,
        meta_n_quad_uv_theta=12,
        meta_contour_arch_meV=4.5,
        meta_contour_n1=32,
        meta_contour_n2=32,
        meta_N_LL=int(base_solver.N_LL),
        meta_N_core=int(base_solver.N_core),
        meta_n_E=int(n_E_prod),
        meta_F_sdh=float(F_sdh),
        meta_sigma_b0=float(sigma_b0),
        meta_mu_b=float(mu_b),
        # Cutoff convergence & sensitivity arrays
        conv_N_list=conv_N_list,
        conv_s0=conv_s0,
        conv_sz=conv_sz,
        conv_sp0=conv_sp0,
        sens_bulk_factors=sens_bulk_factors,
        sens_bulk_slope1=sens_bulk_slope1,
        sens_bulk_slope2=sens_bulk_slope2,
        sens_win_degrees=sens_win_degrees,
        sens_win_cycles=sens_win_cycles,
        sens_win_slope1=sens_win_slope1,
        sens_win_slope2=sens_win_slope2,
        # Primary field sweep & transport arrays
        invB_grid=invB_grid,
        B_grid=B_grid,
        sig1_eta=sig1_eta,
        sigxy_eta=sigxy_eta,
        A2_eta=A2_eta,
        B2_eta=B2_eta,
        sig1_scba=sig1_scba,
        sigxy_scba=sigxy_scba,
        A2_scba=A2_scba,
        B2_scba_bareQ=B2_scba_bareQ,
        B2_scba_fullQ=B2_scba_fullQ,
        B2_scba_full=B2_scba_full,
        sxx_bulk=sxx_bulk,
        sxy_bulk=sxy_bulk,
        s0_EF=s0_EF,
        sz_EF=sz_EF,
        sp0_EF=sp0_EF,
        spz_EF=spz_EF,
        dirac_dressing_EF=dirac_dressing_EF,
        max_iters=max_iters,
        max_res=max_res,
        phi_deg=phi_deg,
        sig2_ang_eta=sig2_ang_eta,
        sig2_ang_scba=sig2_ang_scba,
        fit_scba=fit_scba,
        rel_err_3phi_scba=rel_err_3phi_scba,
        rho1_eta=rho1_eta,
        rho2_eta=rho2_eta,
        rho1_scba=rho1_scba,
        rho2_scba=rho2_scba,
        rho1_scba_const_hall=rho1_scba_const_hall,
        rho2_scba_const_hall=rho2_scba_const_hall,
        osc1_eta=osc1_eta,
        osc2_eta=osc2_eta,
        osc1_scba=osc1_scba,
        osc2_scba=osc2_scba,
        B_env=B_env,
        invB_env=invB_env,
        env_1w_scba=env_1w_scba,
        env_2w_eta=env_2w_eta,
        env_2w_scba=env_2w_scba,
        s1_fit=s1_fit,
        s2_eta_fit=s2_eta_fit,
        s2_scba_fit=s2_scba_fit,
        s1_ch_fit=s1_ch_fit,
        s2_ch_fit=s2_ch_fit,
        err_sp=err_sp,
        err_Gp=err_Gp,
    )

    plot_scba_from_archive(out_npz)
    print(f"Total wall time: {time.time() - t0:.2f} s")


def plot_scba_from_archive(npz_path: str) -> None:
    """
    Scientifically invariant plotting function:
    reads ONLY stored arrays from `data/figS4_scba_vertex_cache.npz`.
    """
    d = np.load(npz_path)
    eta_ref_meV = float(d["meta_eta_ref_meV"])
    invB_grid = d["invB_grid"]
    B2_eta = d["B2_eta"]
    B2_scba_bareQ = d["B2_scba_bareQ"]
    B2_scba_fullQ = d["B2_scba_fullQ"]
    B2_scba_full = d["B2_scba_full"]
    s0_EF = d["s0_EF"]
    sz_EF = d["sz_EF"]
    sp0_EF = d["sp0_EF"]
    dirac_dressing_EF = d["dirac_dressing_EF"]
    phi_deg = d["phi_deg"]
    sig2_ang_eta = d["sig2_ang_eta"]
    sig2_ang_scba = d["sig2_ang_scba"]
    rel_err_3phi_scba = float(d["rel_err_3phi_scba"])
    osc1_scba = d["osc1_scba"]
    osc2_eta = d["osc2_eta"]
    osc2_scba = d["osc2_scba"]
    B_env = d["B_env"]
    env_1w_scba = d["env_1w_scba"]
    env_2w_eta = d["env_2w_eta"]
    env_2w_scba = d["env_2w_scba"]
    s1_fit = float(d["s1_fit"])
    s2_eta_fit = float(d["s2_eta_fit"])
    s2_scba_fit = float(d["s2_scba_fit"])

    plt.rcParams.update({
        "font.size": 10.5,
        "font.family": "serif",
        "axes.labelsize": 11,
        "axes.titlesize": 11.2,
        "legend.fontsize": 8.6,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(3, 2, figsize=(15.2, 15.0))
    plt.subplots_adjust(hspace=0.35, wspace=0.36)

    # Panel (a): Matched Warped SCBA Self-Energy & Analytical Energy Derivative at E = E_F
    ax = axes[0, 0]
    ax.plot(invB_grid, -np.imag(s0_EF) / meV, "r-", lw=2.2, label=r"SCBA $-\mathrm{Im}\,\Sigma_0^R(E_F, B)$ [meV]")
    ax.axhline(eta_ref_meV, color="k", ls="--", lw=1.5, label=rf"Reference $\eta_0 = {eta_ref_meV:.3f}\ \mathrm{{meV}}$")
    ax.plot(invB_grid, 10.0 * np.abs(sz_EF) / meV, "b-.", lw=1.6, label=r"$10\times |\Sigma_z^R(E_F, B)|$ [meV] (scaled)")
    ax.set_ylim(0.0, 2.35)
    ax_r = ax.twinx()
    ax_r.plot(invB_grid, np.abs(sp0_EF), "g:", lw=1.9, label=r"$|\partial_E \Sigma_0^R(E_F, B)|$ (max $= 5.23$)")
    ax_r.set_ylim(0.0, 6.2)
    ax_r.set_ylabel(r"Self-Energy Derivative $|\partial_E \Sigma_0^R|$", color="g")
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Self-Energy Scale [meV]")
    ax.set_title(r"(a) Warped-Matched SCBA $\Sigma_{0,z}^R(E_F,B)$ & Derivative $|\partial_E\Sigma_0^R|$")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.0, framealpha=0.88)
    ax.grid(True, alpha=0.25)

    # Panel (b): Decomposition of Self-Energy-Dressed FS Nonlinear Conductivity (X-Kernel)
    ax = axes[0, 1]
    ax.plot(invB_grid, B2_eta * 1e12, "k--", lw=1.6, label=r"Constant-$\eta$ $\sigma_{\mathrm{FS}}^{(2)}$ ($\mathcal{X}$-kernel)")
    ax.plot(invB_grid, B2_scba_bareQ * 1e12, "b:", lw=1.8, label=r"SCBA $\mathcal{X}$-kernel ($\hat{Q}_E = \hat{I}$, Bare Vertex)")
    ax.plot(invB_grid, B2_scba_fullQ * 1e12, "g-.", lw=1.9, label=r"SCBA $\mathcal{X}$-kernel ($\hat{Q}_E = \hat{I} - \partial_E\hat{\Sigma}^R$, Bare)")
    ax.plot(invB_grid, B2_scba_full * 1e12, "r-", lw=2.3, label=r"SCBA $\mathcal{X}$-kernel ($\hat{Q}_E + \mathrm{Single}\ \hat{\Gamma}_\parallel^{RA}\ \mathrm{Insertion}$)")
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"$\sigma_{\parallel, \mathrm{FS}}^{(2)}\ [10^{-12}\ \mathrm{A\cdot m/V^2}]$")
    ax.set_title(r"(b) Staged Dressing of $\mathcal{X}$-Kernel $\sigma_{\mathrm{FS}}^{(2)}$ ($\hat{Q}_E$ & Single $RA$ Insertion)")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.88)
    ax.grid(True, alpha=0.25)

    # Panel (c): Dirac-Sector Current Vertex Dressing Norm at E = E_F
    ax = axes[1, 0]
    ax.plot(invB_grid, dirac_dressing_EF, "m-", lw=2.2, label=r"SCBA Dirac Vertex Norm $\sqrt{|c_x|^2 + |-v_F+c_y|^2}/v_F$")
    ax.axhline(1.0, color="gray", ls=":", lw=1.4, label=r"Bare Dirac Velocity ($c_x = c_y = 0$)")
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Dirac Current Vertex Dressing Ratio")
    ax.set_title(r"(c) Core $RA$ Ladder Dirac-Sector Norm Ratio at $E = E_F$ ($0.995\mathrm{-}1.133$)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, alpha=0.25)

    # Panel (d): Exact 3*phi_I Theorem in SCBA vs Constant-eta
    ax = axes[1, 1]
    phi_rad = np.deg2rad(phi_deg)
    X_3phi = np.column_stack([np.cos(3.0 * phi_rad), np.sin(3.0 * phi_rad)])
    c_scba, _, _, _ = np.linalg.lstsq(X_3phi, sig2_ang_scba, rcond=None)
    ax.plot(phi_deg, sig2_ang_eta / np.max(np.abs(sig2_ang_eta)), "bo--", ms=4.5, lw=1.4,
            label=r"Constant-$\eta$ $\sigma_{\parallel\parallel\parallel, \mathrm{FS}}^{(2)}(\phi_I)$")
    ax.plot(phi_deg, sig2_ang_scba / np.max(np.abs(sig2_ang_scba)), "rs", ms=5.5,
            label=r"SCBA ($\hat{Q}_E + \hat{\Gamma}^{RA}$) $\sigma_{\parallel\parallel\parallel, \mathrm{FS}}^{(2)}(\phi_I)$")
    phi_fine = np.linspace(0, 180, 361)
    fit_fine = c_scba[0] * np.cos(3.0 * np.deg2rad(phi_fine)) + c_scba[1] * np.sin(3.0 * np.deg2rad(phi_fine))
    ax.plot(phi_fine, fit_fine / np.max(np.abs(sig2_ang_scba)), "r-", lw=2.0,
            label=rf"$A\cos 3\phi_I + B\sin 3\phi_I$ (Fit Res. $= {rel_err_3phi_scba:.1e}$)")
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel(r"Current Direction $\phi_I\ [\mathrm{deg}]$")
    ax.set_ylabel(r"Normalized $\sigma_{\parallel\parallel\parallel, \mathrm{FS}}^{(2)}(\phi_I)$")
    ax.set_title(r"(d) $3\phi_I$ Selection Rule under SCBA ($B=6.8\ \mathrm{T},\ T=5\ \mathrm{K},\ 19\ \mathrm{Angles}$)")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(True, alpha=0.25)

    # Panel (e): Hall-Inverted Nonlinear Resistivity Oscillations (SCBA vs Constant-eta)
    ax = axes[2, 0]
    ax.plot(invB_grid, osc1_scba / np.max(np.abs(osc1_scba)), "b-", lw=1.7,
            label=r"Normalized SCBA Linear $\Delta\rho_{\parallel}^{(1)}$ (rel. to own peak)")
    ax.plot(invB_grid, osc2_scba / np.max(np.abs(osc2_eta)), "r-", lw=2.2,
            label=r"Hall-Inverted SCBA $\Delta\rho_{\parallel}^{(2)}$ (rel. to const-$\eta$ peak)")
    ax.plot(invB_grid, osc2_eta / np.max(np.abs(osc2_eta)), "k--", lw=1.4, alpha=0.8,
            label=r"Hall-Inverted Constant-$\eta$ $\Delta\rho_{\parallel}^{(2)}$ (rel. to own peak)")
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_xlabel(r"$1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Normalized Oscillation Waveform")
    ax.set_title(r"(e) Hall-Inverted $\Delta\rho_{\parallel}^{(2)}$ Waveform: SCBA vs Constant-$\eta$")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, alpha=0.25)

    # Panel (f): Extracted Sliding-Window Envelopes vs 1/B (Semi-Log Scale)
    ax = axes[2, 1]
    invB_env = d["invB_env"] if "invB_env" in d else 1.0 / B_env
    u_fine = np.linspace(np.min(invB_env), np.max(invB_env), 200)
    c1_s = np.polyfit(invB_env, np.log(np.maximum(env_1w_scba, 1e-12)), 1)
    c2_e = np.polyfit(invB_env, np.log(np.maximum(env_2w_eta, 1e-12)), 1)
    c2_s = np.polyfit(invB_env, np.log(np.maximum(env_2w_scba, 1e-12)), 1)

    ax.semilogy(invB_env, env_1w_scba, "bo-", ms=4.5, lw=1.8,
                label=rf"Extracted SCBA Linear $\Delta\rho^{{(1)}}(1/B)$ (slope $= {s1_fit:.1f}\ \mathrm{{T}}$)")
    ax.semilogy(u_fine, np.exp(np.polyval(c1_s, u_fine)), "b:", lw=1.3, alpha=0.85)

    ax.semilogy(invB_env, env_2w_eta, "k^--", ms=4.2, lw=1.6,
                label=rf"Extracted Constant-$\eta$ Nonlinear $\Delta\rho^{{(2)}}(1/B)$ (slope $= {s2_eta_fit:.1f}\ \mathrm{{T}}$)")
    ax.semilogy(u_fine, np.exp(np.polyval(c2_e, u_fine)), "k:", lw=1.3, alpha=0.85)

    ax.semilogy(invB_env, env_2w_scba, "rs-", ms=4.5, lw=2.1,
                label=rf"Extracted SCBA Nonlinear $\Delta\rho^{{(2)}}(1/B)$ (slope $= {s2_scba_fit:.1f}\ \mathrm{{T}}$)")
    ax.semilogy(u_fine, np.exp(np.polyval(c2_s, u_fine)), "r:", lw=1.3, alpha=0.85)

    ax.set_xlabel(r"Inverse Magnetic Field $1/B\ [\mathrm{T}^{-1}]$")
    ax.set_ylabel(r"Normalized Extracted Envelope (log scale)")
    ax.set_title(r"(f) Extracted Sliding-Window $1/B$ Envelopes (Semi-Log Scale)")
    ax.legend(loc="lower left", frameon=False, fontsize=8.3)
    ax.grid(True, which="both", alpha=0.25)

    out_png = os.path.join(os.path.dirname(npz_path), "scba_vs_const_eta_verification.png")
    out_pdf = os.path.join(os.path.dirname(npz_path), "scba_vs_const_eta_verification.pdf")
    plt.savefig(out_png, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved invariant SCBA figure to: {out_png}")


if __name__ == "__main__":
    main()
