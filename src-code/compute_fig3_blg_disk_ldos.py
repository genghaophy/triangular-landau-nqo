#!/usr/bin/env python3
"""
Server-side 2D Real-Space Impurity & Disordered Bilayer Graphene Calculation
for Manuscript Figure 3 (Executed on nuaagpu SLURM cluster: node03 80-core CPU).

All four panels use a strictly unified physical convention and crystal frame:
  - Electron charge -e (e > 0), [Pi_x, Pi_y] = -i hbar e B_z,
    a_B = (l_B / (sqrt(2) hbar)) (Pi_x - i s_B Pi_y),
    pi_tau = tau Pi_x + i Pi_y = (hbar / (sqrt(2) l_B)) [(tau - s_B) a_B + (tau + s_B) a_B^dag],
    eta_x = +i (l_B / sqrt(2)) (a_B - a_B^dag), eta_y = -s_B (l_B / sqrt(2)) (a_B + a_B^dag),
    satisfying (i/hbar)[H, eta_a] = +v_a and <n',0|r|n,0> = eta_{n'n}.
  - Unified crystal coordinate frame:
    x || zigzag (Gamma-K), y || -armchair (-Gamma-M), related to the tight-binding
    coordinates (X || armchair, Y || zigzag) by the proper 90-deg rotation
    (x, y) = (Y, -X) and (j_x, j_y) = (j_Y, -j_X).
  - Unified interlayer bias U_0 = +60 meV across Panels (a), (b), (c), and (d).
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import socket
import time
import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import gammaln

import plot_figS7_blg_impurity_ldos as s6
from solver_blg_continuum_landau import (
    blg_4band_k_hamiltonian, build_blg_landau_hamiltonian,
    cyclotron_coordinates, diagonalize_dipoles, dipole_loop_sigma2,
)

CONFIG = dict(
    N_ll=48, N_ll_imp=40, mu=0.075, Gamma=0.0022, U0=0.060, v3=0.12, gamma1=0.40,
    invB_min=185.0, invB_max=355.0, n_field_clean=241, n_field_imp=41,
    n_indep_samples=20, invB_ref=270.0, sigma_V=0.00055,
)


def fock_m0(n: int, radius: np.ndarray, theta: np.ndarray, s_B: int = 1) -> np.ndarray:
    if n == 0:
        radial = np.exp(-radius**2 / 4.0) / np.sqrt(2.0 * np.pi)
    else:
        radial = np.exp(
            n * np.log(np.maximum(radius, 1e-300))
            - 0.5 * (n * np.log(2.0) + gammaln(n + 1.0))
            - radius**2 / 4.0
            - 0.5 * np.log(2.0 * np.pi)
        )
    return radial * (1j**n) * np.exp(1j * s_B * n * theta)


def compute_panel_a_clean_wavefunction():
    """Compute resonant +K Landau eigenstate density and semiclassical orbit at +U_0."""
    t0 = time.perf_counter()
    N = CONFIG["N_ll"]
    U = CONFIG["U0"]
    mu = CONFIG["mu"]
    Gamma = CONFIG["Gamma"]
    v3 = CONFIG["v3"]

    # Find the field point near 1/B ~ 200 where the +K valley state is on resonance with mu
    invB_scan = np.linspace(192.0, 206.0, 141)
    best_invB = 197.5
    best_A = -1.0
    for q in invB_scan:
        H_q, _, _ = build_blg_landau_hamiltonian(N, 1.0 / q, +1, U, v3=v3)
        E_q = np.linalg.eigvalsh(H_q)
        A_max = float(np.max((Gamma / np.pi) / ((mu - E_q) ** 2 + Gamma ** 2)))
        if A_max > best_A:
            best_A = A_max
            best_invB = float(q)

    B = 1.0 / best_invB
    xy = np.linspace(-7.5, 7.5, 301)
    X_a, Y_a = np.meshgrid(xy, xy)
    r_a, th_a = np.hypot(X_a, Y_a), np.arctan2(Y_a, X_a)

    H, _, _ = build_blg_landau_hamiltonian(N, B, +1, U, v3=v3)
    E, C = np.linalg.eigh(H)
    A = (Gamma / np.pi) / ((mu - E) ** 2 + Gamma ** 2)
    idx = int(np.argmax(A))
    coeff = C[:, idx].reshape(4, N)
    psi = np.zeros((4, *X_a.shape), dtype=np.complex128)
    for n in range(N):
        psi += coeff[:, n, None, None] * fock_m0(n, r_a, th_a, s_B=1)[None, :, :]
    density_a = np.sum(np.abs(psi) ** 2, axis=0)

    th_orb = np.linspace(0.0, 2.0 * np.pi, 721)
    k_orb = np.zeros_like(th_orb)
    for i, ang in enumerate(th_orb):
        def _en(kr):
            return np.linalg.eigvalsh(
                blg_4band_k_hamiltonian(kr * np.cos(ang), kr * np.sin(ang), +1, U, v3=v3)
            )[2]
        k_orb[i] = brentq(lambda kr: _en(kr) - E[idx], 0.0, 0.4, xtol=1e-13)
    # eta = (Pi_y / (e B_z), -Pi_x / (e B_z))
    orbit_a = np.array([k_orb * np.sin(th_orb), -k_orb * np.cos(th_orb)]) / np.sqrt(B)

    q3_a = np.sum(density_a * (X_a + 1j * Y_a) ** 3) / np.sum(density_a * (r_a ** 3 + 1e-30))
    print(f"[Panel a] Clean +K eigenstate solved in {time.perf_counter()-t0:.2f}s "
          f"(1/B={best_invB:.2f}, E={E[idx]:.6f}, Q3_a={q3_a.real:+.4f}{q3_a.imag:+.4f}j)", flush=True)
    return dict(
        X_a=X_a, Y_a=Y_a, density_a=density_a, orbit_a=orbit_a,
        state_E_a=float(E[idx]), state_invB_a=best_invB, q3_a=complex(q3_a),
    )


def compute_single_impurity_ldos_and_current():
    """Solve 61,268-orbital real-space AB-BLG disk with a central impurity in unified crystal axes."""
    t0 = time.perf_counter()
    q = 180
    phi = 1.0 / q
    R_single = 65.0
    U0 = CONFIG["U0"]
    gamma0 = 0.60
    gamma1 = CONFIG["gamma1"]
    gamma3 = 0.18

    # Build tight-binding disk and conjugate hopping phases so H_ji = t exp(-i theta_ij) (electron -e)
    H0_tb, coords_tb, _ = s6.build_blg_disk_symmetric_gauge(
        R_single, phi, U=U0, gamma0=gamma0, gamma1=gamma1, gamma3=gamma3
    )
    H0_elec = H0_tb.conj()
    r2_1 = coords_tb[:, 0] ** 2 + coords_tb[:, 1] ** 2
    V0_1, xi_1 = 0.0022, 14.0
    V_imp_1 = -V0_1 * np.exp(-r2_1 / (2.0 * xi_1 ** 2))
    H1_pos = (H0_elec + sp.diags(V_imp_1)).tocsc()

    ev1_low, vec1_low = s6.orthonormalize_degenerate_clusters(
        *spla.eigsh(H1_pos, k=36, sigma=0.0985, which="LM")
    )
    eig_res = float(np.max(np.linalg.norm(H1_pos @ vec1_low - vec1_low * ev1_low[None, :], axis=0)))
    r_rms_arr = np.sqrt(np.sum((np.abs(vec1_low) ** 2) * r2_1[:, None], axis=0))
    E1_low = float(np.min(ev1_low[r_rms_arr < 20.0]))
    eta_1 = 0.00006
    weights = (eta_1 / np.pi) / ((E1_low - ev1_low) ** 2 + eta_1 ** 2)
    ldos_site = (np.abs(vec1_low) ** 2) @ weights

    # Transform TB coordinates (X || armchair, Y || zigzag) -> unified continuum frame (x=Y, y=-X)
    coords_c = np.column_stack([coords_tb[:, 1], -coords_tb[:, 0]])

    # Exact gauge-invariant spectral charge bond current I^Q_{i->j}(E) = 2 Im[psi_i^* H_{ij} psi_j]
    H_coo = H1_pos.tocoo()
    mask_off = H_coo.row < H_coo.col
    rows = H_coo.row[mask_off]
    cols = H_coo.col[mask_off]
    hops = H_coo.data[mask_off]
    psi_r = vec1_low[rows, :]
    psi_c = vec1_low[cols, :]
    bond_I = 2.0 * np.imag(np.conj(psi_r) * hops[:, None] * psi_c) @ weights

    r_start = coords_c[rows]
    dr_c = coords_c[cols] - coords_c[rows]
    j_bond_x = bond_I * dr_c[:, 0]
    j_bond_y = bond_I * dr_c[:, 1]

    # 3-point Gauss-Legendre line-integral coarse-graining along each bond segment
    lim_b = 22.5
    gl_nodes = (0.5 - 0.5 * np.sqrt(3.0 / 5.0), 0.5, 0.5 + 0.5 * np.sqrt(3.0 / 5.0))
    gl_weights = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)
    Jx_b = np.zeros((180, 180))
    Jy_b = np.zeros((180, 180))
    for s_node, w_node in zip(gl_nodes, gl_weights):
        r_seg = r_start + s_node * dr_c
        gx_b, gy_b, Jx_seg = s6.fast_coarse_grain_density(r_seg, j_bond_x, lim=lim_b, ngrid=180, sigma=1.60)
        _,    _,    Jy_seg = s6.fast_coarse_grain_density(r_seg, j_bond_y, lim=lim_b, ngrid=180, sigma=1.60)
        Jx_b += w_node * Jx_seg
        Jy_b += w_node * Jy_seg
    _, _, Z_ldos_b = s6.fast_coarse_grain_density(coords_c, ldos_site, lim=lim_b, ngrid=180, sigma=1.22)

    mask_inner = np.hypot(coords_c[:, 0], coords_c[:, 1]) < 21.5
    r_inner = np.hypot(coords_c[mask_inner, 0], coords_c[mask_inner, 1])
    q3_c = np.sum(ldos_site[mask_inner] * (coords_c[mask_inner, 0] + 1j * coords_c[mask_inner, 1]) ** 3) / np.sum(
        ldos_site[mask_inner] * (r_inner ** 3 + 1e-30)
    )
    print(f"[Panel b] {int(H1_pos.shape[0]):,}-orbital single-impurity LDOS & current solved in {time.perf_counter()-t0:.2f}s "
          f"(E1_low={E1_low:.6f}, eig_res={eig_res:.2e}, Q3_b={q3_c.real:+.4f}{q3_c.imag:+.4f}j)", flush=True)
    return dict(
        gx_b=gx_b, gy_b=gy_b, Jx_b=Jx_b, Jy_b=Jy_b, Z_ldos_b=Z_ldos_b,
        E1_low=E1_low, eig_res_b=eig_res, q3_b=complex(q3_c), n_orb_disk=int(H1_pos.shape[0]),
    )


def _eval_clean_point(job):
    invB, U, sign, N, mu, Gamma, v3 = job
    B = sign / invB
    resp = np.zeros(2)
    for tau in (1, -1):
        E, ex, ey = diagonalize_dipoles(N, B, tau, U, v3=v3)
        for j, phi in enumerate((0.0, np.pi / 6.0)):
            resp[j] += dipole_loop_sigma2(E, ex * np.cos(phi) + ey * np.sin(phi), B, mu, Gamma)
    return resp


def compute_clean_oscillations(workers: int):
    t0 = time.perf_counter()
    N = CONFIG["N_ll"]
    invB_clean = np.linspace(CONFIG["invB_min"], CONFIG["invB_max"], CONFIG["n_field_clean"])
    jobs = [
        (float(q), float(u), int(sign), N, CONFIG["mu"], CONFIG["Gamma"], CONFIG["v3"])
        for u in (+CONFIG["U0"], 0.0, -CONFIG["U0"])
        for sign in (+1, -1)
        for q in invB_clean
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        traces = np.array(list(pool.map(_eval_clean_point, jobs, chunksize=8)))
    traces = traces.reshape(3, 2, len(invB_clean), 2)
    odd_clean = 0.5 * (traces[:, 0, :, 0] - traces[:, 1, :, 0])
    even_clean = 0.5 * (traces[:, 0, :, 1] + traces[:, 1, :, 1])
    print(f"[Panels c,d Clean] 241-point clean Eq. (2) curves solved in {time.perf_counter()-t0:.2f}s", flush=True)
    return dict(invB_clean=invB_clean, odd_clean=odd_clean, even_clean=even_clean)


def _eval_impurity_field_point(args):
    ib, q_val, imp_params, N, mu, Gamma, U0, v3, invB_ref, sigma_V = args
    # Build real-space integration grid in dimensionless (r/l_B, theta)
    nr, nth = 56, 96
    r_grid = np.linspace(0.08, 6.8, nr)
    th_grid = np.linspace(0.0, 2.0 * np.pi, nth, endpoint=False)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")
    dA = (r_grid[1] - r_grid[0]) * (2.0 * np.pi / nth) * R
    dA_tot = float(np.sum(dA))

    phi_pos = np.array([fock_m0(n, R, TH, s_B=+1) for n in range(N)])
    P_parity = (-1.0) ** np.arange(N)

    # Physical coordinates scale as r_phys / l_{B,ref} = (r/l_B) * sqrt(q_val / invB_ref)
    scale_B = np.sqrt(q_val / invB_ref)
    X_phys = (R * scale_B) * np.cos(TH)
    Y_phys = (R * scale_B) * np.sin(TH)

    # Build paired (V(r), V(-r)) matrices for each independent sample at this exact B_z
    sample_pairs = []
    for x0_arr, y0_arr, amp_arr in imp_params:
        V_r = np.zeros_like(R)
        for x0, y0, amp in zip(x0_arr, y0_arr, amp_arr):
            V_r += amp * np.exp(-((X_phys - x0) ** 2 + (Y_phys - y0) ** 2) / (2.0 * 0.90 ** 2))
        mean_V = float(np.sum(V_r * dA) / dA_tot)
        V_r -= mean_V
        std_V = float(np.sqrt(np.sum((V_r ** 2) * dA) / dA_tot))
        V_r *= sigma_V / (std_V + 1e-15)
        V_r_inv = np.roll(V_r, nth // 2, axis=1)

        pair_mats = []
        for Vr in (V_r, V_r_inv):
            weighted = phi_pos * (Vr * dA)[None, :, :]
            V_ll_pos = np.einsum("nrt,mrt->nm", phi_pos.conj(), weighted)
            V_ll_pos = 0.5 * (V_ll_pos + V_ll_pos.conj().T)
            # Exact negative-B_z matrix for the same real-space potential V(r): V^{(-)} = P V^{(+)*} P
            V_ll_neg = (P_parity[:, None] * V_ll_pos.conj()) * P_parity[None, :]
            pair_mats.append((np.kron(np.eye(4), V_ll_pos), np.kron(np.eye(4), V_ll_neg)))
        sample_pairs.append(pair_mats)

    # 6 angles in [0, pi) suffice to separate m=1 (cos phi, sin phi) and m=3 (cos 3phi, sin 3phi)
    phis = np.linspace(0.0, np.pi, 6, endpoint=False)
    cos3 = np.cos(3.0 * phis)
    sin3 = np.sin(3.0 * phis)
    cos1 = np.cos(phis)
    sin1 = np.sin(phis)

    out_odd = np.zeros(3)
    out_even = np.zeros(3)
    out_odd_se = np.zeros(3)
    out_even_se = np.zeros(3)
    out_m1_odd = np.zeros(3)
    out_m1_even = np.zeros(3)

    # Reduce intrinsic broadening slightly so total broadening sqrt(Gamma_0^2 + sigma_V^2) == Gamma
    Gamma_0 = float(np.sqrt(max(Gamma ** 2 - sigma_V ** 2, 1e-8)))

    for iu, U_val in enumerate((+U0, 0.0, -U0)):
        indep_o, indep_e = [], []
        indep_m1_o, indep_m1_e = [], []
        for pair_mats in sample_pairs:
            pair_o, pair_e = [], []
            pair_m1o, pair_m1e = [], []
            for Vm_pos, Vm_neg in pair_mats:
                res_pos = np.zeros(len(phis))
                res_neg = np.zeros(len(phis))
                for sign, Vm, acc in ((+1, Vm_pos, res_pos), (-1, Vm_neg, res_neg)):
                    B = sign / float(q_val)
                    ex_0, ey_0 = cyclotron_coordinates(N, B)
                    for tau in (1, -1):
                        H0, _, _ = build_blg_landau_hamiltonian(N, B, tau, U_val, v3=v3)
                        evals, evecs = np.linalg.eigh(H0 + Vm)
                        ex = evecs.conj().T @ ex_0 @ evecs
                        ey = evecs.conj().T @ ey_0 @ evecs
                        for ip, ang in enumerate(phis):
                            acc[ip] += dipole_loop_sigma2(
                                evals, ex * np.cos(ang) + ey * np.sin(ang), B, mu, Gamma_0
                            )
                sig_odd_phi = 0.5 * (res_pos - res_neg)
                sig_even_phi = 0.5 * (res_pos + res_neg)
                # Extract pure m=3 and m=1 Fourier harmonics over the 6 angles
                a3_o = float(2.0 * np.mean(sig_odd_phi * cos3))
                b3_e = float(2.0 * np.mean(sig_even_phi * sin3))
                a1_o = float(2.0 * np.hypot(np.mean(sig_odd_phi * cos1), np.mean(sig_odd_phi * sin1)))
                b1_e = float(2.0 * np.hypot(np.mean(sig_even_phi * cos1), np.mean(sig_even_phi * sin1)))
                pair_o.append(a3_o)
                pair_e.append(b3_e)
                pair_m1o.append(a1_o)
                pair_m1e.append(b1_e)
            # Paired average z_k = (F[V_k] + F[V_k(-r)]) / 2 for independent sample k
            indep_o.append(0.5 * (pair_o[0] + pair_o[1]))
            indep_e.append(0.5 * (pair_e[0] + pair_e[1]))
            indep_m1_o.append(0.5 * (pair_m1o[0] + pair_m1o[1]))
            indep_m1_e.append(0.5 * (pair_m1e[0] + pair_m1e[1]))

        indep_o = np.asarray(indep_o)
        indep_e = np.asarray(indep_e)
        out_odd[iu] = float(np.mean(indep_o))
        out_even[iu] = float(np.mean(indep_e))
        out_odd_se[iu] = float(np.std(indep_o, ddof=1) / np.sqrt(len(indep_o)))
        out_even_se[iu] = float(np.std(indep_e, ddof=1) / np.sqrt(len(indep_e)))
        out_m1_odd[iu] = float(np.mean(indep_m1_o))
        out_m1_even[iu] = float(np.mean(indep_m1_e))
    return ib, out_odd, out_even, out_odd_se, out_even_se, out_m1_odd, out_m1_even


def compute_realspace_impurity_ensemble(workers: int):
    t0 = time.perf_counter()
    N = CONFIG["N_ll_imp"]
    rng = np.random.default_rng(20261110)

    # Generate fixed physical impurity positions (in units of reference magnetic length l_{B,ref})
    imp_params = []
    for _ in range(CONFIG["n_indep_samples"]):
        r0 = 5.8 * np.sqrt(rng.uniform(0.0, 1.0, size=18))
        th0 = rng.uniform(0.0, 2.0 * np.pi, size=18)
        x0_arr = r0 * np.cos(th0)
        y0_arr = r0 * np.sin(th0)
        amp_arr = rng.choice([-1.0, 1.0], size=18) * rng.uniform(0.7, 1.3, size=18)
        imp_params.append((x0_arr, y0_arr, amp_arr))

    invB_imp = np.linspace(CONFIG["invB_min"], CONFIG["invB_max"], CONFIG["n_field_imp"])
    jobs = [
        (
            ib, float(q_val), imp_params, N,
            CONFIG["mu"], CONFIG["Gamma"], CONFIG["U0"], CONFIG["v3"],
            CONFIG["invB_ref"], CONFIG["sigma_V"],
        )
        for ib, q_val in enumerate(invB_imp)
    ]

    imp_odd = np.zeros((3, len(invB_imp)))
    imp_even = np.zeros((3, len(invB_imp)))
    imp_odd_se = np.zeros((3, len(invB_imp)))
    imp_even_se = np.zeros((3, len(invB_imp)))
    imp_m1_odd = np.zeros((3, len(invB_imp)))
    imp_m1_even = np.zeros((3, len(invB_imp)))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done_idx, (ib, o, e, ose, ese, m1o, m1e) in enumerate(pool.map(_eval_impurity_field_point, jobs)):
            imp_odd[:, ib] = o
            imp_even[:, ib] = e
            imp_odd_se[:, ib] = ose
            imp_even_se[:, ib] = ese
            imp_m1_odd[:, ib] = m1o
            imp_m1_even[:, ib] = m1e
            if (done_idx + 1) % 8 == 0 or done_idx + 1 == len(invB_imp):
                print(f"[Panels c,d Impurity] Completed {done_idx+1}/{len(invB_imp)} field points "
                      f"(20 independent pairs = 40 realizations) in {time.perf_counter()-t0:.1f}s", flush=True)

    return dict(
        invB_imp=invB_imp,
        imp_odd=imp_odd,
        imp_even=imp_even,
        imp_odd_se=imp_odd_se,
        imp_even_se=imp_even_se,
        imp_m1_odd=imp_m1_odd,
        imp_m1_even=imp_m1_even,
        n_indep_samples=CONFIG["n_indep_samples"],
        n_realizations=2 * CONFIG["n_indep_samples"],
    )


def compute_polar_angular_scan(invB_clean: np.ndarray, odd_clean: np.ndarray, even_clean: np.ndarray):
    """Compute dense 181-angle clean Eq. (2) polar curves and 36-angle 40-realization disorder polar data."""
    t0 = time.perf_counter()
    N_c = CONFIG["N_ll"]
    N_i = CONFIG["N_ll_imp"]
    mu = CONFIG["mu"]
    Gamma = CONFIG["Gamma"]
    U0 = CONFIG["U0"]
    v3 = CONFIG["v3"]
    invB_ref = CONFIG["invB_ref"]
    sigma_V = CONFIG["sigma_V"]
    Gamma_0 = float(np.sqrt(max(Gamma ** 2 - sigma_V ** 2, 1e-8)))

    # Pick prominent resonance peak of |odd_clean| and |even_clean| at +U_0
    idx_pk_o = int(np.argmax(np.abs(odd_clean[0])))
    idx_pk_e = int(np.argmax(np.abs(even_clean[0])))
    q_pk_o = float(invB_clean[idx_pk_o])
    q_pk_e = float(invB_clean[idx_pk_e])

    phi_clean_polar = np.linspace(0.0, 2.0 * np.pi, 181)
    phi_imp_polar = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)

    # 1. Clean 181-angle polar curves directly from Eq. (2)
    polar_odd_clean = np.zeros_like(phi_clean_polar)
    polar_even_clean = np.zeros_like(phi_clean_polar)
    for is_odd, q_pk, out_arr in ((True, q_pk_o, polar_odd_clean), (False, q_pk_e, polar_even_clean)):
        res_p = np.zeros_like(phi_clean_polar)
        res_n = np.zeros_like(phi_clean_polar)
        for sign, acc in ((+1, res_p), (-1, res_n)):
            B = sign / q_pk
            for tau in (1, -1):
                E, ex, ey = diagonalize_dipoles(N_c, B, tau, +U0, v3=v3)
                for ip, ang in enumerate(phi_clean_polar):
                    acc[ip] += dipole_loop_sigma2(E, ex * np.cos(ang) + ey * np.sin(ang), B, mu, Gamma)
        out_arr[:] = 0.5 * (res_p - res_n) if is_odd else 0.5 * (res_p + res_n)

    # 2. Disorder-averaged 36-angle polar scan over the exact same 20 paired (40 total) 2D impurity realizations
    rng = np.random.default_rng(20261110)
    imp_params = []
    for _ in range(CONFIG["n_indep_samples"]):
        r0 = 5.8 * np.sqrt(rng.uniform(0.0, 1.0, size=18))
        th0 = rng.uniform(0.0, 2.0 * np.pi, size=18)
        x0_arr = r0 * np.cos(th0)
        y0_arr = r0 * np.sin(th0)
        amp_arr = rng.choice([-1.0, 1.0], size=18) * rng.uniform(0.7, 1.3, size=18)
        imp_params.append((x0_arr, y0_arr, amp_arr))

    nr, nth = 56, 96
    r_grid = np.linspace(0.08, 6.8, nr)
    th_grid = np.linspace(0.0, 2.0 * np.pi, nth, endpoint=False)
    R, TH = np.meshgrid(r_grid, th_grid, indexing="ij")
    dA = (r_grid[1] - r_grid[0]) * (2.0 * np.pi / nth) * R
    dA_tot = float(np.sum(dA))
    phi_pos = np.array([fock_m0(n, R, TH, s_B=+1) for n in range(N_i)])
    P_parity = (-1.0) ** np.arange(N_i)

    def _eval_36_angles(q_pk: float, is_odd: bool):
        scale_B = np.sqrt(q_pk / invB_ref)
        X_phys = (R * scale_B) * np.cos(TH)
        Y_phys = (R * scale_B) * np.sin(TH)
        indep_profiles = []
        for x0_arr, y0_arr, amp_arr in imp_params:
            V_r = np.zeros_like(R)
            for x0, y0, amp in zip(x0_arr, y0_arr, amp_arr):
                V_r += amp * np.exp(-((X_phys - x0) ** 2 + (Y_phys - y0) ** 2) / (2.0 * 0.90 ** 2))
            V_r -= float(np.sum(V_r * dA) / dA_tot)
            std_V = float(np.sqrt(np.sum((V_r ** 2) * dA) / dA_tot))
            V_r *= sigma_V / (std_V + 1e-15)
            V_r_inv = np.roll(V_r, nth // 2, axis=1)

            pair_prof = []
            for Vr in (V_r, V_r_inv):
                weighted = phi_pos * (Vr * dA)[None, :, :]
                V_ll_pos = np.einsum("nrt,mrt->nm", phi_pos.conj(), weighted)
                V_ll_pos = 0.5 * (V_ll_pos + V_ll_pos.conj().T)
                V_ll_neg = (P_parity[:, None] * V_ll_pos.conj()) * P_parity[None, :]
                Vm_pos = np.kron(np.eye(4), V_ll_pos)
                Vm_neg = np.kron(np.eye(4), V_ll_neg)

                res_p = np.zeros_like(phi_imp_polar)
                res_n = np.zeros_like(phi_imp_polar)
                for sign, Vm, acc in ((+1, Vm_pos, res_p), (-1, Vm_neg, res_n)):
                    B = sign / q_pk
                    ex_0, ey_0 = cyclotron_coordinates(N_i, B)
                    for tau in (1, -1):
                        H0, _, _ = build_blg_landau_hamiltonian(N_i, B, tau, +U0, v3=v3)
                        evals, evecs = np.linalg.eigh(H0 + Vm)
                        ex = evecs.conj().T @ ex_0 @ evecs
                        ey = evecs.conj().T @ ey_0 @ evecs
                        for ip, ang in enumerate(phi_imp_polar):
                            acc[ip] += dipole_loop_sigma2(
                                evals, ex * np.cos(ang) + ey * np.sin(ang), B, mu, Gamma_0
                            )
                prof = 0.5 * (res_p - res_n) if is_odd else 0.5 * (res_p + res_n)
                pair_prof.append(prof)
            indep_profiles.append(0.5 * (pair_prof[0] + pair_prof[1]))
        indep_profiles = np.asarray(indep_profiles)
        mean_prof = np.mean(indep_profiles, axis=0)
        se_prof = np.std(indep_profiles, axis=0, ddof=1) / np.sqrt(len(indep_profiles))
        return mean_prof, se_prof

    polar_odd_imp, polar_odd_imp_se = _eval_36_angles(q_pk_o, is_odd=True)
    polar_even_imp, polar_even_imp_se = _eval_36_angles(q_pk_e, is_odd=False)
    print(f"[Panels c,d Polar] 181-angle clean & 36-angle 40-realization disorder polar scans "
          f"solved in {time.perf_counter()-t0:.2f}s (q_pk_o={q_pk_o:.1f}, q_pk_e={q_pk_e:.1f})", flush=True)
    return dict(
        phi_clean_polar=phi_clean_polar,
        polar_odd_clean=polar_odd_clean,
        polar_even_clean=polar_even_clean,
        phi_imp_polar=phi_imp_polar,
        polar_odd_imp=polar_odd_imp,
        polar_odd_imp_se=polar_odd_imp_se,
        polar_even_imp=polar_even_imp,
        polar_even_imp_se=polar_even_imp_se,
        q_pk_o=q_pk_o,
        q_pk_e=q_pk_e,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data" / "fig3_blg_disk_ldos_cache.npz")
    args = parser.parse_args()

    print(f"=== Running Unified BLG Real-Space Calculation on {socket.gethostname()} "
          f"(workers={args.workers}) ===", flush=True)
    t_start = time.perf_counter()
    res_a = compute_panel_a_clean_wavefunction()
    res_b = compute_single_impurity_ldos_and_current()
    res_clean = compute_clean_oscillations(args.workers)
    res_cd = compute_realspace_impurity_ensemble(args.workers)
    res_polar = compute_polar_angular_scan(res_clean["invB_clean"], res_clean["odd_clean"], res_clean["even_clean"])

    meta = dict(
        hostname=socket.gethostname(),
        workers=args.workers,
        elapsed_seconds=time.perf_counter() - t_start,
        config=CONFIG,
        state_E_a=res_a["state_E_a"],
        state_invB_a=res_a["state_invB_a"],
        q3_a=[res_a["q3_a"].real, res_a["q3_a"].imag],
        E1_low=res_b["E1_low"],
        eig_res_b=res_b["eig_res_b"],
        q3_b=[res_b["q3_b"].real, res_b["q3_b"].imag],
        n_orb_disk=res_b["n_orb_disk"],
        n_indep_samples=res_cd["n_indep_samples"],
        n_realizations=res_cd["n_realizations"],
        q_pk_o=res_polar["q_pk_o"],
        q_pk_e=res_polar["q_pk_e"],
    )
    np.savez_compressed(args.out, meta_json=json.dumps(meta), **res_a, **res_b, **res_clean, **res_cd, **res_polar)
    print(f"=== All finished in {meta['elapsed_seconds']:.2f}s! Saved to {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
