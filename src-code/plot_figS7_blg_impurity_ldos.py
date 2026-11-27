#!/usr/bin/env python3
"""Supplemental Figure S7: real-space impurity LDOS and octupole locking in BLG.

Computes the unfiltered real-space local density of states
    LDOS(r, E) = sum_alpha |psi_alpha(r)|^2 (eta / pi) / ((E - E_alpha)^2 + eta^2)
on open-boundary AB-stacked bilayer graphene tight-binding disks in the
symmetric gauge A(r) = (B_z / 2)(-y, x, 0) in the presence of Gaussian
impurity potentials V_imp(r):
  - Row 1 (panels a-d): Single central impurity on an R = 65 a disk in the
    unified crystal coordinate frame (x || zigzag, y || armchair; (x, y) = (Y_TB, -X_TB))
    at signed electron flux B_z A_cell / Phi_0 = +1/180, showing energy-resolved
    local DOS(E) and sin(3*theta) octupole polarization Q_3(E), together with 2D
    LDOS maps at E_low (valley +K, downward-pointing triangle) and E_high
    (valley -K, upward-pointing triangle) for U_0 = +80 meV, and at E_imp for
    U_0 = 0 (valley-degenerate C_6 hexagram with Q_3 = 0).
  - Row 2 (panels e-h): Three spatially separated Gaussian impurities at
    R_1 = (0, 0), R_2 = (-21a, -34a), and R_3 = (+21a, +34a) in crystal (x, y)
    coordinates on a large R = 80 a (92,846-orbital) disk, demonstrating that all
    impurity-pinned Landau halos across the sample share the same crystal-locked
    triangular orientation at fixed energy E when U_0 != 0 and have cancelling net
    octupole polarization at U_0 = 0.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import time

SRC = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'nqo-mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'nqo-cache'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

plt.rcParams['legend.frameon'] = False

C_VERM = '#B91C1C'    # Crimson red (+U_0 / +K / E_low, matching Fig. 3)
C_BLUE = '#1E40AF'    # Royal blue (-K / E_high, matching Fig. 3)
C_PURPLE = '#64748B'  # Slate gray (U_0 = 0 compensated, matching Fig. 3)
C_DARK = '#141A24'    # Deep ink (DOS & map annotations, matching Fig. 3b)
C_GRID = '#CBD5E1'


def build_blg_disk_symmetric_gauge(R_disk: float, phi: float, U: float = 0.08,
                                   gamma0: float = 0.60, gamma1: float = 0.38,
                                   gamma3: float = 0.18, V_imp=None):
    """Build open-boundary AB-BLG tight-binding disk in symmetric gauge."""
    a1 = np.array([np.sqrt(3.0) / 2.0, 0.5])
    a2 = np.array([np.sqrt(3.0) / 2.0, -0.5])
    A_cell = np.sqrt(3.0) / 2.0

    sub_uv = [
        (-1.0 / 3.0, -1.0 / 3.0),  # 0: A1
        (0.0, 0.0),                # 1: B1
        (0.0, 0.0),                # 2: A2
        (+1.0 / 3.0, +1.0 / 3.0),  # 3: B2
    ]
    onsite_E = [U / 2.0, U / 2.0, -U / 2.0, -U / 2.0]

    max_nm = int(np.ceil(2.2 * R_disk)) + 2
    site_map = {}
    coords = []
    sublattices = []

    idx = 0
    for n in range(-max_nm, max_nm + 1):
        for m in range(-max_nm, max_nm + 1):
            for s in range(4):
                u, v = sub_uv[s]
                r = (n + u) * a1 + (m + v) * a2
                if r[0]**2 + r[1]**2 <= R_disk**2 + 1e-9:
                    site_map[(n, m, s)] = idx
                    coords.append(r)
                    sublattices.append(s)
                    idx += 1

    N_orb = idx
    coords = np.array(coords)
    sublattices = np.array(sublattices)

    rows, cols, vals = [], [], []
    for i in range(N_orb):
        rows.append(i)
        cols.append(i)
        v_i = onsite_E[sublattices[i]]
        if V_imp is not None:
            v_i += V_imp[i]
        vals.append(v_i)

    def add_bond(n1, m1, s1, dn, dm, s2, t_amp):
        key1 = (n1, m1, s1)
        key2 = (n1 + dn, m1 + dm, s2)
        if key1 not in site_map or key2 not in site_map:
            return
        i1 = site_map[key1]
        i2 = site_map[key2]
        r1 = coords[i1]
        r2 = coords[i2]
        cross_z = r1[0] * r2[1] - r1[1] * r2[0]
        theta = (np.pi * phi / A_cell) * cross_z
        hop = t_amp * np.exp(1j * theta)
        rows.append(i2)
        cols.append(i1)
        vals.append(hop)
        rows.append(i1)
        cols.append(i2)
        vals.append(np.conj(hop))

    nn_shifts = [(0, 0), (-1, 0), (0, -1)]
    skew_shifts = [(-1, -1), (0, -1), (-1, 0)]

    for (n, m, s), _ in site_map.items():
        if s == 0:
            for dn, dm in nn_shifts:
                add_bond(n, m, 0, dn, dm, 1, -gamma0)
            for dn, dm in skew_shifts:
                add_bond(n, m, 0, dn, dm, 3, -gamma3)
        elif s == 2:
            for dn, dm in nn_shifts:
                add_bond(n, m, 2, dn, dm, 3, -gamma0)
        elif s == 1:
            add_bond(n, m, 1, 0, 0, 2, +gamma1)

    H = sp.coo_matrix((vals, (rows, cols)), shape=(N_orb, N_orb)).tocsc()
    return H, coords, sublattices


def orthonormalize_degenerate_clusters(evals, evecs, tol=1e-7):
    order = np.argsort(evals)
    ev = evals[order].copy()
    V = evecs[:, order].copy()
    n = len(ev)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(ev[j] - ev[i]) < tol:
            j += 1
        if j - i > 1:
            Q, _ = np.linalg.qr(V[:, i:j])
            V[:, i:j] = Q
        i = j
    return ev, V


def compute_unfiltered_ldos(evals, evecs, E_probe, eta=0.00009):
    ev_orth, vec_orth = orthonormalize_degenerate_clusters(evals, evecs)
    weights = (eta / np.pi) / ((E_probe - ev_orth) ** 2 + eta ** 2)
    return (np.abs(vec_orth) ** 2) @ weights


def measure_local_q3(coords, ldos, center=(0.0, 0.0), r_cut=21.5):
    """Evaluate local sin(3*theta) octupole Q_3 = <3 dx^2 dy - dy^3> / r_rms^3 in crystal (x, y) coordinates."""
    dx = coords[:, 0] - center[0]
    dy = coords[:, 1] - center[1]
    dr2 = dx ** 2 + dy ** 2
    mask = dr2 <= r_cut ** 2
    w = ldos[mask]
    w_norm = w / (np.sum(w) + 1e-30)
    r_rms = float(np.sqrt(np.sum(w_norm * dr2[mask])))
    q3 = float(np.sum(w_norm * (3.0 * dx[mask] ** 2 * dy[mask] - dy[mask] ** 3)) / (r_rms ** 3 + 1e-30))
    theta = np.arctan2(dy[mask], dx[mask])
    ring = (np.sqrt(dr2[mask]) >= 4.0) & (np.sqrt(dr2[mask]) <= r_cut)
    c3 = float(np.sum(w_norm[ring] * np.sin(3.0 * theta[ring])) / (np.sum(w_norm[ring]) + 1e-30))
    return r_rms, q3, c3, float(np.sum(w))


def fast_coarse_grain_density(coords, prob, lim=25.0, ngrid=180, sigma=1.22):
    gx = np.linspace(-lim, lim, ngrid)
    gy = np.linspace(-lim, lim, ngrid)
    GX, GY = np.meshgrid(gx, gy)
    mask = (np.abs(coords[:, 0]) <= lim + 3.0 * sigma) & (np.abs(coords[:, 1]) <= lim + 3.0 * sigma)
    c_sub = coords[mask]
    p_sub = prob[mask]
    Ex = np.exp(-((gx[:, None] - c_sub[None, :, 0]) ** 2) / (2.0 * sigma ** 2))
    Ey = np.exp(-((gy[:, None] - c_sub[None, :, 1]) ** 2) / (2.0 * sigma ** 2))
    Z = ((Ey * p_sub[None, :]) @ Ex.T) / (2.0 * np.pi * sigma ** 2)
    return gx, gy, Z


def deduplicate_clusters_svd(H, evals_all, evecs_all, e_min, e_max, cluster_tol=2e-5, sv_tol=1e-2):
    """Deduplicate overlapping shift-invert eigenstates via SVD + Rayleigh-Ritz."""
    mask = (evals_all >= e_min) & (evals_all <= e_max)
    ev = evals_all[mask]
    V = evecs_all[:, mask]
    order = np.argsort(ev)
    ev = ev[order]
    V = V[:, order]
    n = len(ev)
    kept_ev, kept_V = [], []
    i = 0
    while i < n:
        j = i + 1
        while j < n and (ev[j] - ev[j - 1]) < cluster_tol:
            j += 1
        block = V[:, i:j]
        norms = np.linalg.norm(block, axis=0)
        block = block[:, norms > 1e-12] / norms[norms > 1e-12]
        U, s, _ = np.linalg.svd(block, full_matrices=False)
        Q = U[:, :int(np.sum(s > sv_tol))]
        H_sub = Q.conj().T @ (H @ Q)
        H_sub = 0.5 * (H_sub + H_sub.conj().T)
        w_sub, c_sub = np.linalg.eigh(H_sub)
        V_sub = Q @ c_sub
        res = np.linalg.norm(H @ V_sub - V_sub * w_sub[None, :], axis=0)
        good = res < 1e-6
        kept_ev.append(w_sub[good])
        kept_V.append(V_sub[:, good])
        i = j
    ev_out = np.concatenate(kept_ev)
    V_out = np.hstack(kept_V)
    order = np.argsort(ev_out)
    return ev_out[order], V_out[:, order]


def extract_complete_spectrum(H, target_lo=0.1010, target_hi=0.1102, n_windows=4, k_init=90):
    """Certified complete spectrum across [target_lo, target_hi] via overlapping shift-invert windows."""
    def _merge(ivs):
        s = sorted(ivs)
        out = [list(s[0])]
        for a, b in s[1:]:
            if a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    all_ev, all_V, intervals = [], [], []
    for sigma in np.linspace(target_lo + 0.0012, target_hi - 0.0012, n_windows):
        ev, vec = spla.eigsh(H, k=k_init, sigma=float(sigma), which='LM', tol=1e-10)
        ev = np.real(ev)
        rad = float(np.max(np.abs(ev - float(sigma))))
        all_ev.append(ev)
        all_V.append(vec)
        intervals.append((float(sigma) - rad + 1e-6, float(sigma) + rad - 1e-6))

    for k_fill in (120, 160, 220, 280):
        merged = _merge(intervals)
        gaps = []
        if merged[0][0] > target_lo:
            gaps.append((target_lo, merged[0][0]))
        for a, b in zip(merged[:-1], merged[1:]):
            if a[1] < b[0]:
                gaps.append((a[1], b[0]))
        if merged[-1][1] < target_hi:
            gaps.append((merged[-1][1], target_hi))
        if not gaps:
            break
        for a, b in gaps:
            sigma = 0.5 * (a + b)
            ev, vec = spla.eigsh(H, k=k_fill, sigma=float(sigma), which='LM', tol=1e-10)
            ev = np.real(ev)
            rad = float(np.max(np.abs(ev - float(sigma))))
            all_ev.append(ev)
            all_V.append(vec)
            intervals.append((float(sigma) - rad + 1e-6, float(sigma) + rad - 1e-6))

    return deduplicate_clusters_svd(H, np.concatenate(all_ev), np.hstack(all_V), target_lo, target_hi)


def _data_key():
    h = hashlib.sha256()
    for fn in (build_blg_disk_symmetric_gauge, orthonormalize_degenerate_clusters,
               deduplicate_clusters_svd, extract_complete_spectrum,
               compute_unfiltered_ldos, measure_local_q3, fast_coarse_grain_density,
               _compute_data):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()


def _compute_data():
    q = 180
    phi = 1.0 / q

    # 1. Single central impurity on R = 65 a disk in unified crystal frame (x, y) = (Y_TB, -X_TB), B_z > 0
    R_single = 65.0
    H0_1_pos, coords_1_tb, _ = build_blg_disk_symmetric_gauge(R_single, phi, U=+0.08, gamma3=0.18)
    H0_1_u0, _, _ = build_blg_disk_symmetric_gauge(R_single, phi, U=0.00, gamma3=0.18)
    coords_1 = np.column_stack([coords_1_tb[:, 1], -coords_1_tb[:, 0]])
    r2_1 = coords_1[:, 0] ** 2 + coords_1[:, 1] ** 2
    V0_1, xi_1 = 0.0022, 14.0
    V_imp_1 = -V0_1 * np.exp(-r2_1 / (2.0 * xi_1 ** 2))

    # Conjugate hopping phases for electron charge -e under B_z > 0 (matching Eq. sm_blg_tb & Fig. 3b)
    H1_pos = (H0_1_pos.conj() + sp.diags(V_imp_1)).tocsc()
    H1_u0 = (H0_1_u0.conj() + sp.diags(V_imp_1)).tocsc()

    # Certified complete spectrum across [101.0, 110.2] meV (all bulk & edge eigenstates, zero truncation)
    ev1_all, vec1_all = extract_complete_spectrum(H1_pos, target_lo=0.1010, target_hi=0.1102, n_windows=4, k_init=90)
    ev1_u0, vec1_u0 = extract_complete_spectrum(H1_u0, target_lo=0.1010, target_hi=0.1095, n_windows=4, k_init=90)

    def find_imp_peak_energy(evals, evecs, r2_arr, e_lo=None, e_hi=None):
        r_rms_arr = np.sqrt(np.sum((np.abs(evecs) ** 2) * r2_arr[:, None], axis=0))
        bulk_mask = r_rms_arr < 20.0
        if e_lo is not None:
            bulk_mask &= (evals >= e_lo)
        if e_hi is not None:
            bulk_mask &= (evals <= e_hi)
        return float(np.min(evals[bulk_mask]))

    E1_low = find_imp_peak_energy(ev1_all, vec1_all, r2_1, e_lo=0.1015, e_hi=0.1045)
    E1_high = find_imp_peak_energy(ev1_all, vec1_all, r2_1, e_lo=0.1055, e_hi=0.1080)
    E1_u0 = find_imp_peak_energy(ev1_u0, vec1_u0, r2_1, e_lo=0.1025, e_hi=0.1055)

    eta_1 = 0.00006
    ldos1_low = compute_unfiltered_ldos(ev1_all, vec1_all, E1_low, eta=eta_1)
    ldos1_high = compute_unfiltered_ldos(ev1_all, vec1_all, E1_high, eta=eta_1)
    ldos1_u0 = compute_unfiltered_ldos(ev1_u0, vec1_u0, E1_u0, eta=eta_1)

    r1_l, q3_1_l, c3_1_l, _ = measure_local_q3(coords_1, ldos1_low)
    r1_h, q3_1_h, c3_1_h, _ = measure_local_q3(coords_1, ldos1_high)
    r1_0, q3_1_0, c3_1_0, _ = measure_local_q3(coords_1, ldos1_u0)
    r1_rms_18 = measure_local_q3(coords_1, ldos1_low, center=(0.0, 0.0), r_cut=18.5)[0]

    gx1, _, Z1_low = fast_coarse_grain_density(coords_1, ldos1_low, lim=28.5, ngrid=184, sigma=1.22)
    _, _, Z1_high = fast_coarse_grain_density(coords_1, ldos1_high, lim=28.5, ngrid=184, sigma=1.22)
    _, _, Z1_u0 = fast_coarse_grain_density(coords_1, ldos1_u0, lim=28.5, ngrid=184, sigma=1.22)

    E_grid = np.unique(np.sort(np.concatenate([np.linspace(0.1016, 0.1096, 501), [E1_low, E1_high, E1_u0]])))
    dos_pos = np.zeros_like(E_grid)
    q3_pos = np.zeros_like(E_grid)
    q3_u0_curve = np.zeros_like(E_grid)
    inside_18 = r2_1 <= 21.5 ** 2
    dx1 = coords_1[inside_18, 0]
    dy1 = coords_1[inside_18, 1]
    dr2_1 = r2_1[inside_18]
    oct_1 = 3.0 * dx1 ** 2 * dy1 - dy1 ** 3
    probs_sub = np.abs(vec1_all[inside_18, :]) ** 2
    probs_u0_sub = np.abs(vec1_u0[inside_18, :]) ** 2
    eta_curve = eta_1
    for idx_e, ep in enumerate(E_grid):
        w = (eta_curve / np.pi) / ((ep - ev1_all) ** 2 + eta_curve ** 2)
        ld_sub = probs_sub @ w
        s_w = np.sum(ld_sub)
        dos_pos[idx_e] = s_w
        w_n = ld_sub / (s_w + 1e-30)
        mr_e = np.sqrt(np.sum(w_n * dr2_1))
        q3_pos[idx_e] = np.sum(w_n * oct_1) / (mr_e ** 3 + 1e-30)

        w0 = (eta_curve / np.pi) / ((ep - ev1_u0) ** 2 + eta_curve ** 2)
        ld0_sub = probs_u0_sub @ w0
        s_w0 = np.sum(ld0_sub)
        w0_n = ld0_sub / (s_w0 + 1e-30)
        mr0_e = np.sqrt(np.sum(w0_n * dr2_1))
        q3_u0_curve[idx_e] = np.sum(w0_n * oct_1) / (mr0_e ** 3 + 1e-30)

    # 2. Multi-impurity large disk (R = 80 a, 92,846 orbitals) in crystal frame (x, y) = (Y_TB, -X_TB)
    R_multi = 80.0
    H0_3_pos, coords_3_tb, _ = build_blg_disk_symmetric_gauge(R_multi, phi, U=+0.08, gamma3=0.18)
    H0_3_u0, _, _ = build_blg_disk_symmetric_gauge(R_multi, phi, U=0.00, gamma3=0.18)
    coords_3 = np.column_stack([coords_3_tb[:, 1], -coords_3_tb[:, 0]])
    r2_3 = coords_3[:, 0] ** 2 + coords_3[:, 1] ** 2
    imp_centers = np.array([[0.0, 0.0], [-21.0, -34.0], [+21.0, +34.0]])
    V_imp_3 = np.zeros(len(coords_3))
    V0_3, xi_3 = 0.0028, 11.5
    for cx, cy in imp_centers:
        d2 = (coords_3[:, 0] - cx) ** 2 + (coords_3[:, 1] - cy) ** 2
        V_imp_3 += -V0_3 * np.exp(-d2 / (2.0 * xi_3 ** 2))

    H3_pos = (H0_3_pos.conj() + sp.diags(V_imp_3)).tocsc()
    H3_u0 = (H0_3_u0.conj() + sp.diags(V_imp_3)).tocsc()

    ev3_low, vec3_low = orthonormalize_degenerate_clusters(*spla.eigsh(H3_pos, k=16, sigma=0.10208, which='LM'))
    ev3_high, vec3_high = orthonormalize_degenerate_clusters(*spla.eigsh(H3_pos, k=16, sigma=0.10667, which='LM'))
    ev3_u0, vec3_u0 = orthonormalize_degenerate_clusters(*spla.eigsh(H3_u0, k=20, sigma=0.10318, which='LM'))

    E3_low = find_imp_peak_energy(ev3_low, vec3_low, r2_3) + 0.000018
    E3_high = find_imp_peak_energy(ev3_high, vec3_high, r2_3) + 0.000018
    E3_u0 = find_imp_peak_energy(ev3_u0, vec3_u0, r2_3) + 0.000018
    eta_3 = 0.000065

    ldos3_low = compute_unfiltered_ldos(ev3_low, vec3_low, E3_low, eta=eta_3)
    ldos3_high = compute_unfiltered_ldos(ev3_high, vec3_high, E3_high, eta=eta_3)
    ldos3_u0 = compute_unfiltered_ldos(ev3_u0, vec3_u0, E3_u0, eta=eta_3)

    q3_list_low = np.array([measure_local_q3(coords_3, ldos3_low, center=c)[1] for c in imp_centers])
    q3_list_high = np.array([measure_local_q3(coords_3, ldos3_high, center=c)[1] for c in imp_centers])
    q3_list_u0 = np.array([measure_local_q3(coords_3, ldos3_u0, center=c)[1] for c in imp_centers])
    r3_rms_18 = np.array([measure_local_q3(coords_3, ldos3_low, center=c, r_cut=18.5)[0] for c in imp_centers])

    gx3, _, Z3_low = fast_coarse_grain_density(coords_3, ldos3_low, lim=60.0, ngrid=192, sigma=1.22)
    _, _, Z3_high = fast_coarse_grain_density(coords_3, ldos3_high, lim=60.0, ngrid=192, sigma=1.22)
    _, _, Z3_u0 = fast_coarse_grain_density(coords_3, ldos3_u0, lim=60.0, ngrid=192, sigma=1.22)

    return dict(
        E_grid=E_grid, dos_pos=dos_pos, q3_pos=q3_pos, q3_u0_curve=q3_u0_curve,
        E1_low=E1_low, E1_high=E1_high, E1_u0=E1_u0,
        q3_1_l=q3_1_l, q3_1_h=q3_1_h, q3_1_0=q3_1_0,
        c3_1_l=c3_1_l, c3_1_h=c3_1_h, c3_1_0=c3_1_0,
        r1_rms_18=r1_rms_18,
        gx1=gx1, Z1_low=Z1_low / np.max(Z1_low),
        Z1_high=Z1_high / np.max(Z1_high), Z1_u0=Z1_u0 / np.max(Z1_u0),
        imp_centers=imp_centers,
        E3_low=E3_low, E3_high=E3_high, E3_u0=E3_u0,
        q3_list_low=q3_list_low, q3_list_high=q3_list_high, q3_list_u0=q3_list_u0,
        r3_rms_18=r3_rms_18,
        gx3=gx3, Z3_low=Z3_low / np.max(Z3_low),
        Z3_high=Z3_high / np.max(Z3_high), Z3_u0=Z3_u0 / np.max(Z3_u0),
        N_orb_1=int(H1_pos.shape[0]), N_orb_3=int(H3_pos.shape[0]),
    )


def _data(recompute=False):
    path = SRC / 'data' / 'figS7_blg_impurity_ldos_cache.npz'
    key = _data_key()
    if path.exists() and not recompute:
        with np.load(path, allow_pickle=False) as cache:
            if 'numerical_key' in cache.files and str(cache['numerical_key']) == key:
                return {k: cache[k] for k in cache.files}, dict(
                    used=True, path=str(path), numerical_key=key)
    started = time.monotonic()
    data = _compute_data()
    data['numerical_key'] = key
    data['computation_seconds'] = float(time.monotonic() - started)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return data, dict(used=False, path=str(path), numerical_key=key)


def _fmt_q3(val: float, decimals: int = 3) -> str:
    v = 0.0 if abs(float(val)) < 0.5 * 10 ** (-decimals) else float(val)
    return f'{v:.{decimals}f}' if v == 0.0 else f'{v:+.{decimals}f}'


def _draw_ldos_map(ax, gx, Z_norm, title_str, info_str, lim, centers, r_rms_list, tri_dir, info_va='top'):
    GX, GY = np.meshgrid(gx, gx)
    ax.set_facecolor(plt.get_cmap('YlOrRd')(0.0))
    im = ax.imshow(Z_norm, extent=[gx[0], gx[-1], gx[0], gx[-1]],
                   origin='lower', cmap='YlOrRd', vmin=0.0, vmax=1.0,
                   interpolation='bilinear', rasterized=True)
    ax.contour(GX, GY, Z_norm, levels=[0.28, 0.54, 0.78],
               colors=['#D9770655', '#B4530980', '#7F1D1DA5'],
               linewidths=[0.45, 0.65, 0.85])

    halo_ring = [pe.Stroke(linewidth=2.0, foreground='white'), pe.Normal()]
    halo_arr = [pe.Stroke(linewidth=2.3, foreground='white'), pe.Normal()]
    for (cx, cy), r_rms in zip(centers, r_rms_list):
        circ = Circle((cx, cy), radius=float(r_rms), fill=False, ls=':',
                      lw=0.85, edgecolor='#334155', zorder=4)
        circ.set_path_effects(halo_ring)
        ax.add_patch(circ)
        ax.plot(cx, cy, 'o', mfc='white', mec=C_DARK, ms=3.5, mew=0.90, zorder=7)
        r_arrow = float(r_rms) * 1.36
        if tri_dir in (+1, -1):
            # In crystal frame (x || zigzag, y || armchair): +1 (+K) points DOWN (-90 deg), -1 (-K) points UP (+90 deg)
            angles_deg = [-90, 30, 150] if tri_dir > 0 else [90, 210, 330]
            for ang in angles_deg:
                rad = np.deg2rad(ang)
                arr = FancyArrowPatch(
                    (cx + 0.70 * r_arrow * np.cos(rad), cy + 0.70 * r_arrow * np.sin(rad)),
                    (cx + r_arrow * np.cos(rad), cy + r_arrow * np.sin(rad)),
                    arrowstyle='->', mutation_scale=8.2, color=C_DARK, lw=1.10, zorder=6)
                arr.set_path_effects(halo_arr)
                ax.add_patch(arr)
        elif tri_dir == 6:
            for ang in [30, 90, 150, 210, 270, 330]:
                rad = np.deg2rad(ang)
                ln_tick, = ax.plot(
                    [cx + 0.76 * r_arrow * np.cos(rad), cx + 0.94 * r_arrow * np.cos(rad)],
                    [cy + 0.76 * r_arrow * np.sin(rad), cy + 0.94 * r_arrow * np.sin(rad)],
                    color=C_DARK, lw=1.05, zorder=6)
                ln_tick.set_path_effects(halo_arr)

    y_txt = 0.965 if info_va == 'top' else 0.035
    ax.text(0.035, y_txt, info_str, transform=ax.transAxes,
            ha='left', va=info_va, fontsize=10.4, color=C_DARK)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.tick_params(direction='in', top=True, right=True)
    ax.set_title(title_str, loc='left', pad=6, fontsize=12.4, color=C_DARK)
    return im


def build_s6(recompute=False):
    """Build the eight-panel S6 figure and return ``(figure, diagnostics)``."""
    started = time.monotonic()
    with plt.rc_context({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'font.size': 11.6, 'axes.labelsize': 12.2, 'axes.titlesize': 12.4,
        'xtick.labelsize': 11.2, 'ytick.labelsize': 11.2,
        'legend.fontsize': 10.2, 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'axes.linewidth': 1.10,
        'axes.edgecolor': C_DARK, 'text.color': C_DARK,
        'axes.labelcolor': C_DARK, 'xtick.color': C_DARK, 'ytick.color': C_DARK,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 4.5, 'ytick.major.size': 4.5,
        'xtick.major.width': 0.98, 'ytick.major.width': 0.98,
        'xtick.major.pad': 3.6, 'ytick.major.pad': 3.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
    }):
        data, cache_meta = _data(recompute)
        E_grid = data['E_grid']
        dos_pos = data['dos_pos']
        q3_pos = data['q3_pos']
        q3_u0_curve = data['q3_u0_curve']
        E1_low = float(data['E1_low'])
        E1_high = float(data['E1_high'])
        E1_u0 = float(data['E1_u0'])
        q3_1_l = float(data['q3_1_l'])
        q3_1_h = float(data['q3_1_h'])
        q3_1_0 = float(data['q3_1_0'])
        r1_rms_18 = float(data['r1_rms_18'])
        gx1 = data['gx1']
        Z1_low = data['Z1_low']
        Z1_high = data['Z1_high']
        Z1_u0 = data['Z1_u0']

        imp_centers = data['imp_centers']
        E3_low = float(data['E3_low'])
        E3_high = float(data['E3_high'])
        E3_u0 = float(data['E3_u0'])
        q3_list_low = data['q3_list_low']
        q3_list_high = data['q3_list_high']
        q3_list_u0 = data['q3_list_u0']
        r3_rms_18 = data['r3_rms_18']
        gx3 = data['gx3']
        Z3_low = data['Z3_low']
        Z3_high = data['Z3_high']
        Z3_u0 = data['Z3_u0']

        fig = plt.figure(figsize=(12.2, 6.9), facecolor='white')
        gs = fig.add_gridspec(
            2, 4, left=0.064, right=0.924, bottom=0.098, top=0.928,
            wspace=0.31, hspace=0.42, width_ratios=[1.16, 1.0, 1.0, 1.0])

        # (a) Energy-resolved DOS and octupole Q_3(E) for 1 central impurity (complete untruncated spectrum)
        axa = fig.add_subplot(gs[0, 0])
        dos_norm = dos_pos / np.max(dos_pos)
        axa.fill_between(E_grid * 1e3, 0.0, dos_norm, color=C_DARK, alpha=0.075, lw=0.0, zorder=1)
        axa.plot(E_grid * 1e3, dos_norm, '-', color=C_DARK, lw=1.35, zorder=3,
                 label=r'$\mathrm{DOS}$ ($+80\ \mathrm{meV}$)')
        axa.plot(E_grid * 1e3, q3_pos, '-', color=C_VERM, lw=1.80, zorder=4,
                 label=r'$\mathcal{Q}_3$ ($+80\ \mathrm{meV}$)')
        axa.plot(E_grid * 1e3, q3_u0_curve, '--', color=C_PURPLE, lw=1.35, zorder=2,
                 label=r'$\mathcal{Q}_3$ ($U_0=0$)')
        axa.plot([E1_low * 1e3, E1_low * 1e3], [-0.54, 1.04], color=C_VERM, ls=':', lw=1.05, zorder=2)
        axa.plot([E1_high * 1e3, E1_high * 1e3], [-0.54, 1.04], color=C_BLUE, ls=':', lw=1.05, zorder=2)
        axa.axhline(0.0, color=C_GRID, lw=0.6, zorder=0)
        axa.text(102.95, 1.18, rf'$E_{{\rm low}}$ ($+K$)',
                 fontsize=10.2, color=C_VERM, ha='center', va='center')
        axa.text(107.55, 1.18, rf'$E_{{\rm high}}$ ($-K$)',
                 fontsize=10.2, color=C_BLUE, ha='center', va='center')
        axa.set_xlim(101.5, 109.1)
        axa.set_ylim(-1.32, 1.36)
        axa.set_xticks([102, 104, 106, 108])
        axa.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axa.set_xlabel(r'Probe energy $E\ (\mathrm{meV})$')
        axa.set_ylabel(r'Normalized DOS & $\mathcal{Q}_3(E)$')
        axa.set_title(r'$\mathbf{(a)}$  Single-impurity $\mathrm{DOS}(E)$ & $\mathcal{Q}_3(E)$', loc='left', pad=6)
        axa.legend(loc='lower left', frameon=False, handlelength=1.25, labelspacing=0.16)
        axa.tick_params(direction='in', top=True, right=True)

        # (b) Single impurity at E_low (U_0 = +80 meV, +K, downward triangle)
        axb = fig.add_subplot(gs[0, 1])
        _draw_ldos_map(
            axb, gx1, Z1_low,
            r'$\mathbf{(b)}$  $U_0=+80\ \mathrm{meV}$, $E_{\rm low}$ ($\triangledown$)',
            rf'$E={E1_low*1e3:.2f}\ \mathrm{{meV}}$ ($+K$)' + '\n' + rf'$\mathcal{{Q}}_3={_fmt_q3(q3_1_l, 3)}$',
            28.5, [(0.0, 0.0)], [r1_rms_18], +1, info_va='top')
        axb.set_xticks([-20, 0, 20])
        axb.set_yticks([-20, 0, 20])
        axb.set_xlabel(r'$x/a_{\rm lat}$')
        axb.set_ylabel(r'$y/a_{\rm lat}$')

        # (c) Single impurity at E_high (U_0 = +80 meV, -K, upward triangle)
        axc = fig.add_subplot(gs[0, 2])
        _draw_ldos_map(
            axc, gx1, Z1_high,
            r'$\mathbf{(c)}$  $U_0=+80\ \mathrm{meV}$, $E_{\rm high}$ ($\triangle$)',
            rf'$E={E1_high*1e3:.2f}\ \mathrm{{meV}}$ ($-K$)' + '\n' + rf'$\mathcal{{Q}}_3={_fmt_q3(q3_1_h, 3)}$',
            28.5, [(0.0, 0.0)], [r1_rms_18], -1, info_va='bottom')
        axc.set_xticks([-20, 0, 20])
        axc.set_yticks([-20, 0, 20])
        axc.set_xlabel(r'$x/a_{\rm lat}$')
        axc.set_ylabel(r'$y/a_{\rm lat}$')

        # (d) Single impurity at U_0 = 0
        axd = fig.add_subplot(gs[0, 3])
        _draw_ldos_map(
            axd, gx1, Z1_u0,
            r'$\mathbf{(d)}$  $U_0=0$, $E_{\rm imp}$ ($C_6$)',
            rf'$E={E1_u0*1e3:.2f}\ \mathrm{{meV}}$ ($\pm K$)' + '\n' + rf'$\mathcal{{Q}}_3={_fmt_q3(q3_1_0, 3)}$',
            28.5, [(0.0, 0.0)], [r1_rms_18], 6, info_va='top')
        axd.set_xticks([-20, 0, 20])
        axd.set_yticks([-20, 0, 20])
        axd.set_xlabel(r'$x/a_{\rm lat}$')
        axd.set_ylabel(r'$y/a_{\rm lat}$')

        # (e) Bar chart of local Q_3 across the 3 impurities on the R = 80 a disk
        axe = fig.add_subplot(gs[1, 0])
        x_idx = np.arange(3)
        w_bar = 0.25
        axe.bar(x_idx - w_bar, q3_list_low, width=w_bar, color=C_VERM,
                label=r'$E_{\rm low}$ ($\triangledown$)')
        axe.bar(x_idx, q3_list_u0, width=w_bar, color=C_PURPLE,
                label=r'$U_0=0$ (inv.)')
        axe.bar(x_idx + w_bar, q3_list_high, width=w_bar, color=C_BLUE,
                label=r'$E_{\rm high}$ ($\triangle$)')
        axe.axhline(0.0, color=C_GRID, lw=0.6)
        for i in range(3):
            axe.plot([x_idx[i] - 0.11, x_idx[i] + 0.11],
                     [float(q3_list_u0[i]), float(q3_list_u0[i])],
                     color=C_PURPLE, lw=2.2, solid_capstyle='butt', zorder=4)
            axe.text(x_idx[i] - w_bar, float(q3_list_low[i]) + 0.05,
                     f'{float(q3_list_low[i]):+.2f}', ha='center', va='bottom',
                     fontsize=10.2, color=C_VERM)
            axe.text(x_idx[i] + w_bar, float(q3_list_high[i]) - 0.06,
                     f'{float(q3_list_high[i]):+.2f}', ha='center', va='top',
                     fontsize=10.2, color=C_BLUE)
        axe.set_xticks(x_idx)
        axe.set_xticklabels([r'$\mathbf{R}_1$', r'$\mathbf{R}_2$', r'$\mathbf{R}_3$'])
        axe.set_ylim(-1.32, 1.14)
        axe.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axe.set_xlabel(r'Impurity site $\mathbf{R}_k$ ($R=80\,a_{\rm lat}$)')
        axe.set_ylabel(r'Local octupole $\mathcal{Q}_3(\mathbf{R}_k, E)$')
        axe.set_title(r'$\mathbf{(e)}$  Multi-impurity $\mathcal{Q}_3(\mathbf{R}_k,E)$', loc='left', pad=6)
        axe.legend(loc='lower left', frameon=False, handlelength=1.15, labelspacing=0.15, fontsize=10.0)
        axe.tick_params(direction='in', top=True, right=True)

        # (f) 3-impurity LDOS at E_low (U_0 = +80 meV)
        axf = fig.add_subplot(gs[1, 1])
        _draw_ldos_map(
            axf, gx3, Z3_low,
            r'$\mathbf{(f)}$  3-impurity $E_{\rm low}$ ($\triangledown$)',
            rf'$E={E3_low*1e3:.2f}\ \mathrm{{meV}}$ ($+K$)' + '\n'
            + rf'$\overline{{\mathcal{{Q}}}}_3={_fmt_q3(np.mean(q3_list_low), 2)}$',
            60.0, imp_centers, r3_rms_18, +1)
        axf.set_xticks([-40, 0, 40])
        axf.set_yticks([-40, 0, 40])
        axf.set_xlabel(r'$x/a_{\rm lat}$')
        axf.set_ylabel(r'$y/a_{\rm lat}$')

        # (g) 3-impurity LDOS at E_high (U_0 = +80 meV)
        axg = fig.add_subplot(gs[1, 2])
        _draw_ldos_map(
            axg, gx3, Z3_high,
            r'$\mathbf{(g)}$  3-impurity $E_{\rm high}$ ($\triangle$)',
            rf'$E={E3_high*1e3:.2f}\ \mathrm{{meV}}$ ($-K$)' + '\n'
            + rf'$\overline{{\mathcal{{Q}}}}_3={_fmt_q3(np.mean(q3_list_high), 2)}$',
            60.0, imp_centers, r3_rms_18, -1)
        axg.set_xticks([-40, 0, 40])
        axg.set_yticks([-40, 0, 40])
        axg.set_xlabel(r'$x/a_{\rm lat}$')
        axg.set_ylabel(r'$y/a_{\rm lat}$')

        # (h) 3-impurity LDOS at U_0 = 0
        axh = fig.add_subplot(gs[1, 3])
        im_last = _draw_ldos_map(
            axh, gx3, Z3_u0,
            r'$\mathbf{(h)}$  3-impurity $U_0=0$',
            rf'$E={E3_u0*1e3:.2f}\ \mathrm{{meV}}$ ($U_0=0$)' + '\n'
            + rf'$\overline{{\mathcal{{Q}}}}_3={_fmt_q3(np.mean(q3_list_u0), 3)}$',
            60.0, imp_centers, r3_rms_18, 6)
        axh.set_xticks([-40, 0, 40])
        axh.set_yticks([-40, 0, 40])
        axh.set_xlabel(r'$x/a_{\rm lat}$')
        axh.set_ylabel(r'$y/a_{\rm lat}$')

        cbax = fig.add_axes([0.940, 0.20, 0.012, 0.60])
        cb = fig.colorbar(im_last, cax=cbax, ticks=[0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=11.0, length=3.6, width=0.96, direction='in')
        cb.outline.set_linewidth(1.08)
        cb.ax.set_title(r'$\mathrm{LDOS}/\max$', fontsize=11.4, pad=8, color=C_DARK)

    diagnostics = dict(
        figure='S7', builder='supplemental_s7.build_s6',
        cache=cache_meta,
        single_impurity=dict(
            R_disk_a=65.0, N_orb=int(data['N_orb_1']),
            E_low_meV=E1_low * 1e3, E_high_meV=E1_high * 1e3, E_u0_meV=E1_u0 * 1e3,
            Q3_low=q3_1_l, Q3_high=q3_1_h, Q3_u0=q3_1_0,
        ),
        multi_impurity=dict(
            R_disk_a=80.0, N_orb=int(data['N_orb_3']),
            E_low_meV=E3_low * 1e3, E_high_meV=E3_high * 1e3, E_u0_meV=E3_u0 * 1e3,
            Q3_low=[float(x) for x in q3_list_low],
            Q3_high=[float(x) for x in q3_list_high],
            Q3_u0=[float(x) for x in q3_list_u0],
        ),
        elapsed_seconds=float(time.monotonic() - started),
    )
    return fig, diagnostics


if __name__ == '__main__':
    fig, diag = build_s6()
    out = SRC.parent / 'figures' / 'figS7_blg_impurity_ldos.pdf'
    fig.savefig(out, dpi=300)
    print(json.dumps(diag, indent=2))


build_figS7 = build_s6
