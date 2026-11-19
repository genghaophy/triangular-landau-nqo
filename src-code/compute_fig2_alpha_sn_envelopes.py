#!/usr/bin/env python3
"""
Envelope-decay archive builder and diagnostic renderer adhering to APS (Physical Review Letters)
figure preparation guidelines:
  - Exact two-column width: 17.78 cm (7.000 inches, conventionally 17.8 cm) at 600 dpi
  - NO internal subplot titles (`set_title` and `suptitle` are never used; all descriptive text,
    parameter definitions, and equations belong in the manuscript figure captions)
  - Lowercase panel labels `(a)`, `(b)`, `(c)` in bold 9.5 pt font
  - Inward ticks on all four axes (`direction="in"`, `top=True`, `right=True`)
  - Axis labels with units in parentheses, e.g., `1/B (T^{-1})`
  - All text elements >= 8.0 pt at 1:1 final print size (7.000 in width) so capital letters
    and numerals meet the APS >= 2 mm legibility requirement.

Architecture:
  1. `build_complete_archive(base_dir)` computes/validates all provenance-checked control arrays,
     eigenvalue spectra, protocol sensitivity matrices, and processed observables, saving a
     completely self-contained archive `data/fig2_alpha_sn_decay_cache.npz`.
  2. `render_figures_from_archive(archive_path, out_dir)` reads ONLY `data/fig2_alpha_sn_decay_cache.npz`
     (with zero dependency on upstream `.npz` files or microscopic Kubo routines) and renders
     all 4 figures (`prl_fig1..4_*.png` and `.pdf`).
  Pass `--from-archive` to execute only `render_figures_from_archive` directly from the archive.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

# -----------------------------------------------------------------------------
# Global APS / PRL Two-Column Publication Style (7.000 inches = 17.78 cm width)
# Every text size >= 8.0 pt at 1:1 print scale
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "cm",
    "font.size": 8.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.major.size": 3.4,
    "ytick.major.size": 3.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.pad": 2.8,
    "ytick.major.pad": 2.8,
    "figure.dpi": 600,
    "savefig.dpi": 600,
})


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def solve_k_contour(phi_arr: np.ndarray, w: float = 0.25, bz_eff: float = 0.0) -> np.ndarray:
    """
    Solve the dimensionless constant-energy contour u(phi) = k_F(phi)/k_0 of
      u^2 + [bz_eff + w * u^3 * cos(3*phi)]^2 = 1
    by Newton iteration from u = 1.
    """
    u = np.ones_like(phi_arr, dtype=float)
    c3 = np.cos(3.0 * phi_arr)
    for _ in range(30):
        m = bz_eff + w * (u ** 3) * c3
        f_val = (u ** 2) + (m ** 2) - 1.0
        df_du = 2.0 * u + 6.0 * w * (u ** 2) * c3 * m
        u = u - f_val / df_du
    return u


def compute_channel_ab_and_transverse(
    sxx_tss: np.ndarray,
    sxy_tss: np.ndarray,
    c1_tss: np.ndarray,
    c2_tss: np.ndarray,
    sxx_bulk: np.ndarray,
    sxy_bulk: np.ndarray,
    phi_I: float,
) -> dict:
    """
    Exact 2D isotropic linear resistivity tensor R = (sigma^{(1)}_tot)^{-1} and
    second-order nonlinear resistivity projections along u = (cos phi_I, sin phi_I)
    and v = (-sin phi_I, cos phi_I).
    """
    sxx_tot = sxx_tss + sxx_bulk
    sxy_tot = sxy_tss + sxy_bulk
    det_s = (sxx_tot ** 2) + (sxy_tot ** 2)
    r = sxx_tot / det_s
    h = -sxy_tot / det_s  # R_{uv} = +h, R_{vu} = -h, so E_v / j_u = R_{vu} = -h

    c3 = np.cos(3.0 * phi_I)
    s3 = np.sin(3.0 * phi_I)
    sigma_uuu = c1_tss * c3 + c2_tss * s3
    sigma_vuu = -c1_tss * s3 + c2_tss * c3

    r2_h2 = (r ** 2) + (h ** 2)
    rho_uuu_A = -r * r2_h2 * sigma_uuu
    rho_uuu_B = +h * r2_h2 * sigma_vuu
    rho_uuu = rho_uuu_A + rho_uuu_B
    rho_vuu = -r2_h2 * (h * sigma_uuu + r * sigma_vuu)

    return {
        "r": r,
        "h": h,
        "r2_h2": r2_h2,
        "sigma_uuu": sigma_uuu,
        "sigma_vuu": sigma_vuu,
        "rho_uuu_A": rho_uuu_A,
        "rho_uuu_B": rho_uuu_B,
        "rho_uuu": rho_uuu,
        "rho_vuu": rho_vuu,
    }


def _eval_B_control_point(args: tuple) -> tuple:
    from solver_dirac_landau_kubo import WarpedDiracLandauSystem, evaluate_directional_kubo

    B_val, vF, lambda_w, N_max, mu_J, T_base, eta_J, n_quad_fs, n_quad_sea = args
    sys_zero = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=0.0, N_max=N_max)
    sys_pos = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=+lambda_w, N_max=N_max)
    sys_neg = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=-lambda_w, N_max=N_max)

    ops_z = sys_zero.build_operators(B=float(B_val))
    rz = evaluate_directional_kubo(
        ops_z, mu_J=mu_J, T_K=T_base, eta_J=eta_J, phi_I=np.pi / 6.0,
        n_quad_fs=n_quad_fs, n_quad_sea=n_quad_sea,
    )
    c2_z = float(rz["sigma_xxx_2"])

    ops_p = sys_pos.build_operators(B=float(B_val))
    ops_n = sys_neg.build_operators(B=float(B_val))

    evals_p = np.asarray(ops_p["evals"], dtype=np.float64)
    evals_n = np.asarray(ops_n["evals"], dtype=np.float64)
    max_ediff = float(np.max(np.abs(evals_p - evals_n)))

    area = float(ops_p["area"])
    lor_p = (eta_J / np.pi) / ((mu_J - evals_p) ** 2 + (eta_J ** 2))
    lor_n = (eta_J / np.pi) / ((mu_J - evals_n) ** 2 + (eta_J ** 2))
    dos_p = float(np.sum(lor_p) / area)
    dos_n = float(np.sum(lor_n) / area)

    rn0 = evaluate_directional_kubo(
        ops_n, mu_J=mu_J, T_K=T_base, eta_J=eta_J, phi_I=0.0,
        n_quad_fs=n_quad_fs, n_quad_sea=n_quad_sea,
    )
    rn30 = evaluate_directional_kubo(
        ops_n, mu_J=mu_J, T_K=T_base, eta_J=eta_J, phi_I=np.pi / 6.0,
        n_quad_fs=n_quad_fs, n_quad_sea=n_quad_sea,
    )
    return (
        c2_z,
        float(rn30["sigma_xx_1"]),
        float(rn30["sigma_xy_1"]),
        float(rn0["sigma_xxx_2"]),
        float(rn30["sigma_xxx_2"]),
        dos_p,
        dos_n,
        max_ediff,
        evals_p,
        evals_n,
    )


def _eval_lam_point(args: tuple) -> tuple:
    from solver_dirac_landau_kubo import WarpedDiracLandauSystem, evaluate_directional_kubo

    lw_val, vF, N_max, mu_J, T_base, eta_J, n_quad_fs, n_quad_sea = args
    sys_l = WarpedDiracLandauSystem(vF=vF, lambda_w_eV_A3=float(lw_val), N_max=N_max)
    ops_l = sys_l.build_operators(B=7.5)
    rl = evaluate_directional_kubo(
        ops_l, mu_J=mu_J, T_K=T_base, eta_J=eta_J, phi_I=np.pi / 6.0,
        n_quad_fs=n_quad_fs, n_quad_sea=n_quad_sea,
    )
    return float(rl["sigma_xx_1"]), float(rl["sigma_xxx_2"])


def find_nearest_zero_crossing_deg(phi_deg: np.ndarray, y_val: np.ndarray, target_deg: float = 60.0) -> float:
    """
    Numerically extract all sign-change roots of y_val(phi_deg) by linear interpolation
    and return the root nearest to target_deg.
    """
    roots = []
    for k in range(len(phi_deg) - 1):
        y0, y1 = y_val[k], y_val[k + 1]
        if y0 == 0.0:
            roots.append(float(phi_deg[k]))
        elif y0 * y1 < 0.0:
            frac = -y0 / (y1 - y0)
            roots.append(float(phi_deg[k] + frac * (phi_deg[k + 1] - phi_deg[k])))
    roots_arr = np.array(roots, dtype=float)
    return float(roots_arr[np.argmin(np.abs(roots_arr - target_deg))])


def wrap_mod60_signed(delta_deg: np.ndarray) -> np.ndarray:
    """Wrap angle differences into [-30, +30) deg modulo 60 deg."""
    return ((delta_deg + 30.0) % 60.0) - 30.0


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.18, y: float = 1.03) -> None:
    """Add APS-standard lowercase panel label `(a)`, `(b)`, `(c)` without any subplot title."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="bottom", ha="left", color="#000000")


def build_complete_archive(base_dir: str, force_recompute: bool = False) -> str:
    """
    Build and verify the self-contained numerical archive `data/fig2_alpha_sn_decay_cache.npz`.
    All figure rendering subsequently reads ONLY this archive.
    """
    from solver_dirac_landau_kubo import (
        meV,
        invert_two_channel_tensors,
        extract_harmonics,
        extract_sliding_window_envelope,
    )

    upstream_npz_path = os.path.join(base_dir, "data", "dirac_landau_kubo_verification.npz")
    verify_script_path = os.path.join(base_dir, "solver_dirac_landau_kubo.py")
    generator_script_path = os.path.abspath(__file__)
    archive_path = os.path.join(base_dir, "data", "fig2_alpha_sn_decay_cache.npz")

    if not os.path.exists(upstream_npz_path):
        import subprocess
        print("Upstream data/dirac_landau_kubo_verification.npz not found; running solver_dirac_landau_kubo.py first...", flush=True)
        subprocess.run([sys.executable, verify_script_path], cwd=base_dir, check=True)

    sha_upstream = sha256_file(upstream_npz_path)
    sha_verify = sha256_file(verify_script_path)
    sha_generator = sha256_file(generator_script_path)

    d1 = np.load(upstream_npz_path)

    inv_B = d1["inv_B_grid"]
    B_grid = d1["B_grid"]
    F_sdh = float(d1["meta_F_sdh"])
    vF = float(d1["meta_vF"])
    lambda_w = float(d1["meta_lambda_w"])
    N_max = int(d1["meta_N_max"])
    EF_meV = float(d1["meta_EF_meV"])
    mu_J = float(d1["meta_mu_J"])
    eta_J = float(d1["meta_eta_q_J"])
    eta_meV = eta_J / meV
    T_base = 5.0
    poly_deg_default = int(d1["meta_poly_degree"])
    win_cycles_default = float(d1["meta_win_cycles"])
    n_harmonics_default = 2
    n_quad_fs = 180
    n_quad_sea = 160
    kT_cutoff = 12.0
    n_matsubara = int(max(300, round(900.0 / T_base)))
    mu_b = float(d1["meta_mu_b"])
    sigma_b0 = float(d1["meta_sigma_b0"])

    sxx_1b = d1["sxx_1b"]
    sxy_1b = d1["sxy_1b"]
    c1_1b = d1["sxxx_0_1b"]
    c2_1b = d1["sxxx_30_1b"]
    sxxx_fs_1b = d1["sxxx_fs_1b"]
    sxxx_sea_1b = d1["sxxx_sea_1b"]
    sxx_bulk_1b = d1["sxx_bulk_1b"]
    sxy_bulk_1b = d1["sxy_bulk_1b"]

    # 1. Load or compute provenance-verified control cache
    cache_path = os.path.join(base_dir, "prl_controls_cache.npz")
    lam_sweep = np.linspace(-250.0, 250.0, 21)
    cache_valid = False
    if os.path.exists(cache_path) and not force_recompute:
        dc = np.load(cache_path)
        required_keys = {
            "c2_zero_1b", "sxx_neg_1b", "sxy_neg_1b", "c1_neg_1b", "c2_neg_1b",
            "dos_pos_1b", "dos_neg_1b", "max_eval_diff_1b", "evals_pos_1b", "evals_neg_1b",
            "sxx_lam_sweep", "c2_lam_sweep",
            "B_grid", "meta_vF", "meta_lambda_w", "meta_N_max", "meta_mu_J", "meta_T_base", "meta_eta_J",
            "meta_n_quad_fs", "meta_n_quad_sea", "meta_kT_cutoff", "meta_n_matsubara",
            "meta_sha256_verify_script", "meta_sha256_upstream_npz",
        }
        if required_keys.issubset(set(dc.files)):
            if (
                dc["B_grid"].shape == B_grid.shape
                and np.allclose(dc["B_grid"], B_grid, rtol=0.0, atol=1e-12)
                and np.isclose(float(dc["meta_vF"]), vF, rtol=0.0, atol=1e-12)
                and np.isclose(float(dc["meta_lambda_w"]), lambda_w, rtol=0.0, atol=1e-12)
                and int(dc["meta_N_max"]) == N_max
                and np.isclose(float(dc["meta_mu_J"]), mu_J, rtol=0.0, atol=1e-25)
                and np.isclose(float(dc["meta_T_base"]), T_base, rtol=0.0, atol=1e-12)
                and np.isclose(float(dc["meta_eta_J"]), eta_J, rtol=0.0, atol=1e-25)
                and int(dc["meta_n_quad_fs"]) == n_quad_fs
                and int(dc["meta_n_quad_sea"]) == n_quad_sea
                and np.isclose(float(dc["meta_kT_cutoff"]), kT_cutoff, rtol=0.0, atol=1e-12)
                and int(dc["meta_n_matsubara"]) == n_matsubara
                and str(dc["meta_sha256_verify_script"]) == sha_verify
                and str(dc["meta_sha256_upstream_npz"]) == sha_upstream
            ):
                cache_valid = True
                print("Loaded provenance-verified control arrays from prl_controls_cache.npz.")
                c2_zero_1b = dc["c2_zero_1b"]
                sxx_neg_1b = dc["sxx_neg_1b"]
                sxy_neg_1b = dc["sxy_neg_1b"]
                c1_neg_1b = dc["c1_neg_1b"]
                c2_neg_1b = dc["c2_neg_1b"]
                dos_pos_1b = dc["dos_pos_1b"]
                dos_neg_1b = dc["dos_neg_1b"]
                max_eval_diff_1b = dc["max_eval_diff_1b"]
                evals_pos_1b = dc["evals_pos_1b"]
                evals_neg_1b = dc["evals_neg_1b"]
                sxx_lam_sweep = dc["sxx_lam_sweep"]
                c2_lam_sweep = dc["c2_lam_sweep"]

    if not cache_valid:
        n_workers = min(32, os.cpu_count() or 8)
        print(f"Computing exact control arrays across {len(B_grid)} B points using {n_workers} workers...")
        b_tasks = [
            (float(b), vF, lambda_w, N_max, mu_J, T_base, eta_J, n_quad_fs, n_quad_sea)
            for b in B_grid
        ]
        l_tasks = [
            (float(lw), vF, N_max, mu_J, T_base, eta_J, n_quad_fs, n_quad_sea)
            for lw in lam_sweep
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            res_b = list(ex.map(_eval_B_control_point, b_tasks))
            res_l = list(ex.map(_eval_lam_point, l_tasks))

        c2_zero_1b = np.array([r[0] for r in res_b], dtype=np.float64)
        sxx_neg_1b = np.array([r[1] for r in res_b], dtype=np.float64)
        sxy_neg_1b = np.array([r[2] for r in res_b], dtype=np.float64)
        c1_neg_1b = np.array([r[3] for r in res_b], dtype=np.float64)
        c2_neg_1b = np.array([r[4] for r in res_b], dtype=np.float64)
        dos_pos_1b = np.array([r[5] for r in res_b], dtype=np.float64)
        dos_neg_1b = np.array([r[6] for r in res_b], dtype=np.float64)
        max_eval_diff_1b = np.array([r[7] for r in res_b], dtype=np.float64)
        evals_pos_1b = np.array([r[8] for r in res_b], dtype=np.float64)
        evals_neg_1b = np.array([r[9] for r in res_b], dtype=np.float64)

        arr_l = np.array(res_l, dtype=np.float64)
        sxx_lam_sweep = arr_l[:, 0]
        c2_lam_sweep = arr_l[:, 1]

        np.savez(
            cache_path,
            B_grid=B_grid,
            meta_vF=vF,
            meta_lambda_w=lambda_w,
            meta_N_max=N_max,
            meta_mu_J=mu_J,
            meta_T_base=T_base,
            meta_eta_J=eta_J,
            meta_n_quad_fs=n_quad_fs,
            meta_n_quad_sea=n_quad_sea,
            meta_kT_cutoff=kT_cutoff,
            meta_n_matsubara=n_matsubara,
            meta_sha256_verify_script=sha_verify,
            meta_sha256_upstream_npz=sha_upstream,
            c2_zero_1b=c2_zero_1b,
            sxx_neg_1b=sxx_neg_1b,
            sxy_neg_1b=sxy_neg_1b,
            c1_neg_1b=c1_neg_1b,
            c2_neg_1b=c2_neg_1b,
            dos_pos_1b=dos_pos_1b,
            dos_neg_1b=dos_neg_1b,
            max_eval_diff_1b=max_eval_diff_1b,
            evals_pos_1b=evals_pos_1b,
            evals_neg_1b=evals_neg_1b,
            lam_sweep=lam_sweep,
            sxx_lam_sweep=sxx_lam_sweep,
            c2_lam_sweep=c2_lam_sweep,
        )

    # Verify independent array-level eigenvalue and symmetry assertions
    max_eval_err_meV = float(np.max(np.abs(evals_pos_1b - evals_neg_1b)) / meV)
    max_dos_rel_err = float(np.max(np.abs(dos_pos_1b - dos_neg_1b)) / np.max(dos_pos_1b))
    max_sxx_rel_err = float(np.max(np.abs(sxx_1b - sxx_neg_1b)) / np.max(np.abs(sxx_1b)))
    max_sxy_rel_err = float(np.max(np.abs(sxy_1b - sxy_neg_1b)) / np.max(np.abs(sxy_1b)))
    max_c2_flip_rel = float(np.max(np.abs(c2_1b + c2_neg_1b)) / np.max(np.abs(c2_1b)))
    max_zero_ctrl = float(np.max(np.abs(c2_zero_1b)))

    assert max_eval_err_meV < 1e-11
    assert max_dos_rel_err < 1e-12
    assert max_sxx_rel_err < 1e-12
    assert max_sxy_rel_err < 1e-12
    assert max_c2_flip_rel < 1e-10
    assert max_zero_ctrl < 1e-22

    # 2. Figure 1(a) contour data
    phi_dense = np.linspace(0.0, 2.0 * np.pi, 721)
    hbar_SI = 1.054571817e-34
    e_SI = 1.602176634e-19
    k_F = mu_J / (hbar_SI * vF)
    w_phys = (lambda_w * e_SI * 1e-30) * (k_F ** 2) / (hbar_SI * vF)
    w_vis = 0.36
    u0 = solve_k_contour(phi_dense, w=w_vis, bz_eff=0.0)
    kx0 = u0 * np.cos(phi_dense)
    ky0 = u0 * np.sin(phi_dense)
    m_orb_raw = (u0 ** 3) * np.cos(3.0 * phi_dense)
    m_orb_norm = m_orb_raw / np.max(np.abs(m_orb_raw))
    u_kx = float(solve_k_contour(np.array([0.0]), w=w_vis, bz_eff=0.0)[0])

    # 3. Figure 2(a, b, c) arrays
    osc_rho2_30 = d1["osc_rho2"]
    osc_rho2_60 = d1["osc_rho2_60"]
    osc_rho2_90 = d1["osc_rho2_90"]
    ratio_60_30_pct = float(100.0 * np.max(np.abs(osc_rho2_60)) / np.max(np.abs(osc_rho2_30)))
    max_flip_90_30 = float(np.max(np.abs(osc_rho2_90 + osc_rho2_30)))
    assert max_flip_90_30 < 1e-13

    phi_deg_grid = d1["angles_deg"]
    phi_rad_grid = np.deg2rad(phi_deg_grid)
    s1_phi = d1["sxx_ang"]
    s2_phi = d1["sxxx_ang"]
    A_6p8 = float(2.0 * np.mean(s2_phi[:-1] * np.cos(3.0 * phi_rad_grid[:-1])))
    B_6p8 = float(2.0 * np.mean(s2_phi[:-1] * np.sin(3.0 * phi_rad_grid[:-1])))
    chi_amp_6p8 = float(np.hypot(A_6p8, B_6p8))
    roots_mod60 = (np.rad2deg(np.arctan2(-A_6p8, B_6p8)) / 3.0) + 60.0 * np.arange(-4, 5)
    node_6p8 = float(roots_mod60[np.argmin(np.abs(roots_mod60 - 60.0))])

    r1_pos, r2_pos, _, _ = invert_two_channel_tensors(
        sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
    )
    r1_neg, r2_neg, _, _ = invert_two_channel_tensors(
        sxx_neg_1b, sxy_neg_1b, c1_neg_1b, c2_neg_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
    )
    bg1_p, osc1_p, _ = extract_harmonics(inv_B, r1_pos, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    bg1_n, osc1_n, _ = extract_harmonics(inv_B, r1_neg, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc2_p, _ = extract_harmonics(inv_B, r2_pos, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc2_n, _ = extract_harmonics(inv_B, r2_neg, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    lin_p_pct = 100.0 * osc1_p / np.mean(bg1_p)
    lin_n_pct = 100.0 * osc1_n / np.mean(bg1_n)

    # 4. Figure 3(a, b, c) arrays
    decomp_30 = compute_channel_ab_and_transverse(
        sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 6.0
    )
    assert np.max(np.abs(decomp_30["rho_uuu"] - r2_pos)) < 1e-14
    _, osc_A_30, _ = extract_harmonics(inv_B, decomp_30["rho_uuu_A"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_B_30, _ = extract_harmonics(inv_B, decomp_30["rho_uuu_B"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_tot_30, _ = extract_harmonics(inv_B, decomp_30["rho_uuu"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    assert np.max(np.abs((osc_A_30 + osc_B_30) - osc_tot_30)) < 1e-13
    pct_B_30 = float(100.0 * np.max(np.abs(osc_B_30)) / np.max(np.abs(osc_tot_30)))

    decomp_60 = compute_channel_ab_and_transverse(
        sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 3.0
    )
    _, osc_A_60, _ = extract_harmonics(inv_B, decomp_60["rho_uuu_A"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_B_60, _ = extract_harmonics(inv_B, decomp_60["rho_uuu_B"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_tot_60, _ = extract_harmonics(inv_B, decomp_60["rho_uuu"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    assert np.max(np.abs((osc_A_60 + osc_B_60) - osc_tot_60)) < 1e-13

    r_tot = decomp_30["r"]
    h_tot = decomp_30["h"]
    r_bg, _, _ = extract_harmonics(inv_B, r_tot, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    h_bg, _, _ = extract_harmonics(inv_B, h_tot, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    r2_h2_bg = (r_bg ** 2) + (h_bg ** 2)

    rho2_fs_conv = -r_tot * (r_tot ** 2 + h_tot ** 2) * sxxx_fs_1b
    rho2_smooth_R = -r2_h2_bg * (r_bg * decomp_30["sigma_uuu"] - h_bg * decomp_30["sigma_vuu"])

    _, osc_rho1_30, _ = extract_harmonics(inv_B, r_tot, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_rho2_fs_conv, _ = extract_harmonics(inv_B, rho2_fs_conv, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_rho2_smooth_R, _ = extract_harmonics(inv_B, rho2_smooth_R, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_sig_full_30, _ = extract_harmonics(inv_B, c2_1b, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_sig_fs_30, _ = extract_harmonics(inv_B, sxxx_fs_1b, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)

    _, invB_env, env_1_raw = extract_sliding_window_envelope(inv_B, osc_rho1_30, F=F_sdh, win_cycles=win_cycles_default)
    _, _, env_fs_conv_raw = extract_sliding_window_envelope(inv_B, osc_rho2_fs_conv, F=F_sdh, win_cycles=win_cycles_default)
    _, _, env_smooth_R_raw = extract_sliding_window_envelope(inv_B, osc_rho2_smooth_R, F=F_sdh, win_cycles=win_cycles_default)
    _, _, env_2_raw = extract_sliding_window_envelope(inv_B, osc_tot_30, F=F_sdh, win_cycles=win_cycles_default)
    _, _, env_sig_full_raw = extract_sliding_window_envelope(inv_B, osc_sig_full_30, F=F_sdh, win_cycles=win_cycles_default)
    _, _, env_sig_fs_raw = extract_sliding_window_envelope(inv_B, osc_sig_fs_30, F=F_sdh, win_cycles=win_cycles_default)

    env_1 = env_1_raw / env_1_raw[0]
    env_fs_conv = env_fs_conv_raw / env_fs_conv_raw[0]
    env_sm_norm = env_smooth_R_raw / env_smooth_R_raw[0]
    env_2 = env_2_raw / env_2_raw[0]
    env_sig_full = env_sig_full_raw / env_sig_full_raw[0]
    env_sig_fs = env_sig_fs_raw / env_sig_fs_raw[0]

    fit_1 = np.polyfit(invB_env, np.log(env_1), 1)
    fit_fs = np.polyfit(invB_env, np.log(env_fs_conv), 1)
    fit_sm = np.polyfit(invB_env, np.log(env_sm_norm), 1)
    fit_2 = np.polyfit(invB_env, np.log(env_2), 1)
    fit_sig_full = np.polyfit(invB_env, np.log(env_sig_full), 1)
    fit_sig_fs = np.polyfit(invB_env, np.log(env_sig_fs), 1)

    slope_B1 = float(-fit_1[0])
    slope_B2_fs_conv = float(-fit_fs[0])
    slope_smooth_R = float(-fit_sm[0])
    slope_B2 = float(-fit_2[0])
    slope_sig_full = float(-fit_sig_full[0])
    slope_sig_fs = float(-fit_sig_fs[0])

    shunt_grid = np.linspace(0.0, 7.5, 31)
    sxx_surf_mean = float(np.mean(sxx_1b))
    ratio_default = np.zeros_like(shunt_grid)
    ratio_min_band = np.zeros_like(shunt_grid)
    ratio_max_band = np.zeros_like(shunt_grid)
    slope1_shunt = np.zeros_like(shunt_grid)
    slope2_shunt = np.zeros_like(shunt_grid)

    protocols_all = [(3, 1.6), (3, 2.2), (4, 1.6), (4, 2.2)]
    protocol_degrees = np.array([p[0] for p in protocols_all], dtype=int)
    protocol_win_cycles = np.array([p[1] for p in protocols_all], dtype=float)
    slope1_protocols_matrix = np.zeros((len(protocols_all), len(shunt_grid)), dtype=np.float64)
    slope2_protocols_matrix = np.zeros((len(protocols_all), len(shunt_grid)), dtype=np.float64)
    ratio_protocols_matrix = np.zeros((len(protocols_all), len(shunt_grid)), dtype=np.float64)

    for idx_s, sf in enumerate(shunt_grid):
        sb0 = sf * sxx_surf_mean
        sxx_b = sb0 / (1.0 + (mu_b * B_grid) ** 2)
        sxy_b = sb0 * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)
        r1_s, r2_s, _, _ = invert_two_channel_tensors(
            sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_b, sxy_b, phi_I=np.pi / 6.0
        )
        _, o1_d4, _ = extract_harmonics(inv_B, r1_s, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
        _, o2_d4, _ = extract_harmonics(inv_B, r2_s, F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
        _, u_e, e1_d4 = extract_sliding_window_envelope(inv_B, o1_d4, F=F_sdh, win_cycles=win_cycles_default)
        _, u_e, e2_d4 = extract_sliding_window_envelope(inv_B, o2_d4, F=F_sdh, win_cycles=win_cycles_default)
        s1_d4 = float(-np.polyfit(u_e, np.log(e1_d4), 1)[0])
        s2_d4 = float(-np.polyfit(u_e, np.log(e2_d4), 1)[0])
        slope1_shunt[idx_s] = s1_d4
        slope2_shunt[idx_s] = s2_d4
        ratio_default[idx_s] = s2_d4 / s1_d4

        for idx_p, (deg_p, win_p) in enumerate(protocols_all):
            _, o1_p, _ = extract_harmonics(inv_B, r1_s, F=F_sdh, degree=deg_p, harmonics=n_harmonics_default)
            _, o2_p, _ = extract_harmonics(inv_B, r2_s, F=F_sdh, degree=deg_p, harmonics=n_harmonics_default)
            _, u_ep, e1_p = extract_sliding_window_envelope(inv_B, o1_p, F=F_sdh, win_cycles=win_p)
            _, u_ep, e2_p = extract_sliding_window_envelope(inv_B, o2_p, F=F_sdh, win_cycles=win_p)
            sp1 = float(-np.polyfit(u_ep, np.log(e1_p), 1)[0])
            sp2 = float(-np.polyfit(u_ep, np.log(e2_p), 1)[0])
            slope1_protocols_matrix[idx_p, idx_s] = sp1
            slope2_protocols_matrix[idx_p, idx_s] = sp2
            ratio_protocols_matrix[idx_p, idx_s] = sp2 / sp1

        ratio_min_band[idx_s] = np.min(ratio_protocols_matrix[:, idx_s])
        ratio_max_band[idx_s] = np.max(ratio_protocols_matrix[:, idx_s])

    # 5. Figure 4(a, b, c) arrays
    phi_map_deg = np.linspace(35.0, 85.0, 251)
    phi_map_rad = np.deg2rad(phi_map_deg)
    theta_H_rad = np.arctan2(h_tot, r_tot)
    theta_H_deg = np.rad2deg(theta_H_rad)

    chi_abs = np.hypot(c1_1b, c2_1b)
    A_rho = ((r_tot ** 2 + h_tot ** 2) ** 1.5) * chi_abs
    sigma_map_norm = np.zeros((len(phi_map_deg), len(inv_B)))
    rho2_map_norm = np.zeros((len(phi_map_deg), len(inv_B)))
    for idx_p, p_rad in enumerate(phi_map_rad):
        res_p = compute_channel_ab_and_transverse(
            sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=float(p_rad)
        )
        sigma_map_norm[idx_p, :] = res_p["sigma_uuu"] / chi_abs
        rho2_map_norm[idx_p, :] = res_p["rho_uuu"] / A_rho

    # Truthful isotropic amplitude mask: |chi| >= 0.14 * max|chi| (110 of 128 points)
    amp_mask_1b = chi_abs >= 0.14 * np.max(chi_abs)

    # Extract genuine continuous unwrapped zero-contour branches within each contiguous unmasked segment
    phi_root_dense = np.linspace(-90.0, 240.0, 6601)
    phi_root_dense_rad = np.deg2rad(phi_root_dense)
    c3_d = np.cos(3.0 * phi_root_dense_rad)
    s3_d = np.sin(3.0 * phi_root_dense_rad)

    branch_offsets_m = np.array([-1, 0, 1], dtype=int)
    node_sigma_branches_deg = np.full((len(branch_offsets_m), len(inv_B)), np.nan, dtype=np.float64)
    node_rho_branches_deg = np.full((len(branch_offsets_m), len(inv_B)), np.nan, dtype=np.float64)

    idx_true = np.where(amp_mask_1b)[0]
    splits = np.where(np.diff(idx_true) > 1)[0] + 1
    segments = np.split(idx_true, splits)
    for seg in segments:
        phi_mod60_seg = (np.rad2deg(np.arctan2(-c1_1b[seg], c2_1b[seg])) / 3.0) % 60.0
        unw_seg = np.rad2deg(np.unwrap(np.deg2rad(phi_mod60_seg * 6.0))) / 6.0
        # Shift base branch m=0 so mean of segment is near 60 deg
        m0 = np.round((60.0 - np.mean(unw_seg)) / 60.0)
        base_seg = unw_seg + 60.0 * m0
        for ib_local, ib in enumerate(seg):
            sig_p = c1_1b[ib] * c3_d + c2_1b[ib] * s3_d
            sig_vp = -c1_1b[ib] * s3_d + c2_1b[ib] * c3_d
            rho_p = -(r_tot[ib] ** 2 + h_tot[ib] ** 2) * (r_tot[ib] * sig_p - h_tot[ib] * sig_vp)
            for m_idx, m_val in enumerate(branch_offsets_m):
                targ_s = base_seg[ib_local] + 60.0 * m_val
                root_s = find_nearest_zero_crossing_deg(phi_root_dense, sig_p, target_deg=targ_s)
                root_r = find_nearest_zero_crossing_deg(phi_root_dense, rho_p, target_deg=root_s + theta_H_deg[ib] / 3.0)
                node_sigma_branches_deg[m_idx, ib] = root_s
                node_rho_branches_deg[m_idx, ib] = root_r

    # Also store principal branch m=0 nearest 60 deg for reference
    phi_node_sigma_deg = node_sigma_branches_deg[1, :].copy()
    phi_node_rho_deg = node_rho_branches_deg[1, :].copy()

    # Figure 4(b) numerical root extraction across 4 shunt regimes
    phi_root_grid_deg = np.linspace(0.0, 180.0, 1801)
    phi_root_grid_rad = np.deg2rad(phi_root_grid_deg)
    c3_grid = np.cos(3.0 * phi_root_grid_rad)
    s3_grid = np.sin(3.0 * phi_root_grid_rad)

    shunt_factors_4b = np.array([0.0, 1.0, 3.5, 7.0], dtype=np.float64)
    shunt_offsets_4b = np.array([0, 2, 4, 1], dtype=int)
    max_root_residual_deg = 0.0
    plotted_theta_H_deg = []
    plotted_shift_num_deg = []
    plotted_shunt_factor = []
    plotted_field_index = []

    for sf_val, offset_idx in zip(shunt_factors_4b, shunt_offsets_4b):
        sb0 = sf_val * sxx_surf_mean
        sxx_b = sb0 / (1.0 + (mu_b * B_grid) ** 2)
        sxy_b = sb0 * (mu_b * B_grid) / (1.0 + (mu_b * B_grid) ** 2)
        res_s = compute_channel_ab_and_transverse(
            sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_b, sxy_b, phi_I=np.pi / 3.0
        )
        th_H_s = np.rad2deg(np.arctan2(res_s["h"], res_s["r"]))
        valid_indices = np.where(amp_mask_1b)[0][offset_idx::6]
        for idx_b in valid_indices:
            sig_prof = c1_1b[idx_b] * c3_grid + c2_1b[idx_b] * s3_grid
            sig_v_prof = -c1_1b[idx_b] * s3_grid + c2_1b[idx_b] * c3_grid
            r_b = res_s["r"][idx_b]
            h_b = res_s["h"][idx_b]
            rho_prof = -(r_b ** 2 + h_b ** 2) * (r_b * sig_prof - h_b * sig_v_prof)

            root_sig = find_nearest_zero_crossing_deg(phi_root_grid_deg, sig_prof, target_deg=60.0)
            root_rho = find_nearest_zero_crossing_deg(phi_root_grid_deg, rho_prof, target_deg=root_sig + th_H_s[idx_b] / 3.0)
            dphi_num = float(wrap_mod60_signed(np.array([root_rho - root_sig]))[0])
            res_err = abs(dphi_num - th_H_s[idx_b] / 3.0)
            max_root_residual_deg = max(max_root_residual_deg, res_err)
            plotted_theta_H_deg.append(float(th_H_s[idx_b]))
            plotted_shift_num_deg.append(dphi_num)
            plotted_shunt_factor.append(float(sf_val))
            plotted_field_index.append(int(idx_b))

    assert max_root_residual_deg < 1e-6

    # Figure 4(c) fixed-60 deg longitudinal vs transverse oscillations
    res_60 = compute_channel_ab_and_transverse(
        sxx_1b, sxy_1b, c1_1b, c2_1b, sxx_bulk_1b, sxy_bulk_1b, phi_I=np.pi / 3.0
    )
    _, osc_uu_60, _ = extract_harmonics(inv_B, res_60["rho_uuu"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    _, osc_vu_60, _ = extract_harmonics(inv_B, res_60["rho_vuu"], F=F_sdh, degree=poly_deg_default, harmonics=n_harmonics_default)
    err_vu60_uu30 = float(np.max(np.abs(osc_vu_60 + osc_tot_30)))
    assert err_vu60_uu30 < 1e-13
    max_vu_60 = float(np.max(np.abs(osc_vu_60)))
    max_uu_60 = float(np.max(np.abs(osc_uu_60)))

    np.savez(
        archive_path,
        # Provenance & numerical configuration metadata
        meta_sha256_verify_script=sha_verify,
        meta_sha256_upstream_npz=sha_upstream,
        meta_sha256_generator_script=sha_generator,
        meta_vF=vF,
        meta_lambda_w=lambda_w,
        meta_N_max=N_max,
        meta_EF_meV=EF_meV,
        meta_mu_J=mu_J,
        meta_eta_J=eta_J,
        meta_eta_meV=eta_meV,
        meta_T_base=T_base,
        meta_F_sdh=F_sdh,
        meta_poly_degree=poly_deg_default,
        meta_win_cycles=win_cycles_default,
        meta_n_harmonics=n_harmonics_default,
        meta_env_norm_index=0,
        meta_fit_invB_min=float(invB_env[0]),
        meta_fit_invB_max=float(invB_env[-1]),
        meta_n_quad_fs=n_quad_fs,
        meta_n_quad_sea=n_quad_sea,
        meta_kT_cutoff=kT_cutoff,
        meta_n_matsubara=n_matsubara,
        meta_mu_b=mu_b,
        meta_sigma_b0=sigma_b0,
        meta_w_phys=w_phys,
        meta_w_vis=w_vis,
        # Figure 1 data
        fig1a_phi_dense=phi_dense,
        fig1a_kx0=kx0,
        fig1a_ky0=ky0,
        fig1a_m_orb_norm=m_orb_norm,
        fig1a_u_kx=u_kx,
        inv_B=inv_B,
        B_grid=B_grid,
        sxx_pos_1b=sxx_1b,
        sxy_pos_1b=sxy_1b,
        c1_pos_1b=c1_1b,
        c2_pos_1b=c2_1b,
        sxxx_fs_1b=sxxx_fs_1b,
        sxxx_sea_1b=sxxx_sea_1b,
        sxx_bulk_1b=sxx_bulk_1b,
        sxy_bulk_1b=sxy_bulk_1b,
        c2_zero_1b=c2_zero_1b,
        # Figure 2 data
        sxx_neg_1b=sxx_neg_1b,
        sxy_neg_1b=sxy_neg_1b,
        c1_neg_1b=c1_neg_1b,
        c2_neg_1b=c2_neg_1b,
        dos_pos_1b=dos_pos_1b,
        dos_neg_1b=dos_neg_1b,
        max_eval_diff_1b=max_eval_diff_1b,
        evals_pos_1b=evals_pos_1b,
        evals_neg_1b=evals_neg_1b,
        lam_sweep=lam_sweep,
        sxx_lam_sweep=sxx_lam_sweep,
        c2_lam_sweep=c2_lam_sweep,
        osc_rho2_30=osc_rho2_30,
        osc_rho2_60=osc_rho2_60,
        osc_rho2_90=osc_rho2_90,
        ratio_60_30_pct=ratio_60_30_pct,
        phi_deg_grid=phi_deg_grid,
        s1_phi=s1_phi,
        s2_phi=s2_phi,
        A_6p8=A_6p8,
        B_6p8=B_6p8,
        node_6p8=node_6p8,
        lin_p_pct=lin_p_pct,
        lin_n_pct=lin_n_pct,
        osc2_p=osc2_p,
        osc2_n=osc2_n,
        # Figure 3 data
        osc_A_30=osc_A_30,
        osc_B_30=osc_B_30,
        osc_tot_30=osc_tot_30,
        pct_B_30=pct_B_30,
        osc_A_60=osc_A_60,
        osc_B_60=osc_B_60,
        osc_tot_60=osc_tot_60,
        invB_env=invB_env,
        env_1=env_1,
        env_fs_conv=env_fs_conv,
        env_smooth_R=env_sm_norm,
        env_2=env_2,
        env_sig_full=env_sig_full,
        env_sig_fs=env_sig_fs,
        osc_sig_full_30=osc_sig_full_30,
        osc_sig_fs_30=osc_sig_fs_30,
        slope_B1=slope_B1,
        slope_B2_fs_conv=slope_B2_fs_conv,
        slope_smooth_R=slope_smooth_R,
        slope_B2=slope_B2,
        slope_sig_full=slope_sig_full,
        slope_sig_fs=slope_sig_fs,
        shunt_grid=shunt_grid,
        slope1_shunt=slope1_shunt,
        slope2_shunt=slope2_shunt,
        ratio_default=ratio_default,
        ratio_min_band=ratio_min_band,
        ratio_max_band=ratio_max_band,
        protocol_degrees=protocol_degrees,
        protocol_win_cycles=protocol_win_cycles,
        slope1_protocols_matrix=slope1_protocols_matrix,
        slope2_protocols_matrix=slope2_protocols_matrix,
        ratio_protocols_matrix=ratio_protocols_matrix,
        # Figure 4 data
        phi_map_deg=phi_map_deg,
        sigma_map_norm=sigma_map_norm,
        rho2_map_norm=rho2_map_norm,
        phi_node_sigma_deg=phi_node_sigma_deg,
        phi_node_rho_deg=phi_node_rho_deg,
        node_sigma_branches_deg=node_sigma_branches_deg,
        node_rho_branches_deg=node_rho_branches_deg,
        amp_mask_1b=amp_mask_1b,
        theta_H_deg=theta_H_deg,
        shunt_factors_4b=shunt_factors_4b,
        shunt_offsets_4b=shunt_offsets_4b,
        plotted_theta_H_deg=np.array(plotted_theta_H_deg, dtype=np.float64),
        plotted_shift_num_deg=np.array(plotted_shift_num_deg, dtype=np.float64),
        plotted_shunt_factor=np.array(plotted_shunt_factor, dtype=np.float64),
        plotted_field_index=np.array(plotted_field_index, dtype=int),
        max_root_residual_deg=max_root_residual_deg,
        osc_uu_60=osc_uu_60,
        osc_vu_60=osc_vu_60,
        max_vu_60=max_vu_60,
        max_uu_60=max_uu_60,
    )
    print("Saved self-contained data/fig2_alpha_sn_decay_cache.npz successfully.")
    return archive_path


def render_figures_from_archive(archive_path: str, out_dir: str) -> None:
    """
    Render all 4 PRL main-text figures strictly from `data/fig2_alpha_sn_decay_cache.npz`
    with zero external file dependencies.
    """
    arc = np.load(archive_path)
    inv_B = arc["inv_B"]

    # =========================================================================
    # FIGURE 1: Purely Orbital Mechanism of NQO (g_z = 0) — 2-Panel Layout (a)+(b)
    # =========================================================================
    fig1 = plt.figure(figsize=(7.0, 2.74), dpi=600)
    fig1.patch.set_facecolor("#FFFFFF")
    gs1 = gridspec.GridSpec(
        1, 2, left=0.068, right=0.990, bottom=0.18, top=0.91,
        wspace=0.15, width_ratios=[1.02, 1.98]
    )

    # --- Fig 1(a): Momentum-space contour & odd orbital magnetic moment ---
    ax1a = fig1.add_subplot(gs1[0, 0])
    ax1a.set_facecolor("#FFFFFF")
    ax1a.set_aspect("equal")
    add_panel_label(ax1a, "(a)", x=-0.22, y=1.02)

    kx0 = arc["fig1a_kx0"]
    ky0 = arc["fig1a_ky0"]
    m_orb_norm = arc["fig1a_m_orb_norm"]
    u_kx = float(arc["fig1a_u_kx"])

    ax1a.axhline(0, color="#CBD5E1", lw=0.6, zorder=1)
    ax1a.axvline(0, color="#CBD5E1", lw=0.6, zorder=1)
    for ang_deg in [30, 90, 150]:
        rad = np.deg2rad(ang_deg)
        ax1a.plot([-1.30 * np.cos(rad), 1.30 * np.cos(rad)],
                  [-1.30 * np.sin(rad), 1.30 * np.sin(rad)],
                  color="#E2E8F0", lw=0.6, ls="--", zorder=1)

    ax1a.text(1.36, -0.34, r"$\bar{\Gamma}\bar{K}$", fontsize=8.0, color="#334155", ha="center", va="center")
    ax1a.text(1.12, 0.88, r"$\bar{\Gamma}\bar{M}$", fontsize=8.0, color="#334155", ha="center", va="center")

    ax1a.plot(kx0, ky0, color="#334155", lw=2.8, zorder=3)
    pts = np.array([kx0, ky0]).T.reshape(-1, 1, 2)
    segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segments, cmap="RdBu_r", norm=plt.Normalize(-1.0, 1.0), linewidth=2.1, zorder=4)
    lc.set_array(0.5 * (m_orb_norm[:-1] + m_orb_norm[1:]))
    ax1a.add_collection(lc)

    cbar1a = fig1.colorbar(lc, ax=ax1a, orientation="horizontal", fraction=0.055, pad=0.25, ticks=[-1.0, 0.0, 1.0])
    cbar1a.set_label(r"$m_{\mathrm{orb},z}(\mathbf{k})/m_{\max}$", fontsize=8.2, labelpad=2.0)
    cbar1a.ax.tick_params(labelsize=8.0, pad=1.5)

    ax1a.scatter([u_kx, -u_kx], [0.0, 0.0], color=["#991B1B", "#1E3A8A"], s=16, zorder=6)
    ax1a.annotate(
        "", xy=(u_kx + 0.50, 0.0), xytext=(u_kx + 0.03, 0.0),
        arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.16", color="#B91C1C", lw=1.25),
        zorder=6,
    )
    ax1a.text(1.36, 0.22, r"$\mathbf{v}(\mathbf{k})$", fontsize=8.2, fontweight="bold", ha="center", va="bottom", color="#B91C1C")

    ax1a.annotate(
        "", xy=(-u_kx - 0.50, 0.0), xytext=(-u_kx - 0.03, 0.0),
        arrowprops=dict(arrowstyle="->,head_width=0.16,head_length=0.16", color="#1D4ED8", lw=1.25),
        zorder=6,
    )
    ax1a.text(-1.36, 0.22, r"$\mathbf{v}(-\mathbf{k})$", fontsize=8.2, fontweight="bold", ha="center", va="bottom", color="#1D4ED8")

    ax1a.set_xlim(-1.82, 1.82)
    ax1a.set_ylim(-1.48, 1.48)
    ax1a.set_xticks([-1.0, 0.0, 1.0])
    ax1a.set_yticks([-1.0, 0.0, 1.0])
    ax1a.set_xlabel(r"$k_x / k_F$", labelpad=2.0)
    ax1a.set_ylabel(r"$k_y / k_F$", labelpad=1.0)

    # --- Fig 1(b): Clean 2-Zone Microscopic Diagram ---
    # Left Zone (x in [0.0, 11.2]): Spin-locked oscillator ladder offset -> |W_up| != |W_down| => W_{n,n+3} != 0
    # Right Zone (x in [11.2, 20.0]): Three-step quantum loop closure for sigma^{(2)} (Delta n_loop = 0)
    ax1b = fig1.add_subplot(gs1[0, 1])
    ax1b.set_xlim(0.0, 20.0)
    ax1b.set_ylim(0.0, 10.2)
    ax1b.axis("off")
    add_panel_label(ax1b, "(b)", x=-0.02, y=1.02)

    # Single vertical dashed divider between the two conceptual stages
    ax1b.plot([11.20, 11.20], [0.4, 9.8], color="#CBD5E1", lw=0.85, ls="--")

    # ---- LEFT ZONE: Spin-Locked Oscillator Ladders (m = n-1 .. n+3) & |W_up| != |W_down| ----
    ax1b.text(5.60, 9.55, r"$\hat{H}_w:\ |W_\uparrow|\neq |W_\downarrow|$",
              fontsize=8.4, fontweight="bold", color="#5B21B6", ha="center", va="center")

    x_up_l, x_up_r, x_up_c = 1.85, 3.85, 2.85
    x_dn_l, x_dn_r, x_dn_c = 7.35, 9.35, 8.35

    ax1b.text(x_up_c, 8.55, r"$|\uparrow\rangle$", fontsize=8.5, fontweight="bold",
              color="#991B1B", ha="center", va="center")
    ax1b.text(x_dn_c, 8.55, r"$|\downarrow\rangle$", fontsize=8.5, fontweight="bold",
              color="#1E40AF", ha="center", va="center")

    y_rungs = [1.10, 2.75, 4.40, 6.05, 7.70]
    lbl_rungs = [r"$n-1$", r"$n$", r"$n+1$", r"$n+2$", r"$n+3$"]
    for idx_r, (yr, lr) in enumerate(zip(y_rungs, lbl_rungs)):
        ax1b.text(1.50, yr, lr, fontsize=8.0, color="#334155", ha="right", va="center")
        # Subtle full-width reference guide across both columns so ladder alignment is effortless
        ax1b.plot([x_up_l, x_dn_r], [yr, yr], color="#E2E8F0", lw=0.65, ls=":", zorder=1)

        # Spin-up rung (active at n-1 and n+2)
        active_up = idx_r in (0, 3)
        ax1b.plot([x_up_l, x_up_r], [yr, yr],
                  color="#DC2626" if active_up else "#CBD5E1",
                  lw=2.5 if active_up else 1.1, solid_capstyle="round", zorder=3)
        # Spin-down rung (active at n and n+3)
        active_dn = idx_r in (1, 4)
        ax1b.plot([x_dn_l, x_dn_r], [yr, yr],
                  color="#2563EB" if active_dn else "#CBD5E1",
                  lw=2.5 if active_dn else 1.1, solid_capstyle="round", zorder=3)

    # Diagonal dashed connectors in the wide central corridor [3.85, 7.35]
    # showing the 1-rung offset pairing of |n> and |n+3> using compact notation
    ax1b.plot([x_up_r + 0.08, x_dn_l - 0.08], [1.10, 2.75], color="#475569", lw=1.3, ls="--", zorder=2)
    ax1b.text(5.60, 1.925, r"$|n\rangle$", fontsize=8.2, fontweight="bold", color="#0F172A",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#94A3B8", lw=0.75), zorder=5)

    ax1b.plot([x_up_r + 0.08, x_dn_l - 0.08], [6.05, 7.70], color="#475569", lw=1.3, ls="--", zorder=2)
    ax1b.text(5.60, 6.875, r"$|n+3\rangle$", fontsize=8.2, fontweight="bold", color="#0F172A",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#94A3B8", lw=0.75), zorder=5)

    # Clean vertical Delta m = +3 warping transitions labeled with compact symbols +W_up and -W_down
    # positioned at the exact midpoint between rungs so no text crosses a horizontal rung
    ax1b.annotate("", xy=(x_up_c, 5.91), xytext=(x_up_c, 1.24),
                  arrowprops=dict(arrowstyle="<->,head_width=0.15,head_length=0.15", color="#DC2626", lw=1.35),
                  zorder=4)
    ax1b.text(x_up_c, 3.575, r"$+W_\uparrow$", fontsize=8.3, fontweight="bold", color="#991B1B",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.95), zorder=5)

    ax1b.annotate("", xy=(x_dn_c, 7.56), xytext=(x_dn_c, 2.89),
                  arrowprops=dict(arrowstyle="<->,head_width=0.15,head_length=0.15", color="#2563EB", lw=1.35),
                  zorder=4)
    ax1b.text(x_dn_c, 5.225, r"$-W_\downarrow$", fontsize=8.3, fontweight="bold", color="#1E40AF",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.95), zorder=5)

    # ---- RIGHT ZONE: Closed Nonlinear Quantum Loop for sigma^{(2)} ----
    ax1b.text(16.00, 9.55, r"$\sigma^{(2)}\ \mathrm{loop}\ (\Delta n_{\mathrm{loop}}=0)$",
              fontsize=8.3, fontweight="bold", color="#0F172A", ha="center", va="center")

    y_ll = [1.10, 3.30, 5.50, 7.70]
    lbl_ll = [r"$|n\rangle$", r"$|n+1\rangle$", r"$|n+2\rangle$", r"$|n+3\rangle$"]
    x_spine = 14.85
    for y_l, l_str in zip(y_ll, lbl_ll):
        ax1b.text(13.85, y_l, l_str, fontsize=8.0, color="#0F172A", ha="right", va="center")
        ax1b.plot([14.10, 18.45], [y_l, y_l], color="#CBD5E1", lw=1.1, solid_capstyle="round", zorder=2)
        ax1b.scatter([x_spine], [y_l], color="#0F172A", s=18, zorder=6)

    # Three upward Delta n = +1 steps via Dirac velocity v_0 along the spine
    for k_step in range(3):
        y_bot = y_ll[k_step] + 0.16
        y_top = y_ll[k_step + 1] - 0.16
        ax1b.annotate("", xy=(x_spine, y_top), xytext=(x_spine, y_bot),
                      arrowprops=dict(arrowstyle="->,head_width=0.15,head_length=0.15", color="#0F172A", lw=1.3),
                      zorder=4)
        ax1b.text(x_spine, 0.5 * (y_bot + y_top), r"$\hat{v}_0$", fontsize=8.2, color="#0F172A",
                  ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.95), zorder=5)

    # Inner closed loop: Warping velocity vertex v_w (Delta n = -2 from |n+2> back to |n>)
    ax1b.annotate(
        "", xy=(x_spine + 0.14, y_ll[0] + 0.08), xytext=(x_spine + 0.14, y_ll[2] - 0.08),
        arrowprops=dict(
            arrowstyle="->,head_width=0.16,head_length=0.16",
            color="#059669", lw=1.45,
            connectionstyle="arc3,rad=-0.48",
        ),
        zorder=4,
    )
    ax1b.text(15.96, 2.55, r"$\hat{v}_w$", fontsize=8.3, fontweight="bold", color="#047857",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.95), zorder=5)

    # Outer closed loop: Warping hybridization H_w (Delta n = -3 from |n+3> back to |n>)
    ax1b.annotate(
        "", xy=(x_spine + 0.18, y_ll[0] - 0.02), xytext=(x_spine + 0.14, y_ll[3] - 0.06),
        arrowprops=dict(
            arrowstyle="->,head_width=0.16,head_length=0.16",
            color="#7C3AED", lw=1.45, ls="--",
            connectionstyle="arc3,rad=-0.58",
        ),
        zorder=4,
    )
    ax1b.text(17.52, 4.40, r"$\hat{H}_w$", fontsize=8.3, fontweight="bold", color="#5B21B6",
              ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.95), zorder=5)

    fig1.savefig(os.path.join(out_dir, "prl_fig1_orbital_mechanism.png"), dpi=600)
    fig1.savefig(os.path.join(out_dir, "prl_fig1_orbital_mechanism.pdf"))
    plt.close(fig1)
    print("Saved APS-compliant prl_fig1_orbital_mechanism.png and .pdf")

    # =========================================================================
    # FIGURE 2: Threefold Symmetry & Isospectral Beyond-DOS Proof
    # =========================================================================
    fig2 = plt.figure(figsize=(7.0, 2.62), dpi=600)
    fig2.patch.set_facecolor("#FFFFFF")
    gs2 = gridspec.GridSpec(1, 3, left=0.072, right=0.988, bottom=0.19, top=0.90, wspace=0.34)

    # --- Fig 2(a) ---
    ax2a = fig2.add_subplot(gs2[0, 0])
    ax2a.set_facecolor("#FFFFFF")
    add_panel_label(ax2a, "(a)", x=-0.23, y=1.02)

    osc_rho2_30 = arc["osc_rho2_30"]
    osc_rho2_60 = arc["osc_rho2_60"]
    osc_rho2_90 = arc["osc_rho2_90"]

    offset_step = 4.2
    for off_val in [offset_step, 0.0, -offset_step]:
        ax2a.axhline(off_val, color="#CBD5E1", lw=0.6, ls=":", zorder=1)

    ax2a.plot(inv_B, osc_rho2_30 + offset_step, color="#DC2626", lw=1.35, ls="-",
              label=r"$30^\circ$")
    ax2a.plot(inv_B, osc_rho2_60, color="#059669", lw=1.35, ls="-.",
              label=r"$60^\circ$")
    ax2a.plot(inv_B, osc_rho2_90 - offset_step, color="#1D4ED8", lw=1.35, ls="--",
              label=r"$90^\circ$")

    ax2a.set_xlim(0.074, 0.238)
    ax2a.set_ylim(-7.0, 10.2)
    ax2a.set_yticks([-4, 0, 4, 8])
    ax2a.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$")
    ax2a.set_ylabel(r"$\Delta\rho_{uuu}^{(2)}\ (\mathrm{V\,m/A^2})$", labelpad=1.5)
    ax2a.legend(loc="upper right", ncol=3, fontsize=8.0, frameon=False, handlelength=1.1, columnspacing=0.5)

    # --- Fig 2(b) ---
    ax2b = fig2.add_subplot(gs2[0, 1])
    ax2b.set_facecolor("#FFFFFF")
    add_panel_label(ax2b, "(b)", x=-0.23, y=1.02)

    phi_deg_grid = arc["phi_deg_grid"]
    s1_phi = arc["s1_phi"]
    s2_phi = arc["s2_phi"]
    A_6p8 = float(arc["A_6p8"])
    B_6p8 = float(arc["B_6p8"])
    chi_amp_6p8 = float(np.hypot(A_6p8, B_6p8))
    node_6p8 = float(arc["node_6p8"])

    phi_fine_deg = np.linspace(0.0, 120.0, 361)
    phi_fine_rad = np.deg2rad(phi_fine_deg)
    s2_uuu_norm = (A_6p8 * np.cos(3.0 * phi_fine_rad) + B_6p8 * np.sin(3.0 * phi_fine_rad)) / chi_amp_6p8
    s2_vuu_norm = (-A_6p8 * np.sin(3.0 * phi_fine_rad) + B_6p8 * np.cos(3.0 * phi_fine_rad)) / chi_amp_6p8

    mask_120 = phi_deg_grid <= 120.0
    s1_norm_pts = s1_phi[mask_120] / np.mean(s1_phi)

    ax2b.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax2b.plot(phi_fine_deg, np.ones_like(phi_fine_deg), color="#0F172A", lw=1.1, ls="--",
              label=r"$\sigma_{uu}^{(1)}$")
    ax2b.scatter(phi_deg_grid[mask_120], s1_norm_pts, facecolors="none", edgecolors="#0F172A",
                 s=16, lw=0.75, zorder=4)

    ax2b.plot(phi_fine_deg, s2_uuu_norm, color="#DC2626", lw=1.35,
              label=r"$\sigma_{uuu}^{(2)}$")
    ax2b.scatter(phi_deg_grid[mask_120], s2_phi[mask_120] / chi_amp_6p8, color="#DC2626", s=16, zorder=5)

    ax2b.plot(phi_fine_deg, s2_vuu_norm, color="#2563EB", lw=1.35, ls="-.",
              label=r"$\sigma_{vuu}^{(2)}$")

    # Vertical guide terminated cleanly at y = 1.05 below the legend
    ax2b.plot([node_6p8, node_6p8], [-1.15, 1.05], color="#059669", lw=1.05, ls=":", zorder=3)
    ax2b.scatter([node_6p8, node_6p8], [0.0, 1.0], color="#059669", s=22, zorder=6)

    ax2b.set_xlim(-4.0, 124.0)
    ax2b.set_ylim(-1.25, 1.82)
    ax2b.set_yticks([-1.0, 0.0, 1.0])
    ax2b.set_xticks([0, 30, 60, 90, 120])
    ax2b.set_xlabel(r"$\phi\ (\mathrm{deg})$")
    ax2b.set_ylabel(r"Normalized Conductivity", labelpad=1.5)
    ax2b.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=False, handlelength=1.1, columnspacing=0.5)

    # --- Fig 2(c) ---
    gs2c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs2[0, 2], height_ratios=[1.0, 1.08], hspace=0.14)
    ax2c_top = fig2.add_subplot(gs2c[0, 0])
    ax2c_bot = fig2.add_subplot(gs2c[1, 0])
    ax2c_top.set_facecolor("#FFFFFF")
    ax2c_bot.set_facecolor("#FFFFFF")
    add_panel_label(ax2c_top, "(c)", x=-0.24, y=1.05)

    lin_p_pct = arc["lin_p_pct"]
    lin_n_pct = arc["lin_n_pct"]
    osc2_p = arc["osc2_p"]
    osc2_n = arc["osc2_n"]

    ax2c_top.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax2c_top.plot(inv_B, lin_p_pct, color="#DC2626", lw=1.35, ls="-", label=r"$+\lambda_w$")
    ax2c_top.plot(inv_B, lin_n_pct, color="#2563EB", lw=1.3, ls="--", label=r"$-\lambda_w$")
    ax2c_top.set_xlim(0.074, 0.238)
    ax2c_top.set_ylim(-28.0, 26.0)
    ax2c_top.set_yticks([-20, 0, 20])
    ax2c_top.set_xticklabels([])
    ax2c_top.set_ylabel(r"$\Delta\rho_{xx}^{(1)}/\rho_{\mathrm{bg}}^{(1)}\ (\%)$", fontsize=8.2, labelpad=1.2)
    ax2c_top.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=False, handlelength=1.2, columnspacing=0.6)

    ax2c_bot.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax2c_bot.plot(inv_B, osc2_p, color="#DC2626", lw=1.35, ls="-", label=r"$+\lambda_w$")
    ax2c_bot.plot(inv_B, osc2_n, color="#2563EB", lw=1.3, ls="--", label=r"$-\lambda_w$")
    ax2c_bot.set_xlim(0.074, 0.238)
    ax2c_bot.set_ylim(-2.6, 2.6)
    ax2c_bot.set_yticks([-2, 0, 2])
    ax2c_bot.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$")
    ax2c_bot.set_ylabel(r"$\Delta\rho_{uuu}^{(2)}\ (\mathrm{V\,m/A^2})$", fontsize=8.2, labelpad=1.2)

    fig2.savefig(os.path.join(out_dir, "prl_fig2_beyond_dos_isospectral.png"), dpi=600)
    fig2.savefig(os.path.join(out_dir, "prl_fig2_beyond_dos_isospectral.pdf"))
    plt.close(fig2)
    print("Saved APS-compliant prl_fig2_beyond_dos_isospectral.png and .pdf")

    # =========================================================================
    # FIGURE 3: Tensor Conversion Channels & 1/B Envelope Decay Hierarchy
    # =========================================================================
    fig3 = plt.figure(figsize=(7.0, 2.62), dpi=600)
    fig3.patch.set_facecolor("#FFFFFF")
    gs3 = gridspec.GridSpec(1, 3, left=0.072, right=0.988, bottom=0.19, top=0.90, wspace=0.33)

    # --- Fig 3(a) ---
    gs3a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs3[0, 0], height_ratios=[1.05, 1.0], hspace=0.14)
    ax3a_top = fig3.add_subplot(gs3a[0, 0])
    ax3a_bot = fig3.add_subplot(gs3a[1, 0])
    ax3a_top.set_facecolor("#FFFFFF")
    ax3a_bot.set_facecolor("#FFFFFF")
    add_panel_label(ax3a_top, "(a)", x=-0.24, y=1.05)

    osc_tot_30 = arc["osc_tot_30"]
    osc_A_30 = arc["osc_A_30"]
    osc_B_30 = arc["osc_B_30"]
    osc_tot_60 = arc["osc_tot_60"]
    osc_A_60 = arc["osc_A_60"]
    osc_B_60 = arc["osc_B_60"]

    ax3a_top.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax3a_top.plot(inv_B, osc_tot_30, color="#DC2626", lw=1.35, label=r"Total")
    ax3a_top.plot(inv_B, osc_A_30, color="#2563EB", lw=1.2, ls="--", label=r"$\Delta\rho_A^{(2)}$")
    ax3a_top.plot(inv_B, osc_B_30, color="#059669", lw=1.2, ls="-.", label=r"$\Delta\rho_B^{(2)}$")
    ax3a_top.text(0.96, 0.10, r"$30^\circ$", transform=ax3a_top.transAxes,
                  fontsize=8.0, ha="right", va="bottom", color="#0F172A")
    ax3a_top.set_xlim(0.074, 0.238)
    ax3a_top.set_ylim(-2.6, 4.4)
    ax3a_top.set_yticks([-2, 0, 2])
    ax3a_top.set_xticklabels([])
    ax3a_top.set_ylabel(r"$\Delta\rho_{uuu}^{(2)}$", fontsize=8.4, labelpad=1.2)
    ax3a_top.legend(loc="upper right", ncol=3, fontsize=8.0, frameon=False, handlelength=1.0, columnspacing=0.45)

    ax3a_bot.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax3a_bot.plot(inv_B, osc_tot_60, color="#DC2626", lw=1.35)
    ax3a_bot.plot(inv_B, osc_A_60, color="#2563EB", lw=1.2, ls="--")
    ax3a_bot.plot(inv_B, osc_B_60, color="#059669", lw=1.25, ls="-.")
    ax3a_bot.text(0.96, 0.72, r"$60^\circ$", transform=ax3a_bot.transAxes,
                  fontsize=8.0, ha="right", va="bottom", color="#0F172A")
    ax3a_bot.set_xlim(0.074, 0.238)
    ax3a_bot.set_ylim(-0.48, 0.54)
    ax3a_bot.set_yticks([-0.3, 0.0, 0.3])
    ax3a_bot.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$")
    ax3a_bot.set_ylabel(r"$(\mathrm{V\,m/A^2})$", fontsize=8.2, labelpad=1.2)

    # --- Fig 3(b): All 5 envelopes with staggered hollow/filled markers ---
    ax3b = fig3.add_subplot(gs3[0, 1])
    ax3b.set_facecolor("#FFFFFF")
    add_panel_label(ax3b, "(b)", x=-0.23, y=1.02)

    invB_env = arc["invB_env"]
    env_1 = arc["env_1"]
    env_fs_conv = arc["env_fs_conv"]
    env_sm_norm = arc["env_smooth_R"]
    env_2 = arc["env_2"]
    env_sig_full = arc["env_sig_full"]

    fit_1 = np.polyfit(invB_env, np.log(env_1), 1)
    fit_2 = np.polyfit(invB_env, np.log(env_2), 1)
    fit_sig = np.polyfit(invB_env, np.log(env_sig_full), 1)
    u_line = np.linspace(invB_env[0], invB_env[-1], 100)
    ax3b.semilogy(u_line, np.exp(np.polyval(fit_sig, u_line)), color="#7C3AED", lw=0.7, ls=":", alpha=0.65)
    ax3b.semilogy(u_line, np.exp(np.polyval(fit_2, u_line)), color="#DC2626", lw=0.7, ls=":", alpha=0.65)
    ax3b.semilogy(u_line, np.exp(np.polyval(fit_1, u_line)), color="#1D4ED8", lw=0.7, ls=":", alpha=0.65)

    ax3b.semilogy(invB_env, env_sig_full, "^--", color="#7C3AED", mfc="none", mew=0.9, ms=3.8, lw=1.15,
                  markevery=(0, 2), label=r"$\Delta\sigma_{uuu}^{(2)}$")
    ax3b.semilogy(invB_env, env_2, "s-", color="#DC2626", mfc="#DC2626", ms=3.2, lw=1.3,
                  markevery=(1, 2), label=r"$\Delta\rho_{uuu}^{(2)}$")
    ax3b.semilogy(invB_env, env_sm_norm, "v-.", color="#059669", mfc="none", mew=0.95, ms=3.8, lw=1.15,
                  markevery=(0, 2), label=r"Smooth $\bar{R}$")
    ax3b.semilogy(invB_env, env_fs_conv, "D--", color="#D97706", mfc="none", mew=0.9, ms=3.4, lw=1.15,
                  markevery=(1, 2), label=r"Pure $\mathcal{X}$")
    ax3b.semilogy(invB_env, env_1, "o-", color="#1D4ED8", mfc="#1D4ED8", ms=3.2, lw=1.25,
                  markevery=(0, 2), label=r"$\Delta\rho_{xx}^{(1)}$")

    ax3b.set_xlim(0.098, 0.214)
    ax3b.set_ylim(0.011, 2.35)
    ax3b.set_yticks([0.01, 0.1, 1.0])
    ax3b.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$")
    ax3b.set_ylabel(r"Normalized Envelope", labelpad=1.2)
    ax3b.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=False, handlelength=1.2,
                columnspacing=0.55, labelspacing=0.2)

    # --- Fig 3(c) ---
    ax3c = fig3.add_subplot(gs3[0, 2])
    ax3c.set_facecolor("#FFFFFF")
    add_panel_label(ax3c, "(c)", x=-0.23, y=1.02)

    shunt_grid = arc["shunt_grid"]
    ratio_default = arc["ratio_default"]
    ratio_min_band = arc["ratio_min_band"]
    ratio_max_band = arc["ratio_max_band"]
    slope_B1 = float(arc["slope_B1"])
    slope_B2 = float(arc["slope_B2"])

    exp_ratio = 21.3 / 36.5
    ax3c.axhline(1.0, color="#64748B", lw=0.85, ls="--", label=r"Ratio $=1$")
    ax3c.axhline(exp_ratio, color="#DC2626", lw=1.0, ls=":", label=r"Exp.")
    ax3c.fill_between(shunt_grid, ratio_min_band, ratio_max_band, color="#93C5FD", alpha=0.45,
                      label=r"Range")
    ax3c.plot(shunt_grid, ratio_default, "o-", color="#1D4ED8", ms=2.4, lw=1.3,
              label=r"Theory")
    ax3c.scatter([3.5], [slope_B2 / slope_B1], color="#DC2626", s=32, zorder=6,
                 label=r"$3.5\times$")

    ax3c.set_xlim(-0.2, 7.7)
    ax3c.set_ylim(0.42, 1.56)
    ax3c.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax3c.set_xlabel(r"$\sigma_{b,0} / \langle\sigma_{xx,\mathrm{surf}}^{(1)}\rangle_B$")
    ax3c.set_ylabel(r"$\Lambda_B^{(2)} / \Lambda_B^{(1)}$", labelpad=1.5)
    ax3c.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=False, handlelength=1.1,
                columnspacing=0.5, labelspacing=0.2)

    fig3.savefig(os.path.join(out_dir, "prl_fig3_hall_cascade_decay.png"), dpi=600)
    fig3.savefig(os.path.join(out_dir, "prl_fig3_hall_cascade_decay.pdf"))
    plt.close(fig3)
    print("Saved APS-compliant prl_fig3_hall_cascade_decay.png and .pdf")

    # =========================================================================
    # FIGURE 4: Nodal Hall-Angle Rotation & Transverse NQO at Fixed 60 deg
    # =========================================================================
    fig4 = plt.figure(figsize=(7.0, 2.68), dpi=600)
    fig4.patch.set_facecolor("#FFFFFF")
    gs4 = gridspec.GridSpec(1, 3, left=0.072, right=0.988, bottom=0.19, top=0.86, wspace=0.34)

    # --- Fig 4(a) ---
    ax4a = fig4.add_subplot(gs4[0, 0])
    add_panel_label(ax4a, "(a)", x=-0.23, y=1.04)

    phi_map_deg = arc["phi_map_deg"]
    rho2_map_norm = arc["rho2_map_norm"]
    node_sigma_branches_deg = arc["node_sigma_branches_deg"]
    node_rho_branches_deg = arc["node_rho_branches_deg"]

    im4a = ax4a.pcolormesh(
        inv_B, phi_map_deg, rho2_map_norm,
        cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="nearest"
    )
    cbar4a = fig4.colorbar(im4a, ax=ax4a, orientation="horizontal", fraction=0.055, pad=0.25, ticks=[-1.0, 0.0, 1.0])
    cbar4a.set_label(r"$\rho_{uuu}^{(2)} / A_\rho$", fontsize=8.2, labelpad=2.0)
    cbar4a.ax.tick_params(labelsize=8.0, pad=1.5)

    ax4a.axhline(60.0, color="#FFFFFF", lw=0.9, ls=":")
    for m_idx in range(node_sigma_branches_deg.shape[0]):
        lbl_s = r"$\phi_{\mathrm{node}}^\sigma$" if m_idx == 0 else "_nolegend_"
        lbl_r = r"$\phi_{\mathrm{node}}^\rho$" if m_idx == 0 else "_nolegend_"
        l_sig, = ax4a.plot(inv_B, node_sigma_branches_deg[m_idx, :], color="#10B981", lw=1.4, ls="--",
                           label=lbl_s, clip_on=True)
        l_rho, = ax4a.plot(inv_B, node_rho_branches_deg[m_idx, :], color="#FACC15", lw=1.6, ls="-",
                           label=lbl_r, clip_on=True)
        l_sig.set_path_effects([pe.Stroke(linewidth=2.2, foreground="#0F172A"), pe.Normal()])
        l_rho.set_path_effects([pe.Stroke(linewidth=2.4, foreground="#0F172A"), pe.Normal()])

    ax4a.set_xlim(0.074, 0.238)
    ax4a.set_ylim(38.0, 82.0)
    ax4a.set_yticks([40, 60, 80])
    ax4a.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$", labelpad=2.0)
    ax4a.set_ylabel(r"$\phi_I\ (\mathrm{deg})$", labelpad=1.0)
    # Place legend outside the colored plotting area above top spine
    ax4a.legend(
        bbox_to_anchor=(0.54, 1.01), loc="lower center", ncol=2,
        fontsize=8.0, frameon=False, handlelength=1.3, columnspacing=0.7
    )

    # --- Fig 4(b) ---
    ax4b = fig4.add_subplot(gs4[0, 1])
    ax4b.set_facecolor("#FFFFFF")
    add_panel_label(ax4b, "(b)", x=-0.23, y=1.04)

    theta_line = np.linspace(-35.0, 90.0, 250)
    ax4b.plot(theta_line, theta_line / 3.0, color="#0F172A", lw=1.25, ls="-",
              label=r"$\theta_H/3$")
    ax4b.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax4b.axvline(0, color="#CBD5E1", lw=0.6, ls=":")

    plotted_theta_H_deg = arc["plotted_theta_H_deg"]
    plotted_shift_num_deg = arc["plotted_shift_num_deg"]
    plotted_shunt_factor = arc["plotted_shunt_factor"]

    shunt_styles = [
        (0.0, "o", "#DC2626", True, r"$0\times$"),
        (1.0, "s", "#D97706", False, r"$1.0\times$"),
        (3.5, "^", "#1D4ED8", True, r"$3.5\times$"),
        (7.0, "D", "#059669", False, r"$7.0\times$"),
    ]
    for sf_val, mk, col_m, filled, lbl_m in shunt_styles:
        mask_sf = np.isclose(plotted_shunt_factor, sf_val)
        ax4b.scatter(
            plotted_theta_H_deg[mask_sf], plotted_shift_num_deg[mask_sf], marker=mk,
            facecolors=col_m if filled else "none",
            edgecolors=col_m, s=18, lw=0.85, label=lbl_m, zorder=5
        )

    ax4b.set_xlim(-35.0, 90.0)
    ax4b.set_ylim(-12.0, 31.0)
    ax4b.set_xlabel(r"$\theta_H\ (\mathrm{deg})$")
    ax4b.set_ylabel(r"$\Delta\phi_{\mathrm{node}}\ (\mathrm{deg})$", labelpad=1.0)
    ax4b.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=False, handlelength=1.0,
                columnspacing=0.45, labelspacing=0.2)

    # --- Fig 4(c) ---
    ax4c = fig4.add_subplot(gs4[0, 2])
    ax4c.set_facecolor("#FFFFFF")
    add_panel_label(ax4c, "(c)", x=-0.23, y=1.04)

    osc_uu_60 = arc["osc_uu_60"]
    osc_vu_60 = arc["osc_vu_60"]

    ax4c.axhline(0, color="#CBD5E1", lw=0.6, ls=":")
    ax4c.plot(inv_B, osc_vu_60, color="#DC2626", lw=1.35,
              label=r"$\Delta\rho_{vuu}^{(2)}(60^\circ)$")
    ax4c.plot(inv_B, osc_uu_60, color="#1D4ED8", lw=1.25, ls="--",
              label=r"$\Delta\rho_{uuu}^{(2)}(60^\circ)$")

    ax4c.set_xlim(0.074, 0.238)
    ax4c.set_ylim(-2.6, 3.6)
    ax4c.set_yticks([-2, 0, 2])
    ax4c.set_xlabel(r"$1/B\ (\mathrm{T}^{-1})$")
    ax4c.set_ylabel(r"$\Delta\rho^{(2)}\ (\mathrm{V\,m/A^2})$", labelpad=1.5)
    ax4c.legend(loc="upper right", fontsize=8.0, frameon=False, handlelength=1.3, labelspacing=0.2)

    fig4.savefig(os.path.join(out_dir, "prl_fig4_nodal_rotation_prediction.png"), dpi=600)
    fig4.savefig(os.path.join(out_dir, "prl_fig4_nodal_rotation_prediction.pdf"))
    plt.close(fig4)
    print("Saved APS-compliant prl_fig4_nodal_rotation_prediction.png and .pdf")


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    archive_only = "--from-archive" in sys.argv
    force_recompute = "--recompute" in sys.argv
    archive_path = os.path.join(base_dir, "data", "fig2_alpha_sn_decay_cache.npz")

    if not archive_only:
        archive_path = build_complete_archive(base_dir, force_recompute=force_recompute)
    elif not os.path.exists(archive_path):
        raise FileNotFoundError(f"Archive {archive_path} not found for --from-archive rendering.")

    render_figures_from_archive(archive_path, base_dir)


if __name__ == "__main__":
    main()
