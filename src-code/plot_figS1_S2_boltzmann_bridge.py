"""Calculated Supplemental Figures S1 and S2.

Public API: ``build_figS1()`` and ``build_figS2()`` each return ``(Figure, dict)``.
Units in the dimensionless checks are e = hbar = tau = v_F = 1 unless stated otherwise.
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "data" / ".supplemental-mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / "data" / ".supplemental-cache"))

import numpy as np
from scipy.constants import e as E_SI, hbar as HBAR_SI, m_e as ME_SI
from scipy.optimize import brentq
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

plt.rcParams["legend.frameon"] = False

INK = "#141A24"
DARK_SLATE = "#475569"
GREY = "#64748B"
GRID = "#CBD5E1"
BLUE = "#1E40AF"      # Royal blue (-B_z, -U_0, baseline)
CRIMSON = "#B91C1C"   # Crimson red (+B_z, +U_0)
GREEN = "#0F766E"     # Muted viridian teal (house secondary)
RED = "#B5381A"       # Warm red (B_z-odd cos 3phi)
PURPLE = "#281E68"    # Deep indigo (B_z-even sin 3phi)
AMBER = "#B45309"     # Warm amber

HOUSE_DIV_CMAP = LinearSegmentedColormap.from_list(
    "house_div",
    ["#1E3A8A", "#2563EB", "#93C5FD", "#FFFFFF", "#FCA5A5", "#DC2626", "#991B1B"],
)
DENS_INDIGO_CMAP = LinearSegmentedColormap.from_list(
    "dens_indigo",
    ["#FFFFFF", "#F2F1FA", "#D6D3EE", "#948EC9", "#4E4498", "#281E68"],
)


def _module(name):
    spec = importlib.util.spec_from_file_location("supplemental_" + name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _style_dict(scale=1.0):
    return {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": round(9.8 * scale, 2),
        "axes.labelsize": round(10.2 * scale, 2),
        "axes.titlesize": round(10.4 * scale, 2),
        "xtick.labelsize": round(9.2 * scale, 2),
        "ytick.labelsize": round(9.2 * scale, 2),
        "legend.fontsize": round(8.5 * scale, 2),
        "legend.frameon": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": round(0.90 * scale, 2),
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": round(0.80 * scale, 2),
        "ytick.major.width": round(0.80 * scale, 2),
        "xtick.major.size": round(3.6 * scale, 2),
        "ytick.major.size": round(3.6 * scale, 2),
        "xtick.minor.width": round(0.60 * scale, 2),
        "ytick.minor.width": round(0.60 * scale, 2),
        "xtick.minor.size": round(2.0 * scale, 2),
        "ytick.minor.size": round(2.0 * scale, 2),
        "xtick.major.pad": round(3.2 * scale, 2),
        "ytick.major.pad": round(3.2 * scale, 2),
        "lines.linewidth": round(1.65 * scale, 2),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "axes.unicode_minus": True,
    }


def _panel(ax, letter, title, pad=7, y_label=1.03, fs_title=10.4, fs_label=11.2, top_ticks=True):
    ax.set_title(title, loc="left", pad=pad, fontsize=fs_title, color=INK)
    ax.text(-.14, y_label, "(" + letter + ")", transform=ax.transAxes,
            fontsize=fs_label, fontweight="bold", va="bottom", ha="left", color=INK)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.tick_params(axis="both", which="major", direction="in", top=top_ticks, right=True)


def _require_visible(ax, *curves):
    y = np.concatenate([np.asarray(c, dtype=float).ravel() for c in curves])
    lo, hi = ax.get_ylim()
    if not np.all(np.isfinite(y)):
        raise AssertionError("Non-finite plotted data")
    if y.min() < lo or y.max() > hi:
        raise AssertionError(f"Curve clipped in {ax.get_title()}: data [{y.min():.4f}, {y.max():.4f}] outside ylim [{lo}, {hi}]")


def _complex(values):
    val = np.asarray(values)
    return np.stack((val.real, val.imag), axis=-1).tolist()


def _read_cache(name, recompute, sources):
    paths = [*(HERE / path for path in sources)]
    stamp = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    path = HERE / "data" / (name + "_cache.npz")
    data = {}
    if path.exists() and not recompute:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["source_sha256"].item()) == stamp:
                data = {key: archive[key] for key in archive.files if key != "source_sha256"}
    return path, stamp, data


def _write_cache(path, stamp, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, source_sha256=np.array(stamp), **data)


def build_s1(recompute=False):
    """Streamlined 1x3 Boltzmann reference: trigonal Fermi contours & linear-Dirac bipolar channels."""
    transport = _module("solver_boltzmann_channels")

    plt.rcParams.update(_style_dict(scale=1.28))
    fig, axs_row = plt.subplots(1, 3, figsize=(13.6, 4.35))
    axs = axs_row[None, :]
    fig.subplots_adjust(left=.068, right=.982, bottom=.165, top=.765, wspace=.44)

    with np.load(HERE / "data" / "fig2_dirac_crossover_cache.npz", allow_pickle=False) as archive:
        p_si = json.loads(str(archive["metadata_json"]))["parameters_SI"]
    vF_si, kF_si, tau_si = (float(p_si[k]) for k in ("vF", "k0", "tau"))
    mc_si = HBAR_SI * kF_si / vF_si
    beta_per_T = E_SI * tau_si / mc_si
    gz_per_zeta = 4.0 * ME_SI / mc_si

    diagnostics = {"figure": "S1", "methods": {
        "analytical": "src-code/solver_boltzmann_channels.py:F (linear Dirac kappa=0)",
    }, "reference_SI_mapping": {
        "m_c_over_m_e": float(mc_si / ME_SI),
        "beta_per_Tesla": float(beta_per_T),
        "Tesla_per_beta": float(1.0 / beta_per_T),
        "gz_per_zeta_kappa0": float(gz_per_zeta),
    }}

    # Panel (a): Momentum-space trigonal Fermi contours for +Bz and -Bz over Berry curvature / orbital moment.
    ax = axs[0, 0]
    theta = np.linspace(0, 2*np.pi, 721)
    a, b, mu = .12, 1., 1.12
    lam_geometry, field_geometry = .065, 1.
    def dressed_energy(radius, angle, bsign=1.0):
        w = radius**3*np.cos(3*angle)
        energy = np.sqrt(b*b*radius*radius+lam_geometry**2*w*w)
        moment_value = b*b*lam_geometry*w/energy**2
        return a*radius*radius+energy-bsign*field_geometry*moment_value
    k_zero = np.array([brentq(lambda r: dressed_energy(r, t, 0.0)-mu, .01, 3.) for t in theta])
    k_pos = np.array([brentq(lambda r: dressed_energy(r, t, +1.0)-mu, .01, 3.) for t in theta])
    k_neg = np.array([brentq(lambda r: dressed_energy(r, t, -1.0)-mu, .01, 3.) for t in theta])
    grid = np.linspace(-1.25, 1.25, 201)
    gx, gy = np.meshgrid(grid, grid)
    gr, gt = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), 2*np.pi)
    gw = gx**3-3*gx*gy**2
    eps = np.sqrt(b*b*gr*gr+lam_geometry**2*gw*gw)
    omega = np.divide(b*b*lam_geometry*gw, eps**3, out=np.zeros_like(gw), where=eps>1e-9)
    inside = (gr <= 1.0) & (gr>.04)
    omega_scale = np.max(abs(omega[inside]))
    fill = np.ma.masked_where(~inside, omega/omega_scale)
    mapping = ax.pcolormesh(grid, grid, fill, cmap=HOUSE_DIV_CMAP, shading="auto", vmin=-1, vmax=1, rasterized=True, alpha=0.68)
    contour_w = k_pos**3*np.cos(3*theta)
    contour_eps = np.sqrt(b*b*k_pos*k_pos+lam_geometry**2*contour_w**2)
    contour_omega = b*b*lam_geometry*contour_w/contour_eps**3
    moment = contour_eps*contour_omega
    moment_scale = np.max(abs(moment))
    halo = [pe.Stroke(linewidth=3.1, foreground="white"), pe.Normal()]
    ax.plot(k_zero*np.cos(theta), k_zero*np.sin(theta), ":", color=DARK_SLATE, lw=1.2, label=r"$B_z=0$", zorder=3)
    ax.plot(k_pos*np.cos(theta), k_pos*np.sin(theta), "-", color=CRIMSON, lw=1.8, path_effects=halo, zorder=4, label=r"$+B_z$")
    ax.plot(k_neg*np.cos(theta), k_neg*np.sin(theta), "--", color=BLUE, lw=1.65, path_effects=halo, zorder=4, label=r"$-B_z$")
    ax.set(xlabel=r"$k_x/k_F^{(0)}$", ylabel=r"$k_y/k_F^{(0)}$", xlim=(-1.28, 1.28), ylim=(-1.24, 1.54))
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, .995), ncol=3, frameon=False,
              handlelength=1.20, columnspacing=0.60, handletextpad=0.28, fontsize=11.0)
    cax = ax.inset_axes([1.05, 0.08, 0.048, 0.84])
    cbar = fig.colorbar(mapping, cax=cax, ticks=[-1, 0, 1])
    cbar.set_label(r"$\Omega_z(\mathbf{k})/\max|\Omega_z|$", fontsize=12.2)
    cbar.ax.tick_params(direction="in", length=3.8, width=0.95, labelsize=11.4)
    cbar.outline.set_linewidth(1.08)
    x, y = k_pos*np.cos(theta), k_pos*np.sin(theta)
    W = x**3-3*x*y*y
    numerator = W-x*(3*x*x-3*y*y)-y*(-6*x*y)
    diagnostics["geometry"] = {
        "dispersion": "a*k^2+epsilon(k)-B*m_z(k), epsilon=sqrt(b^2*k^2+lambda^2*W^2)",
        "a": a, "b": b, "mu": mu, "B": field_geometry,
        "theta": theta.tolist(), "k_F_zero": k_zero.tolist(), "k_F": k_pos.tolist(), "k_F_neg": k_neg.tolist(),
        "lambda_geometry": lam_geometry, "Zeeman_geometry": 0.,
        "contour_Berry_curvature": contour_omega.tolist(), "contour_orbital_moment": moment.tolist(),
        "Berry_fill_normalization": float(omega_scale), "moment_contour_normalization": float(moment_scale),
        "Euler_minus_two_max_absolute_residual": float(np.max(abs(numerator+2*W))),
    }
    _panel(ax, "a", r"Trigonal Fermi contours ($\pm B_z$) & $\Omega_z(\mathbf{k})$",
           fs_title=13.1, fs_label=14.2)

    # Panel (b): Bipolar Bz-odd conductivity \chi_o(Bz) vs \beta = \omega_c\tau across [-3.5, +3.5] for varying \zeta.
    ax = axs[0, 1]
    beta_bipolar = np.linspace(-3.5, 3.5, 701)
    f1_0, f2_0, fd_0 = transport.F(beta_bipolar, 0.)
    zeta_odd_list = [
        (0.00, RED,        "-",  r"$\zeta=0$"),
        (0.25, AMBER,      "--", r"$\zeta=0.25$"),
        (0.50, DARK_SLATE, "-.", r"$\zeta=0.50$"),
        (0.85, BLUE,       ":",  r"$\zeta=0.85$"),
    ]
    bipolar_odd_records = {}
    for zval, col, ls, lbl in zeta_odd_list:
        chi_complex = 8.0 * beta_bipolar * (-f1_0 + fd_0 + zval * f2_0)
        chi_o_curve = chi_complex.real
        ax.plot(beta_bipolar, chi_o_curve, linestyle=ls, color=col, lw=1.85, label=lbl)
        bipolar_odd_records[f"zeta_{zval:.2f}"] = chi_o_curve.tolist()
    ax.axhline(0, color=GRID, lw=.75, zorder=0)
    ax.axvline(0, color=GRID, lw=.75, zorder=0)
    ax.set(xlabel=r"Cyclotron parameter $\beta=\omega_c\tau\propto B_z$",
           ylabel=r"$\chi_o(B_z)/\sigma_0^{(2)}$", xlim=(-3.5, 3.5), ylim=(-3.45, 4.95))
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticks([-3.0, -1.5, 0.0, 1.5, 3.0])
    _require_visible(ax, *bipolar_odd_records.values())
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.00), ncol=2, frameon=False,
              handlelength=1.35, columnspacing=0.85, handletextpad=0.32, labelspacing=0.18, fontsize=11.2)
    sec_b = ax.secondary_xaxis("top", functions=(lambda beta: beta / beta_per_T, lambda B: B * beta_per_T))
    sec_b.set_xlabel(r"Reference $B_z$ (T)", labelpad=4, fontsize=11.8)
    sec_b.set_xticks([-8, -4, 0, 4, 8])
    sec_b.tick_params(direction="in", length=4.6, width=1.02, labelsize=11.6)
    diagnostics["bipolar_chi_o"] = {
        "beta": beta_bipolar.tolist(),
        "curves": bipolar_odd_records,
        "odd_parity_max_residual": float(np.max(abs(
            np.array(bipolar_odd_records["zeta_0.25"]) + np.array(bipolar_odd_records["zeta_0.25"][::-1])
        ))),
    }
    _panel(ax, "b", r"$B_z$-odd channel $\chi_o(B_z)$ ($\cos 3\phi$)",
           pad=26, y_label=1.16, fs_title=13.1, fs_label=14.2, top_ticks=False)

    # Panel (c): Bipolar Bz-even conductivity \chi_e(Bz) vs \beta = \omega_c\tau across [-3.5, +3.5] for varying \zeta.
    ax = axs[0, 2]
    zeta_even_list = [
        (0.00, PURPLE,     "-",  r"$\zeta=0$"),
        (0.25, GREEN,      "--", r"$\zeta=0.25$"),
        (0.75, DARK_SLATE, "-.", r"$\zeta=0.75$"),
        (1.05, CRIMSON,    ":",  r"$\zeta=1.05$"),
    ]
    bipolar_even_records = {}
    for zval, col, ls, lbl in zeta_even_list:
        chi_complex = 8.0 * beta_bipolar * (-f1_0 + fd_0 + zval * f2_0)
        chi_e_curve = chi_complex.imag
        ax.plot(beta_bipolar, chi_e_curve, linestyle=ls, color=col, lw=1.85, label=lbl)
        bipolar_even_records[f"zeta_{zval:.2f}"] = chi_e_curve.tolist()
    ax.axhline(0, color=GRID, lw=.75, zorder=0)
    ax.axvline(0, color=GRID, lw=.75, zorder=0)
    ax.set(xlabel=r"Cyclotron parameter $\beta=\omega_c\tau\propto B_z$",
           ylabel=r"$\chi_e(B_z)/\sigma_0^{(2)}$", xlim=(-3.5, 3.5), ylim=(-5.9, 4.35))
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticks([-5.0, -2.5, 0.0, 2.5])
    _require_visible(ax, *bipolar_even_records.values())
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.00), ncol=2, frameon=False, handlelength=1.35,
              columnspacing=0.85, handletextpad=0.32, labelspacing=0.18, fontsize=11.2)
    sec_c = ax.secondary_xaxis("top", functions=(lambda beta: beta / beta_per_T, lambda B: B * beta_per_T))
    sec_c.set_xlabel(r"Reference $B_z$ (T)", labelpad=4, fontsize=11.8)
    sec_c.set_xticks([-8, -4, 0, 4, 8])
    sec_c.tick_params(direction="in", length=4.6, width=1.02, labelsize=11.6)
    diagnostics["bipolar_chi_e"] = {
        "beta": beta_bipolar.tolist(),
        "curves": bipolar_even_records,
        "even_parity_max_residual": float(np.max(abs(
            np.array(bipolar_even_records["zeta_0.25"]) - np.array(bipolar_even_records["zeta_0.25"][::-1])
        ))),
    }
    _panel(ax, "c", r"$B_z$-even channel $\chi_e(B_z)$ ($\sin 3\phi$)",
           pad=26, y_label=1.16, fs_title=13.1, fs_label=14.2, top_ticks=False)

    return fig, diagnostics


def _legacy_s1_bottom_row_unused():
    ax = axs[1, 0]
    a, b, kf, zeta = .2, 1., 1., .2
    q, eta = b+2*a*kf, 2*a*kf/(b+2*a*kf)
    T = (a*kf*kf+b*kf)*.009
    magnitudes = np.array([0., .08, .18, .35, .55, .75, 1., 1.6, 2.5, 3.5])
    signed_samples = np.unique(np.r_[-magnitudes, magnitudes])
    f1, f2, fD = transport.F(beta_bipolar, eta)
    # Normalized by field-independent \sigma_0^{(2)} \equiv P_0 / \beta, matching Panels (b) and (c).
    analytical = 8.0 * beta_bipolar * (-f1 + q/b*fD + zeta*f2)
    records = []
    max_relative = 0.
    plotted_d_curves = []
    pde_parity_residuals = {}
    for phi, color, ch_label in ((0., RED, r"\chi_o"), (np.pi/6, PURPLE, r"\chi_e")):
        deg = int(round(np.rad2deg(phi)))
        ana_curve = np.real(analytical * np.exp(-3j * phi))
        plotted_d_curves.append(ana_curve)
        ax.plot(beta_bipolar, ana_curve, color=color, lw=1.65,
                label=rf"Analyt. ${ch_label}$ (${deg}^\circ$)")
        sample_betas = []
        sample_vals = []
        for be in signed_samples:
            components = {}
            for name in ("w1", "w2", "D"):
                key = hashlib.sha256(repr((a,b,kf,float(be),name,T,phi)).encode()).hexdigest()
                if key not in cache:
                    warm = contour.linearized_numeric(a, b, kf, float(be), name, T, phi)
                    cold = contour.linearized_numeric(a, b, kf, float(be), name, T/2, phi)
                    cache[key] = np.array([warm, cold])
                warm, cold = cache[key]
                components[name] = (4*cold-warm)/3
            numeric_global = -components["w1"]+components["D"]/b+zeta/kf*components["w2"]
            expected_global = (-transport.F(float(be), eta)[0]+q/b*transport.F(float(be), eta)[2]
                               +zeta*transport.F(float(be), eta)[1])/(2*np.pi)*np.exp(-2j*phi)
            relative = float(abs(numeric_global-expected_global)/max(abs(expected_global), 1e-14))
            max_relative = max(max_relative, relative)
            projected = float(16.0 * np.pi * be * np.real(numeric_global * np.exp(-1j * phi)))
            sample_betas.append(float(be))
            sample_vals.append(projected)
            records.append({"beta": float(be), "phi_degrees": float(deg),
                            "analytical_global_current": _complex(expected_global),
                            "contour_global_current": _complex(numeric_global),
                            "longitudinal_numeric_normalized": projected,
                            "relative_complex_error": relative})
        order = np.argsort(sample_betas)
        sorted_betas = np.array(sample_betas)[order]
        sorted_vals = np.array(sample_vals)[order]
        plotted_d_curves.append(sorted_vals)
        if deg == 0:
            pde_parity_residuals["odd_phi0_max_abs"] = float(np.max(abs(sorted_vals + sorted_vals[::-1])))
        else:
            pde_parity_residuals["even_phi30_max_abs"] = float(np.max(abs(sorted_vals - sorted_vals[::-1])))
        ax.plot(sorted_betas, sorted_vals, "o",
                mfc="white", mec=color, ms=4.5, mew=1.05,
                label=rf"PDE (${deg}^\circ$)")
    ax.axhline(0, color=GRID, lw=.75, zorder=0)
    ax.axvline(0, color=GRID, lw=.75, zorder=0)
    ax.set(xlabel=r"Cyclotron parameter $\beta=\omega_c\tau\propto B_z$",
           ylabel=r"$\sigma_\parallel^{(2)}(B_z,\phi)/\sigma_0^{(2)}$", xlim=(-3.5, 3.5), ylim=(-4.0, 4.25))
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticks([-4, -2, 0, 2])
    _require_visible(ax, *plotted_d_curves)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False,
              handlelength=1.25, columnspacing=0.72, handletextpad=0.28, labelspacing=0.20, fontsize=10.4)
    diagnostics["contour_validation"] = {
        "a": a, "b": b, "k_F": kf, "kappa": eta, "zeta": zeta,
        "warm_temperature": T, "cold_temperature": T/2,
        "amplitude_step": 2e-5, "energy_points": 401, "angle_points": 48,
        "channels": "orbital moment + phase-space + spin Zeeman",
        "independent_bipolar_samples": signed_samples.tolist(),
        "pde_bipolar_parity_residuals": pde_parity_residuals,
        "max_relative_complex_error": max_relative, "records": records,
    }
    _panel(ax, "d", r"Analytical vs. numerical PDE ($\kappa=2/7,\;\zeta=0.20$)",
           fs_title=13.1, fs_label=14.2)

    # Panels (e, f): Pure 2D Boltzmann numerical integration (orbital_boltzmann_full.evaluate)
    # of \tau^2 and \tau^3 scaling laws across drive angles \phi = 0, 15, 30, 45, 60, 90 deg.
    p_obf = obf.ENGINE.parameters()
    tau0_obf = float(p_obf["tau"])
    B_star = 0.100  # Fixed weak magnetic field (T), so \omega_c(B_*)\tau_0 = 0.03855
    S_star = E_SI**4 * tau0_obf**2 * float(p_obf["lambda_Jm3"]) * B_star / (16.0 * np.pi * HBAR_SI**4)
    phi_grid = np.array([0., 15., 30., 45., 60., 90.])
    r_grid = np.linspace(0.05, 2.00, 79)

    tau_cache_key_pos = "obf_pure_bte_pos_B010_r79"
    tau_cache_key_neg = "obf_pure_bte_neg_B010_r79"
    tau_cache_key_r0 = "obf_pure_bte_r002_B010"
    if tau_cache_key_pos not in cache or tau_cache_key_neg not in cache or tau_cache_key_r0 not in cache:
        pos_mat = np.empty((len(r_grid), len(phi_grid)), dtype=float)
        neg_mat = np.empty((len(r_grid), len(phi_grid)), dtype=float)
        for idx_r, r_val in enumerate(r_grid):
            pp = dict(p_obf, tau=tau0_obf * float(r_val))
            pos_mat[idx_r] = obf.evaluate(+B_star, phi_grid, pp, ntheta=96, energy_order=12, models=("xcn",))["xcn_SI"]
            neg_mat[idx_r] = obf.evaluate(-B_star, phi_grid, pp, ntheta=96, energy_order=12, models=("xcn",))["xcn_SI"]
        r_tiny = 0.002
        pp_tiny = dict(p_obf, tau=tau0_obf * r_tiny)
        vp_tiny = obf.evaluate(+B_star, phi_grid, pp_tiny, ntheta=96, energy_order=12, models=("xcn",))["xcn_SI"]
        vn_tiny = obf.evaluate(-B_star, phi_grid, pp_tiny, ntheta=96, energy_order=12, models=("xcn",))["xcn_SI"]
        y2_r0 = vp_tiny / (S_star * r_tiny**2)
        y3e_r0 = (vp_tiny + vn_tiny) / (2.0 * S_star * r_tiny**3)
        cache[tau_cache_key_pos] = pos_mat
        cache[tau_cache_key_neg] = neg_mat
        cache[tau_cache_key_r0] = np.vstack([y2_r0, y3e_r0])

    pos_mat = cache[tau_cache_key_pos]
    neg_mat = cache[tau_cache_key_neg]
    y2_r0, y3e_r0 = cache[tau_cache_key_r0][0], cache[tau_cache_key_r0][1]

    Y2_curves = pos_mat / (S_star * r_grid[:, None]**2)
    Y3_even_curves = (pos_mat + neg_mat) / (2.0 * S_star * r_grid[:, None]**3)
    Y3_raw_pos = pos_mat / (S_star * r_grid[:, None]**3)

    # Panel (e): \sigma_\parallel^{(2)}(+B_*, \phi) / [S_* (\tau/\tau_0)^2] vs r = \tau/\tau_0
    ax_e = axs[1, 1]
    angle_styles_e = [
        (0,  0, RED,        "-",  r"$0^\circ$"),
        (1, 15, GREEN,      "-",  r"$15^\circ$"),
        (2, 30, PURPLE,     "-",  r"$30^\circ$"),
        (3, 45, AMBER,      "--", r"$45^\circ$"),
        (4, 60, DARK_SLATE, "--", r"$60^\circ$"),
        (5, 90, BLUE,       "--", r"$90^\circ$"),
    ]
    plotted_e = []
    for col_idx, deg, col, ls, lbl in angle_styles_e:
        r_full = np.r_[0.0, r_grid]
        y_full = np.r_[y2_r0[col_idx], Y2_curves[:, col_idx]]
        plotted_e.append(y_full)
        ax_e.plot(r_full, y_full, color=col, ls=ls, lw=1.65, label=lbl)
        ax_e.plot(0.0, y2_r0[col_idx], "o", ms=3.8, mfc="white", mec=col, mew=1.0, zorder=5)
    ax_e.axhline(0, color=GRID, lw=.7, zorder=0)
    ax_e.set(xlabel=r"Normalized relaxation time $r=\tau/\tau_0$",
             ylabel=r"$\sigma_\parallel^{(2)}(+B_*,\phi)/[S_*(\tau/\tau_0)^2]$",
             xlim=(-0.05, 2.05), ylim=(-4.0, 6.25))
    ax_e.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_e.set_yticks([-3.0, -1.5, 0.0, 1.5, 3.0, 4.5])
    _require_visible(ax_e, *plotted_e)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False,
                handlelength=1.22, columnspacing=0.68, handletextpad=0.28, labelspacing=0.18, fontsize=11.0)
    _panel(ax_e, "e", r"Pure Boltzmann $\tau^2$ scaling ($B_*=0.10\;\mathrm{T}$)",
           fs_title=13.1, fs_label=14.2)

    # Panel (f): \sigma_{\parallel,even}^{(2)}(B_*, \phi) / [S_* (\tau/\tau_0)^3] vs r = \tau/\tau_0
    # plus raw unprojected \sigma_\parallel^{(2)}(+B_*, \phi) / [S_* (\tau/\tau_0)^3] at mirror angles 30, 90 deg.
    ax_f = axs[1, 2]
    angle_styles_f = [
        (0, r"$0^\circ,60^\circ$ (even)",  GREY,   "-."),
        (1, r"$15^\circ,45^\circ$ (even)", GREEN,  "-"),
        (2, r"$30^\circ$ (even)",          PURPLE, "-"),
        (5, r"$90^\circ$ (even)",          BLUE,   "--"),
    ]
    plotted_f = []
    for col_idx, lbl, col, ls in angle_styles_f:
        r_full = np.r_[0.0, r_grid]
        y_full = np.r_[y3e_r0[col_idx], Y3_even_curves[:, col_idx]]
        plotted_f.append(y_full)
        ax_f.plot(r_full, y_full, color=col, ls=ls, lw=1.65, label=lbl)
        ax_f.plot(0.0, y3e_r0[col_idx], "o", ms=3.8, mfc="white", mec=col, mew=1.0, zorder=5)
    # Overlay raw unprojected \sigma_\parallel^{(2)}(+B_*,\phi)/[S_* r^3] at mirror lines \phi=30, 90 deg.
    sample_idx = np.linspace(2, len(r_grid) - 1, 7, dtype=int)
    for col_idx, deg, col in ((2, 30, PURPLE), (5, 90, BLUE)):
        raw_pts = Y3_raw_pos[sample_idx, col_idx]
        plotted_f.append(raw_pts)
        ax_f.plot(r_grid[sample_idx], raw_pts, "s", ms=4.0, mfc="white", mec=col, mew=1.0,
                  label=rf"Raw $+B_*$ (${deg}^\circ$)")
    ax_f.axhline(0, color=GRID, lw=.7, zorder=0)
    ax_f.set(xlabel=r"Normalized relaxation time $r=\tau/\tau_0$",
             ylabel=r"$\sigma_{\parallel,\mathrm{even}}^{(2)}(B_*,\phi)/[S_*(\tau/\tau_0)^3]$",
             xlim=(-0.05, 2.05), ylim=(-1.12, 2.35))
    ax_f.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_f.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    _require_visible(ax_f, *plotted_f)
    ax_f.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False,
                handlelength=1.18, columnspacing=0.68, handletextpad=0.28, labelspacing=0.36, fontsize=10.4)
    _panel(ax_f, "f", r"Pure Boltzmann $\tau^3$ scaling ($B_*=0.10\;\mathrm{T}$)",
           fs_title=13.1, fs_label=14.2)

    mirror_raw_vs_even_max = float(max(
        np.max(abs(Y3_raw_pos[:, 2] - Y3_even_curves[:, 2])),
        np.max(abs(Y3_raw_pos[:, 5] - Y3_even_curves[:, 5])),
    ))
    diagnostics["pure_boltzmann_tau_scaling"] = {
        "solver": "solver_boltzmann_periodic.evaluate (exact warped contours, ntheta=96, 48 Gauss-Legendre energy nodes)",
        "B_star_T": B_star,
        "T_K": float(p_obf["T"]),
        "lambda_w_eVA3": 250.0,
        "tau0_ps": float(tau0_obf * 1e12),
        "S_star_SI": float(S_star),
        "phi_deg": phi_grid.tolist(),
        "r_grid": r_grid.tolist(),
        "Y2_r0_limit": y2_r0.tolist(),
        "Y3_even_r0_limit": y3e_r0.tolist(),
        "mirror_30_90_raw_vs_even_max_abs_diff": mirror_raw_vs_even_max,
    }
    _write_cache(cache_path, stamp, cache)
    diagnostics["cache"] = {"path": str(cache_path), "source_sha256": stamp}
    return fig, diagnostics


def _quantum_operators(B, phi, n_basis=90, lam=.006, mass=6., zeeman=.15):
    """Warped Dirac Landau-level, dipole, and velocity operators in natural units."""
    s, magnitude = np.sign(B), abs(B)
    ladder = np.diag(np.sqrt(np.arange(1, n_basis)), 1)
    ad = ladder.T
    pp, pm = ((np.sqrt(2*magnitude)*ad, np.sqrt(2*magnitude)*ladder) if s > 0
              else (np.sqrt(2*magnitude)*ladder, np.sqrt(2*magnitude)*ad))
    ep = (-1j*np.sqrt(2/magnitude)*ad if s > 0 else 1j*np.sqrt(2/magnitude)*ladder)
    px, py = (pp+pm)/2, (pp-pm)/(2j)
    ex, ey = (ep+ep.conj().T)/2, (ep-ep.conj().T)/(2j)
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.diag([1., -1.])
    eye, spin_eye = np.eye(n_basis), np.eye(2)
    K = np.kron
    H = (K(px, sy)-K(py, sx)+lam/2*K(pp@pp@pp+pm@pm@pm, sz)
         +K(px@px+py@py, spin_eye)/(2*mass)+zeeman*B*K(eye, sz))
    c, sn, e1 = np.cos(phi), np.sin(phi), np.exp(1j*phi)
    velocity = (c*K(eye, sy)-sn*K(eye, sx)
                +1.5*lam*K(e1*pp@pp+e1.conjugate()*pm@pm, sz)
                +K(c*px+sn*py, spin_eye)/mass)
    third = 6*lam*np.cos(3*phi)*K(eye, sz)
    return H, velocity, third, K(c*ex+sn*ey, spin_eye), K(ex, spin_eye), K(ey, spin_eye)


def _quantum_basis(B, E0=2.3, broadening=.08, n_basis=90):
    H, _, _, _, ex, ey = _quantum_operators(B, 0., n_basis=n_basis)
    E, U = np.linalg.eigh(H)
    # Exclude only top-of-cutoff boundary artifacts (last-20 oscillator tail >= 1e-10).
    tail = (abs(U.reshape(n_basis, 2, -1))**2)[-20:].sum(axis=(0, 1))
    bulk = np.where(tail < 1e-10)[0]
    spectral = broadening/np.pi/((E0-E)**2+broadening**2)
    return {"B": B, "E": E, "U": U, "bulk": bulk, "tail": tail,
            "broadening": broadening, "spectral": spectral,
            "d": 1/(E0-E+1j*broadening), "ea": E0-E+1j*broadening,
            "ex": U.conj().T@ex@U, "ey": U.conj().T@ey@U,
            "n_basis": n_basis}


def _quantum_contraction(basis, phi, dm_check=False):
    bulk = basis["bulk"]
    E_all = basis["E"]
    E = E_all[bulk]
    U = basis["U"]
    d, ea = basis["d"][bulk], basis["ea"][bulk]
    eta_all = np.cos(phi)*basis["ex"] + np.sin(phi)*basis["ey"]
    eta = eta_all[np.ix_(bulk, bulk)]
    even, odd, sr_lhs, static, sr_rhs = [], [], [], [], []
    _, vp, d3H, _, _, _ = _quantum_operators(basis["B"], phi, n_basis=basis["n_basis"])
    V3 = (U.conj().T@d3H@U)[np.ix_(bulk, bulk)]
    for alpha in range(len(bulk)):
        alpha_full = bulk[alpha]
        D = eta[alpha, :, None]*eta*eta[:, alpha][None, :]
        D_full = eta_all[alpha_full, :, None]*eta_all*eta_all[:, alpha_full][None, :]
        w = 2*ea[alpha]*d[None, :]-2*ea[alpha]**2*d[:, None]*d[None, :]+ea[alpha]**2*d[:, None]**2
        even.append(float(np.sum(w.imag*D.real)))
        odd.append(float(np.sum(w.real*D.imag)))
        # Exact operator commutator sum rule requires complete intermediate states beta, gamma.
        sr_lhs.append(float(np.sum((E_all[:, None]-E_all[None, :])*D_full.imag)))
        sr_rhs.append(float(-V3[alpha, alpha].real/3))
        static.append(np.sum(D_full))
    even, odd = np.asarray(even), np.asarray(odd)
    weights = basis["spectral"][bulk]
    result = {"even": float(weights@even), "odd": float(weights@odd),
              "loop_states": even+odd, "sr_lhs": np.asarray(sr_lhs),
              "sr_rhs": np.asarray(sr_rhs), "static": np.asarray(static),
              "loop": float(weights@(even+odd))}
    if dm_check:
        V = (U.conj().T@vp@U)[np.ix_(bulk, bulk)]
        Gr = np.diag(d)
        Ga = Gr.conj().T
        Q = Gr@eta@Gr@eta@Ga - 0.5*(Gr@Gr@eta@eta@Ga)
        dm_trace = float(-(2.0*basis["broadening"]/np.pi)*np.real(np.trace(V@Q)))
        result.update(dm_trace=dm_trace)
    return result


def build_s2(recompute=False):
    """Symmetric-gauge density, length-gauge density-matrix check, angular parity and sum rule."""
    schematic = _module("solver_dirac_symmetric_orbit")
    cache_path, stamp, cache = _read_cache("figS2_triangular_orbit", recompute, ["solver_dirac_symmetric_orbit.py"])
    cache_hit = bool(cache)
    plt.rcParams.update(_style_dict(scale=1.0))
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    fig.subplots_adjust(left=.10, right=.92, bottom=.095, top=.93, wspace=.42, hspace=.44)
    diagnostics = {"figure": "S2", "density_source": "solver_dirac_symmetric_orbit.landau / wavefunction / density_ridge / chiral_current_field",
                   "quantum_source": "exact finite-basis length-gauge broadened density matrix and dipole loop",
                   "limitations": ["Bulk subspace excludes top-20 oscillator boundary artifacts (< 1e-10 tail weight).",
                                   "The field-sweep curves show the zero-temperature spectral contraction in natural units, before the common conductivity prefactor."]}
    xy = np.linspace(-5., 5., 241)
    X, Y = np.meshgrid(xy, xy)
    R, T = np.hypot(X, Y), np.arctan2(Y, X)
    xy_q = np.linspace(-4.2, 4.2, 13)
    Xq, Yq = np.meshgrid(xy_q, xy_q)
    Rq, Tq = np.hypot(Xq, Yq), np.arctan2(Yq, Xq)
    angles = np.linspace(0, 2*np.pi, 361)
    densities, currents, density_info = {}, {}, []
    for lam in (.025, -.025):
        rows, j_rows = [], []
        for sign in (1, -1):
            key = f"density_{lam}_{sign}"
            if (key + "_rho" not in cache) or (key + "_jx" not in cache):
                E, U, alpha, _, _ = schematic.landau(sign, n_basis=100, lam=lam)
                state = U[:, alpha]
                cache[key+"_rho"] = schematic.wavefunction(state, sign, R, T)
                cache[key+"_ridge"] = schematic.density_ridge(state, sign, angles)
                jx_q, jy_q = schematic.chiral_current_field(state, sign, Rq, Tq, lam=lam)
                cache[key+"_jx"] = jx_q
                cache[key+"_jy"] = jy_q
                cache[key+"_metadata"] = np.array([E[alpha], np.sum(abs(state.reshape(-1, 2)[-20:])**2)])
            rho, ridge = cache[key+"_rho"], cache[key+"_ridge"]
            jx_q, jy_q = cache[key+"_jx"], cache[key+"_jy"]
            rows.append((rho, ridge))
            j_rows.append((jx_q, jy_q))
            density_info.append({"lambda": lam, "sign_B": sign, "energy": float(cache[key+"_metadata"][0]),
                                 "basis_tail_last20": float(cache[key+"_metadata"][1]),
                                 "ridge_radius": ridge.tolist()})
        densities[lam] = rows
        currents[lam] = j_rows

    lam_plot = .025
    rows_plot = densities[lam_plot]
    j_plot = currents[lam_plot]
    norm = rows_plot[0][0].max()
    j_max = float(np.max(np.hypot(j_plot[0][0], j_plot[0][1])))
    r_pos, r_neg = rows_plot[0][1], rows_plot[1][1]
    ridge_halo = [pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()]
    current_handle = Line2D([0], [0], marker=r"$\rightarrow$", markersize=9.5, linestyle="None",
                            color="#D97706", markeredgecolor=INK, markeredgewidth=0.35,
                            label=r"$\mathbf{j}_n^{\mathrm{chiral}}(\mathbf{r})$")

    for index, sign in enumerate((1, -1)):
        ax = axs[0, index]
        rho_s = rows_plot[index][0]
        jx_s, jy_s = j_plot[index]
        jmag = np.hypot(jx_s, jy_s)
        mask = jmag >= 0.17 * j_max
        image = ax.pcolormesh(xy, xy, rho_s/norm, shading="auto", cmap=DENS_INDIGO_CMAP,
                              rasterized=True, vmin=0, vmax=1)
        line_pos, = ax.plot(r_pos*np.cos(angles), r_pos*np.sin(angles), ls="-", color=CRIMSON, lw=1.45,
                            zorder=4, label=r"Ridge, $+B_z$")
        line_pos.set_path_effects(ridge_halo)
        ax.plot(r_neg*np.cos(angles), r_neg*np.sin(angles), ls=(0, (3.2, 3.0)), color=BLUE, lw=1.50,
                zorder=5, label=r"Ridge, $-B_z$")
        ax.quiver(Xq[mask], Yq[mask], jx_s[mask]/j_max, jy_s[mask]/j_max,
                  angles="xy", scale_units="xy", scale=1.32, pivot="mid",
                  color="#FBBF24", edgecolor=INK, linewidth=0.45,
                  width=0.0115, headwidth=3.6, headlength=4.4, headaxislength=3.9,
                  zorder=6)

        # Clean central circulation indicator inside the empty white core (r < 1.2)
        c_col = CRIMSON if sign > 0 else BLUE
        if sign > 0:
            th_arc = np.deg2rad(np.linspace(142, -138, 60))  # clockwise charge current
            circ_txt = "$+B_z$\n$\\mathbf{j}$ CW"
        else:
            th_arc = np.deg2rad(np.linspace(38, 318, 60))    # counterclockwise charge current
            circ_txt = "$-B_z$\n$\\mathbf{j}$ CCW"
        r_arc = 0.88
        xa, ya = r_arc * np.cos(th_arc), r_arc * np.sin(th_arc)
        ax.plot(xa[:-3], ya[:-3], color=c_col, lw=1.15, solid_capstyle="round", zorder=6)
        ax.add_patch(FancyArrowPatch(
            (xa[-5], ya[-5]), (xa[-1], ya[-1]),
            arrowstyle="-|>,head_length=3.6,head_width=2.3",
            color=c_col, lw=1.15, shrinkA=0, shrinkB=0, zorder=6))
        ax.text(0.0, 0.0, circ_txt, ha="center", va="center", fontsize=8.4,
                color=c_col, linespacing=1.08, zorder=7)

        ax.set(xlabel=r"$x/\ell_B$", ylabel=r"$y/\ell_B$", xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.set_aspect("equal")
        handles, labels = ax.get_legend_handles_labels()
        handles.append(current_handle)
        labels.append(r"$\mathbf{j}_n^{\mathrm{chiral}}$")
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.165),
                  ncol=3, columnspacing=0.9, handletextpad=0.35, handlelength=1.45,
                  fontsize=8.3, frameon=False)
        cb = fig.colorbar(image, ax=ax, fraction=.043, pad=.04, ticks=[0, 0.5, 1])
        cb.set_label(r"$|\Psi|^2/\max|\Psi|^2$", fontsize=9.8)
        cb.ax.tick_params(direction="in", length=2.8, width=0.75, labelsize=8.8)
        cb.outline.set_linewidth(0.85)
        b_lbl = "+B_z" if sign > 0 else "-B_z"
        _panel(ax, "ab"[index], rf"Orbit & chiral current, ${b_lbl}$")
    density_parity = []
    for lam, rows in densities.items():
        j_pos, j_neg = currents[lam][0], currents[lam][1]
        jm = float(np.max(np.hypot(j_pos[0], j_pos[1])))
        j_odd_res = float(np.max(np.hypot(j_pos[0]+j_neg[0], j_pos[1]+j_neg[1])) / jm)
        density_parity.append({"lambda": lam,
            "relative_max_B_reversal_difference": float(np.max(abs(rows[0][0]-rows[1][0]))/np.max(rows[0][0])),
            "max_B_reversal_ridge_difference": float(np.max(abs(rows[0][1]-rows[1][1]))),
            "relative_j_chiral_B_odd_residual": j_odd_res})
    inversion = float(np.max(abs(densities[.025][0][0]-densities[-.025][0][0][::-1, ::-1]))/np.max(densities[.025][0][0]))
    diagnostics["density"] = {"basis_size": 100, "n_level": 4, "mass": 6., "zeeman": -2.,
                              "angle": angles.tolist(), "states": density_info, "B_parity": density_parity,
                              "relative_lambda_inversion_residual": inversion}

    ax = axs[1, 0]
    inverse_B = np.linspace(.8, 2.5, 101)
    sweep, residuals = [], []
    for inv in inverse_B:
        key = "dm_loop_"+str(inv)
        if key not in cache:
            base = _quantum_basis(1/inv)
            result = _quantum_contraction(base, .37, dm_check=True)
            cache[key] = np.array([result["dm_trace"], result["loop"],
                                   len(base["bulk"]), np.max(base["tail"][base["bulk"]]),
                                   abs(result["dm_trace"]-result["loop"])])
        row = cache[key]
        residuals.append(float(row[4]))
        sweep.append({"inverse_B": float(inv), "dm_trace": float(row[0]), "loop": float(row[1]),
                      "localized_bulk_states": int(row[2]), "max_retained_tail": float(row[3])})
    values = np.array([r["dm_trace"] for r in sweep])
    ax.plot(inverse_B, values, color=PURPLE, lw=1.65, label="Broadened density-matrix trace")
    ax.plot(inverse_B[::8], [r["loop"] for r in sweep[::8]], "o", ms=4.5, mfc="white", mec=RED, mew=1.05,
            label="Cyclotron-dipole loop")
    ax.axhline(0, color=GRID, lw=.7, zorder=0)
    ax.set(xlabel=r"Inverse field $1/|B_z|$ (natural units)", ylabel="Spectral response (natural units)",
           xlim=(0.8, 2.5), ylim=(-0.23, 0.23))
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax.legend(loc="best", fontsize=8.6, frameon=False)
    _panel(ax, "c", "Broadened density matrix vs. dipole loop")
    diagnostics["density_matrix_bridge"] = {
        "basis_size": 90, "lambda": .006, "mass": 6., "zeeman_per_B": .15,
        "E_F": 2.3, "Gamma": .08, "phi_radians": .37,
        "bulk_state_filter": "last-20 oscillator tail < 1e-10",
        "max_trace_absolute_residual": max(residuals),
        "records": sweep,
    }

    ax = axs[1, 1]
    phis = np.linspace(0, 2*np.pi, 49)
    degrees = np.rad2deg(phis)
    parity, sumrule = {}, []
    for sign in (1, -1):
        key = "angular_"+str(sign)
        if key not in cache:
            base = _quantum_basis(float(sign))
            result = [_quantum_contraction(base, phi) for phi in phis]
            alpha = int(np.argmin(abs(base["E"][base["bulk"]]-2.3)))
            cache[key] = np.array([[r["even"], r["odd"], r["sr_lhs"][alpha], r["sr_rhs"][alpha],
                                    abs(r["static"][alpha].imag)] for r in result])
            cache[key+"_energy"] = np.array(base["E"][base["bulk"][alpha]])
        even, odd = cache[key][:, 0], cache[key][:, 1]
        parity[sign] = (even, odd)
        lhs, rhs = cache[key][:, 2], cache[key][:, 3]
        sumrule.append({"sign_B": sign, "state_energy": float(cache[key+"_energy"].item()),
                        "lhs": lhs.tolist(), "rhs": rhs.tolist(),
                        "max_absolute_residual": float(np.max(abs(lhs-rhs))),
                        "max_static_imaginary_sum": float(np.max(cache[key][:, 4]))})
    scale_e, scale_o = np.max(abs(parity[1][0])), np.max(abs(parity[1][1]))

    def _trig_dense(y_periodic, phi_dense):
        y0 = np.asarray(y_periodic, dtype=float)[:-1]
        n_u = len(y0)
        coeff = np.fft.rfft(y0) / n_u
        ks = np.arange(len(coeff))
        basis = np.exp(1j * phi_dense[:, None] * ks[None, :])
        weights = np.full(len(coeff), 2.0)
        weights[0] = 1.0
        if n_u % 2 == 0:
            weights[-1] = 1.0
        return np.real(basis @ (coeff * weights))

    phis_dense = np.linspace(0, 2*np.pi, 361)
    deg_dense = np.rad2deg(phis_dense)
    for sign, style, lw_p in ((1, "-", 1.70), (-1, (0, (3.4, 2.6)), 1.65)):
        suffix = "+B_z" if sign > 0 else "-B_z"
        ax.plot(deg_dense, _trig_dense(parity[sign][0]/scale_e, phis_dense),
                ls=style, lw=lw_p, color=PURPLE, label=rf"$\Re D$, ${suffix}$")
        ax.plot(deg_dense, _trig_dense(parity[sign][1]/scale_o, phis_dense),
                ls=style, lw=lw_p, color=RED, label=rf"$\Im D$, ${suffix}$")
    ax.set(ylabel="Normalized channel", xlim=(0, 360), ylim=(-1.25, 1.85))
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xticklabels([])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=False)
    # Reserve a distinct strip in this panel for the actual sum-rule values.
    position = ax.get_position()
    ax.set_position([position.x0, position.y0+.31*position.height,
                     position.width, .69*position.height])
    rule_ax = fig.add_axes([position.x0, position.y0, position.width, .21*position.height])
    lhs, rhs = np.asarray(sumrule[0]["lhs"]), np.asarray(sumrule[0]["rhs"])
    rule_scale = np.max(abs(rhs))
    rule_ax.axhline(0, color=GRID, lw=.6, zorder=0)
    rule_ax.plot(deg_dense, _trig_dense(lhs/rule_scale, phis_dense),
                 color=GREEN, lw=1.45, label=r"$\sum\Delta E\,\Im D$")
    rule_ax.plot(degrees[::4], rhs[::4]/rule_scale, "o", ms=3.3, mfc="white", mec=INK, mew=0.95,
                 label=r"$-\langle\partial_{\Pi_\parallel}^3 H_B\rangle/3$")
    rule_ax.set(xlim=(0, 360), ylim=(-1.45, 1.45), xticks=[0, 90, 180, 270, 360], yticks=[-1, 0, 1],
                xlabel=r"Drive angle $\phi$ (degrees)", ylabel="Sum rule")
    rule_ax.tick_params(axis="both", which="major", direction="in", top=True, right=True,
                        length=3.6, width=0.80, labelsize=8.8, pad=3.0)
    rule_ax.yaxis.label.set_size(9.4)
    rule_ax.xaxis.label.set_size(10.2)
    rule_ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.44), ncol=2, fontsize=8.2,
                   handlelength=1.5, columnspacing=1.0, frameon=False)
    for sp in rule_ax.spines.values():
        sp.set_visible(True)
    _panel(ax, "d", "Angular parity and exact commutator sum")
    # Harmonic amplitudes are fitted to the actual contractions, not imposed.
    design = np.stack((np.sin(3*phis), np.cos(3*phis)), axis=-1)
    fits = {}
    for name, data in (("ReD_even", parity[1][0]), ("ImD_odd", parity[1][1])):
        coeff = np.linalg.lstsq(design, data, rcond=None)[0]
        fits[name] = {"sin3phi": float(coeff[0]), "cos3phi": float(coeff[1]),
                      "max_absolute_fit_residual": float(np.max(abs(data-design@coeff)))}
    diagnostics["angular_channels"] = {
        "phi_degrees": degrees.tolist(), "positive_B_even": parity[1][0].tolist(),
        "negative_B_even": parity[-1][0].tolist(), "positive_B_odd": parity[1][1].tolist(),
        "negative_B_odd": parity[-1][1].tolist(), "even_plot_scale": float(scale_e),
        "odd_plot_scale": float(scale_o), "harmonic_fits": fits,
        "relative_even_B_parity_residual": float(np.max(abs(parity[1][0]-parity[-1][0]))/scale_e),
        "relative_odd_B_parity_residual": float(np.max(abs(parity[1][1]+parity[-1][1]))/scale_o),
    }
    diagnostics["commutator_sum_rule"] = {"states": sumrule,
        "identity": "sum_(beta,gamma) (E_beta-E_gamma) Im D = -<d^3 H_B / d Pi_parallel^3>/3 = -2 lambda cos(3phi) <sigma_z>",
        "max_absolute_residual": max(row["max_absolute_residual"] for row in sumrule)}
    if recompute or not cache_hit:
        _write_cache(cache_path, stamp, cache)
    diagnostics["cache"] = {"path": str(cache_path), "source_sha256": stamp}
    return fig, diagnostics


build_figS1 = build_s1
build_figS2 = build_s2
