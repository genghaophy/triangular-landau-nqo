#!/usr/bin/env python3
"""Supplemental Figure S8: purely triangular real-space local-filling evolution in Bernal BLG.

Exact real-space quantum verification of Main Fig. 1(b,c) and Eqs. (1)-(3) for the
realistic four-band Bernal bilayer graphene continuum model Eq. (C1) [SM Eq. (S55)]
(v_F = 1e6 m/s, gamma_1 = 0.40 eV, v_3/v_F = 0.12, U_0 = +60 meV, |B_z| = 7.41 T,
rising flank A'_n > 0 of the resonant conduction Landau state at E = 88.81 meV,
basis cutoff N_osc = 36):

  Top row (a)-(d): E || y (B_z-even static-octupole channel, +K, +B_z)
    (a) Local injection delta rho_inj^(2) at tilde_Gamma = 0.06 (<eta_y>_inj < 0)
    (b) Steady state delta rho_F^(2) at tilde_Gamma = 0.06 (multi-turn washout)
    (c) Steady state delta rho_F^(2) at tilde_Gamma = 0.35 (partial washout)
    (d) Steady state delta rho_F^(2) at tilde_Gamma = 1.20 (overdamped tracking)

  Bottom row (e)-(h): E || x (B_z-odd chiral-circulation channel, Theta-paired valleys)
    (e) Local injection delta rho_inj^(2) at (+K, +B_z, tilde_Gamma = 0.35; <eta_x>_inj = 0)
    (f) Odd-x chiral warping shift delta rho_{F,odd}^(2) at (+K, +B_z, tilde_Gamma = 0.06)
    (g) Odd-x chiral warping shift delta rho_{F,odd}^(2) at (+K, +B_z, tilde_Gamma = 0.35)
    (h) Odd-x chiral warping shift delta rho_{F,odd}^(2) at (-K, -B_z, tilde_Gamma = 0.35)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe

SRC = Path(__file__).resolve().parent
_REPO_ROOT = str(SRC.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nqo_core.models import build_blg_4band_si
from nqo_core.operators import project_operator_to_realspace, symmetric_gauge_basis
from nqo_core.quantum_kinetic import eval_realspace_flank_densities

N_OSC = 64
HBAR = 1.054571817e-34
E_CHG = 1.602176634e-19
V_F = 1.0e6
GAMMA_1 = 0.40
V3_RATIO = 0.12
U0_EV = 0.060
B_TESLA = 7.41
STATE_IDX = 3  # conduction Landau level above gap at E = 88.81 meV (m = 0 sector)
L_GRID = 5.9
N_GRID = 201

ORANGE = "#D95300"
CHARCOAL = "#1F2937"
SLATE = "#475569"


def build_blg_continuum(tau: int, sB: int, v3_ratio: float = V3_RATIO, n_osc: int = N_OSC):
    """Delegate four-band Bernal BLG Landau Hamiltonian [End Matter Eq. (C1)] to ``nqo_core``."""
    sys_b = build_blg_4band_si(
        n_osc=n_osc,
        v3_ratio=v3_ratio,
        gamma1=GAMMA_1,
        U0=U0_EV,
        B_T=B_TESLA,
        vF=V_F,
        tau_v=tau,
        sB=sB,
        paired_cutoff=True,
    )
    return sys_b.evals, sys_b.evecs, sys_b.eta_x, sys_b.eta_y, sys_b.keep


def osc_basis_grid(X: np.ndarray, Y: np.ndarray, sB: int, n_osc: int = N_OSC):
    """Delegate symmetric-gauge m = 0 basis grid to ``nqo_core``."""
    return symmetric_gauge_basis(X, Y, n_osc=n_osc, sB=sB, lB=1.0)


def op_to_realspace(O_red: np.ndarray, keep: list[int], phis: np.ndarray, n_osc: int = N_OSC):
    """Delegate real-space density projection to ``nqo_core``."""
    return project_operator_to_realspace(O_red, keep, phis, n_internal=4, n_osc=n_osc)


def eval_flank(evals, U, eta_op, keep, phis, E0, hwc, tG):
    """Delegate rising-flank local-filling vs steady-state kernels to ``nqo_core``."""
    res = eval_realspace_flank_densities(
        evals, U, eta_op, keep, phis, n_internal=4, n_osc=N_OSC,
        E_level=E0, hwc=hwc, tilde_Gamma=tG, dE=1e-6,
    )
    return res["rho_inj"], res["rho_F"], res["eta_inj"], res["eta_F"]


def draw_panel(ax, X, Y, Z, rho_eq, norm, title, panel_tag, arrow_vec=None, ghost_vec=None,
               badge=None, show_y=False, show_x=False, cmap="RdBu_r"):
    im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap, norm=norm, rasterized=True)
    ax.contour(X, Y, rho_eq, levels=[0.35 * np.max(rho_eq)], colors=CHARCOAL, linewidths=0.72, alpha=0.82)
    ax.axhline(0.0, color=CHARCOAL, lw=0.45, ls=":", alpha=0.45)
    ax.axvline(0.0, color=CHARCOAL, lw=0.45, ls=":", alpha=0.45)

    if ghost_vec is not None:
        ax.annotate("", xy=ghost_vec, xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.25",
                                    color=SLATE, lw=1.0, ls="--", shrinkA=0, shrinkB=0))
    if arrow_vec is not None and np.hypot(*arrow_vec) > 0.16:
        alen = np.hypot(*arrow_vec)
        hl = 0.48 if alen >= 0.7 else 0.34
        hw = 0.30 if alen >= 0.7 else 0.22
        ax.annotate("", xy=arrow_vec, xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                    color=ORANGE, lw=1.75, shrinkA=0, shrinkB=0))

    ax.text(0.05, 0.94, panel_tag, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.6, fontweight="bold", color=CHARCOAL)

    if badge:
        ax.text(0.50, 0.04, badge, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6.5, color=CHARCOAL)

    ax.set_title(title, fontsize=6.9, pad=3.5, color=CHARCOAL)
    ax.set_xlim(-L_GRID, L_GRID)
    ax.set_ylim(-L_GRID, L_GRID)
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([-4, 0, 4])
    ax.set_aspect("equal")
    ax.tick_params(direction="in", length=2.4, width=0.55, pad=2.0)
    if show_x:
        ax.set_xlabel(r"$x/\ell_B$", labelpad=1.8)
    else:
        ax.set_xticklabels([])
    if show_y:
        ax.set_ylabel(r"$y/\ell_B$", labelpad=1.5)
    else:
        ax.set_yticklabels([])
    return im


def build_figS8():
    """Build the 8-panel Supplemental Figure S8 and return ``(figure, diagnostics)``."""
    started = time.monotonic()
    gx = np.linspace(-L_GRID, L_GRID, N_GRID)
    X, Y = np.meshgrid(gx, gx)
    th = np.arctan2(Y, X)

    ev_p, U_p, ex_p, ey_p, keep_p = build_blg_continuum(+1, +1, V3_RATIO)
    ev_0p, U_0p, ex_0p, ey_0p, keep_0p = build_blg_continuum(+1, +1, 0.0)
    ev_m, U_m, ex_m, ey_m, keep_m = build_blg_continuum(-1, -1, V3_RATIO)
    ev_0m, U_0m, ex_0m, ey_0m, keep_0m = build_blg_continuum(-1, -1, 0.0)

    phis_p = osc_basis_grid(X, Y, +1)
    phis_m = osc_basis_grid(X, Y, -1)

    pos_p = np.where((ev_p > 0.032) & (ev_p < 0.25))[0]
    pos_m = np.where((ev_m > 0.032) & (ev_m < 0.25))[0]

    E_p = float(ev_p[pos_p[STATE_IDX]])
    hwc_p = float(0.5 * (ev_p[pos_p[STATE_IDX + 1]] - ev_p[pos_p[STATE_IDX - 1]]))
    psi_p = U_p[:, pos_p[STATE_IDX]]
    rho_eq_p = op_to_realspace(np.outer(psi_p, psi_p.conj()), keep_p, phis_p)
    y3_p = float(np.real(psi_p.conj() @ (ey_p @ ey_p @ ey_p) @ psi_p))

    E_m = float(ev_m[pos_m[STATE_IDX]])
    hwc_m = float(0.5 * (ev_m[pos_m[STATE_IDX + 1]] - ev_m[pos_m[STATE_IDX - 1]]))
    psi_m = U_m[:, pos_m[STATE_IDX]]
    rho_eq_m = op_to_realspace(np.outer(psi_m, psi_m.conj()), keep_m, phis_m)
    y3_m = float(np.real(psi_m.conj() @ (ey_m @ ey_m @ ey_m) @ psi_m))

    # Angular harmonic purity check on equilibrium contour
    mask_ring = rho_eq_p > 0.25 * np.max(rho_eq_p)
    c0 = float(np.mean(rho_eq_p[mask_ring]))
    sin3_amp = float(2.0 * np.mean(rho_eq_p[mask_ring] * np.sin(3.0 * th[mask_ring])) / c0)
    cos6_amp = float(2.0 * np.mean(rho_eq_p[mask_ring] * np.cos(6.0 * th[mask_ring])) / c0)

    # Top row: E || y (+K, +B_z)
    ry_06 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E_p, hwc_p, 0.06)
    ry_35 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E_p, hwc_p, 0.35)
    ry_120 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E_p, hwc_p, 1.20)

    # Bottom row: E || x (+K, +B_z vs Theta-partner -K, -B_z)
    rx_p06 = eval_flank(ev_p, U_p, ex_p, keep_p, phis_p, E_p, hwc_p, 0.06)
    rx_0p06 = eval_flank(ev_0p, U_0p, ex_0p, keep_0p, phis_p, E_p, hwc_p, 0.06)
    rx_p35 = eval_flank(ev_p, U_p, ex_p, keep_p, phis_p, E_p, hwc_p, 0.35)
    rx_0p35 = eval_flank(ev_0p, U_0p, ex_0p, keep_0p, phis_p, E_p, hwc_p, 0.35)
    rx_m35 = eval_flank(ev_m, U_m, ex_m, keep_m, phis_m, E_m, hwc_m, 0.35)
    rx_0m35 = eval_flank(ev_0m, U_0m, ex_0m, keep_0m, phis_m, E_m, hwc_m, 0.35)

    def odd_warping(r_F, r_F0):
        return (0.5 * (r_F - r_F[:, ::-1]) - 0.5 * (r_F0 - r_F0[:, ::-1])) / np.max(np.abs(r_F))

    w_p06 = odd_warping(rx_p06[1], rx_0p06[1])
    w_p35 = odd_warping(rx_p35[1], rx_0p35[1])
    w_m35 = odd_warping(rx_m35[1], rx_0m35[1])
    vw_odd = max(np.max(np.abs(w_p06)), np.max(np.abs(w_p35)), np.max(np.abs(w_m35)))

    rat_06 = ry_06[3] / ry_06[2]
    rat_35 = ry_35[3] / ry_35[2]
    rat_120 = ry_120[3] / ry_120[2]
    ch_p06 = rx_p06[3] / (ry_06[2] - ry_06[3])
    ch_p35 = rx_p35[3] / (ry_35[2] - ry_35[3])
    ch_m35 = rx_m35[3] / (ry_35[2] - ry_35[3])

    with plt.rc_context({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "axes.labelsize": 7.6,
        "axes.titlesize": 7.3,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#222222",
        "text.color": "#222222",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }):
        W_IN, H_IN = 178.0 / 25.4, 88.0 / 25.4
        fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
        fig.patch.set_facecolor("white")

        gs = fig.add_gridspec(
            2, 5,
            width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
            left=0.104, right=0.928, bottom=0.105, top=0.905,
            wspace=0.16, hspace=0.35,
        )

        norm_full = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
        norm_odd = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

        # ---- Row 1: E || y (B_z-even, +K, +B_z) ----
        ax_a = fig.add_subplot(gs[0, 0])
        im_row1 = draw_panel(
            ax_a, X, Y, ry_06[0] / np.max(np.abs(ry_06[0])), rho_eq_p, norm_full,
            title=r"$\delta\rho_{\mathrm{inj}}^{(2)}$ ($\tilde{\Gamma}=0.06$)",
            panel_tag="(a)", arrow_vec=(0.0, -2.0),
            badge=r"$\langle\eta_y\rangle_{\mathrm{inj}}<0$", show_y=True,
        )

        ax_b = fig.add_subplot(gs[0, 1])
        draw_panel(
            ax_b, X, Y, ry_06[1] / np.max(np.abs(ry_06[0])), rho_eq_p, norm_full,
            title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=0.06$)",
            panel_tag="(b)", ghost_vec=(0.0, -2.0), arrow_vec=(0.0, -2.0 * rat_06),
            badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_06:+.2f}$",
        )

        ax_c = fig.add_subplot(gs[0, 2])
        draw_panel(
            ax_c, X, Y, ry_35[1] / np.max(np.abs(ry_35[0])), rho_eq_p, norm_full,
            title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=0.35$)",
            panel_tag="(c)", ghost_vec=(0.0, -2.0), arrow_vec=(0.0, -2.0 * rat_35),
            badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_35:+.2f}$",
        )

        ax_d = fig.add_subplot(gs[0, 3])
        draw_panel(
            ax_d, X, Y, ry_120[1] / np.max(np.abs(ry_120[0])), rho_eq_p, norm_full,
            title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=1.20$)",
            panel_tag="(d)", ghost_vec=(0.0, -2.0), arrow_vec=(0.0, -2.0 * rat_120),
            badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_120:+.2f}$",
        )

        cax1 = fig.add_subplot(gs[0, 4])
        cb1 = fig.colorbar(im_row1, cax=cax1, ticks=[-1, 0, 1])
        cb1.set_label(r"$\delta\rho^{(2)}/\max|\delta\rho_{\mathrm{inj}}^{(2)}|$", fontsize=7.0, labelpad=2.5)
        cb1.ax.tick_params(direction="in", length=2.2, width=0.55, labelsize=6.6)
        cb1.outline.set_linewidth(0.55)

        # ---- Row 2: E || x (B_z-odd, Theta-paired valleys) ----
        ax_e = fig.add_subplot(gs[1, 0])
        draw_panel(
            ax_e, X, Y, rx_p35[0] / np.max(np.abs(rx_p35[0])), rho_eq_p, norm_full,
            title=r"$\delta\rho_{\mathrm{inj}}^{(2)}$ ($+K,+B_z,\tilde{\Gamma}=0.35$)",
            panel_tag="(e)", badge=r"$\langle\eta_x\rangle_{\mathrm{inj}}=0$",
            show_y=True, show_x=True,
        )

        ax_f = fig.add_subplot(gs[1, 1])
        im_row2 = draw_panel(
            ax_f, X, Y, w_p06 / vw_odd, rho_eq_p, norm_odd,
            title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($+K,+B_z,0.06$)",
            panel_tag="(f)", arrow_vec=(np.sign(rx_p06[3]) * 5.8 * abs(ch_p06), 0.0),
            badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_p06:+.2f}$",
            show_x=True,
        )

        ax_g = fig.add_subplot(gs[1, 2])
        draw_panel(
            ax_g, X, Y, w_p35 / vw_odd, rho_eq_p, norm_odd,
            title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($+K,+B_z,0.35$)",
            panel_tag="(g)", arrow_vec=(np.sign(rx_p35[3]) * 5.8 * abs(ch_p35), 0.0),
            badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_p35:+.2f}$",
            show_x=True,
        )

        ax_h = fig.add_subplot(gs[1, 3])
        draw_panel(
            ax_h, X, Y, w_m35 / vw_odd, rho_eq_m, norm_odd,
            title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($-K,-B_z,0.35$)",
            panel_tag="(h)", arrow_vec=(np.sign(rx_m35[3]) * 5.8 * abs(ch_m35), 0.0),
            badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_m35:+.2f}$",
            show_x=True,
        )

        cax2 = fig.add_subplot(gs[1, 4])
        cb2 = fig.colorbar(im_row2, cax=cax2, ticks=[-1, 0, 1])
        cb2.set_label(r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}/\mathrm{max}$", fontsize=7.0, labelpad=2.5)
        cb2.ax.tick_params(direction="in", length=2.2, width=0.55, labelsize=6.6)
        cb2.outline.set_linewidth(0.55)

        fig.text(0.026, 0.72, r"$\mathbf{E}\parallel y$" + "\n" + r"($B_z$-even)",
                 ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color=CHARCOAL)
        fig.text(0.026, 0.29, r"$\mathbf{E}\parallel x$" + "\n" + r"($B_z$-odd)",
                 ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color=CHARCOAL)

    diagnostics = dict(
        figure="S8",
        builder="plot_figS8_blg_quantum_rho.build_figS8",
        model="4-band Bernal BLG Eq. (C1)",
        N_osc=N_OSC,
        B_T=B_TESLA,
        U0_meV=U0_EV * 1e3,
        v3_over_vF=V3_RATIO,
        E_meV=E_p * 1e3,
        E_theta_partner_meV=E_m * 1e3,
        hwc_meV=hwc_p * 1e3,
        eta_y3_plusK_plusB=y3_p,
        eta_y3_minusK_minusB=y3_m,
        sin3_over_cos6=abs(sin3_amp) / (abs(cos6_amp) + 1e-12),
        sin3_amp=sin3_amp,
        cos6_amp=cos6_amp,
        washout_ratios={"0.06": rat_06, "0.35": rat_35, "1.20": rat_120},
        x_inj_centroid=rx_p35[2],
        chi_o_over_chi_e={"+Bz_0.06": ch_p06, "+Bz_0.35": ch_p35, "-Bz_0.35": ch_m35},
        elapsed_seconds=float(time.monotonic() - started),
    )
    return fig, diagnostics


if __name__ == "__main__":
    import json
    fig, diag = build_figS8()
    out_dir = SRC.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figS8_blg_quantum_rho.pdf", dpi=600, facecolor="white")
    fig.savefig(out_dir / "figS8_blg_quantum_rho.svg", dpi=600, facecolor="white")
    plt.close(fig)
    print(json.dumps(diag, indent=2))
