#!/usr/bin/env python3
"""Production script for PRL End Matter Figure 4 (native double-column: 178 x 88 mm).
Exact real-space quantum verification of Main Fig. 1(b,c) and Eqs. (1)-(2)
for the hexagonally warped Dirac surface state Eq. (8) (n = 4, rising flank A'_4 > 0,
lambda_w = +0.042 in natural units e = hbar = v_F = |B_z| = 1, paired-doublet cutoff N_osc = 22):

  Top row (a)-(d): E || y (B_z-even static-octupole channel, +B_z)
    (a) Local injection delta rho_inj^(2) at tilde_Gamma = 0.06 (<eta_y>_inj < 0)
    (b) Steady state delta rho_F^(2) at tilde_Gamma = 0.06 (multi-turn washout)
    (c) Steady state delta rho_F^(2) at tilde_Gamma = 0.35 (partial washout)
    (d) Steady state delta rho_F^(2) at tilde_Gamma = 1.20 (overdamped tracking)

  Bottom row (e)-(h): E || x (B_z-odd chiral-circulation channel)
    (e) Local injection delta rho_inj^(2) at tilde_Gamma = 0.35, +B_z (symmetric, <eta_x>_inj = 0)
    (f) Odd-x chiral warping shift delta rho_{F,odd}^(2) at +B_z, tilde_Gamma = 0.06
    (g) Odd-x chiral warping shift delta rho_{F,odd}^(2) at +B_z, tilde_Gamma = 0.35 (<eta_x>_F < 0)
    (h) Odd-x chiral warping shift delta rho_{F,odd}^(2) at -B_z, tilde_Gamma = 0.35 (<eta_x>_F > 0)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.special import gammaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.text import Text
import matplotlib.patheffects as pe
import pymupdf as fitz

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "figures"
OUT_ARC_PDF = OUT_DIR / "fig4_quantum_rho_evolution.pdf"
OUT_ARC_SVG = OUT_DIR / "fig4_quantum_rho_evolution.svg"

N_OSC = 22
LAM_W = 0.042
L_GRID = 5.6
N_GRID = 201

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 7.4,
    "axes.labelsize": 7.6,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.frameon": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#222222",
    "text.color": "#222222",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

ORANGE = "#D95300"
CHARCOAL = "#1F2937"
SLATE = "#475569"
HALO = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]


def build_dirac_system(sB: int, lam_w: float):
    dim = 2 * N_OSC
    a = np.zeros((N_OSC, N_OSC), dtype=complex)
    for nu in range(N_OSC - 1):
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
    H[:N_OSC, N_OSC:] = -1j * Pi_m
    H[N_OSC:, :N_OSC] = +1j * Pi_p
    Hw_orb = 0.5 * lam_w * (Pi_p @ Pi_p @ Pi_p + Pi_m @ Pi_m @ Pi_m)
    H[:N_OSC, :N_OSC] += Hw_orb
    H[N_OSC:, N_OSC:] -= Hw_orb

    # Paired-doublet truncation removing unpaired top spinor component
    drop = (N_OSC - 1) if sB == +1 else (2 * N_OSC - 1)
    keep = [i for i in range(dim) if i != drop]

    H = H[np.ix_(keep, keep)]
    eta_x = np.block([[eta_x_orb, np.zeros_like(eta_x_orb)],
                      [np.zeros_like(eta_x_orb), eta_x_orb]])[np.ix_(keep, keep)]
    eta_y = np.block([[eta_y_orb, np.zeros_like(eta_y_orb)],
                      [np.zeros_like(eta_y_orb), eta_y_orb]])[np.ix_(keep, keep)]
    evals, evecs = np.linalg.eigh(H)
    return evals, evecs, eta_x, eta_y, keep


def osc_basis_grid(X: np.ndarray, Y: np.ndarray, sB: int):
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    r2 = r * r
    phis = np.zeros((N_OSC,) + X.shape, dtype=complex)
    for nu in range(N_OSC):
        if nu == 0:
            R_nu = np.exp(-0.25 * r2) / np.sqrt(2.0 * np.pi)
        else:
            log_R = (
                -0.5 * np.log(2.0 * np.pi)
                - 0.5 * gammaln(nu + 1.0)
                + nu * np.log(np.maximum(r, 1e-30) / np.sqrt(2.0))
                - 0.25 * r2
            )
            R_nu = np.exp(log_R)
        phis[nu] = (1j ** nu) * np.exp(1j * sB * nu * th) * R_nu
    return phis


def op_to_realspace(O_red, keep, phis):
    dim = 2 * N_OSC
    O_full = np.zeros((dim, dim), dtype=complex)
    O_full[np.ix_(keep, keep)] = O_red
    O_orb = O_full[:N_OSC, :N_OSC] + O_full[N_OSC:, N_OSC:]
    return np.einsum("mn,mxy,nxy->xy", O_orb, phis, phis.conj(), optimize=True).real


def eval_flank(evals, U, eta_op, keep, phis, E4, hwc, tG):
    gamma = tG * hwc
    mu = E4 - min(0.58 * gamma, 0.25 * hwc)
    e2 = eta_op @ eta_op

    def ops(E):
        Gr_d = 1.0 / (E - evals + 1j * gamma)
        Ga_d = Gr_d.conj()
        A_d = (gamma / np.pi) * (Gr_d * Ga_d).real
        Gr = (U * Gr_d) @ U.conj().T
        Ga = (U * Ga_d) @ U.conj().T
        A0 = (U * A_d) @ U.conj().T
        return 0.5 * (e2 @ A0 + A0 @ e2), (gamma / np.pi) * (Gr @ e2 @ Ga)

    dE = 1e-4
    ip, fp = ops(mu + dE)
    im, fm = ops(mu - dE)
    O_inj = (ip - im) / (2.0 * dE)
    O_F = (fp - fm) / (2.0 * dE)

    r_inj = op_to_realspace(O_inj, keep, phis)
    r_F = op_to_realspace(O_F, keep, phis)
    val_inj = float(np.real(np.trace(eta_op @ O_inj)))
    val_F = float(np.real(np.trace(eta_op @ O_F)))
    return r_inj, r_F, val_inj, val_F


def draw_panel(ax, X, Y, Z, rho_eq, norm, title, panel_tag, arrow_vec=None, ghost_vec=None,
               badge=None, show_y=False, show_x=False, cmap="RdBu_r"):
    im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap, norm=norm, rasterized=True)
    ax.contour(X, Y, rho_eq, levels=[0.35 * np.max(rho_eq)], colors=CHARCOAL, linewidths=0.72, alpha=0.80)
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

    t_tag = ax.text(0.05, 0.94, panel_tag, transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.6, fontweight="bold", color=CHARCOAL)
    t_tag.set_path_effects(HALO)

    if badge:
        t_b = ax.text(0.50, 0.05, badge, transform=ax.transAxes, ha="center", va="bottom",
                      fontsize=6.6, color=CHARCOAL)
        t_b.set_path_effects(HALO)

    ax.set_title(title, fontsize=7.1, pad=3.5, color=CHARCOAL)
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


def audit_pdf(fig, pdf_path: Path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    factor = 72.0 / fig.dpi
    H_pt = fig.get_figheight() * 72.0
    labels = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        b = t.get_window_extent(renderer)
        if b.width < 0.1 or b.height < 0.1:
            continue
        labels.append({
            "text": t.get_text(),
            "rect": [b.x0 * factor, H_pt - b.y1 * factor, b.x1 * factor, H_pt - b.y0 * factor],
        })
    overlaps = []
    for i, a in enumerate(labels):
        ra = fitz.Rect(a["rect"])
        aa = fitz.Rect(ra.x0 + 0.35, ra.y0 + 0.35, ra.x1 - 0.35, ra.y1 - 0.35)
        for b in labels[i + 1:]:
            rb = fitz.Rect(b["rect"])
            bb = fitz.Rect(rb.x0 + 0.35, rb.y0 + 0.35, rb.x1 - 0.35, rb.y1 - 0.35)
            inter = aa & bb
            if not inter.is_empty and inter.get_area() > 0.4:
                overlaps.append((a["text"], b["text"], round(inter.get_area(), 2)))
    with fitz.open(pdf_path) as doc:
        page = doc[0]
        w_mm = page.rect.width * 25.4 / 72.0
        h_mm = page.rect.height * 25.4 / 72.0
    return {"size_mm": (round(w_mm, 2), round(h_mm, 2)), "n_labels": len(labels),
            "overlaps": overlaps, "passed": len(overlaps) == 0}


def main():
    gx = np.linspace(-L_GRID, L_GRID, N_GRID)
    X, Y = np.meshgrid(gx, gx)

    # +B_z and -B_z warped + unwarped Dirac systems
    ev_p, U_p, ex_p, ey_p, keep_p = build_dirac_system(+1, +LAM_W)
    ev_0p, U_0p, ex_0p, ey_0p, keep_0p = build_dirac_system(+1, 0.0)
    ev_m, U_m, ex_m, ey_m, keep_m = build_dirac_system(-1, +LAM_W)
    ev_0m, U_0m, ex_0m, ey_0m, keep_0m = build_dirac_system(-1, 0.0)

    phis_p = osc_basis_grid(X, Y, +1)
    phis_m = osc_basis_grid(X, Y, -1)

    pos_p = np.where(ev_p > 0.5)[0]
    idx4_p = pos_p[3]
    E4_p = ev_p[idx4_p]
    hwc_p = 0.5 * (ev_p[pos_p[4]] - ev_p[pos_p[2]])
    psi4_p = U_p[:, idx4_p]
    rho_eq_p = op_to_realspace(np.outer(psi4_p, psi4_p.conj()), keep_p, phis_p)
    y3 = float(np.real(psi4_p.conj() @ (ey_p @ ey_p @ ey_p) @ psi4_p))

    pos_m = np.where(ev_m > 0.5)[0]
    idx4_m = pos_m[3]
    E4_m = ev_m[idx4_m]
    hwc_m = 0.5 * (ev_m[pos_m[4]] - ev_m[pos_m[2]])
    psi4_m = U_m[:, idx4_m]
    rho_eq_m = op_to_realspace(np.outer(psi4_m, psi4_m.conj()), keep_m, phis_m)

    # Top row: E || y (+B_z) at tilde_Gamma = 0.06, 0.35, 1.20
    ry_06 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E4_p, hwc_p, 0.06)
    ry_35 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E4_p, hwc_p, 0.35)
    ry_120 = eval_flank(ev_p, U_p, ey_p, keep_p, phis_p, E4_p, hwc_p, 1.20)

    # Bottom row: E || x (+B_z at 0.06, 0.35; -B_z at 0.35)
    rx_p06 = eval_flank(ev_p, U_p, ex_p, keep_p, phis_p, E4_p, hwc_p, 0.06)
    rx_0p06 = eval_flank(ev_0p, U_0p, ex_0p, keep_0p, phis_p, E4_p, hwc_p, 0.06)
    rx_p35 = eval_flank(ev_p, U_p, ex_p, keep_p, phis_p, E4_p, hwc_p, 0.35)
    rx_0p35 = eval_flank(ev_0p, U_0p, ex_0p, keep_0p, phis_p, E4_p, hwc_p, 0.35)
    rx_m35 = eval_flank(ev_m, U_m, ex_m, keep_m, phis_m, E4_m, hwc_m, 0.35)
    rx_0m35 = eval_flank(ev_0m, U_0m, ex_0m, keep_0m, phis_m, E4_m, hwc_m, 0.35)

    # Relative odd-x warping pile-up normalized by each state's max|rho_F|
    def odd_warping(r_F, r_F0):
        return (0.5 * (r_F - r_F[:, ::-1]) - 0.5 * (r_F0 - r_F0[:, ::-1])) / np.max(np.abs(r_F))

    w_p06 = odd_warping(rx_p06[1], rx_0p06[1])
    w_p35 = odd_warping(rx_p35[1], rx_0p35[1])
    w_m35 = odd_warping(rx_m35[1], rx_0m35[1])
    vw_odd = max(np.max(np.abs(w_p06)), np.max(np.abs(w_p35)), np.max(np.abs(w_m35)))

    # Channel ratios & centroid ratios
    rat_06 = ry_06[3] / ry_06[2]
    rat_35 = ry_35[3] / ry_35[2]
    rat_120 = ry_120[3] / ry_120[2]
    ch_p06 = rx_p06[3] / (ry_06[2] - ry_06[3])
    ch_p35 = rx_p35[3] / (ry_35[2] - ry_35[3])
    ch_m35 = rx_m35[3] / (ry_35[2] - ry_35[3])

    print(f"Warped Dirac n=4: E4={E4_p:.4f}, hwc={hwc_p:.4f}, <eta_y^3>_4={y3:+.4f}")
    print(f"E||y ratios <y>_F/<y>_inj: tG=0.06 -> {rat_06:+.3f}, 0.35 -> {rat_35:+.3f}, 1.20 -> {rat_120:+.3f}")
    print(f"E||x <x>_inj={rx_p35[2]:+.1e}; chi_o/chi_e: (+Bz,0.06)={ch_p06:+.3f}, (+Bz,0.35)={ch_p35:+.3f}, (-Bz,0.35)={ch_m35:+.3f}")

    # Native PRL double-column: 178 x 86 mm
    W_IN, H_IN = 178.0 / 25.4, 86.0 / 25.4
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 5,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
        left=0.104, right=0.928, bottom=0.105, top=0.905,
        wspace=0.14, hspace=0.34,
    )

    norm_full = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    norm_odd = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    # ---- Row 1: E || y (B_z-even static octupole) ----
    ax_a = fig.add_subplot(gs[0, 0])
    im_row1 = draw_panel(
        ax_a, X, Y, ry_06[0] / np.max(np.abs(ry_06[0])), rho_eq_p, norm_full,
        title=r"$\delta\rho_{\mathrm{inj}}^{(2)}$ ($\tilde{\Gamma}=0.06$)",
        panel_tag="(a)", arrow_vec=(0.0, -1.9),
        badge=r"$\langle\eta_y\rangle_{\mathrm{inj}}<0$", show_y=True,
    )

    ax_b = fig.add_subplot(gs[0, 1])
    draw_panel(
        ax_b, X, Y, ry_06[1] / np.max(np.abs(ry_06[0])), rho_eq_p, norm_full,
        title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=0.06$)",
        panel_tag="(b)", ghost_vec=(0.0, -1.9), arrow_vec=(0.0, -1.9 * rat_06),
        badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_06:+.2f}$",
    )

    ax_c = fig.add_subplot(gs[0, 2])
    draw_panel(
        ax_c, X, Y, ry_35[1] / np.max(np.abs(ry_35[0])), rho_eq_p, norm_full,
        title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=0.35$)",
        panel_tag="(c)", ghost_vec=(0.0, -1.9), arrow_vec=(0.0, -1.9 * rat_35),
        badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_35:+.2f}$",
    )

    ax_d = fig.add_subplot(gs[0, 3])
    draw_panel(
        ax_d, X, Y, ry_120[1] / np.max(np.abs(ry_120[0])), rho_eq_p, norm_full,
        title=r"$\delta\rho_{\mathcal{F}}^{(2)}$ ($\tilde{\Gamma}=1.20$)",
        panel_tag="(d)", ghost_vec=(0.0, -1.9), arrow_vec=(0.0, -1.9 * rat_120),
        badge=rf"$\langle\eta_y\rangle_{{\mathcal{{F}}}}/\langle\eta_y\rangle_{{\mathrm{{inj}}}}={rat_120:+.2f}$",
    )

    cax1 = fig.add_subplot(gs[0, 4])
    cb1 = fig.colorbar(im_row1, cax=cax1, ticks=[-1, 0, 1])
    cb1.set_label(r"$\delta\rho^{(2)}/\max|\delta\rho_{\mathrm{inj}}^{(2)}|$", fontsize=7.0, labelpad=2.5)
    cb1.ax.tick_params(direction="in", length=2.2, width=0.55, labelsize=6.6)
    cb1.outline.set_linewidth(0.55)

    # ---- Row 2: E || x (B_z-odd chiral circulation) ----
    ax_e = fig.add_subplot(gs[1, 0])
    draw_panel(
        ax_e, X, Y, rx_p35[0] / np.max(np.abs(rx_p35[0])), rho_eq_p, norm_full,
        title=r"$\delta\rho_{\mathrm{inj}}^{(2)}$ ($+B_z,\,\tilde{\Gamma}=0.35$)",
        panel_tag="(e)", badge=r"$\langle\eta_x\rangle_{\mathrm{inj}}=0$",
        show_y=True, show_x=True,
    )

    ax_f = fig.add_subplot(gs[1, 1])
    im_row2 = draw_panel(
        ax_f, X, Y, w_p06 / vw_odd, rho_eq_p, norm_odd,
        title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($+B_z,\,\tilde{\Gamma}=0.06$)",
        panel_tag="(f)", arrow_vec=(np.sign(rx_p06[3]) * 5.8 * abs(ch_p06), 0.0),
        badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_p06:+.2f}$",
        show_x=True,
    )

    ax_g = fig.add_subplot(gs[1, 2])
    draw_panel(
        ax_g, X, Y, w_p35 / vw_odd, rho_eq_p, norm_odd,
        title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($+B_z,\,\tilde{\Gamma}=0.35$)",
        panel_tag="(g)", arrow_vec=(np.sign(rx_p35[3]) * 5.8 * abs(ch_p35), 0.0),
        badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_p35:+.2f}$",
        show_x=True,
    )

    ax_h = fig.add_subplot(gs[1, 3])
    draw_panel(
        ax_h, X, Y, w_m35 / vw_odd, rho_eq_m, norm_odd,
        title=r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}$ ($-B_z,\,\tilde{\Gamma}=0.35$)",
        panel_tag="(h)", arrow_vec=(np.sign(rx_m35[3]) * 5.8 * abs(ch_m35), 0.0),
        badge=rf"$\Delta\chi_o/\Delta\chi_e={ch_m35:+.2f}$",
        show_x=True,
    )

    cax2 = fig.add_subplot(gs[1, 4])
    cb2 = fig.colorbar(im_row2, cax=cax2, ticks=[-1, 0, 1])
    cb2.set_label(r"$\delta\rho_{\mathcal{F},\mathrm{odd}}^{(2)}/\mathrm{max}$", fontsize=7.0, labelpad=2.5)
    cb2.ax.tick_params(direction="in", length=2.2, width=0.55, labelsize=6.6)
    cb2.outline.set_linewidth(0.55)

    # Row header labels on the far left margin
    fig.text(0.026, 0.72, r"$\mathbf{E}\parallel y$" + "\n" + r"($B_z$-even)",
             ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color=CHARCOAL)
    fig.text(0.026, 0.29, r"$\mathbf{E}\parallel x$" + "\n" + r"($B_z$-odd)",
             ha="center", va="center", rotation=90, fontsize=7.6, fontweight="bold", color=CHARCOAL)

    OUT_ARC_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_ARC_PDF, dpi=600, facecolor="white")
    fig.savefig(OUT_ARC_SVG, dpi=600, facecolor="white")
    rep = audit_pdf(fig, OUT_ARC_PDF)
    plt.close(fig)
    print(f"End Matter Fig. 4: {rep['size_mm'][0]}x{rep['size_mm'][1]} mm | labels={rep['n_labels']} | passed={rep['passed']}")
    if rep["overlaps"]:
        print("  OVERLAPS:", rep["overlaps"])
        raise SystemExit("Fig. 4 overlap check failed!")


if __name__ == "__main__":
    main()
