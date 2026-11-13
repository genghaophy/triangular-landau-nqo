#!/usr/bin/env python3
"""Flagship Two-Column Figure 1 (Streamlined Minimal-Text PRL Edition):
  (a) Equilibrium orbit: exact symmetric-gauge |Psi_n(r)|^2 (n=4, m_g=0) for +B_z
      and -B_z, showing B_z-even triangular ridge and B_z-odd chiral current j_conv.
  (b) 3-step dipole loop: closed Landau-level ring alpha -> gamma -> beta -> alpha
      (two electric-field inputs eta_|| + one velocity output v_||) enabled by
      |n> + |n+-3> mixing.
  (c) Driven wavepacket: B_z-even unidirectional nonequilibrium dipole -e delta<eta_||>^(2)
      (flat base vs sharp apex) vs B_z-odd chiral edge relay <eta_|| v_|| eta_||>_alpha.
  (d) Angular parity: 2x2 polar 3phi rose matrix for +B_z and -B_z.
"""
from pathlib import Path
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fig1v2-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fig1v2-cache"))

import numpy as np
import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "src-code/data/fig1_landau_orbit_cache.npz"
OUT = ROOT / "figures/fig1_landau_mechanism"
ARTIFACT_PNG = ROOT / "figures/supplemental_previews/fig1_landau_mechanism_preview.png"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "legend.frameon": False,
    "axes.linewidth": 0.60,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "savefig.transparent": False,
})

INK = "#141A24"
MUTED = "#526071"
GRID = "#D0D8E2"
ODD_COL = "#B5381A"    # Red: B_z-odd (cos 3phi)
EVEN_COL = "#281E68"   # Indigo: B_z-even (sin 3phi)
TEAL_COL = "#0F766E"   # Flat-edge highlight
AMBER_COL = "#B45309"  # Electric-field input

DENS_CMAP = LinearSegmentedColormap.from_list(
    "dens_indigo", ["#FFFFFF", "#F2F1FA", "#D6D3EE", "#948EC9", "#4E4498", "#281E68"]
)


def arrow(ax, p0, p1, color, lw=1.0, ms=5.8, rad=0.0, z=5, ls="-"):
    cs = f"arc3,rad={rad}" if rad else "arc3,rad=0"
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle=cs,
        arrowstyle=f"-|>,head_length={0.33*ms},head_width={0.21*ms}",
        lw=lw, linestyle=ls, color=color, shrinkA=0, shrinkB=0, zorder=z
    ))


def frame(ax, lim, xlabel, ylabel, show_axes_labels=True):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#D0D7E2")
        s.set_linewidth(0.50)
    arrow(ax, (-0.92 * lim, 0.0), (0.95 * lim, 0.0), "#B8C4D4", lw=0.52, ms=4.2, z=2.0)
    arrow(ax, (0.0, -0.92 * lim), (0.0, 0.95 * lim), "#B8C4D4", lw=0.52, ms=4.2, z=2.0)
    if show_axes_labels:
        ax.text(0.92 * lim, -0.07 * lim, xlabel, ha="right", va="top", fontsize=7.8, color=MUTED)
        ax.text(0.08 * lim, 0.93 * lim, ylabel, ha="left", va="top", fontsize=7.8, color=MUTED)


def draw_equilibrium_rspace(ax, d, i, density_norm, badge_text):
    xy, rho = d["xy"], d["density"][i]
    th = d["angle"]
    lim = 4.82
    half_px = 0.5 * (xy[1] - xy[0])
    extent = [xy[0] - half_px, xy[-1] + half_px, xy[0] - half_px, xy[-1] + half_px]

    ax.imshow(rho, extent=extent, origin="lower", cmap=DENS_CMAP,
              norm=density_norm, interpolation="bilinear", rasterized=True, zorder=0)
    frame(ax, lim, r"$x$", r"$y$", show_axes_labels=(i == 0))

    ax.plot(*d["orbit_circle"], color=MUTED, lw=0.52, ls=(0, (2.0, 2.0)), zorder=3)

    rr = d["ridge_r"][i]
    line, = ax.plot(rr * np.cos(th), rr * np.sin(th), color=EVEN_COL, lw=1.18, zorder=4.5)
    line.set_path_effects([pe.Stroke(linewidth=1.7, foreground="white"), pe.Normal()])

    for j, a in enumerate(np.deg2rad([270, 30, 150])):
        r_ap = float(np.interp(a, th, rr))
        r_start = 1.55 if j == 0 else 1.95
        lw_lobe = 1.00 if j == 0 else 0.75
        arrow(ax, (r_start * np.cos(a), r_start * np.sin(a)),
              (r_ap * np.cos(a), r_ap * np.sin(a)),
              EVEN_COL, lw=lw_lobe, ms=5.8 if j == 0 else 4.8, z=5.5)
        ax.plot(r_ap * np.cos(a), r_ap * np.sin(a), "o", ms=2.0 if j == 0 else 1.5, color=EVEN_COL, zorder=6)
    ax.plot(0, 0, "o", ms=1.6, color=INK, zorder=6.5)

    clockwise = (i == 0)
    r_arc = 3.32
    for base_deg in (90, 210, 330):
        a0, a1 = (base_deg + 22, base_deg - 22) if clockwise else (base_deg - 22, base_deg + 22)
        t_arc = np.deg2rad(np.linspace(a0, a1, 35))
        xj, yj = r_arc * np.cos(t_arc), r_arc * np.sin(t_arc)
        lw_c = 1.00 if base_deg == 90 else 0.78
        ms_c = 5.6 if base_deg == 90 else 4.8
        ax.plot(xj[:-4], yj[:-4], color=ODD_COL, lw=lw_c, solid_capstyle="round", zorder=6)
        arrow(ax, (xj[-6], yj[-6]), (xj[-1], yj[-1]), ODD_COL, lw=lw_c, ms=ms_c, z=6)

    ax.text(-0.90 * lim, 0.90 * lim, badge_text, ha="left", va="top",
            fontsize=8.2, color=INK,
            path_effects=[pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()], zorder=8)


def draw_landau_ring(ax):
    """Panel (b): Top = |n>, |n+1>, |n+2>, |n+3> ladder transitions; Bottom = 3-step loop D_{alpha beta gamma}."""
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-2.26, 2.26)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------------------------------------------------------
    # Top half: Bare Landau ladder |n>, |n+1>, |n+2>, |n+3>
    # ------------------------------------------------------------------
    y_lvls = [0.54, 1.06, 1.58, 2.10]
    lvl_labels = [r"$|n\rangle$", r"$|n\!+\!1\rangle$", r"$|n\!+\!2\rangle$", r"$|n\!+\!3\rangle$"]
    x_bar0, x_bar1 = -0.60, 0.32

    for i, (yl, lbl) in enumerate(zip(y_lvls, lvl_labels)):
        col_bar = EVEN_COL if i in (0, 3) else "#64748B"
        lw_bar = 1.35 if i in (0, 3) else 1.00
        ax.plot([x_bar0, x_bar1], [yl, yl], color=col_bar, lw=lw_bar, solid_capstyle="round", zorder=3)
        ax.text(x_bar0 - 0.10, yl, lbl, ha="right", va="center", fontsize=7.8,
                color=EVEN_COL if i in (0, 3) else INK)

    # Three Delta n = +1 steps climbing the ladder
    x_step = -0.14
    arrow(ax, (x_step, y_lvls[0] + 0.05), (x_step, y_lvls[1] - 0.05), AMBER_COL, lw=1.20, ms=5.2, z=4)
    arrow(ax, (x_step, y_lvls[1] + 0.05), (x_step, y_lvls[2] - 0.05), AMBER_COL, lw=1.20, ms=5.2, z=4)
    arrow(ax, (x_step, y_lvls[2] + 0.05), (x_step, y_lvls[3] - 0.05), ODD_COL, lw=1.20, ms=5.2, z=4)

    ax.text(x_step - 0.10, 0.5 * (y_lvls[0] + y_lvls[1]), r"$+1$", ha="right", va="center", fontsize=7.0, color=AMBER_COL)
    ax.text(x_step - 0.10, 0.5 * (y_lvls[1] + y_lvls[2]), r"$+1$", ha="right", va="center", fontsize=7.0, color=AMBER_COL)
    ax.text(x_step - 0.10, 0.5 * (y_lvls[2] + y_lvls[3]), r"$+1$", ha="right", va="center", fontsize=7.0, color=ODD_COL)

    # Right warping arch: H_w (Delta n = +-3) bidirectional mixing |n+3> <-> |n>
    ax.add_patch(FancyArrowPatch(
        (x_bar1 + 0.04, y_lvls[3] - 0.02), (x_bar1 + 0.04, y_lvls[0] + 0.02),
        connectionstyle="arc3,rad=-0.38",
        arrowstyle="<|-|>,head_length=1.8,head_width=1.15",
        lw=1.15, linestyle=(0, (2.2, 1.6)), color=EVEN_COL, shrinkA=0, shrinkB=0, zorder=4
    ))
    ax.text(0.74, 0.5 * (y_lvls[0] + y_lvls[3]) + 0.16, r"$H_w$", ha="left", va="center",
            fontsize=8.0, color=EVEN_COL)
    ax.text(0.72, 0.5 * (y_lvls[0] + y_lvls[3]) - 0.16, r"$\Delta n\!=\!\pm 3$", ha="left", va="center",
            fontsize=7.1, color=EVEN_COL)

    # Subtle divider between top ladder and bottom eigenstate loop (aligned with panel c divider)
    ax.plot([-1.22, 1.22], [0.22, 0.22], color="#E2E8F0", lw=0.55)

    # ------------------------------------------------------------------
    # Bottom half: Closed 3-step eigenstate loop D_{alpha beta gamma}
    # ------------------------------------------------------------------
    R_ring = 0.64
    cy = -0.92
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(R_ring * np.cos(t), cy + R_ring * np.sin(t), color="#E2E8F0", lw=0.80, ls=(0, (2.5, 2.0)), zorder=1)

    ang_a, ang_g, ang_b = np.deg2rad(-90.0), np.deg2rad(150.0), np.deg2rad(30.0)
    pa = np.array([R_ring * np.cos(ang_a), cy + R_ring * np.sin(ang_a)])
    pg = np.array([R_ring * np.cos(ang_g), cy + R_ring * np.sin(ang_g)])
    pb = np.array([R_ring * np.cos(ang_b), cy + R_ring * np.sin(ang_b)])

    r_node = 0.20
    for p, lbl, sub_col in [
        (pa, r"$|\alpha\rangle$", EVEN_COL),
        (pg, r"$|\gamma\rangle$", INK),
        (pb, r"$|\beta\rangle$", INK),
    ]:
        circ = Circle(p, r_node, facecolor="#F8FAFC", edgecolor=sub_col, lw=1.12, zorder=4)
        ax.add_patch(circ)
        ax.text(p[0], p[1], lbl, ha="center", va="center", fontsize=8.2, color=sub_col, zorder=5)

    def ring_arc(deg0, deg1, col, lw=1.30):
        tt = np.deg2rad(np.linspace(deg0, deg1, 40))
        xx, yy = R_ring * np.cos(tt), cy + R_ring * np.sin(tt)
        ax.plot(xx[:-5], yy[:-5], color=col, lw=lw, zorder=3)
        arrow(ax, (xx[-7], yy[-7]), (xx[-1], yy[-1]), col, lw=lw, ms=6.0, z=3.5)

    ring_arc(-110, -190, AMBER_COL)
    ring_arc(130, 50, AMBER_COL)
    ring_arc(10, -70, ODD_COL)

    # Single-operator vertex labels
    ax.text(-0.74, cy - 0.20, r"$eE\eta_\parallel$", ha="right", va="center", fontsize=7.9, color=AMBER_COL)
    ax.text(0.0, cy + R_ring + 0.09, r"$eE\eta_\parallel$", ha="center", va="bottom", fontsize=7.9, color=AMBER_COL)
    ax.text(0.74, cy - 0.20, r"$v_\parallel$", ha="left", va="center", fontsize=8.1, color=ODD_COL)

    # Center invariant symbol
    ax.text(0.0, cy + 0.02, r"$D_{\alpha\beta\gamma}$", ha="center", va="center", fontsize=8.8, color=INK)

    # Clean bottom parity split
    ax.plot([-1.22, 1.22], [-1.84, -1.84], color="#E2E8F0", lw=0.55)
    ax.text(-0.64, -2.08, r"$\mathrm{Re}\,D \propto \sin 3\phi$", ha="center", va="center",
            fontsize=7.8, color=EVEN_COL)
    ax.text(0.68, -2.08, r"$\mathrm{Im}\,D \propto s_B\cos 3\phi$", ha="center", va="center",
            fontsize=7.8, color=ODD_COL)


def rounded_down_triangle(scale=1.0, dy_top=0.0, dy_bot=0.0):
    th = np.linspace(0, 2 * np.pi, 361)
    r = scale * (1.0 + 0.14 * np.sin(3.0 * th))
    x = r * np.cos(th)
    y = r * np.sin(th)
    y_shift = np.where(y >= 0, y + dy_top, y + dy_bot * (-y / (scale * 1.14)))
    return x, y_shift


def draw_noneq_even(ax):
    """Top of Panel (c): B_z-even nonequilibrium Stark shift (no flat bar)."""
    ax.set_xlim(-1.75, 2.55)
    ax.set_ylim(-1.38, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0 = rounded_down_triangle(scale=0.92)
    ax.plot(x0, y0, color=MUTED, lw=0.75, ls=(0, (2.2, 1.8)), zorder=2)

    xp, yp = rounded_down_triangle(scale=0.92, dy_top=-0.03, dy_bot=-0.28)
    ax.fill(xp, yp, color=EVEN_COL, alpha=0.15, lw=0, zorder=1.5)
    ax.plot(xp, yp, color=EVEN_COL, lw=1.18, zorder=3)

    # Clean geometric labels without artificial flat bar
    ax.text(0.0, 0.90, r"Flat base", ha="center", va="bottom", fontsize=7.6, color=MUTED)
    ax.text(0.0, -1.32, r"Sharp apex", ha="center", va="top", fontsize=7.6, color=EVEN_COL)

    # Vertical +-E arrow
    arrow(ax, (-1.38, -0.36), (-1.38, 0.42), AMBER_COL, lw=1.05, ms=5.2, z=5)
    arrow(ax, (-1.38, 0.42), (-1.38, -0.36), AMBER_COL, lw=1.05, ms=5.2, z=5)
    ax.text(-1.38, 0.54, r"$\pm\mathbf{E}$", ha="center", va="bottom", fontsize=8.0, color=AMBER_COL)

    # Unidirectional wavepacket shift arrow
    ax.plot(0, 0.05, "o", ms=2.2, color=MUTED, zorder=5)
    arrow(ax, (0, 0.02), (0, -0.52), EVEN_COL, lw=1.50, ms=6.2, z=6)
    ax.plot(0, -0.55, "o", ms=3.0, color=EVEN_COL, zorder=6.5)

    # Minimal 2-line right tag (Stark shift)
    ax.text(1.08, 0.20, r"$B_z$-even", ha="left", va="center", fontsize=8.3, color=EVEN_COL)
    ax.text(1.08, -0.20, r"Stark shift", ha="left", va="center", fontsize=8.0, color=EVEN_COL)


def draw_noneq_odd(ax):
    """Bottom of Panel (c): B_z-odd chiral edge relay (no flat bar)."""
    ax.set_xlim(-1.75, 2.55)
    ax.set_ylim(-1.38, 1.34)
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0 = rounded_down_triangle(scale=0.92)
    ax.fill(x0, y0, color="#F8FAFC", lw=0, zorder=1)
    ax.plot(x0, y0, color="#CBD5E1", lw=0.92, zorder=2)
    ax.plot([0, 0], [-1.02, 0.78], color="#CBD5E1", lw=0.65, ls=(0, (2.0, 2.0)), zorder=1.5)

    # Top horizontal straightaway inside the flat edge (no artificial bar)
    arrow(ax, (-0.34, 0.56), (0.34, 0.56), ODD_COL, lw=1.18, ms=5.5, z=5)
    ax.text(0.0, 0.90, r"Flat edge", ha="center", va="bottom", fontsize=7.6, color=ODD_COL)

    # Two slanted return arrows
    arrow(ax, (0.62, 0.28), (0.20, -0.52), ODD_COL, lw=1.08, ms=5.2, z=5)
    arrow(ax, (-0.20, -0.52), (-0.62, 0.28), ODD_COL, lw=1.08, ms=5.2, z=5)
    ax.text(0.0, -1.20, r"Slanted edges", ha="center", va="top", fontsize=7.6, color=MUTED)

    # Horizontal +-E arrow
    arrow(ax, (-1.68, 0.0), (-1.04, 0.0), AMBER_COL, lw=1.05, ms=5.2, z=5)
    arrow(ax, (-1.04, 0.0), (-1.68, 0.0), AMBER_COL, lw=1.05, ms=5.2, z=5)
    ax.text(-1.36, 0.16, r"$\pm\mathbf{E}$", ha="center", va="bottom", fontsize=8.0, color=AMBER_COL)

    # Minimal 2-line right tag (Chiral relay)
    ax.text(1.08, 0.20, r"$B_z$-odd", ha="left", va="center", fontsize=8.3, color=ODD_COL)
    ax.text(1.08, -0.20, r"Chiral relay", ha="left", va="center", fontsize=8.0, color=ODD_COL)


def draw_polar_rose(ax, mode, sign_B=1):
    lim = 1.20
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")

    t = np.linspace(0, 2 * np.pi, 721)
    for r_ref in (0.5, 1.0):
        ax.plot(r_ref * np.cos(t), r_ref * np.sin(t), color="#E5EBF2", lw=0.45, zorder=1)
    ax.plot([-1.05, 1.05], [0, 0], color=GRID, lw=0.50, zorder=1)
    ax.plot([0, 0], [-1.05, 1.05], color=GRID, lw=0.50, zorder=1)

    val = np.sin(3.0 * t) if mode == "even" else (sign_B * np.cos(3.0 * t))
    col = EVEN_COL if mode == "even" else ODD_COL

    pos_mask = val >= 0
    neg_mask = val <= 0
    xp, yp = np.abs(val) * np.cos(t), np.abs(val) * np.sin(t)

    ax.fill(np.where(pos_mask, xp, 0.0), np.where(pos_mask, yp, 0.0),
            color=col, alpha=0.22, lw=0, zorder=2)
    ax.plot(np.where(pos_mask, xp, np.nan), np.where(pos_mask, yp, np.nan),
            color=col, lw=1.15, zorder=4)
    ax.plot(np.where(neg_mask, xp, np.nan), np.where(neg_mask, yp, np.nan),
            color=col, lw=0.88, ls=(0, (2.0, 1.5)), zorder=3.5)


def draw_swatch(fig, x, y, text, color, dashed=False):
    ls = (0, (2.2, 1.5)) if dashed else "-"
    fig.lines.append(matplotlib.lines.Line2D(
        [x, x + 0.024], [y, y], transform=fig.transFigure, color=color, lw=1.3, ls=ls
    ))
    fig.text(x + 0.029, y, text, ha="left", va="center", fontsize=7.8, color=color)


def check_overlaps(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    bad = [(a, b) for i, (a, ba) in enumerate(boxes) for (b, bb) in boxes[i + 1:] if ba.overlaps(bb)]
    W, H = fig.bbox.width, fig.bbox.height
    out = [s for s, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
    print("text overlaps:", bad if bad else "none", "| outside canvas:", out if out else "none")
    return len(bad) == 0 and len(out) == 0


def render(d):
    W_MM, H_MM = 178.0, 82.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=600)

    # Crisp column dividers
    for x_sep in (0.228, 0.472, 0.742):
        fig.lines.append(matplotlib.lines.Line2D(
            [x_sep, x_sep], [0.055, 0.915], transform=fig.transFigure,
            color="#E2E8F0", lw=0.60
        ))

    # Minimal 2-word column headers
    y_hdr = 0.968
    fig.text(0.008, y_hdr, "(a)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.118, y_hdr, "Equilibrium orbit", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.238, y_hdr, "(b)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.355, y_hdr, "3-step dipole loop", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.482, y_hdr, "(c)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.612, y_hdr, "Driven wavepacket", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.752, y_hdr, "(d)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.876, y_hdr, "Angular parity", ha="center", va="top", fontsize=8.8, color=INK)

    # ------------------------------------------------------------------
    # Column (a): Equilibrium real-space triangular orbit
    # ------------------------------------------------------------------
    density_norm = Normalize(vmin=0.0, vmax=float(np.max(d["density"])) * 1.15)
    s_mm = 31.2
    pw_a = s_mm / W_MM
    ph_a = s_mm / H_MM
    xa = 0.026
    ax_a_top = fig.add_axes([xa, 0.515, pw_a, ph_a])
    ax_a_bot = fig.add_axes([xa, 0.112, pw_a, ph_a])
    draw_equilibrium_rspace(ax_a_top, d, 0, density_norm, r"$+B_z$")
    draw_equilibrium_rspace(ax_a_bot, d, 1, density_norm, r"$-B_z$")

    draw_swatch(fig, 0.020, 0.048, r"$|\Psi_n|^2$", EVEN_COL, dashed=False)
    draw_swatch(fig, 0.114, 0.048, r"$\mathbf{j}_n^{\mathrm{chiral}}$", ODD_COL, dashed=False)

    # ------------------------------------------------------------------
    # Column (b): Landau-level 3-step cyclotron-dipole ring
    # ------------------------------------------------------------------
    ax_b = fig.add_axes([0.236, 0.035, 0.228, 0.870])
    draw_landau_ring(ax_b)

    # ------------------------------------------------------------------
    # Column (c): Driven wavepacket dynamics (Even top, Odd bottom)
    # ------------------------------------------------------------------
    ax_c_top = fig.add_axes([0.478, 0.495, 0.258, 0.410])
    ax_c_bot = fig.add_axes([0.478, 0.048, 0.258, 0.420])
    draw_noneq_even(ax_c_top)
    draw_noneq_odd(ax_c_bot)
    fig.lines.append(matplotlib.lines.Line2D(
        [0.492, 0.726], [0.480, 0.480], transform=fig.transFigure,
        color="#E2E8F0", lw=0.55
    ))

    # ------------------------------------------------------------------
    # Column (d): 2x2 Polar 3phi Rose Matrix (larger roses, minimal labels)
    # ------------------------------------------------------------------
    fig.text(0.824, 0.892, r"$\chi_e\sin 3\phi$", ha="center", va="top", fontsize=8.4, color=EVEN_COL)
    fig.text(0.938, 0.892, r"$\chi_o\cos 3\phi$", ha="center", va="top", fontsize=8.4, color=ODD_COL)

    r_mm = 23.2
    pw_d = r_mm / W_MM
    ph_d = r_mm / H_MM
    x_even = 0.824 - 0.5 * pw_d
    x_odd = 0.938 - 0.5 * pw_d
    y_bpos = 0.525
    y_bneg = 0.145

    fig.text(0.752, y_bpos + 0.5 * ph_d, r"$+B_z$", ha="left", va="center", fontsize=8.0, color=INK)
    fig.text(0.752, y_bneg + 0.5 * ph_d, r"$-B_z$", ha="left", va="center", fontsize=8.0, color=INK)

    draw_polar_rose(fig.add_axes([x_even, y_bpos, pw_d, ph_d]), "even", sign_B=+1)
    draw_polar_rose(fig.add_axes([x_odd,  y_bpos, pw_d, ph_d]), "odd",  sign_B=+1)
    draw_polar_rose(fig.add_axes([x_even, y_bneg, pw_d, ph_d]), "even", sign_B=-1)
    draw_polar_rose(fig.add_axes([x_odd,  y_bneg, pw_d, ph_d]), "odd",  sign_B=-1)

    draw_swatch(fig, 0.805, 0.048, r"$+$", INK, dashed=False)
    draw_swatch(fig, 0.890, 0.048, r"$-$", MUTED, dashed=True)

    ok = check_overlaps(fig)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), dpi=600)
    fig.savefig(OUT.with_suffix(".svg"), dpi=600)
    if ARTIFACT_PNG.parent.exists():
        fig.savefig(ARTIFACT_PNG, dpi=300)
    plt.close(fig)
    return ok


def main():
    with np.load(CACHE, allow_pickle=False) as archive:
        data = dict(archive)
    ok = render(data)
    print(f"Saved {OUT.with_suffix('.pdf')}, {OUT.with_suffix('.svg')}, and {ARTIFACT_PNG} | clean={ok}")


if __name__ == "__main__":
    main()
