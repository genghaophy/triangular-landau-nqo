#!/usr/bin/env python3
"""Flagship Two-Column Figure 1 (Streamlined Minimal-Text PRL Edition):
  (a) Equilibrium orbit: exact symmetric-gauge |Psi_n(r)|^2 (n=4, m_g=0) for +B_z
      and -B_z, showing B_z-even triangular ridge and B_z-odd chiral current j_n^chiral.
  (b) 3-step dipole loop: channel-neutral bare Landau ladder |n>..|n+3> + H_w mixing (top)
      and closed 3-step eigenstate ring D_{alpha beta gamma} (bottom), splitting into
      Re D (B_z-even, indigo) and Im D (B_z-odd, red).
  (c) Driven wavepacket: B_z-even orbital polarization (side vs corner, E perp side)
      vs B_z-odd dissipative chiral diode (short flat path L under +E vs longer damped
      two-side return path 2L under -E, E || side).
  (d) Angular parity: 2x2 polar 3phi rose matrix for +B_z and -B_z.
"""
from pathlib import Path
import os
import sys
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fig1v2-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fig1v2-cache"))

import numpy as np
import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.patheffects as pe

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from svg_utils import sanitize_svg_file

ROOT = SRC_DIR.parent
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
    "svg.fonttype": "none",
    "savefig.transparent": False,
})

INK = "#141A24"        # Channel-neutral black/charcoal (E-field, states, operators, ladder)
MUTED = "#526071"      # Channel-neutral slate (secondary structure, geometry tags)
GRID = "#D0D8E2"
ODD_COL = "#B5381A"    # Strictly B_z-odd chiral-current channel (cos 3phi)
EVEN_COL = "#281E68"   # Strictly B_z-even orbital-polarization channel (sin 3phi)

DENS_CMAP = LinearSegmentedColormap.from_list(
    "dens_indigo", ["#FFFFFF", "#F2F1FA", "#D6D3EE", "#948EC9", "#4E4498", "#281E68"]
)


def arrow(ax, p0, p1, color, lw=1.0, ms=5.8, rad=0.0, z=5, ls="-", alpha=1.0):
    cs = f"arc3,rad={rad}" if rad else "arc3,rad=0"
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle=cs,
        arrowstyle=f"-|>,head_length={0.33*ms},head_width={0.21*ms}",
        lw=lw, linestyle=ls, color=color, alpha=alpha, shrinkA=0, shrinkB=0, zorder=z
    ))


def double_arrow(ax, p0, p1, color, lw=1.0, ms=5.0, z=5):
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle="arc3,rad=0",
        arrowstyle=f"<|-|>,head_length={0.32*ms},head_width={0.20*ms}",
        lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z
    ))


def fading_polyline_with_head(ax, pts, color, lw_start=1.38, lw_end=0.64,
                              alpha_start=0.90, alpha_end=0.30, z=5.0, head_ms=5.0):
    """Draw a smooth polyline that tapers in width and fades in opacity (dissipative decay)."""
    pts = np.asarray(pts, dtype=float)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_fine = np.linspace(0.0, s[-1], 90)
    x_fine = np.interp(s_fine, s, pts[:, 0])
    y_fine = np.interp(s_fine, s, pts[:, 1])

    pts_fine = np.column_stack([x_fine[:-3], y_fine[:-3]])
    segments = np.stack([pts_fine[:-1], pts_fine[1:]], axis=1)
    n_seg = len(segments)
    u = np.linspace(0.0, 1.0, n_seg)
    r, g, b, _ = to_rgba(color)
    colors = [(r, g, b, float(alpha_start + (alpha_end - alpha_start) * ui)) for ui in u]
    lws = [float(lw_start + (lw_end - lw_start) * ui) for ui in u]
    lc = LineCollection(segments, colors=colors, linewidths=lws, capstyle="round", zorder=z)
    ax.add_collection(lc)

    arrow(ax, (x_fine[-6], y_fine[-6]), (x_fine[-1], y_fine[-1]),
          color=color, lw=lw_end, ms=head_ms, z=z + 0.2, alpha=max(alpha_end + 0.08, 0.48))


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
    rf = d["flow_r"][i]
    for base_deg in (90, 210, 330):
        a0, a1 = (base_deg + 22, base_deg - 22) if clockwise else (base_deg - 22, base_deg + 22)
        t_arc = np.deg2rad(np.linspace(a0, a1, 35))
        r_arc = np.interp(np.mod(t_arc, 2.0 * np.pi), th, rf)
        xj, yj = r_arc * np.cos(t_arc), r_arc * np.sin(t_arc)
        lw_c = 1.00 if base_deg == 90 else 0.78
        ms_c = 5.6 if base_deg == 90 else 4.8
        ax.plot(xj[:-4], yj[:-4], color=ODD_COL, lw=lw_c, solid_capstyle="round", zorder=6)
        arrow(ax, (xj[-6], yj[-6]), (xj[-1], yj[-1]), ODD_COL, lw=lw_c, ms=ms_c, z=6)

    ax.text(-0.90 * lim, 0.90 * lim, badge_text, ha="left", va="top",
            fontsize=8.2, color=INK,
            path_effects=[pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()], zorder=8)


def draw_landau_ring(ax):
    """Panel (b): Channel-neutral bare ladder (top) and 3-step loop D_{alpha beta gamma} (bottom);
    channel colors appear strictly at the parity split into Re D (indigo) and Im D (red).
    """
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-2.26, 2.26)
    ax.set_aspect("equal")
    ax.axis("off")

    # Top half: Bare Landau ladder |n>, |n+1>, |n+2>, |n+3> (strictly neutral INK / MUTED)
    y_lvls = [0.54, 1.06, 1.58, 2.10]
    lvl_labels = [r"$|n\rangle$", r"$|n\!+\!1\rangle$", r"$|n\!+\!2\rangle$", r"$|n\!+\!3\rangle$"]
    x_bar0, x_bar1 = -0.60, 0.32

    for i, (yl, lbl) in enumerate(zip(y_lvls, lvl_labels)):
        col_bar = INK if i in (0, 3) else "#7B8798"
        lw_bar = 1.35 if i in (0, 3) else 0.92
        ax.plot([x_bar0, x_bar1], [yl, yl], color=col_bar, lw=lw_bar, solid_capstyle="round", zorder=3)
        ax.text(x_bar0 - 0.10, yl, lbl, ha="right", va="center", fontsize=7.8,
                color=INK if i in (0, 3) else MUTED)

    x_step = -0.14
    for k in range(3):
        arrow(ax, (x_step, y_lvls[k] + 0.05), (x_step, y_lvls[k + 1] - 0.05), INK, lw=1.15, ms=5.1, z=4)
        ax.text(x_step - 0.10, 0.5 * (y_lvls[k] + y_lvls[k + 1]), r"$+1$",
                ha="right", va="center", fontsize=7.0, color=INK)

    ax.add_patch(FancyArrowPatch(
        (x_bar1 + 0.04, y_lvls[3] - 0.02), (x_bar1 + 0.04, y_lvls[0] + 0.02),
        connectionstyle="arc3,rad=-0.38",
        arrowstyle="<|-|>,head_length=1.8,head_width=1.15",
        lw=1.12, linestyle=(0, (2.2, 1.6)), color=MUTED, shrinkA=0, shrinkB=0, zorder=4
    ))
    ax.text(0.74, 0.5 * (y_lvls[0] + y_lvls[3]) + 0.16, r"$H_w$", ha="left", va="center",
            fontsize=8.0, color=INK)
    ax.text(0.72, 0.5 * (y_lvls[0] + y_lvls[3]) - 0.16, r"$\Delta n\!=\!\pm 3$", ha="left", va="center",
            fontsize=7.1, color=MUTED)

    ax.plot([-1.22, 1.22], [0.22, 0.22], color="#E2E8F0", lw=0.55)

    # Bottom half: Closed 3-step eigenstate loop D_{alpha beta gamma} (strictly neutral INK / MUTED)
    R_ring = 0.64
    cy = -0.92
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(R_ring * np.cos(t), cy + R_ring * np.sin(t), color="#E2E8F0", lw=0.80, ls=(0, (2.5, 2.0)), zorder=1)

    ang_a, ang_g, ang_b = np.deg2rad(-90.0), np.deg2rad(150.0), np.deg2rad(30.0)
    pa = np.array([R_ring * np.cos(ang_a), cy + R_ring * np.sin(ang_a)])
    pg = np.array([R_ring * np.cos(ang_g), cy + R_ring * np.sin(ang_g)])
    pb = np.array([R_ring * np.cos(ang_b), cy + R_ring * np.sin(ang_b)])

    r_node = 0.20
    for p, lbl, lw_n in [
        (pa, r"$|\alpha\rangle$", 1.22),
        (pg, r"$|\gamma\rangle$", 1.02),
        (pb, r"$|\beta\rangle$", 1.02),
    ]:
        circ = Circle(p, r_node, facecolor="#F8FAFC", edgecolor=INK, lw=lw_n, zorder=4)
        ax.add_patch(circ)
        ax.text(p[0], p[1], lbl, ha="center", va="center", fontsize=8.2, color=INK, zorder=5)

    def ring_arc(deg0, deg1, col, lw=1.25, dashed=False):
        tt = np.deg2rad(np.linspace(deg0, deg1, 40))
        xx, yy = R_ring * np.cos(tt), cy + R_ring * np.sin(tt)
        ls = (0, (2.2, 1.5)) if dashed else "-"
        ax.plot(xx[:-5], yy[:-5], color=col, lw=lw, ls=ls, zorder=3)
        arrow(ax, (xx[-7], yy[-7]), (xx[-1], yy[-1]), col, lw=lw, ms=5.8, z=3.5)

    ring_arc(-110, -190, INK, lw=1.25, dashed=False)
    ring_arc(130, 50, INK, lw=1.25, dashed=False)
    ring_arc(10, -70, MUTED, lw=1.20, dashed=True)

    ax.text(-0.74, cy - 0.20, r"$eE\eta_\parallel$", ha="right", va="center", fontsize=7.9, color=INK)
    ax.text(0.0, cy + R_ring + 0.09, r"$eE\eta_\parallel$", ha="center", va="bottom", fontsize=7.9, color=INK)
    ax.text(0.74, cy - 0.20, r"$v_\parallel$", ha="left", va="center", fontsize=8.1, color=INK)
    ax.text(0.0, cy + 0.02, r"$D_{\alpha\beta\gamma}$", ha="center", va="center", fontsize=8.8, color=INK)

    # Channel colors emerge here at the parity split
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
    """Top of Panel (c): B_z-even orbital polarization (side vs corner, E perp side)."""
    ax.set_xlim(-1.75, 2.65)
    ax.set_ylim(-1.54, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0 = rounded_down_triangle(scale=0.88)
    ax.plot(x0, y0, color=MUTED, lw=0.75, ls=(0, (2.2, 1.8)), zorder=2)

    xp, yp = rounded_down_triangle(scale=0.88, dy_top=-0.03, dy_bot=-0.25)
    ax.fill(xp, yp, color=EVEN_COL, alpha=0.14, lw=0, zorder=1.5)
    ax.plot(xp, yp, color=EVEN_COL, lw=1.18, zorder=3)

    ax.text(0.0, 0.85, r"Side", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.text(0.0, -1.30, r"Corner", ha="center", va="top", fontsize=7.5, color=MUTED)

    # Pure BLACK vertical +-E arrow
    double_arrow(ax, (-1.36, -0.36), (-1.36, 0.40), INK, lw=1.05, ms=5.2, z=5)
    ax.text(-1.36, 0.50, r"$\pm\mathbf{E}$", ha="center", va="bottom", fontsize=8.0, color=INK)

    # Unidirectional orbital-polarization shift arrow (indigo)
    ax.plot(0, 0.05, "o", ms=2.2, color=MUTED, zorder=5)
    arrow(ax, (0, 0.02), (0, -0.43), EVEN_COL, lw=1.55, ms=6.0, z=6)
    ax.plot(0, -0.54, "o", ms=3.0, color=EVEN_COL, zorder=6.5)

    ax.text(1.04, 0.60, r"$B_z$-even", ha="left", va="center", fontsize=8.2, color=EVEN_COL)
    ax.text(1.04, 0.20, r"Orbital", ha="left", va="center", fontsize=7.8, color=EVEN_COL)
    ax.text(1.04, -0.18, r"polarization", ha="left", va="center", fontsize=7.8, color=EVEN_COL)
    ax.text(1.04, -0.60, r"($\mathbf{E}\,\perp\,\mathrm{side}$)", ha="left", va="center", fontsize=7.3, color=MUTED)


def draw_noneq_odd(ax):
    """Bottom of Panel (c) [Option C]: Shared-endpoint forward (1 flat side, L, +E)
    vs return (2 slanted sides, 2L, -E, damped by loss Gamma) chiral diode loop.
    """
    ax.set_xlim(-1.75, 2.65)
    ax.set_ylim(-1.50, 1.36)
    ax.set_aspect("equal")
    ax.axis("off")

    xA, xB, y_split = -0.66, 0.70, 0.46
    xV, yV = 0.02, -0.78

    # Neutral equilibrium triangle reference
    ax.fill([xA, xB, xV], [y_split, y_split, yV], color="#F8FAFC", lw=0, zorder=1)
    ax.plot([xA, xB, xV, xA], [y_split, y_split, yV, y_split],
            color="#CBD5E1", lw=0.65, ls=(0, (2.0, 1.8)), zorder=1.5)

    # Turning vertex markers
    ax.plot([xA, xB], [y_split, y_split], "o", ms=2.5, color=INK, zorder=6)
    ax.plot([xV], [yV], "o", ms=2.1, color=MUTED, zorder=5)

    # Pure BLACK separated field arrows: +E (top) vs -E (bottom)
    arrow(ax, (-1.70, 0.50), (-1.12, 0.50), INK, lw=1.05, ms=5.0, z=5)
    ax.text(-1.41, 0.65, r"$+\mathbf{E}$", ha="center", va="bottom", fontsize=7.6, color=INK)

    arrow(ax, (-1.12, -0.38), (-1.70, -0.38), INK, lw=1.05, ms=5.0, z=5)
    ax.text(-1.41, -0.23, r"$-\mathbf{E}$", ha="center", va="bottom", fontsize=7.6, color=INK)

    # Upper forward channel: straight flat side A -> B (length L, low dissipative loss)
    arrow(ax, (xA + 0.11, y_split + 0.04), (xB - 0.11, y_split + 0.04), ODD_COL, lw=1.95, ms=6.0, z=5.8)
    ax.text(0.5 * (xA + xB), y_split + 0.24, r"Short ($L$, low loss)", ha="center", va="bottom", fontsize=7.2, color=INK)

    # Lower return channel: bent 2-side path B -> V -> A (length 2L, damped by Gamma)
    ret_c = [
        [xB - 0.04, y_split - 0.09],
        [0.5 * (xB + xV), 0.5 * (y_split + yV)],
        [xV, yV],
        [0.5 * (xV + xA), 0.5 * (yV + y_split)],
        [xA + 0.04, y_split - 0.09],
    ]
    fading_polyline_with_head(ax, ret_c, ODD_COL, lw_start=1.42, lw_end=0.76,
                              alpha_start=0.92, alpha_end=0.44, z=5.0, head_ms=5.4)
    ax.text(xV, yV - 0.18, r"Long ($2L$, damped)", ha="center", va="top", fontsize=7.2, color=MUTED)

    # Neutral dissipation cue in wide upper-center interior
    ax.text(xV, 0.04, r"loss $\Gamma$", ha="center", va="center", fontsize=7.0, color=MUTED)

    # Right summary block + net rectified horizontal current arrow
    ax.text(1.06, 0.56, r"$B_z$-odd", ha="left", va="center", fontsize=8.2, color=ODD_COL)
    ax.text(1.06, 0.16, r"Chiral diode", ha="left", va="center", fontsize=7.8, color=ODD_COL)
    ax.text(1.06, -0.22, r"($\mathbf{E}\,\parallel\,\mathrm{side}$)", ha="left", va="center", fontsize=7.2, color=MUTED)
    arrow(ax, (1.08, -0.66), (2.02, -0.66), ODD_COL, lw=1.65, ms=6.0, z=6)
    ax.text(1.55, -0.86, r"net $\mathbf{j}_{\mathrm{odd}}^{(2)}$", ha="center", va="top", fontsize=7.2, color=ODD_COL)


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


def build_figure(d):
    W_MM, H_MM = 178.0, 82.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=600)

    for x_sep in (0.228, 0.472, 0.742):
        fig.lines.append(matplotlib.lines.Line2D(
            [x_sep, x_sep], [0.055, 0.915], transform=fig.transFigure,
            color="#E2E8F0", lw=0.60
        ))

    y_hdr = 0.968
    fig.text(0.008, y_hdr, "(a)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.118, y_hdr, "Equilibrium orbit", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.238, y_hdr, "(b)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.355, y_hdr, "3-step dipole loop", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.482, y_hdr, "(c)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.612, y_hdr, "Driven wavepacket", ha="center", va="top", fontsize=8.8, color=INK)

    fig.text(0.752, y_hdr, "(d)", ha="left", va="top", fontsize=9.4, fontweight="bold", color=INK)
    fig.text(0.876, y_hdr, "Angular parity", ha="center", va="top", fontsize=8.8, color=INK)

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

    ax_b = fig.add_axes([0.236, 0.035, 0.228, 0.870])
    draw_landau_ring(ax_b)

    ax_c_top = fig.add_axes([0.478, 0.495, 0.258, 0.410])
    ax_c_bot = fig.add_axes([0.478, 0.042, 0.258, 0.426])
    draw_noneq_even(ax_c_top)
    draw_noneq_odd(ax_c_bot)
    fig.lines.append(matplotlib.lines.Line2D(
        [0.492, 0.726], [0.480, 0.480], transform=fig.transFigure,
        color="#E2E8F0", lw=0.55
    ))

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
    return fig


def render(d):
    fig = build_figure(d)
    ok = check_overlaps(fig)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), dpi=600)
    svg_path = OUT.with_suffix(".svg")
    fig.savefig(svg_path, dpi=600)
    sanitize_svg_file(svg_path)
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
