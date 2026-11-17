#!/usr/bin/env python3
r"""
Generate Single-Column 2x2 Figure 3 (`figures/fig3_bilayer_graphene.pdf` & `.svg`)
for Gate-Switchable Purely Orbital Nonlinear Quantum Oscillations in Bernal Bilayer Graphene:
  (a) Microscopic 4-sublattice Bernal AB-stacked bilayer graphene Peierls tight-binding
      lattice schematic showing Layer 1 (+U_0/2, A_1, B_1) and Layer 2 (-U_0/2, A_2, B_2),
      hopping parameters (\gamma_0, \gamma_1, \gamma_3), 3D spatial inversion center P,
      and explicit crystal coordinate axes (x || zigzag, y || armchair, B || z).
  (b) Real-space 61,268-orbital tight-binding disk with a single central impurity at +U_0
      in the identical crystal coordinate frame (x || zigzag, y || armchair):
      normalized local density of states \tilde{\rho}_{imp}(r, E) and circulating triangular
      spectral orbital charge current vector field j(r, E) (quiver arrows).
  (c) Valley-summed B_z-odd channel \tilde{\chi}_o(\Phi_0/|\Phi|) split vertically into
      +U_0 (top, red), U_0=0 (middle, gray), and -U_0 (bottom, blue), comparing semi-transparent
      clean 2D Peierls tight-binding curves with independent 20-sample 2D multi-impurity
      averages (solid black dots with +-1 SE error bars), plus polar inset of \cos 3\phi at +U_0.
  (d) Valley-summed B_z-even channel \tilde{\chi}_e(\Phi_0/|\Phi|) split vertically into
      +U_0 (top, red), U_0=0 (middle, gray), and -U_0 (bottom, blue), comparing semi-transparent
      clean 2D Peierls tight-binding curves with independent 20-sample 2D multi-impurity
      averages (solid black dots with +-1 SE error bars), plus polar inset of \sin 3\phi at +U_0.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fig2v2-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fig2v2-cache"))

import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from svg_utils import sanitize_svg_file

DATA_DIR = SRC_DIR / "data"
FIG_DIR = SRC_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_PNG = FIG_DIR / "supplemental_previews" / "fig3_bilayer_graphene_preview.png"

B_EV2_PER_T = 6.582119569e-4

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 7.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 5.8,
    "legend.frameon": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

C_RED = "#B91C1C"
C_BLUE = "#1E40AF"
C_BLACK = "#111827"
C_GRAY = "#94A3B8"


def _bbox_crosses_rect_border(bt, br, tol=0.5):
    """Return True if text bbox bt crosses any of the 4 border edges of axes bbox br."""
    # Check left and right vertical edges
    for x_edge in (br.x0, br.x1):
        if (bt.x0 < x_edge - tol and bt.x1 > x_edge + tol) and (bt.y1 > br.y0 + tol and bt.y0 < br.y1 - tol):
            return True
    # Check bottom and top horizontal edges
    for y_edge in (br.y0, br.y1):
        if (bt.y0 < y_edge - tol and bt.y1 > y_edge + tol) and (bt.x1 > br.x0 + tol and bt.x0 < br.x1 - tol):
            return True
    return False


def _segments_strictly_cross(p1, p2, q1, q2, tol=1e-4) -> bool:
    """Return True iff closed segments p1-p2 and q1-q2 intersect away from shared endpoints."""
    for a in (p1, p2):
        for b in (q1, q2):
            if np.hypot(a[0] - b[0], a[1] - b[1]) < tol:
                return False

    def ccw(u, v, w):
        return (w[1] - u[1]) * (v[0] - u[0]) > (v[1] - u[1]) * (w[0] - u[0])

    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


def check_overlaps(fig, main_axes=(), inset_axes=(), schem_ax=None, atom_circles=()):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r), t.axes) for t in texts]
    bad = [
        (a, b)
        for i, (a, ba, _) in enumerate(boxes)
        for (b, bb, _) in boxes[i + 1:]
        if ba.overlaps(bb)
    ]
    inset_hits = []
    for ax_in in inset_axes:
        b_in = ax_in.get_window_extent(r)
        for s, bt, t_ax in boxes:
            if t_ax is not ax_in and bt.overlaps(b_in):
                inset_hits.append(s)
    spine_hits = []
    for ax_m in main_axes:
        br = ax_m.get_window_extent(r)
        for s, bt, _ in boxes:
            if _bbox_crosses_rect_border(bt, br):
                spine_hits.append(s)
    atom_hits = []
    if schem_ax is not None and atom_circles:
        for cx, cy, rad in atom_circles:
            p0 = schem_ax.transData.transform((cx, cy))
            p1 = schem_ax.transData.transform((cx + rad, cy))
            rad_px = abs(p1[0] - p0[0])
            for s, bt, t_ax in boxes:
                if t_ax is schem_ax:
                    # Closest point on rectangle bt to circle center p0
                    qx = min(max(p0[0], bt.x0), bt.x1)
                    qy = min(max(p0[1], bt.y0), bt.y1)
                    if np.hypot(qx - p0[0], qy - p0[1]) < rad_px:
                        atom_hits.append(s)
    W, H = fig.bbox.width, fig.bbox.height
    out = [s for s, b, _ in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
    print("text overlaps:", bad if bad else "none",
          "| spine collisions:", spine_hits if spine_hits else "none",
          "| inset collisions:", inset_hits if inset_hits else "none",
          "| atom collisions:", atom_hits if atom_hits else "none",
          "| outside canvas:", out if out else "none")
    return (len(bad) == 0 and len(spine_hits) == 0 and len(inset_hits) == 0
            and len(atom_hits) == 0 and len(out) == 0)


def _draw_blg_atom(ax, xy, sub, r=0.056, z=8, faint=False, atom_log=None):
    """Draw sublattice atom: A1/B2 open circles (non-dimer), B1/A2 filled circles (dimer)."""
    x, y = float(xy[0]), float(xy[1])
    c1 = "#DF7A7A" if faint else C_RED
    c2 = "#60A5FA" if faint else C_BLUE
    rim_lw = 0.90 if faint else 1.25
    if sub == "A1":
        patch = Circle((x, y), r, facecolor="#FFFFFF", edgecolor=c1, lw=rim_lw, zorder=z)
    elif sub == "B1":
        patch = Circle((x, y), r, facecolor=c1, edgecolor="#FFFFFF", lw=0.55, zorder=z)
    elif sub == "A2":
        patch = Circle((x, y), r, facecolor=c2, edgecolor="#FFFFFF", lw=0.55, zorder=z)
    elif sub == "B2":
        patch = Circle((x, y), r, facecolor="#FFFFFF", edgecolor=c2, lw=rim_lw, zorder=z)
    else:
        raise ValueError(f"Unknown sublattice {sub}")
    ax.add_patch(patch)
    if atom_log is not None:
        atom_log.append((x, y, r * 1.04))


def _draw_arrow(ax, p0, p1, color="#0F172A", lw=0.88, ms=4.6, z=6):
    patch = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
        color=color, shrinkA=0.0, shrinkB=0.0, zorder=z
    )
    ax.add_patch(patch)
    return patch


def draw_blg_tb_panel_a(axa, atom_log):
    """Draw Bernal AB-stacked bilayer graphene tight-binding hopping model + (x, y) crystal axes."""
    axa.set_xlim(0.0, 3.68)
    axa.set_ylim(0.0, 3.205)
    axa.set_aspect("equal")
    axa.axis("off")

    a = 1.0
    b = a / np.sqrt(3.0)
    dz = 1.54
    S = 0.84
    ox, oy = 0.62, 1.46

    def proj(x, y, z):
        return np.array([ox + S * (x + 0.26 * y), oy + S * (0.42 * y + z)])

    # Layer 1 (z = -dz/2, +U_0/2): 2 contiguous hexagons (x0 = 0.0, 1.0)
    L1_polys_3d = []
    L1_bonds_3d = set()
    L1_atoms_3d = {}
    for x0 in (0.0, 1.0):
        verts = [
            (x0, 0.0, "B1"),
            (x0 + 0.5, -0.5 * b, "A1"),
            (x0 + 1.0, 0.0, "B1"),
            (x0 + 1.0, b, "A1"),
            (x0 + 0.5, 1.5 * b, "B1"),
            (x0, b, "A1"),
        ]
        L1_polys_3d.append([(vx, vy, -0.5 * dz) for vx, vy, _ in verts])
        for vx, vy, sub in verts:
            L1_atoms_3d[(round(vx, 5), round(vy, 5))] = sub
        for i in range(6):
            p1 = (round(verts[i][0], 5), round(verts[i][1], 5))
            p2 = (round(verts[(i + 1) % 6][0], 5), round(verts[(i + 1) % 6][1], 5))
            L1_bonds_3d.add(tuple(sorted([p1, p2])))

    # Layer 2 (z = +dz/2, -U_0/2): 2 contiguous AB-stacked hexagons centered above A1 = (0, b), (1, b)
    L2_polys_3d = []
    L2_bonds_3d = set()
    L2_atoms_3d = {}
    for xc in (0.0, 1.0):
        verts = [
            (xc, 0.0, "A2"),
            (xc + 0.5, 0.5 * b, "B2"),
            (xc + 0.5, 1.5 * b, "A2"),
            (xc, 2.0 * b, "B2"),
            (xc - 0.5, 1.5 * b, "A2"),
            (xc - 0.5, 0.5 * b, "B2"),
        ]
        L2_polys_3d.append([(vx, vy, +0.5 * dz) for vx, vy, _ in verts])
        for vx, vy, sub in verts:
            L2_atoms_3d[(round(vx, 5), round(vy, 5))] = sub
        for i in range(6):
            p1 = (round(verts[i][0], 5), round(verts[i][1], 5))
            p2 = (round(verts[(i + 1) % 6][0], 5), round(verts[(i + 1) % 6][1], 5))
            L2_bonds_3d.add(tuple(sorted([p1, p2])))

    for poly3 in L1_polys_3d:
        axa.add_patch(Polygon([proj(*p) for p in poly3], closed=True,
                              facecolor="#FEF2F2", edgecolor="none", alpha=0.82, zorder=1.0))
    for poly3 in L2_polys_3d:
        axa.add_patch(Polygon([proj(*p) for p in poly3], closed=True,
                              facecolor="#EFF6FF", edgecolor="none", alpha=0.84, zorder=1.5))

    all_honeycomb_segs_2d = []
    fg_g0_key = tuple(sorted([(round(1.0, 5), round(0.0, 5)), (round(1.5, 5), round(-0.5 * b, 5))]))
    for p1, p2 in L1_bonds_3d:
        q1, q2 = proj(p1[0], p1[1], -0.5 * dz), proj(p2[0], p2[1], -0.5 * dz)
        all_honeycomb_segs_2d.append((q1, q2))
        if tuple(sorted([p1, p2])) == fg_g0_key:
            continue
        axa.plot([q1[0], q2[0]], [q1[1], q2[1]], color="#E5989B", lw=0.85, zorder=2.5)

    for p1, p2 in L2_bonds_3d:
        q1, q2 = proj(p1[0], p1[1], +0.5 * dz), proj(p2[0], p2[1], +0.5 * dz)
        all_honeycomb_segs_2d.append((q1, q2))
        axa.plot([q1[0], q2[0]], [q1[1], q2[1]], color="#93C5FD", lw=0.85, zorder=2.8)

    # Three representative hopping bonds (1 per parameter, 0 interior crossings)
    pB1_fg = proj(0.0, 0.0, -0.5 * dz)
    pA2_fg = proj(0.0, 0.0, +0.5 * dz)
    axa.plot([pB1_fg[0], pA2_fg[0]], [pB1_fg[1], pA2_fg[1]], color="#475569", lw=1.70, zorder=4.5)

    pA1_skew = proj(1.0, b, -0.5 * dz)
    pB2_skew = proj(1.5, 0.5 * b, +0.5 * dz)
    axa.plot([pA1_skew[0], pB2_skew[0]], [pA1_skew[1], pB2_skew[1]],
             color="#0F172A", lw=1.42, ls=(0, (2.8, 1.8)), zorder=4.6)

    pB1_g0 = proj(1.0, 0.0, -0.5 * dz)
    pA1_g0 = proj(1.5, -0.5 * b, -0.5 * dz)
    axa.plot([pB1_g0[0], pA1_g0[0]], [pB1_g0[1], pA1_g0[1]], color=C_RED, lw=1.75, zorder=4.7)

    for name, seg in (("gamma_1 dimer", (pB1_fg, pA2_fg)), ("gamma_3 skew", (pA1_skew, pB2_skew))):
        for q1, q2 in all_honeycomb_segs_2d:
            if _segments_strictly_cross(seg[0], seg[1], q1, q2):
                raise RuntimeError(f"Panel (a) {name} crossed a honeycomb bond!")

    # Inversion center P at (0, 0, 0) on the highlighted dimer
    pP = proj(0.0, 0.0, 0.0)
    axa.plot(pP[0], pP[1], marker="D", ms=3.9, mfc="#FEF3C7", mec="#B45309", mew=0.95, zorder=9.0)
    atom_log.append((float(pP[0]), float(pP[1]), 0.07))

    fg_L1_set = {(round(0.0, 5), round(0.0, 5)), (round(1.0, 5), round(b, 5)),
                 (round(1.0, 5), round(0.0, 5)), (round(1.5, 5), round(-0.5 * b, 5))}
    fg_L2_set = {(round(0.0, 5), round(0.0, 5)), (round(1.5, 5), round(0.5 * b, 5))}

    for (vx, vy), sub in L1_atoms_3d.items():
        is_fg = (vx, vy) in fg_L1_set
        _draw_blg_atom(axa, proj(vx, vy, -0.5 * dz), sub,
                       r=0.064 if is_fg else 0.045, z=7.5 if is_fg else 5.5,
                       faint=not is_fg, atom_log=atom_log)
    for (vx, vy), sub in L2_atoms_3d.items():
        is_fg = (vx, vy) in fg_L2_set
        _draw_blg_atom(axa, proj(vx, vy, +0.5 * dz), sub,
                       r=0.064 if is_fg else 0.045, z=8.0 if is_fg else 6.0,
                       faint=not is_fg, atom_log=atom_log)

    # Layer bias labels
    axa.text(0.52, 2.86, r"Layer 2 ($-U_0/2$)", fontsize=6.5, fontweight="bold",
             color=C_BLUE, ha="left", va="center")
    axa.text(0.08, 0.20, r"Layer 1 ($+U_0/2$)", fontsize=6.5, fontweight="bold",
             color=C_RED, ha="left", va="center")

    # Dimer gamma_1, P, B_1, A_2 labels
    axa.text(pP[0] - 0.13, pP[1], r"$\mathcal{P}$", fontsize=6.9, fontweight="bold",
             color="#B45309", ha="right", va="center")
    axa.text(pB1_fg[0] + 0.11, pP[1] + 0.22, r"$\gamma_1$", fontsize=7.0, fontweight="bold",
             color="#475569", ha="left", va="center")
    axa.text(pB1_fg[0] - 0.12, pB1_fg[1] - 0.02, r"$B_1$", fontsize=6.6, fontweight="bold",
             color=C_RED, ha="right", va="center")
    axa.text(pA2_fg[0] - 0.11, pA2_fg[1] - 0.08, r"$A_2$", fontsize=6.6, fontweight="bold",
             color=C_BLUE, ha="right", va="top")

    # Skew gamma_3, A_1, B_2 labels
    mid_skew = 0.50 * (pA1_skew + pB2_skew)
    axa.text(mid_skew[0] + 0.12, mid_skew[1] - 0.03, r"$\gamma_3$", fontsize=7.0, fontweight="bold",
             color="#0F172A", ha="left", va="center")
    axa.text(pA1_skew[0] - 0.06, pA1_skew[1] + 0.17, r"$A_1$", fontsize=6.6, fontweight="bold",
             color=C_RED, ha="right", va="bottom")
    axa.text(pB2_skew[0] + 0.12, pB2_skew[1] - 0.08, r"$B_2$", fontsize=6.6, fontweight="bold",
             color=C_BLUE, ha="left", va="top")

    # Intralayer gamma_0 right below highlighted front edge
    mid_g0 = 0.50 * (pB1_g0 + pA1_g0)
    axa.text(mid_g0[0] + 0.04, mid_g0[1] - 0.16, r"$\gamma_0$", fontsize=7.0, fontweight="bold",
             color=C_RED, ha="center", va="top")

    # Explicit 3D right-handed crystal coordinate triad (x || zigzag, y || armchair, B || z)
    p_ax = np.array([2.60, 0.50])
    p_x = p_ax + np.array([0.70, 0.0])
    e_y_proj = np.array([0.26, 0.42]) / np.hypot(0.26, 0.42)
    p_y = p_ax + 0.62 * e_y_proj
    p_z = p_ax + np.array([0.0, 0.72])

    _draw_arrow(axa, p_ax, p_x, color="#0F172A", lw=0.88, ms=4.5, z=6)
    _draw_arrow(axa, p_ax, p_y, color="#0F172A", lw=0.88, ms=4.5, z=6)
    _draw_arrow(axa, p_ax, p_z, color="#0F172A", lw=0.88, ms=4.5, z=6)
    axa.plot(p_ax[0], p_ax[1], "o", mfc="#0F172A", mec="none", ms=1.8, zorder=7)

    axa.text(p_x[0] + 0.06, p_x[1], r"$x$", fontsize=6.8, color="#0F172A", ha="left", va="center")
    axa.text(0.5 * (p_ax[0] + p_x[0]) + 0.04, p_ax[1] - 0.10, "zigzag",
             fontsize=5.4, color="#475569", ha="center", va="top")
    axa.text(p_y[0] + 0.05, p_y[1] + 0.02, r"$y$", fontsize=6.8, color="#0F172A", ha="left", va="bottom")
    axa.text(p_y[0] + 0.06, p_y[1] - 0.10, "armchair",
             fontsize=5.4, color="#475569", ha="left", va="top")
    axa.text(p_z[0], p_z[1] + 0.05, r"$\mathbf{B}\parallel z$", fontsize=6.2,
             color="#0F172A", ha="center", va="bottom")


def draw_polar_inset(fig, parent_ax, phi_c, prof_c, is_odd: bool):
    """Draw a clean 6-lobe polar inset at +U_0 (shaded solid >0, unfilled dashed <0)."""
    pos = parent_ax.get_position()
    w_fig, h_fig = fig.get_size_inches()
    w_in = 0.084
    h_in = w_in * (w_fig / h_fig)
    x_in = pos.x1 - w_in - 0.006
    y_in = pos.y1 - h_in - 0.005
    ax_p = fig.add_axes([x_in, y_in, w_in, h_in], projection="polar")

    p_scale = float(np.max(np.abs(prof_c)))
    fn_c = prof_c / p_scale

    r_pos = np.maximum(fn_c, 0.0)
    r_neg = np.maximum(-fn_c, 0.0)

    # Same-color (+U_0 = C_RED) convention unified with Fig. 1(d):
    # positive lobes (>0): shaded + solid C_RED; negative lobes (<0): unfilled + dashed C_RED
    ax_p.fill(phi_c, r_pos, color=C_RED, alpha=0.25, zorder=2)
    ax_p.plot(phi_c, r_pos, color=C_RED, lw=0.80, ls="-", zorder=3)
    ax_p.plot(phi_c, r_neg, color=C_RED, lw=0.72, ls=(0, (2.0, 1.4)), alpha=0.90, zorder=3)

    ax_p.set_ylim(0, 1.12)
    ax_p.set_rticks([])
    ax_p.set_thetagrids([0, 90, 180, 270], labels=["", "", "", ""])
    ax_p.grid(True, color="#CBD5E1", lw=0.40, ls=":")
    ax_p.spines["polar"].set_linewidth(0.55)
    ax_p.spines["polar"].set_color("#64748B")
    lbl = r"$\cos 3\phi$" if is_odd else r"$\sin 3\phi$"
    ax_p.text(-0.08, 0.50, lbl, transform=ax_p.transAxes, ha="right", va="center",
              fontsize=5.8, color="#0F172A")
    return ax_p


def plot_waterfall_panel(
    fig, ax, x_clean, y_clean_3, x_imp, y_imp_3, y_imp_se_3,
    phi_c, prof_c, phi_i, prof_i, ylabel: str, is_odd: bool, err_mult: float = 1.0
):
    """Plot +U_0 (top), U_0=0 (middle), and -U_0 (bottom) clean curves + disorder-averaged markers."""
    scale = float(np.max(np.abs(y_clean_3[0])))
    yc_pos = y_clean_3[0] / scale
    yc_zero = y_clean_3[1] / scale
    yc_neg = y_clean_3[2] / scale

    yi_pos = y_imp_3[0] / scale
    yi_zero = y_imp_3[1] / scale
    yi_neg = y_imp_3[2] / scale

    se_pos = y_imp_se_3[0] / scale
    se_zero = y_imp_se_3[1] / scale
    se_neg = y_imp_se_3[2] / scale

    lane = 1.25
    amp = 0.60

    for off in (+lane, 0.0, -lane):
        ax.axhline(off, color="#E2E8F0", lw=0.55, zorder=0)

    peaks = find_peaks(np.abs(yc_pos), distance=50, prominence=0.45)[0]
    for ip in peaks:
        xp = x_clean[ip]
        y_top_p = +lane + amp * yc_pos[ip]
        y_bot_p = -lane + amp * yc_neg[ip]
        ax.plot([xp, xp], [y_bot_p, y_top_p], ls=(0, (1.8, 2.2)), color=C_GRAY, lw=0.45, alpha=0.55, zorder=1)

    # Smooth semi-transparent Clean curves (larger effective broadening)
    ax.plot(x_clean, +lane + amp * yc_pos, "-", color=C_RED, lw=1.15, alpha=0.48, zorder=2)
    ax.plot(x_clean, 0.0 + amp * yc_zero, "-", color="#64748B", lw=1.00, alpha=0.48, zorder=2)
    ax.plot(x_clean, -lane + amp * yc_neg, "-", color=C_BLUE, lw=1.15, alpha=0.48, zorder=2)

    # Plot all computed q-points directly when len(x_imp) <= 32, otherwise thin by 2
    if len(x_imp) <= 32:
        keep_mask = np.ones(len(x_imp), dtype=bool)
    else:
        keep_mask = np.zeros(len(x_imp), dtype=bool)
        keep_mask[::2] = True
        for qp in (76.0, 100.0, 122.0, 144.0):
            idx_p = int(np.argmin(np.abs(x_imp - qp)))
            keep_mask[max(0, idx_p - 1):min(len(x_imp), idx_p + 2)] = False
            keep_mask[idx_p] = True

    xi = x_imp[keep_mask]
    err_scale = float(err_mult)  # Standard error of the disorder mean (±1 SE)
    # High-contrast solid black points & black error bars across all 3 gate biases
    for off, yi, sei, ms in (
        (+lane, yi_pos[keep_mask], err_scale * se_pos[keep_mask], 1.45),
        (0.0,   yi_zero[keep_mask], err_scale * se_zero[keep_mask], 1.25),
        (-lane, yi_neg[keep_mask], err_scale * se_neg[keep_mask], 1.45),
    ):
        plotline, caplines, barlinecols = ax.errorbar(
            xi, off + amp * yi, yerr=amp * sei, fmt="o",
            mfc=C_BLACK, mec=C_BLACK, ecolor=C_BLACK, ms=ms, mew=0.35,
            elinewidth=0.66, capsize=1.28, capthick=0.58, zorder=5
        )
        plotline.set_zorder(5)
        for cl in caplines:
            cl.set_zorder(6)
        for bc in barlinecols:
            bc.set_zorder(6)

    # Place gate labels in the flat trough (x ~ 88.5) and open right gap, completely clear of all peaks & insets
    x_mid = 88.5
    x_right = x_clean[-1] - 0.02 * (x_clean[-1] - x_clean[0])
    ax.text(x_mid, +lane + 0.22, r"$+U_0$", color=C_RED, fontsize=5.9, ha="center", va="bottom")
    ax.text(x_right, +0.22, r"$U_0=0$", color=C_BLACK, fontsize=5.7, ha="right", va="bottom")
    ax.text(x_mid, -lane - 0.22, r"$-U_0$", color=C_BLUE, fontsize=5.9, ha="center", va="top")

    ax.set_xlim(x_clean[0], x_clean[-1])
    ax.set_ylim(-2.42, 4.72)
    ax.set_xticks([75, 110, 145])
    ax.set_yticks([-lane, 0.0, +lane])
    ax.set_yticklabels([r"$-$", r"$0$", r"$+$"])
    ax.set_xlabel(r"$\Phi_0/|\Phi|$", labelpad=1.5)
    ax.set_ylabel(ylabel, labelpad=1.5)

    leg_handles = [
        Line2D([0], [0], color="#475569", lw=1.15, alpha=0.58, ls="-", label="Clean"),
        Line2D([0], [0], marker="o", linestyle="None", mfc=C_BLACK, mec=C_BLACK,
               markersize=2.1, markeredgewidth=0.40, label="Disorder"),
    ]
    ax.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(-0.01, 1.01),
              ncol=1, fontsize=5.4, handlelength=0.90, handletextpad=0.25, labelspacing=0.12, frameon=False)

    return draw_polar_inset(fig, ax, phi_c, prof_c, is_odd=is_odd)


def main():
    d_imp = np.load(DATA_DIR / "fig3_blg_disk_ldos_cache.npz")

    fig = plt.figure(figsize=(3.42, 3.08))

    # Exact square top-row height h_top = w_top * (3.42 / 3.08) so colorbars match spines 1:1
    w_top = 0.292
    h_top = w_top * (3.42 / 3.08)
    y_top = 0.580
    axa = fig.add_axes([0.025, 0.518, 0.455, 0.440])
    axb = fig.add_axes([0.595, y_top, w_top, h_top])
    axc = fig.add_axes([0.130, 0.108, 0.345, 0.346])
    axd = fig.add_axes([0.600, 0.108, 0.345, 0.346])

    # Align (a) identically with (c) horizontally (x_fig = 0.0334) and (b) vertically (y_fig = y_top + 1.045*h_top)
    x_fig_a = 0.130 - 0.28 * 0.345
    y_fig_a = y_top + 1.045 * h_top
    axa.text((x_fig_a - 0.025) / 0.455, (y_fig_a - 0.518) / 0.440, "(a)",
             transform=axa.transAxes, fontsize=8.4, fontweight="bold",
             va="bottom", ha="left", color="#0F172A")
    for ax, lbl, xl in ((axb, "(b)", -0.26), (axc, "(c)", -0.28), (axd, "(d)", -0.26)):
        ax.text(xl, 1.045, lbl, transform=ax.transAxes, fontsize=8.4,
                fontweight="bold", va="bottom", ha="left", color="#0F172A")

    # =========================================================================
    # Panel (a): Bernal AB bilayer tight-binding hopping model & (x, y) axes
    # =========================================================================
    atom_log = []
    draw_blg_tb_panel_a(axa, atom_log)

    # =========================================================================
    # Panel (b): Real-space single-impurity LDOS + circulating orbital current
    # =========================================================================
    gx_b = d_imp["gx_b"]
    gy_b = d_imp["gy_b"]
    Z_ldos = d_imp["Z_ldos_b"]
    Z_norm = Z_ldos / np.max(Z_ldos)
    Jx = d_imp["Jx_b"]
    Jy = d_imp["Jy_b"]

    ext_b = float(np.max(np.abs(gx_b)))
    axb.set_facecolor(plt.get_cmap("YlOrRd")(0.0))
    im_b = axb.imshow(
        Z_norm, extent=(-ext_b, ext_b, -ext_b, ext_b), origin="lower",
        cmap="YlOrRd", vmin=0.0, vmax=1.0, interpolation="bilinear", rasterized=True
    )

    # Interpolate vector field onto an origin-symmetric grid so quiver arrows are balanced
    j_max = float(np.max(np.hypot(Jx, Jy)))
    interp_x = RegularGridInterpolator((gy_b, gx_b), Jx / j_max, bounds_error=False, fill_value=0.0)
    interp_y = RegularGridInterpolator((gy_b, gx_b), Jy / j_max, bounds_error=False, fill_value=0.0)

    q_1d = np.linspace(-18.0, 18.0, 13)
    QX, QY = np.meshgrid(q_1d, q_1d)
    pts = np.column_stack([QY.ravel(), QX.ravel()])
    U_q = interp_x(pts).reshape(QX.shape)
    V_q = interp_y(pts).reshape(QY.shape)
    J_q = np.hypot(U_q, V_q)
    mask_q = (J_q > 0.14) & (np.hypot(QX, QY) <= 19.5) & (np.hypot(QX, QY) >= 3.2)

    axb.quiver(
        QX[mask_q], QY[mask_q], U_q[mask_q], V_q[mask_q],
        color="#0F172A", pivot="mid", angles="xy", scale_units="xy", scale=0.22,
        width=0.0085, headwidth=3.3, headlength=3.7, headaxislength=3.1, zorder=4
    )
    axb.plot(0.0, 0.0, "o", mfc="white", mec="#0F172A", ms=3.2, mew=0.8, zorder=5)

    axb.set_aspect("equal")
    axb.set_xlim(-22.0, 22.0)
    axb.set_ylim(-22.0, 22.0)
    axb.set_xticks([-15, 0, 15])
    axb.set_yticks([-15, 0, 15])
    axb.set_xlabel(r"$x/a$", labelpad=1.5)
    axb.set_ylabel(r"$y/a$", labelpad=1.0)
    axb.text(-20.8, 20.8, r"Imp. ($+U_0$)", va="top", ha="left", fontsize=5.8, color=C_BLACK, zorder=6)

    cb_ax = fig.add_axes([0.595 + w_top + 0.011, y_top, 0.013, h_top])
    cb_b = fig.colorbar(im_b, cax=cb_ax, ticks=[0, 1])
    cb_b.ax.tick_params(labelsize=5.8, length=1.8, width=0.55, pad=1.2)
    cb_b.outline.set_linewidth(0.55)
    cb_b.ax.text(0.5, 1.06, r"$\tilde{\rho}_{\mathrm{imp}}$", transform=cb_b.ax.transAxes,
                 ha="center", va="bottom", fontsize=6.2)

    # =========================================================================
    # Panels (c) & (d): 2D Real-Space Tight-Binding + Multi-Impurity Oscillations
    # =========================================================================
    d_tb = np.load(DATA_DIR / "fig3_blg_torus_disorder_cache.npz")
    mc = d_tb["q_clean"] >= 62.0
    mi = d_tb["q_imp"] >= 62.0
    x_clean = d_tb["q_clean"][mc]
    x_imp = d_tb["q_imp"][mi]

    ax_p_c = plot_waterfall_panel(
        fig, axc, x_clean, d_tb["odd_clean"][:, mc], x_imp, d_tb["imp_odd"][:, mi], d_tb["imp_odd_se"][:, mi],
        d_tb["phi_clean_polar"], d_tb["polar_odd_clean"], d_tb["phi_imp_polar"], d_tb["polar_odd_imp"],
        ylabel=r"$\tilde{\chi}_o$ ($B_z$-odd)", is_odd=True, err_mult=1.0
    )
    ax_p_d = plot_waterfall_panel(
        fig, axd, x_clean, d_tb["even_clean"][:, mc], x_imp, d_tb["imp_even"][:, mi], d_tb["imp_even_se"][:, mi],
        d_tb["phi_clean_polar"], d_tb["polar_even_clean"], d_tb["phi_imp_polar"], d_tb["polar_even_imp"],
        ylabel=r"$\tilde{\chi}_e$ ($B_z$-even)", is_odd=False, err_mult=1.0
    )

    ok = check_overlaps(
        fig, main_axes=(axb, axc, axd, cb_ax), inset_axes=(ax_p_c, ax_p_d),
        schem_ax=axa, atom_circles=atom_log
    )
    out_pdf = FIG_DIR / "fig3_bilayer_graphene.pdf"
    out_svg = FIG_DIR / "fig3_bilayer_graphene.svg"
    fig.savefig(out_pdf)
    fig.savefig(out_svg)
    if sanitize_svg_file is not None:
        sanitize_svg_file(out_svg)
    if PREVIEW_PNG.parent.exists():
        fig.savefig(PREVIEW_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}, {out_svg}, and {PREVIEW_PNG} | clean={ok}")


if __name__ == "__main__":
    main()
