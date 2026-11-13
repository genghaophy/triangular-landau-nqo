#!/usr/bin/env python3
r"""
Generate Supplemental Material Figure S5 (`figures/figS5_blg_lattice_hopping.pdf` & `.svg`)
illustrating the microscopic 4-sublattice Bernal AB-stacked bilayer graphene Peierls
tight-binding lattice model, signed hopping parameters (-gamma_0, +gamma_1, -gamma_3),
interlayer gate bias (+/-U_0/2), 3D spatial inversion center P, crystal coordinate axes
(x || zigzag, y || armchair), electron Peierls flux phases, and exact mapping to the
four-band/two-band continuum Hamiltonian and Delta n = +-3 triangular cyclotron orbits.

Design follows the classic McCann & Koshino (Rep. Prog. Phys. 76, 056503, 2013, Fig. 2)
and Castro et al. (Phys. Rev. Lett. 99, 216802, 2007, Fig. 2a) visual conventions:
  - Pure white canvas without heavy dashboard boxes; thin, airy background honeycombs.
  - Panel (a): Two complete, unmistakably recognizable 3-hexagon graphene honeycomb
    sheets stacked in Bernal AB alignment in shallow parallel perspective, with ONLY
    ONE representative bond highlighted per hopping parameter (-gamma_0, +gamma_1,
    -gamma_3) and ZERO interior bond crossings.
  - Panel (b): Clean flat plan view of two adjacent Layer-1 hexagons showing crystal
    axes, primitive vectors (a_1, a_2), intralayer NN vectors (delta_1,2,3), a single
    opposite-projection skew vector (-delta_1, -gamma_3) to B_2, and one CCW Peierls
    flux hexagon.
  - Panel (c): Minimal two-pathway interference bridge (direct skew vs virtual dimer),
    single effective operator equation, Delta n = +-3 multiplet coupling, and enlarged
    spatial-inversion-partner real-space triangular cyclotron orbits.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_blg_lat"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "xdg_blg_lat"))

import numpy as np
import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from scipy.optimize import brentq

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
FIG_OUT = ROOT_DIR / "figures" / "figS5_blg_lattice_hopping"
PREVIEW_PNG = ROOT_DIR / "figures" / "supplemental_previews" / "sm_figS5.png"

sys.path.insert(0, str(SRC_DIR))
from svg_utils import sanitize_svg_file
from solver_blg_continuum_landau import blg_4band_k_hamiltonian

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "legend.frameon": False,
})

# Clean publication palette unified with Main Text Figs. 1 & 3
BG_WHITE = "#FFFFFF"
INK = "#141A24"
MUTED = "#475569"
HAIRLINE = "#E2E8F0"

# Layer 1 (+U_0/2, bottom): crimson red (matches +U_0 in Main Text Fig. 3)
L1_COL = "#B91C1C"
L1_SOFT = "#E5989B"
L1_FILL = "#FEF2F2"

# Layer 2 (-U_0/2, top): royal blue (matches -U_0 in Main Text Fig. 3)
L2_COL = "#1E40AF"
L2_SOFT = "#93C5FD"
L2_FILL = "#EFF6FF"

# Hopping & symmetry accents (Main Text slate, deep ink, and warm amber — zero neon purple/green)
DIMER_COL = "#475569"    # +gamma_1 vertical dimer (neutral slate)
SKEW_COL = "#141A24"     # -gamma_3 interlayer skew (crisp deep ink dashed)
FLUX_FILL = "#FEF3C7"    # magnetic plaquette fill
FLUX_COL = "#B45309"     # Peierls flux loop (matches Fig. 1 amber)
GOLD_P = "#B45309"       # inversion center P (matches Fig. 1 amber)

# Valley/gate triangular orbits unified with Main Text Fig. 3 (+U_0 red, -U_0 blue)
ORB_PLUS = "#B91C1C"     # +K (+U_0) crimson red
ORB_MINUS = "#1E40AF"    # -K (-U_0) royal blue


def arrow(ax, p0, p1, color=INK, lw=1.10, ms=5.4, ls="-", rad=0.0, z=5):
    patch = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def draw_atom(ax, xy, sub, r=0.056, z=8, faint=False, log_list=None):
    """Sublattice convention (unified with Main Text Fig. 3):
      A1: open white circle with red rim (non-dimer, Layer 1, +U_0/2)
      B1: filled red circle (dimer, Layer 1, +U_0/2)
      A2: filled blue circle (dimer, Layer 2, -U_0/2)
      B2: open white circle with blue rim (non-dimer, Layer 2, -U_0/2)
    """
    x, y = float(xy[0]), float(xy[1])
    c1 = "#DF7A7A" if faint else L1_COL
    c2 = "#60A5FA" if faint else L2_COL
    rim_lw = 1.05 if faint else 1.45

    if sub == "A1":
        c = Circle((x, y), r, facecolor=BG_WHITE, edgecolor=c1, lw=rim_lw, zorder=z)
    elif sub == "B1":
        c = Circle((x, y), r, facecolor=c1, edgecolor=BG_WHITE, lw=0.65, zorder=z)
    elif sub == "A2":
        c = Circle((x, y), r, facecolor=c2, edgecolor=BG_WHITE, lw=0.65, zorder=z)
    elif sub == "B2":
        c = Circle((x, y), r, facecolor=BG_WHITE, edgecolor=c2, lw=rim_lw, zorder=z)
    else:
        raise ValueError(f"Unknown sublattice {sub}")

    ax.add_patch(c)
    if log_list is not None:
        log_list.append(((x, y), r * 1.06))


def halo_text(ax, x, y, s, fontsize=8.0, color=INK, ha="center", va="center", fontweight="normal", z=12):
    return ax.text(
        x, y, s, fontsize=fontsize, color=color, ha=ha, va=va, fontweight=fontweight, zorder=z,
        path_effects=[pe.Stroke(linewidth=2.4, foreground=BG_WHITE), pe.Normal()],
    )


def _segments_strictly_cross(p1, p2, q1, q2, tol=1e-4) -> bool:
    """Return True iff closed segments p1-p2 and q1-q2 intersect away from shared endpoints."""
    for a in (p1, p2):
        for b in (q1, q2):
            if np.hypot(a[0] - b[0], a[1] - b[1]) < tol:
                return False

    def ccw(u, v, w):
        return (w[1] - u[1]) * (v[0] - u[0]) > (v[1] - u[1]) * (w[0] - u[0])

    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


# ---------------------------------------------------------------------------
# Panel (a): Two-Sheet 3-Hexagon Bernal AB Bilayer & Single Representative Hoppings
# ---------------------------------------------------------------------------
def draw_panel_a(ax, atom_log):
    ax.set_xlim(0.0, 3.68)
    ax.set_ylim(0.0, 3.80)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(0.08, 3.58, "(a)", fontsize=7.8, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.36, 3.58, "Bernal AB bilayer & hoppings", fontsize=7.3, color=INK, ha="left", va="center")

    # Crystal coordinates: a = 1, b = 1/sqrt(3)
    # Origin (0, 0, 0) placed at the midpoint P of the front-left dimer (B1, A2)
    a = 1.0
    b = a / np.sqrt(3.0)
    dz = 1.72          # generous vertical separation between the two 3-hexagon sheets
    S = 0.76           # panel data scale
    ox, oy = 0.64, 1.66

    def proj(x, y, z):
        return np.array([ox + S * (x + 0.26 * y), oy + S * (0.42 * y + z)])

    # Layer 1 (z = -dz/2): 3 contiguous hexagons with bottom-left B1 at x0 = 0, 1, 2
    L1_polys_3d = []
    L1_bonds_3d = set()
    L1_atoms_3d = {}
    for x0 in (0.0, 1.0, 2.0):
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

    # Layer 2 (z = +dz/2): 3 contiguous AB-stacked hexagons centered above A1 = (0, b), (1, b), (2, b)
    L2_polys_3d = []
    L2_bonds_3d = set()
    L2_atoms_3d = {}
    for xc in (0.0, 1.0, 2.0):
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

    # Subtle translucent honeycomb fills so both layers immediately read as flat graphene sheets
    for poly3 in L1_polys_3d:
        pts2 = [proj(*p) for p in poly3]
        ax.add_patch(Polygon(pts2, closed=True, facecolor=L1_FILL, edgecolor="none", alpha=0.80, zorder=1.0))
    for poly3 in L2_polys_3d:
        pts2 = [proj(*p) for p in poly3]
        ax.add_patch(Polygon(pts2, closed=True, facecolor=L2_FILL, edgecolor="none", alpha=0.82, zorder=1.5))

    # One subtle right-edge vertical register guide at (2.5, 1.5*b) (zero bond crossings)
    g_bot = proj(2.5, 1.5 * b, -0.5 * dz)
    g_top = proj(2.5, 1.5 * b, +0.5 * dz)
    ax.plot([g_bot[0], g_top[0]], [g_bot[1], g_top[1]],
            color="#CBD5E1", lw=0.75, ls=(0, (2.2, 2.0)), zorder=1.8)

    # Background honeycomb bonds (thin, airy)
    all_honeycomb_segs_2d = []
    fg_g0_key = tuple(sorted([(round(1.0, 5), round(0.0, 5)), (round(1.5, 5), round(-0.5 * b, 5))]))
    for p1, p2 in L1_bonds_3d:
        q1, q2 = proj(p1[0], p1[1], -0.5 * dz), proj(p2[0], p2[1], -0.5 * dz)
        all_honeycomb_segs_2d.append((q1, q2))
        if tuple(sorted([p1, p2])) == fg_g0_key:
            continue
        ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=L1_SOFT, lw=0.95, zorder=2.5)

    for p1, p2 in L2_bonds_3d:
        q1, q2 = proj(p1[0], p1[1], +0.5 * dz), proj(p2[0], p2[1], +0.5 * dz)
        all_honeycomb_segs_2d.append((q1, q2))
        ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=L2_SOFT, lw=0.95, zorder=2.8)

    # --- ONLY THREE HIGHLIGHTED REPRESENTATIVE BONDS (1 per parameter, 0 crossings) ---
    # 1) Vertical dimer +gamma_1 at origin (0, 0): B1(0, 0, -dz/2) <-> A2(0, 0, +dz/2)
    pB1_fg = proj(0.0, 0.0, -0.5 * dz)
    pA2_fg = proj(0.0, 0.0, +0.5 * dz)
    ax.plot([pB1_fg[0], pA2_fg[0]], [pB1_fg[1], pA2_fg[1]], color=DIMER_COL, lw=1.95, zorder=4.5)

    # 2) Interlayer skew -gamma_3: A1(1.0, b, -dz/2) <-> B2(1.5, 0.5*b, +dz/2) [in-plane -delta_2]
    pA1_skew = proj(1.0, b, -0.5 * dz)
    pB2_skew = proj(1.5, 0.5 * b, +0.5 * dz)
    ax.plot([pA1_skew[0], pB2_skew[0]], [pA1_skew[1], pB2_skew[1]],
            color=SKEW_COL, lw=1.60, ls=(0, (3.2, 2.0)), zorder=4.6)

    # 3) Intralayer NN -gamma_0 on front-most Layer-1 edge: B1(1.0, 0) <-> A1(1.5, -0.5*b)
    pB1_g0 = proj(1.0, 0.0, -0.5 * dz)
    pA1_g0 = proj(1.5, -0.5 * b, -0.5 * dz)
    ax.plot([pB1_g0[0], pA1_g0[0]], [pB1_g0[1], pA1_g0[1]], color=L1_COL, lw=1.95, zorder=4.7)

    # Programmatic check: zero interior crossings of highlighted interlayer bonds with ALL 32 honeycomb bonds
    for name, seg in (("+gamma_1 dimer", (pB1_fg, pA2_fg)), ("-gamma_3 skew", (pA1_skew, pB2_skew)), ("register guide", (g_bot, g_top))):
        for q1, q2 in all_honeycomb_segs_2d:
            if _segments_strictly_cross(seg[0], seg[1], q1, q2):
                raise RuntimeError(f"Panel (a) {name} crossed a honeycomb bond!")

    # Inversion center P at (0, 0, 0) on the highlighted dimer
    pP = proj(0.0, 0.0, 0.0)
    ax.plot(pP[0], pP[1], marker="D", ms=4.5, mfc="#FEF3C7", mec=GOLD_P, mew=1.10, zorder=9.0)

    # Draw background & foreground atoms
    fg_L1_set = {(round(0.0, 5), round(0.0, 5)), (round(1.0, 5), round(b, 5)),
                 (round(1.0, 5), round(0.0, 5)), (round(1.5, 5), round(-0.5 * b, 5))}
    fg_L2_set = {(round(0.0, 5), round(0.0, 5)), (round(1.5, 5), round(0.5 * b, 5))}

    for (vx, vy), sub in L1_atoms_3d.items():
        is_fg = (vx, vy) in fg_L1_set
        draw_atom(ax, proj(vx, vy, -0.5 * dz), sub,
                  r=0.064 if is_fg else 0.044, z=7.5 if is_fg else 5.5,
                  faint=not is_fg, log_list=atom_log)
    for (vx, vy), sub in L2_atoms_3d.items():
        is_fg = (vx, vy) in fg_L2_set
        draw_atom(ax, proj(vx, vy, +0.5 * dz), sub,
                  r=0.064 if is_fg else 0.044, z=8.0 if is_fg else 6.0,
                  faint=not is_fg, log_list=atom_log)

    # Direct, proximity-placed labels (ZERO stiff leader lines, ZERO duplicate legend bars)
    ax.text(0.10, 3.06, r"Layer 2 ($-U_0/2$)", fontsize=7.8, fontweight="bold", color=L2_COL, ha="left", va="center")
    ax.text(0.10, 0.50, r"Layer 1 ($+U_0/2$)", fontsize=7.8, fontweight="bold", color=L1_COL, ha="left", va="center")

    # Dimer +gamma_1 & P labels in the wide-open gap between sheets
    ax.text(pP[0] - 0.12, pP[1], r"$\mathcal{P}$", fontsize=8.4, fontweight="bold", color=GOLD_P, ha="right", va="center")
    ax.text(pB1_fg[0] + 0.11, pP[1] + 0.24, r"$+\gamma_1$", fontsize=8.2, fontweight="bold", color=DIMER_COL, ha="left", va="center")
    ax.text(pB1_fg[0] - 0.11, pB1_fg[1] - 0.02, r"$B_1$", fontsize=7.8, fontweight="bold", color=L1_COL, ha="right", va="center")
    ax.text(pA2_fg[0] - 0.10, pA2_fg[1] - 0.10, r"$A_2$", fontsize=7.8, fontweight="bold", color=L2_COL, ha="right", va="top")

    # Skew -gamma_3 & A1, B2 labels in open central air gap
    mid_skew = 0.50 * (pA1_skew + pB2_skew)
    ax.text(mid_skew[0] + 0.12, mid_skew[1] - 0.02, r"$-\gamma_3$", fontsize=8.2, fontweight="bold", color=SKEW_COL, ha="left", va="center")
    ax.text(pA1_skew[0] - 0.10, pA1_skew[1] + 0.13, r"$A_1$", fontsize=7.8, fontweight="bold", color=L1_COL, ha="right", va="bottom")
    ax.text(pB2_skew[0] + 0.11, pB2_skew[1] - 0.11, r"$B_2$", fontsize=7.8, fontweight="bold", color=L2_COL, ha="left", va="top")

    # Intralayer -gamma_0 right below highlighted front edge
    mid_g0 = 0.50 * (pB1_g0 + pA1_g0)
    ax.text(mid_g0[0] + 0.06, mid_g0[1] - 0.13, r"$-\gamma_0$", fontsize=8.2, fontweight="bold", color=L1_COL, ha="center", va="top")

    # Clean bottom symmetry summary
    ax.text(
        1.84, 0.16,
        r"$\mathcal{P}=\Sigma_x P_o:\;(A_1,B_1)\!\leftrightarrow\!(B_2,A_2),\;\;U_0\!\mapsto\!-U_0$",
        fontsize=7.35, color=MUTED, ha="center", va="center",
    )


# ---------------------------------------------------------------------------
# Panel (b): De-Cluttered Top Plan View — Crystal Frame, Vectors & Peierls Flux
# ---------------------------------------------------------------------------
def draw_panel_b(ax, atom_log):
    ax.set_xlim(0.0, 3.04)
    ax.set_ylim(0.0, 3.80)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(0.08, 3.58, "(b)", fontsize=7.8, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.36, 3.58, "Crystal frame & Peierls flux", fontsize=7.3, color=INK, ha="left", va="center")

    S = 0.84
    a = 1.0 * S
    ox, oy = 1.52, 1.84
    bu = 1.0 / np.sqrt(3.0)

    def cxy(x_u, y_u):
        return np.array([ox + x_u * a, oy + y_u * a])

    H_left_u = [
        (0.0, 0.0, "B1"),           # 0: shared origin dimer site
        (0.0, bu, "A1"),            # 1: shared top A1 (origin of delta_1,2,3)
        (-0.5, 1.5 * bu, "B1"),     # 2
        (-1.0, bu, "A1"),           # 3
        (-1.0, 0.0, "B1"),          # 4
        (-0.5, -0.5 * bu, "A1"),    # 5
    ]
    H_right_u = [
        (0.0, 0.0, "B1"),           # 0
        (+0.5, -0.5 * bu, "A1"),    # 1: bottom A1 of right hexagon
        (+1.0, 0.0, "B1"),          # 2
        (+1.0, bu, "A1"),           # 3
        (+0.5, 1.5 * bu, "B1"),     # 4
        (0.0, bu, "A1"),            # 5
    ]
    C_u = (+0.5, 0.5 * bu)          # single representative upper-layer B2 at center of right hexagon
    D_a1_u = (+0.5, -1.5 * bu)      # R = +a_1
    D_a2_u = (-0.5, -1.5 * bu)      # R = +a_2

    p_left = [cxy(x, y) for x, y, _ in H_left_u]
    p_right = [cxy(x, y) for x, y, _ in H_right_u]
    p_C = cxy(*C_u)
    p_Da1 = cxy(*D_a1_u)
    p_Da2 = cxy(*D_a2_u)

    # Plaquette fills
    ax.add_patch(Polygon(p_left, closed=True, facecolor=FLUX_FILL, edgecolor="none", alpha=0.60, zorder=1))
    ax.add_patch(Polygon(p_right, closed=True, facecolor=L1_FILL, edgecolor="none", alpha=0.45, zorder=1))

    # Crisp thin Layer-1 honeycomb bonds
    for poly in (p_left, p_right):
        for k in range(6):
            q0, q1 = poly[k], poly[(k + 1) % 6]
            ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color="#94A3B8", lw=0.95, zorder=2.5)
    ax.plot([p_right[1][0], p_Da1[0]], [p_right[1][1], p_Da1[1]], color="#CBD5E1", lw=0.80, zorder=2)
    ax.plot([p_left[5][0], p_Da2[0]], [p_left[5][1], p_Da2[1]], color="#CBD5E1", lw=0.80, zorder=2)

    # 3 intralayer NN vectors delta_1, delta_2, delta_3 from A1 = (0, bu)
    pA_ref = p_left[1]
    pB_d1, pB_d2, pB_d3 = p_left[0], p_left[2], p_right[4]
    for p_end in (pB_d1, pB_d2, pB_d3):
        v = p_end - pA_ref
        arrow(ax, pA_ref + 0.14 * v, p_end - 0.15 * v, color=L1_COL, lw=1.35, ms=5.2, z=5)

    # ONLY ONE representative interlayer skew arrow (-delta_1, -gamma_3) inside right hexagon:
    # from bottom A1 (+0.5, -0.5*bu) straight up to central B2 (+0.5, +0.5*bu)
    v_skew = p_C - p_right[1]
    arrow(ax, p_right[1] + 0.16 * v_skew, p_C - 0.18 * v_skew,
          color=SKEW_COL, lw=1.35, ms=5.2, ls=(0, (2.6, 1.8)), z=5)

    # CCW Peierls flux loop inside left hexagon
    c_hex_L = cxy(-0.5, 0.5 * bu)
    r_loop = 0.205
    th_loop = np.deg2rad(np.linspace(-40.0, 255.0, 80))
    xl = c_hex_L[0] + r_loop * np.cos(th_loop)
    yl = c_hex_L[1] + r_loop * np.sin(th_loop)
    ax.plot(xl, yl, color=FLUX_COL, lw=1.10, zorder=5)
    arrow(ax, (xl[-6], yl[-6]), (xl[-1], yl[-1]), color=FLUX_COL, lw=1.10, ms=5.0, z=5.5)
    ax.text(c_hex_L[0], c_hex_L[1], r"$\Phi$", fontsize=8.2, fontweight="bold", color=FLUX_COL, ha="center", va="center", zorder=6)

    # Directed Peierls link arrow along bottom-left bond (H_left[4] -> H_left[5])
    q_i, q_j = p_left[4], p_left[5]
    vm = q_j - q_i
    arrow(ax, q_i + 0.26 * vm, q_i + 0.78 * vm, color=FLUX_COL, lw=1.30, ms=5.4, z=5.5)

    # Primitive Bravais vectors a_1 and a_2 from origin (0, 0)
    pO = p_right[0]
    arrow(ax, pO + 0.14 * (p_Da1 - pO), p_Da1 - 0.14 * (p_Da1 - pO), color=INK, lw=1.20, ms=5.3, z=6)
    arrow(ax, pO + 0.14 * (p_Da2 - pO), p_Da2 - 0.14 * (p_Da2 - pO), color=INK, lw=1.20, ms=5.3, z=6)

    # Clean Layer-1 atoms (no heavy concentric bullseyes everywhere) + single B2 site in right hexagon
    drawn_pts = []
    for x, y, sub in H_left_u + H_right_u + [(D_a1_u[0], D_a1_u[1], "B1"), (D_a2_u[0], D_a2_u[1], "B1")]:
        pt = cxy(x, y)
        if any(np.hypot(pt[0] - q[0], pt[1] - q[1]) < 1e-4 for q in drawn_pts):
            continue
        drawn_pts.append(pt)
        draw_atom(ax, pt, sub, r=0.052, z=8, log_list=atom_log)
    draw_atom(ax, p_C, "B2", r=0.058, z=8.5, log_list=atom_log)

    # Vector & site labels in open air
    halo_text(ax, pA_ref[0] + 0.13, 0.5 * (pA_ref[1] + pB_d1[1]) + 0.02, r"$\boldsymbol{\delta}_1$", fontsize=7.7, color=L1_COL)
    halo_text(ax, 0.5 * (pA_ref[0] + pB_d2[0]) - 0.02, 0.5 * (pA_ref[1] + pB_d2[1]) + 0.19, r"$\boldsymbol{\delta}_2$", fontsize=7.8, color=L1_COL)
    halo_text(ax, 0.5 * (pA_ref[0] + pB_d3[0]) + 0.02, 0.5 * (pA_ref[1] + pB_d3[1]) + 0.19, r"$\boldsymbol{\delta}_3$", fontsize=7.8, color=L1_COL)

    ax.text(p_C[0], p_C[1] + 0.095, r"$B_2$", fontsize=7.6, fontweight="bold", color=L2_COL, ha="center", va="bottom")
    ax.text(p_C[0] + 0.085, p_C[1] - 0.155, r"$-\boldsymbol{\delta}_1$",
            fontsize=7.5, fontweight="bold", color=SKEW_COL, ha="left", va="center")

    ax.text(0.5 * (q_i[0] + q_j[0]) - 0.10, 0.5 * (q_i[1] + q_j[1]) - 0.13,
            r"$\mathcal{U}_{j\leftarrow i}$", fontsize=7.8, color=FLUX_COL, ha="right", va="top")

    ax.text(p_Da1[0] + 0.12, p_Da1[1] + 0.03, r"$\mathbf{a}_1$", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(p_Da2[0] - 0.12, p_Da2[1] + 0.03, r"$\mathbf{a}_2$", fontsize=8.0, fontweight="bold", color=INK, ha="right", va="center")

    # Crystal axes triad in upper-left corner
    ax_o = np.array([0.16, 2.86])
    arrow(ax, ax_o, ax_o + np.array([0.34, 0.0]), color=INK, lw=1.00, ms=4.8, z=6)
    arrow(ax, ax_o, ax_o + np.array([0.0, 0.34]), color=INK, lw=1.00, ms=4.8, z=6)
    ax.text(ax_o[0] + 0.38, ax_o[1], r"$x\parallel\mathrm{zigzag}$", fontsize=7.2, color=INK, ha="left", va="center")
    ax.text(ax_o[0] - 0.02, ax_o[1] + 0.38, r"$y\parallel\mathrm{armchair}$", fontsize=7.2, color=INK, ha="left", va="bottom")

    # Single clean Peierls loop formula at bottom
    ax.text(
        1.52, 0.22,
        r"$\prod_{\circlearrowleft}\mathcal{U}_{j\leftarrow i}=\mathrm{e}^{-\mathrm{i}2\pi\Phi/\Phi_0}\;\;(\Phi=B_z A_{\mathrm{cell}})$",
        fontsize=7.65, color=FLUX_COL, ha="center", va="center",
    )


# ---------------------------------------------------------------------------
# Panel (c): Two-Pathway Interference & Real-Space Triangular Orbits
# ---------------------------------------------------------------------------
def compute_valley_orbit(tau: int, U: float = 0.060, v3: float = 0.22, gamma1: float = 0.40, E_target: float = 0.075):
    th_orb = np.linspace(0.0, 2.0 * np.pi, 361)
    k_orb = np.zeros_like(th_orb)
    for i, ang in enumerate(th_orb):
        def _en(kr):
            return np.linalg.eigvalsh(
                blg_4band_k_hamiltonian(kr * np.cos(ang), kr * np.sin(ang), tau, U, vF=1.0, v3=v3, gamma1=gamma1)
            )[2]
        k_orb[i] = brentq(lambda kr: _en(kr) - E_target, 0.0, 0.45, xtol=1e-12)
    eta_x = k_orb * np.sin(th_orb)
    eta_y = -k_orb * np.cos(th_orb)
    r_mean = float(np.mean(np.hypot(eta_x[:-1], eta_y[:-1])))
    return eta_x / r_mean, eta_y / r_mean


def draw_panel_c(ax, atom_log):
    ax.set_xlim(0.0, 3.16)
    ax.set_ylim(0.0, 3.80)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(0.08, 3.58, "(c)", fontsize=7.8, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.36, 3.58, r"Two-pathway warping & $\Delta n=\pm 3$", fontsize=7.3, color=INK, ha="left", va="center")

    # 1. Compact, non-redundant two-pathway bridge (B2 -> A1)
    pB2 = np.array([0.46, 2.92])
    pA2 = np.array([1.18, 2.66])
    pB1 = np.array([1.98, 2.66])
    pA1 = np.array([2.70, 2.92])

    arrow(ax, pB2 + np.array([0.08, 0.05]), pA1 + np.array([-0.08, 0.05]),
          color=SKEW_COL, lw=1.35, ms=5.4, ls=(0, (2.8, 1.8)), rad=-0.22, z=4)
    ax.text(1.58, 3.30, r"Direct skew ($-\gamma_3$)", fontsize=7.4, fontweight="bold", color=SKEW_COL, ha="center", va="center")

    arrow(ax, pB2 + np.array([0.08, -0.04]), pA2 + np.array([-0.09, 0.04]), color=L2_COL, lw=1.15, ms=4.8, z=4)
    arrow(ax, pA2 + np.array([0.09, 0.0]), pB1 + np.array([-0.09, 0.0]), color=DIMER_COL, lw=1.55, ms=5.0, z=4)
    arrow(ax, pB1 + np.array([0.09, 0.04]), pA1 + np.array([-0.08, -0.04]), color=L1_COL, lw=1.15, ms=4.8, z=4)
    ax.text(1.58, 2.34, r"Via dimer ($-\gamma_0,\,+\gamma_1,\,-\gamma_0$)", fontsize=7.3, color=DIMER_COL, ha="center", va="center")

    for pt, sub, lbl, col, dx, va_m in (
        (pB2, "B2", r"$B_2$", L2_COL, -0.10, "center"),
        (pA2, "A2", r"$A_2$", L2_COL, 0.0, "bottom"),
        (pB1, "B1", r"$B_1$", L1_COL, 0.0, "bottom"),
        (pA1, "A1", r"$A_1$", L1_COL, +0.10, "center"),
    ):
        draw_atom(ax, pt, sub, r=0.058, z=8, log_list=atom_log)
        if dx != 0.0:
            ax.text(pt[0] + dx, pt[1], lbl, fontsize=7.6, fontweight="bold", color=col,
                    ha="right" if dx < 0 else "left", va=va_m)
        else:
            ax.text(pt[0], pt[1] + 0.10, lbl, fontsize=7.4, color=col, ha="center", va="bottom")

    # 2. Single crisp effective coupling & Landau multiplet selection rule
    ax.text(
        1.58, 1.92,
        r"$(H_{\mathrm{eff}})_{A_1 B_2}=v_3\pi_{\tau_v}^\dagger-\frac{v_F^2}{\gamma_1}\pi_{\tau_v}^2$",
        fontsize=8.8, color=INK, ha="center", va="center",
    )
    ax.text(
        1.58, 1.52,
        r"$\mathcal{M}_{n-3}\;\longleftrightarrow\;\mathcal{M}_n\;\longleftrightarrow\;\mathcal{M}_{n+3}\;\;(\Delta n=\pm 3)$",
        fontsize=7.65, fontweight="bold", color=INK, ha="center", va="center",
    )

    # 3. Enlarged inversion-partner semiclassical real-space cyclotron orbits
    ex_p, ey_p = compute_valley_orbit(+1, U=+0.060, v3=0.22, gamma1=0.40, E_target=0.075)
    ex_m, ey_m = compute_valley_orbit(-1, U=-0.060, v3=0.22, gamma1=0.40, E_target=0.075)
    th_ref = np.linspace(0.0, 2.0 * np.pi, 181)

    R_orb = 0.34
    c_plus = np.array([0.74, 0.80])
    c_minus = np.array([2.42, 0.80])

    for ctr, ox_arr, oy_arr, col, v_lbl in (
        (c_plus, ex_p, ey_p, ORB_PLUS, r"$+K\;(+U_0)$"),
        (c_minus, ex_m, ey_m, ORB_MINUS, r"$-K\;(-U_0)$"),
    ):
        ax.plot(ctr[0] + R_orb * np.cos(th_ref), ctr[1] + R_orb * np.sin(th_ref),
                color="#94A3B8", lw=0.75, ls=(0, (2.0, 1.8)), zorder=2)
        xp = ctr[0] + R_orb * ox_arr
        yp = ctr[1] + R_orb * oy_arr
        ax.fill(xp, yp, color=col, alpha=0.13, zorder=3)
        ax.plot(xp, yp, color=col, lw=1.45, zorder=4)
        ax.plot(ctr[0], ctr[1], "o", ms=2.2, color=INK, zorder=5)
        ax.text(ctr[0], 0.16, v_lbl, fontsize=7.5, fontweight="bold", color=col, ha="center", va="center")

    ax.text(1.58, 0.88, r"$\mathcal{P}$", fontsize=8.3, fontweight="bold", color=GOLD_P, ha="center", va="bottom")
    arrow(ax, (1.22, 0.80), (1.94, 0.80), color=GOLD_P, lw=0.95, ms=4.8, z=5)
    arrow(ax, (1.94, 0.80), (1.22, 0.80), color=GOLD_P, lw=0.95, ms=4.8, z=5)
    ax.text(1.58, 0.70, r"$\boldsymbol{\eta}\mapsto-\boldsymbol{\eta}$", fontsize=7.2, color=GOLD_P, ha="center", va="top")


# ---------------------------------------------------------------------------
# Strict 5-Gate Programmatic Collision Audit
# ---------------------------------------------------------------------------
def audit_layout(fig, axes_list, atom_logs):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height

    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r), t.axes, t) for t in texts]

    bad_text = [
        (a, b)
        for i, (a, ba, _, _) in enumerate(boxes)
        for (b, bb, _, _) in boxes[i + 1 :]
        if ba.overlaps(bb)
    ]

    bad_card = []
    for ax in axes_list:
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        for s, b, tax, _ in boxes:
            if tax is not ax:
                continue
            d0 = ax.transData.inverted().transform((b.x0, b.y0))
            d1 = ax.transData.inverted().transform((b.x1, b.y1))
            if d0[0] < 0.04 or d1[0] > xlim[1] - 0.04 or d0[1] < 0.04 or d1[1] > ylim[1] - 0.04:
                bad_card.append((s, np.round([d0[0], d1[0], d0[1], d1[1]], 2).tolist()))

    bad_atoms = []
    for ax, atoms in zip(axes_list, atom_logs):
        for (cx, cy), rad in atoms:
            c_px = ax.transData.transform((cx, cy))
            e_px = ax.transData.transform((cx + rad, cy))
            r_px = abs(e_px[0] - c_px[0])
            for s, b, tax, _ in boxes:
                if tax is not ax:
                    continue
                qx = np.clip(c_px[0], b.x0, b.x1)
                qy = np.clip(c_px[1], b.y0, b.y1)
                if np.hypot(qx - c_px[0], qy - c_px[1]) < r_px + 1.5:
                    bad_atoms.append(s)

    out_canvas = [s for s, b, _, _ in boxes if b.x0 < 2 or b.y0 < 2 or b.x1 > W - 2 or b.y1 > H - 2]

    bad_lines = []
    for ax in axes_list:
        ax_boxes = [(s, b, t_obj) for s, b, tax, t_obj in boxes if tax is ax]
        for ln in ax.get_lines():
            if not ln.get_visible() or ln.get_linestyle() == "None":
                continue
            xd = np.asarray(ln.get_xdata(), dtype=float)
            yd = np.asarray(ln.get_ydata(), dtype=float)
            if len(xd) < 2:
                continue
            pts_x, pts_y = [], []
            for i_seg in range(len(xd) - 1):
                seg_len = float(np.hypot(xd[i_seg + 1] - xd[i_seg], yd[i_seg + 1] - yd[i_seg]))
                ts = np.linspace(0.0, 1.0, max(2, int(seg_len * 80)))
                pts_x.append(xd[i_seg] + ts * (xd[i_seg + 1] - xd[i_seg]))
                pts_y.append(yd[i_seg] + ts * (yd[i_seg + 1] - yd[i_seg]))
            px_pts = ax.transData.transform(np.column_stack([np.concatenate(pts_x), np.concatenate(pts_y)]))
            for s, b, _ in ax_boxes:
                inside = (
                    (px_pts[:, 0] >= b.x0 - 2.0)
                    & (px_pts[:, 0] <= b.x1 + 2.0)
                    & (px_pts[:, 1] >= b.y0 - 2.0)
                    & (px_pts[:, 1] <= b.y1 + 2.0)
                )
                if np.any(inside):
                    bad_lines.append(s)

        # Also check FancyArrowPatch paths (sampled in display pixels) against text bboxes
        for patch in ax.patches:
            if not isinstance(patch, FancyArrowPatch) or not patch.get_visible():
                continue
            verts_disp = patch.get_verts()
            if len(verts_disp) < 2:
                continue
            arr_x, arr_y = [], []
            for i_seg in range(len(verts_disp) - 1):
                seg_px = float(np.hypot(verts_disp[i_seg + 1, 0] - verts_disp[i_seg, 0],
                                        verts_disp[i_seg + 1, 1] - verts_disp[i_seg, 1]))
                ts = np.linspace(0.0, 1.0, max(2, int(seg_px / 2.0)))
                arr_x.append(verts_disp[i_seg, 0] + ts * (verts_disp[i_seg + 1, 0] - verts_disp[i_seg, 0]))
                arr_y.append(verts_disp[i_seg, 1] + ts * (verts_disp[i_seg + 1, 1] - verts_disp[i_seg, 1]))
            px_arr = np.column_stack([np.concatenate(arr_x), np.concatenate(arr_y)])
            for s, b, _ in ax_boxes:
                inside = (
                    (px_arr[:, 0] >= b.x0 - 1.5)
                    & (px_arr[:, 0] <= b.x1 + 1.5)
                    & (px_arr[:, 1] >= b.y0 - 1.5)
                    & (px_arr[:, 1] <= b.y1 + 1.5)
                )
                if np.any(inside):
                    bad_lines.append(f"arrow:{s}")

    print(
        f"BLG lattice 5-gate audit -> text={bad_text or 'none'} | "
        f"margin={bad_card or 'ok'} | atoms={bad_atoms or 'none'} | "
        f"canvas={out_canvas or 'ok'} | line_hits={bad_lines or 'none'}"
    )
    return bad_text, bad_card, bad_atoms, out_canvas, bad_lines


def main():
    # Exact 1:1 data-to-figure scaling across all 3 panels:
    # xlim spans: 3.68, 3.04, 3.16 (sum = 9.88); w_fracs = span * 0.098
    scale = 0.098
    w_a, w_b, w_c = 3.68 * scale, 3.04 * scale, 3.16 * scale
    h_frac = 0.984
    W_MM = 178.0
    H_MM = W_MM * (3.80 * scale) / h_frac

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=450, facecolor=BG_WHITE)

    x_a = 0.006
    x_b = x_a + w_a + 0.010
    x_c = x_b + w_b + 0.010
    ax_a = fig.add_axes([x_a, 0.008, w_a, h_frac])
    ax_b = fig.add_axes([x_b, 0.008, w_b, h_frac])
    ax_c = fig.add_axes([x_c, 0.008, w_c, h_frac])

    # Subtle vertical panel dividers on pure white canvas
    for x_sep in (x_a + w_a + 0.005, x_b + w_b + 0.005):
        fig.lines.append(
            matplotlib.lines.Line2D(
                [x_sep, x_sep], [0.06, 0.94],
                transform=fig.transFigure, color=HAIRLINE, lw=0.85, zorder=1,
            )
        )

    atoms_a, atoms_b, atoms_c = [], [], []
    draw_panel_a(ax_a, atoms_a)
    draw_panel_b(ax_b, atoms_b)
    draw_panel_c(ax_c, atoms_c)

    bt, bc, ba, oc, bl = audit_layout(fig, [ax_a, ax_b, ax_c], [atoms_a, atoms_b, atoms_c])
    if bt or bc or ba or oc or bl:
        raise RuntimeError(
            f"Layout collision in BLG lattice figure: text={bt}, margin={bc}, atoms={ba}, canvas={oc}, lines={bl}"
        )

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT.with_suffix(".pdf"), dpi=450, facecolor=BG_WHITE)
    with plt.rc_context({"svg.fonttype": "none"}):
        svg_path = FIG_OUT.with_suffix(".svg")
        fig.savefig(svg_path, dpi=450, facecolor=BG_WHITE)
        if sanitize_svg_file is not None:
            sanitize_svg_file(svg_path)

    if PREVIEW_PNG.parent.exists():
        fig.savefig(PREVIEW_PNG, dpi=450, facecolor=BG_WHITE)

    plt.close(fig)
    print("Saved 5-gate + 0-crossing verified BLG lattice & hopping figure to:", FIG_OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
