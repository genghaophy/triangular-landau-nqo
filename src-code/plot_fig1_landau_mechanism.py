#!/usr/bin/env python3
"""Production script for Main Text Figure 1 (native PRL double-column: 178 x 92 mm).
Standardized condensed-matter magnetotransport terminology aligned with Kubo (1959),
Ando & Uemura (1974), Dmitriev et al. (RMP 2012), and the manuscript text:

  Left stage rail : 1. Filling -> 2. Orbit -> 3. Scattering -> 4. Signal
  Three columns   : (a) Linear SdH (+E_y)
                    (b) Static octupole (+-E_y)
                    (c) Chiral circulation (+-E_x)

Outputs:
  - ../figures/fig1_landau_mechanism.{pdf,svg} (600 dpi native 178 x 92 mm)
  - automated PyMuPDF zero-overlap, zero-divider-crossing & zero-clipping verification
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.text import Text
import matplotlib.patheffects as pe
import pymupdf as fitz

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "figures"
OUT_ARC_PDF = OUT_DIR / "fig1_landau_mechanism.pdf"
OUT_ARC_SVG = OUT_DIR / "fig1_landau_mechanism.svg"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.2,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.frameon": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#222222",
    "text.color": "#222222",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})

# High-contrast Okabe-Ito semantic palette (strict 1-to-1 physical mapping)
ORANGE = "#D95300"      # Excess occupation (+delta N) & internal shift Delta eta
ORANGE_DARK = "#9A3412" # High-contrast '+' / '++' markers
BLUE = "#0072B2"        # Depletion (-delta N)
BLUE_DARK = "#07477A"   # High-contrast '-' marker
CHARCOAL = "#1F2937"    # Orbit contours, equations, charge current j, +B_z solid trace
INDIGO = "#2E2A6E"      # Chiral cyclotron motion arrows (e^-, +B_z)
SLATE = "#526071"       # Secondary labels & left stage rail
GRAY_LINE = "#CBD5E1"   # Subtle hairlines & reference circles
GRAY_DASH = "#7D8897"   # -B_z dashed waveform
TEAL = "#0F766E"        # Guiding-center shift Delta R & new guiding center
BAND_TINT = "#F8FAFC"   # Subtle alternating row tint
WHITE_HALO = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]

W_MM = 178.0
H_MM = 92.0
EPS_TRI = 0.098         # Strictly convex C3v downward triangle (kappa_min = 0.025 > 0)
ROW_DIVIDERS_MM = (14.8, 31.6, 59.4, 74.0)


def axes_mm(fig, x: float, top: float, w: float, h: float):
    return fig.add_axes([
        x / W_MM,
        1.0 - (top + h) / H_MM,
        w / W_MM,
        h / H_MM,
    ])


def text_mm(fig, x: float, y_top: float, s: str, **kw):
    return fig.text(x / W_MM, 1.0 - y_top / H_MM, s, **kw)


def add_arrow(ax, p0, p1, color=CHARCOAL, lw=1.15, hl=3.6, hw=2.3, ls="-", z=8):
    ax.add_patch(FancyArrowPatch(
        p0, p1,
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z,
    ))


def tri_r(th):
    return 1.0 + EPS_TRI * np.sin(3.0 * th)


def draw_origin_reticle(ax, cx: float, cy: float, r: float = 0.072):
    ax.plot([cx - r, cx + r], [cy, cy], color=SLATE, lw=0.65, zorder=6)
    ax.plot([cx, cx], [cy - r, cy + r], color=SLATE, lw=0.65, zorder=6)


def draw_vivid_occupation(ax, mode: str, is_triangle: bool, scale: float = 1.0,
                          cx: float = 0.0, cy: float = 0.0, show_ref_circle: bool = False):
    """Seamless single-polygon occupation ribbons (pure width encoding, zero seams,
    exact area conservation in cyclotron-motion steady state, vanishing on a circle).
    """
    n_pts = 720
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    r_base = tri_r(th) if is_triangle else np.ones_like(th)
    x0 = r_base * np.cos(th)
    y0 = r_base * np.sin(th)
    ds = np.hypot(np.gradient(x0, th), np.gradient(y0, th))

    if mode == "linear_y":
        w = y0 / np.max(np.abs(y0))
    elif mode == "y2":
        w = (y0 ** 2) / np.max(y0 ** 2)
    elif mode == "x2_inj":
        w = (x0 ** 2) / np.max(x0 ** 2)
    elif mode in ("x2_flight", "x2_flight_neg"):
        w_inj = x0 ** 2
        eps_factor = (EPS_TRI / 0.098) if is_triangle else 0.0
        if mode == "x2_flight":
            ang_pile, ang_dep = 138.0, 34.0
        else:
            ang_pile, ang_dep = 42.0, 146.0
        shift_transfer = 0.62 * eps_factor * (
            np.exp(-((np.mod(th - np.deg2rad(ang_pile) + np.pi, 2*np.pi) - np.pi) / 0.56) ** 2)
            - 0.78 * np.exp(-((np.mod(th - np.deg2rad(ang_dep) + np.pi, 2*np.pi) - np.pi) / 0.54) ** 2)
        )
        w_raw = np.maximum(0.0, w_inj + shift_transfer)
        w_conserved = w_raw * (float(np.sum(w_inj * ds)) / float(np.sum(w_raw * ds)))
        w = w_conserved / np.max(w_conserved)
    else:
        raise ValueError(mode)

    th_c = np.append(th, th[0])
    r_c = scale * np.append(r_base, r_base[0])
    w_c = np.append(w, w[0])

    if show_ref_circle:
        ax.plot(cx + scale * np.cos(th_c), cy + scale * np.sin(th_c),
                color="#94A3B8", lw=0.70, ls=(0, (2.2, 1.8)), zorder=1)

    for max_half, alpha_val, z_lay in ((0.27 * scale, 0.24, 2), (0.20 * scale, 0.86, 3)):
        for sign_val, col in ((1, ORANGE), (-1, BLUE)):
            w_part = np.maximum(0.0, sign_val * w_c)
            if np.max(w_part) < 1e-4:
                continue
            hw = max_half * w_part
            ro = r_c + hw
            ri = np.maximum(0.08 * scale, r_c - hw)
            xp = cx + np.concatenate([ro * np.cos(th_c), (ri * np.cos(th_c))[::-1]])
            yp = cy + np.concatenate([ro * np.sin(th_c), (ri * np.sin(th_c))[::-1]])
            ax.fill(xp, yp, facecolor=col, edgecolor="none", alpha=alpha_val, antialiased=True, zorder=z_lay)

    ax.plot(cx + r_c * np.cos(th_c), cy + r_c * np.sin(th_c), color=CHARCOAL, lw=1.0, zorder=5)


def draw_spectral_icon(ax, kind: str, show_A_label: bool = True):
    E = np.linspace(-1.85, 1.85, 320)
    G = 0.52
    if kind == "peak":
        E0, mu, dE = 0.0, 0.0, 0.40
    else:
        E0, mu, dE = 0.46, 0.0, 0.44

    A = (G / np.pi) / ((E - E0) ** 2 + G ** 2)
    A_pk = (G / np.pi) / (G ** 2)
    A_mu = (G / np.pi) / ((mu - E0) ** 2 + G ** 2)

    ax.plot(E, A, color=CHARCOAL, lw=1.05, zorder=5)
    ax.plot([-1.85, 1.85], [0, 0], color=GRAY_LINE, lw=0.6, zorder=1)
    ax.fill_between(E[E <= mu - dE], 0, A[E <= mu - dE], color="#E5E7EB", alpha=0.80, zorder=1)

    if kind == "peak":
        m_n = (E >= mu - dE) & (E <= mu)
        m_p = (E >= mu) & (E <= mu + dE)
        ax.fill_between(E[m_n], 0, A[m_n], color=BLUE, alpha=0.72, zorder=2)
        ax.fill_between(E[m_p], 0, A[m_p], color=ORANGE, alpha=0.82, zorder=2)
        ax.plot([mu, mu], [0, A_pk * 1.08], color=CHARCOAL, lw=0.65, ls=":", zorder=6)
        ax.text(mu, A_pk * 1.12, r"$\mu$", ha="center", va="bottom", fontsize=8.0, color=CHARCOAL)
    else:
        m_n = (E >= mu - dE) & (E <= mu)
        m_p = (E >= mu) & (E <= mu + dE)
        ax.fill_between(E[m_n], 0, A[m_n], color="#E5E7EB", alpha=0.65, zorder=2)
        ax.fill_between(E[m_p], 0, A_mu, color="#E5E7EB", alpha=0.65, zorder=2)
        ax.fill_between(E[m_n], A[m_n], A_mu, color=ORANGE, alpha=0.95, zorder=4)
        ax.fill_between(E[m_p], A_mu, A[m_p], color=ORANGE, alpha=0.95, zorder=4)
        ax.plot([mu - dE - 0.18, mu + dE + 0.18], [A_mu, A_mu], color=SLATE, lw=0.65, ls="--", zorder=6)
        ax.plot([mu, mu], [0, A_pk * 1.08], color=CHARCOAL, lw=0.65, ls=":", zorder=6)
        ax.text(mu - 0.10, A_pk * 1.12, r"$\mu$", ha="right", va="bottom", fontsize=8.0, color=CHARCOAL)
        ax.text(mu + 0.12, A_pk * 1.12, r"$A'>0$", ha="left", va="bottom", fontsize=7.9, color=ORANGE)

    if show_A_label:
        ax.text(-1.82, A_pk * 0.92, r"$A(\varepsilon)$", ha="left", va="center", fontsize=7.7, color=SLATE)
    ax.text(1.89, 0.06 * A_pk, r"$\varepsilon$", ha="left", va="center", fontsize=7.6, color=SLATE)

    ax.set_xlim(-1.90, 2.16)
    ax.set_ylim(-0.10 * A_pk, A_pk * 1.66)
    ax.axis("off")


def draw_clean_scattering_row(ax, direction: str, j_label: str):
    ax.set_xlim(0.0, 44.0)
    ax.set_ylim(0.0, 12.8)
    ax.axis("off")

    if direction in ("a_down", "b_up"):
        y_lo, y_hi = 2.8, 10.0
        ym = 6.4

        # Slot 1: Delta eta
        x_eta = 8.8
        if direction == "a_down":
            add_arrow(ax, (x_eta, y_lo + 0.4), (x_eta, y_hi - 0.4), color=ORANGE, lw=1.45, hl=3.7, hw=2.3, z=7)
        else:
            add_arrow(ax, (x_eta, y_hi - 0.4), (x_eta, y_lo + 0.4), color=ORANGE, lw=1.45, hl=3.7, hw=2.3, z=7)
        ax.text(x_eta - 1.5, ym, r"$\Delta\eta$", ha="right", va="center", fontsize=8.2, color=ORANGE)

        add_arrow(ax, (11.8, ym), (14.6, ym), color=GRAY_LINE, lw=0.90, hl=2.5, hw=1.6, z=5)

        # Slot 2: Delta R (open -> filled circle)
        x_R = 22.0
        y_old = y_hi if direction == "a_down" else y_lo
        y_new = y_lo if direction == "a_down" else y_hi
        ax.plot(x_R, y_old, "o", ms=4.0, mfc="white", mec=CHARCOAL, mew=0.95, zorder=8)
        ax.plot(x_R, y_new, "o", ms=4.0, mfc=TEAL, mec=TEAL, mew=0.5, zorder=8)
        pad = 1.25 if y_new < y_old else -1.25
        add_arrow(ax, (x_R, y_old - pad), (x_R, y_new + pad), color=TEAL, lw=1.45, hl=3.7, hw=2.3, z=7)
        ax.text(x_R - 1.5, ym, r"$\Delta R$", ha="right", va="center", fontsize=8.2, color=TEAL)

        add_arrow(ax, (25.5, ym), (28.3, ym), color=GRAY_LINE, lw=0.90, hl=2.5, hw=1.6, z=5)

        # Slot 3: charge current j
        x_j = 32.8
        if direction == "a_down":
            add_arrow(ax, (x_j, y_lo + 0.2), (x_j, y_hi - 0.2), color=CHARCOAL, lw=1.70, hl=4.3, hw=2.7, z=8)
        else:
            add_arrow(ax, (x_j, y_hi - 0.2), (x_j, y_lo + 0.2), color=CHARCOAL, lw=1.70, hl=4.3, hw=2.7, z=8)
        ax.text(x_j + 1.8, ym, j_label, ha="left", va="center", fontsize=8.6, color=CHARCOAL)

    else:
        # Paired +B_z (top, solid) and -B_z (bottom, dashed/muted) rows
        y_p, y_n = 6.9, 2.4
        y_lbl = 8.4

        # Shared column labels above the +B_z row
        ax.text(10.8, y_lbl, r"$\Delta\eta$", ha="center", va="bottom", fontsize=8.0, color=ORANGE)
        ax.text(23.5, y_lbl, r"$\Delta R$", ha="center", va="bottom", fontsize=8.0, color=TEAL)
        ax.text(37.7, y_lbl, j_label, ha="center", va="bottom", fontsize=8.4, color=CHARCOAL)

        # ---- Top row: +B_z (Delta eta ->, Delta R <-, j ->) ----
        ax.text(0.0, y_p, r"$+B_z$", ha="left", va="center", fontsize=7.0, fontweight="bold", color=CHARCOAL)
        add_arrow(ax, (7.3, y_p), (14.3, y_p), color=ORANGE, lw=1.35, hl=3.4, hw=2.1, z=7)
        add_arrow(ax, (15.7, y_p), (18.0, y_p), color=GRAY_LINE, lw=0.85, hl=2.3, hw=1.5, z=5)
        x_new_p, x_old_p = 19.8, 27.2
        ax.plot(x_old_p, y_p, "o", ms=3.5, mfc="white", mec=CHARCOAL, mew=0.9, zorder=8)
        ax.plot(x_new_p, y_p, "o", ms=3.5, mfc=TEAL, mec=TEAL, mew=0.5, zorder=8)
        add_arrow(ax, (x_old_p - 1.2, y_p), (x_new_p + 1.2, y_p), color=TEAL, lw=1.35, hl=3.4, hw=2.1, z=7)
        add_arrow(ax, (29.0, y_p), (31.3, y_p), color=GRAY_LINE, lw=0.85, hl=2.3, hw=1.5, z=5)
        add_arrow(ax, (33.4, y_p), (42.0, y_p), color=CHARCOAL, lw=1.60, hl=4.0, hw=2.5, z=8)

        # ---- Bottom row: -B_z (Delta eta <-, Delta R ->, j <-) ----
        ax.text(0.0, y_n, r"$-B_z$", ha="left", va="center", fontsize=7.0, color=SLATE)
        dash_st = (0, (2.4, 1.4))
        add_arrow(ax, (14.3, y_n), (7.3, y_n), color=ORANGE, lw=1.10, hl=3.1, hw=1.9, ls=dash_st, z=7)
        add_arrow(ax, (15.7, y_n), (18.0, y_n), color=GRAY_LINE, lw=0.80, hl=2.2, hw=1.4, z=5)
        x_old_n, x_new_n = 19.8, 27.2
        ax.plot(x_old_n, y_n, "o", ms=3.5, mfc="white", mec=SLATE, mew=0.85, zorder=8)
        ax.plot(x_new_n, y_n, "o", ms=3.5, mfc=TEAL, mec=TEAL, mew=0.5, alpha=0.78, zorder=8)
        add_arrow(ax, (x_old_n + 1.2, y_n), (x_new_n - 1.2, y_n), color=TEAL, lw=1.10, hl=3.1, hw=1.9, ls=dash_st, z=7)
        add_arrow(ax, (29.0, y_n), (31.3, y_n), color=GRAY_LINE, lw=0.80, hl=2.2, hw=1.4, z=5)
        add_arrow(ax, (42.0, y_n), (33.4, y_n), color=GRAY_DASH, lw=1.35, hl=3.7, hw=2.3, ls=dash_st, z=8)


def draw_waveform(ax, mode: str, y_label: str):
    u = np.linspace(0.55, 2.75, 280)
    for m in (1, 2):
        ax.axvline(m, color="#DCE3EC", lw=0.75, zorder=0)
    ax.axhline(0, color="#E2E8F0", lw=0.55, zorder=0)

    if mode == "linear":
        yp = np.cos(2 * np.pi * u)
        yn = yp
        parity_txt = r"$B$-even"
    elif mode == "even":
        yp = np.sin(2 * np.pi * u)
        yn = yp
        parity_txt = r"$B$-even"
    else:
        yp = -np.sin(2 * np.pi * u)
        yn = +np.sin(2 * np.pi * u)
        parity_txt = r"$B$-odd"

    ax.plot(u, yp, color=CHARCOAL, lw=1.25, zorder=4)
    ax.plot(u, yn, color=GRAY_DASH, lw=0.90, ls=(0, (2.6, 1.8)), zorder=5)

    if mode == "linear":
        ax.plot(1.0, 1.0, "D", ms=3.5, mfc="white", mec=CHARCOAL, mew=0.95, zorder=7)
    else:
        u_f = 1.75
        ax.axvline(u_f, color=ORANGE, lw=0.65, ls=":", alpha=0.85, zorder=1)
        ax.plot(u_f, np.interp(u_f, u, yp), "D", ms=3.5, mfc=ORANGE, mec="white", mew=0.5, zorder=7)
        if mode == "odd":
            ax.plot(u_f, np.interp(u_f, u, yn), "D", ms=3.3, mfc="white", mec=ORANGE, mew=0.85, zorder=7)
        y_br = -1.34
        ax.plot([1.75, 2.00], [y_br, y_br], color=ORANGE, lw=0.80, zorder=6)
        ax.plot([1.75, 1.75], [y_br - 0.13, y_br + 0.13], color=ORANGE, lw=0.80, zorder=6)
        ax.plot([2.00, 2.00], [y_br - 0.13, y_br + 0.13], color=ORANGE, lw=0.80, zorder=6)
        ax.text(1.66, y_br, r"$\pi/2$", ha="right", va="center", fontsize=7.2, color=ORANGE)

    ax.text(1.0, 1.12, "LL", ha="center", va="bottom", fontsize=7.3, color=SLATE)
    ax.text(2.0, 1.12, "LL", ha="center", va="bottom", fontsize=7.3, color=SLATE)
    ax.text(2.75, 1.12, parity_txt, ha="right", va="bottom", fontsize=7.6, color=CHARCOAL)
    ax.text(0.54, -1.10, y_label, ha="left", va="top", fontsize=7.9, color=CHARCOAL)
    ax.text(2.75, -1.10, r"$n_F$", ha="right", va="top", fontsize=7.9, color=SLATE)

    ax.set_xlim(0.52, 2.78)
    ax.set_ylim(-2.06, 1.98)
    ax.axis("off")


def draw_legend_bar(fig):
    ax = axes_mm(fig, 2.5, 1.6, 173.0, 6.6)
    ax.set_xlim(0, 173.0)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ym = 3.4

    ax.fill([0.5, 4.1, 4.1, 0.5], [2.2, 2.2, 4.6, 4.6], color=ORANGE, alpha=0.86, lw=0)
    ax.text(5.0, ym, r"$+\delta N$ excess", ha="left", va="center", fontsize=7.5, color=CHARCOAL)
    ax.fill([23.8, 27.4, 27.4, 23.8], [2.2, 2.2, 4.6, 4.6], color=BLUE, alpha=0.82, lw=0)
    ax.text(28.3, ym, r"$-\delta N$ depletion", ha="left", va="center", fontsize=7.5, color=CHARCOAL)

    ax.plot([49.6, 49.6], [1.6, 5.1], color="#E2E8F0", lw=0.75)

    ax.text(51.4, ym, r"Scattering ($1/\tau_q$, $r$ fixed):", ha="left", va="center", fontsize=7.4, color=SLATE)
    ax.plot(90.2, ym, "o", ms=3.4, mfc="white", mec=CHARCOAL, mew=0.9)
    add_arrow(ax, (92.1, ym), (96.5, ym), color=TEAL, lw=1.15, hl=3.0, hw=1.9)
    ax.plot(98.1, ym, "o", ms=3.4, mfc=TEAL, mec=TEAL)
    ax.text(100.1, ym, r"$\Delta R=-\Delta\eta$", ha="left", va="center", fontsize=7.7, color=TEAL)

    ax.plot([121.0, 121.0], [1.6, 5.1], color="#E2E8F0", lw=0.75)

    ax.text(122.6, ym, "Signal:", ha="left", va="center", fontsize=7.4, color=SLATE)
    ax.plot([133.2, 138.0], [ym, ym], color=CHARCOAL, lw=1.2)
    ax.text(139.0, ym, r"$+B_z$", ha="left", va="center", fontsize=7.5, color=CHARCOAL)
    ax.plot([148.2, 153.0], [ym, ym], color=GRAY_DASH, lw=0.95, ls=(0, (2.6, 1.8)))
    ax.text(154.0, ym, r"$-B_z$", ha="left", va="center", fontsize=7.5, color=SLATE)

    ox, oy = 163.5, 1.4
    add_arrow(ax, (ox, oy), (ox + 5.5, oy), color=CHARCOAL, lw=0.75, hl=2.3, hw=1.5)
    add_arrow(ax, (ox, oy), (ox, oy + 3.6), color=CHARCOAL, lw=0.75, hl=2.3, hw=1.5)
    ax.text(ox + 6.2, oy, r"$x$", ha="left", va="center", fontsize=7.4, color=CHARCOAL)
    ax.text(ox + 0.9, oy + 3.8, r"$y$", ha="left", va="center", fontsize=7.4, color=CHARCOAL)

    ax.plot([0, 173], [0.2, 0.2], color="#CBD5E1", lw=0.65)


def build_figure():
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=600)
    fig.patch.set_facecolor("white")

    ax_bg = axes_mm(fig, 0.0, 0.0, W_MM, H_MM)
    ax_bg.set_xlim(0.0, W_MM)
    ax_bg.set_ylim(H_MM, 0.0)
    ax_bg.axis("off")

    ry0, ry1, ry2, ry3 = ROW_DIVIDERS_MM
    y_bot = 90.6

    # Left stage rail width = 19.2 mm (fits '3. Scattering' cleanly with generous margin)
    x_rail_end = 19.2
    ax_bg.add_patch(Rectangle((x_rail_end, ry1), 175.5 - x_rail_end, ry2 - ry1, facecolor=BAND_TINT, edgecolor="none", zorder=0))
    ax_bg.add_patch(Rectangle((x_rail_end, ry3), 175.5 - x_rail_end, y_bot - ry3, facecolor=BAND_TINT, edgecolor="none", zorder=0))

    col_step = (175.5 - x_rail_end) / 3.0  # 52.1 mm per column
    v1 = x_rail_end + col_step
    v2 = x_rail_end + 2.0 * col_step

    for ry in ROW_DIVIDERS_MM:
        ax_bg.plot([2.5, 175.5], [ry, ry], color="#E5EAF0", lw=0.60, zorder=1)
    for vx in (x_rail_end, v1, v2):
        ax_bg.plot([vx, vx], [9.4, y_bot], color="#E2E8F0", lw=0.65, zorder=1)

    draw_legend_bar(fig)

    stages = [
        ((ry0 + ry1) / 2.0, "1. Filling"),
        ((ry1 + ry2) / 2.0, "2. Orbit"),
        ((ry2 + ry3) / 2.0, "3. Scattering"),
        ((ry3 + y_bot) / 2.0, "4. Signal"),
    ]
    for y_mid, lbl in stages:
        text_mm(fig, 2.4, y_mid, lbl, fontsize=7.5, fontweight="bold", color=SLATE, ha="left", va="center")
    for idx in range(len(stages) - 1):
        add_arrow(ax_bg, (9.6, stages[idx][0] + 3.6), (9.6, stages[idx + 1][0] - 3.6),
                  color="#CBD5E1", lw=0.85, hl=2.6, hw=1.7, z=2)

    pad_x = 2.0
    col_w = col_step - 2.0 * pad_x  # 48.1 mm usable width per column
    xs = [x_rail_end + pad_x, v1 + pad_x, v2 + pad_x]

    headers = [
        (xs[0], r"(a) Linear SdH", r"$+E_y$", "up"),
        (xs[1], r"(b) Static octupole", r"$\pm E_y$", "ud"),
        (xs[2], r"(c) Chiral circulation", r"$\pm E_x$", "lr"),
    ]
    y_hdr_c = 11.8
    for x0, title, drive, emode in headers:
        text_mm(fig, x0, y_hdr_c, title, fontsize=8.8, fontweight="bold", color=CHARCOAL, ha="left", va="center")
        xr = x0 + col_w
        text_mm(fig, xr, y_hdr_c, drive, fontsize=8.0, color=CHARCOAL, ha="right", va="center")
        if emode == "up":
            ax_bg.add_patch(FancyArrowPatch(
                (xr - 7.4, y_hdr_c + 1.85), (xr - 7.4, y_hdr_c - 1.85),
                arrowstyle="-|>,head_length=2.7,head_width=1.65",
                color=CHARCOAL, lw=0.95, shrinkA=0, shrinkB=0, zorder=5,
            ))
        elif emode == "ud":
            ax_bg.add_patch(FancyArrowPatch(
                (xr - 7.5, y_hdr_c + 1.95), (xr - 7.5, y_hdr_c - 1.95),
                arrowstyle="<|-|>,head_length=2.3,head_width=1.45",
                color=CHARCOAL, lw=0.90, shrinkA=0, shrinkB=0, zorder=5,
            ))
        else:
            ax_bg.add_patch(FancyArrowPatch(
                (xr - 11.6, y_hdr_c), (xr - 7.0, y_hdr_c),
                arrowstyle="<|-|>,head_length=2.3,head_width=1.45",
                color=CHARCOAL, lw=0.90, shrinkA=0, shrinkB=0, zorder=5,
            ))

    # ==================== ROW 1: SPECTRAL FILLING ====================
    ax_s1 = axes_mm(fig, xs[0] + 7.5, 16.5, 33.0, 10.3)
    draw_spectral_icon(ax_s1, "peak", show_A_label=True)
    text_mm(fig, xs[0] + col_w / 2, 28.6, r"$\delta N^{(1)} \propto A(\mu)\,E_y\eta_y$",
            fontsize=8.0, color=CHARCOAL, ha="center", va="center")

    ax_s2 = axes_mm(fig, xs[1] + 7.5, 16.5, 33.0, 10.3)
    draw_spectral_icon(ax_s2, "flank", show_A_label=False)
    text_mm(fig, xs[1] + col_w / 2, 28.6, r"$\delta N^{(2)} \propto A'(\mu)\,E_y^2\eta_y^2$",
            fontsize=8.0, color=CHARCOAL, ha="center", va="center")

    ax_s3 = axes_mm(fig, xs[2] + 7.5, 16.5, 33.0, 10.3)
    draw_spectral_icon(ax_s3, "flank", show_A_label=False)
    text_mm(fig, xs[2] + col_w / 2, 28.6, r"$\delta N^{(2)} \propto A'(\mu)\,E_x^2\eta_x^2$",
            fontsize=8.0, color=CHARCOAL, ha="center", va="center")

    # ==================== ROW 2: ORBIT OCCUPATION ====================
    # (a) Circular orbit
    ax_o1 = axes_mm(fig, xs[0] + 8.0, 32.8, 32.0, 25.4)
    draw_vivid_occupation(ax_o1, "linear_y", is_triangle=False, scale=0.95)
    draw_origin_reticle(ax_o1, 0.0, 0.0)
    add_arrow(ax_o1, (0.0, 0.06), (0.0, 0.56), color=ORANGE, lw=1.45, hl=4.0, hw=2.5, z=8)
    t1 = ax_o1.text(0.0, 1.22, r"$+$", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=ORANGE_DARK)
    t2 = ax_o1.text(0.84, -0.84, r"$-$", ha="left", va="top", fontsize=8.8, fontweight="bold", color=BLUE_DARK)
    t1.set_path_effects(WHITE_HALO); t2.set_path_effects(WHITE_HALO)
    ax_o1.text(0.0, -1.32, r"$\langle\eta_y\rangle_{\mathrm{inj}} > 0$", ha="center", va="top",
               fontsize=7.9, color=ORANGE)
    ax_o1.set_xlim(-1.75, 1.75)
    ax_o1.set_ylim(-1.78, 1.60)
    ax_o1.set_aspect("equal")
    ax_o1.axis("off")

    # (b) Circular baseline vs. downward triangle (symmetric cancellation vs. static octupole)
    ax_o2 = axes_mm(fig, xs[1] - 0.8, 32.6, 49.6, 25.8)
    sc_b = 0.72
    x_cir, x_tri, y_b = -1.36, +1.22, -0.16

    # Left: circular orbit (symmetric +/+ -> zero net shift)
    draw_vivid_occupation(ax_o2, "y2", is_triangle=False, scale=sc_b, cx=x_cir, cy=y_b)
    draw_origin_reticle(ax_o2, x_cir, y_b, r=0.06)
    ax_o2.text(x_cir, 1.24, "circle", ha="center", va="center", fontsize=7.1, color=SLATE)
    tc1 = ax_o2.text(x_cir, y_b + 0.38, r"$+$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tc2 = ax_o2.text(x_cir, y_b - 0.38, r"$+$", ha="center", va="center", fontsize=7.3, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tc1.set_path_effects(WHITE_HALO); tc2.set_path_effects(WHITE_HALO)
    ax_o2.text(x_cir, -1.24, r"$\langle\eta_y\rangle_{\mathrm{inj}}=0$", ha="center", va="top",
               fontsize=7.3, color=SLATE)

    ax_o2.text(-0.09, y_b, "vs.", ha="center", va="center", fontsize=7.1, fontstyle="italic", color=SLATE)

    # Right: triangular orbit (+ flat vs. ++ corner -> downward dipole)
    draw_vivid_occupation(ax_o2, "y2", is_triangle=True, scale=sc_b, cx=x_tri, cy=y_b)
    draw_origin_reticle(ax_o2, x_tri, y_b, r=0.06)
    ax_o2.text(x_tri, 1.44, "triangle", ha="center", va="center", fontsize=7.1, fontweight="bold", color=CHARCOAL)
    ax_o2.text(x_tri, 1.08, r"$\langle\eta_y^3\rangle < 0$", ha="center", va="center", fontsize=6.8, color=CHARCOAL)
    add_arrow(ax_o2, (x_tri, y_b - 0.04), (x_tri, y_b - 0.44), color=ORANGE, lw=1.40, hl=3.8, hw=2.4, z=8)
    tt1 = ax_o2.text(x_tri, y_b + 0.34, r"$+$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tt2 = ax_o2.text(x_tri + 0.56, y_b - 0.72, r"$++$", ha="left", va="center", fontsize=7.1, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tt1.set_path_effects(WHITE_HALO); tt2.set_path_effects(WHITE_HALO)
    ax_o2.text(x_tri, -1.24, r"$\langle\eta_y\rangle_{\mathrm{inj}}<0$", ha="center", va="top",
               fontsize=7.4, color=ORANGE)

    ax_o2.set_xlim(-2.48, 2.66)
    ax_o2.set_ylim(-1.66, 1.72)
    ax_o2.set_aspect("equal")
    ax_o2.axis("off")

    # (c) Y-branch: top symmetric local filling -> (tau_q down-left / down-right) -> +B_z (CCW) vs. -B_z (CW)
    ax_o3 = axes_mm(fig, xs[2] - 0.8, 32.6, 49.6, 25.8)

    # Top-center: symmetric local filling (no prose title; compact reticle + shoulders + <eta_x>_inj = 0)
    sc_top = 0.53
    x_top, y_top = 0.0, 0.85
    draw_vivid_occupation(ax_o3, "x2_inj", is_triangle=True, scale=sc_top, cx=x_top, cy=y_top)
    draw_origin_reticle(ax_o3, x_top, y_top, r=0.05)
    t_inj_l = ax_o3.text(x_top - 0.25, y_top + 0.22, r"$+$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=ORANGE_DARK, zorder=9)
    t_inj_r = ax_o3.text(x_top + 0.25, y_top + 0.22, r"$+$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=ORANGE_DARK, zorder=9)
    t_inj_l.set_path_effects(WHITE_HALO); t_inj_r.set_path_effects(WHITE_HALO)
    ax_o3.text(x_top, 0.08, r"$\langle\eta_x\rangle_{\mathrm{inj}}=0$", ha="center", va="top",
               fontsize=6.9, color=SLATE)

    # Down-left and down-right tau_q branching arrows
    add_arrow(ax_o3, (-0.68, 0.56), (-1.24, 0.18), color=INDIGO, lw=1.05, hl=2.8, hw=1.8)
    ax_o3.text(-0.90, 0.48, r"$\tau_q$", ha="right", va="bottom", fontsize=7.0, color=INDIGO, fontweight="bold")
    add_arrow(ax_o3, (+0.68, 0.56), (+1.24, 0.18), color=GRAY_DASH, lw=1.00, hl=2.7, hw=1.8, ls=(0, (2.2, 1.3)))
    ax_o3.text(+0.90, 0.48, r"$\tau_q$", ha="left", va="bottom", fontsize=7.0, color=SLATE, fontweight="bold")

    # Bottom-left (+B_z, CCW, pile-up left -> <eta_x>_F < 0) and Bottom-right (-B_z, CW, pile-up right -> <eta_x>_F > 0)
    sc_bot = 0.68
    x_l, x_r, y_bot_tri = -1.96, +1.96, -0.35

    # ---- Left: +B_z (CCW, solid indigo) ----
    draw_vivid_occupation(ax_o3, "x2_flight", is_triangle=True, scale=sc_bot, cx=x_l, cy=y_bot_tri)
    draw_origin_reticle(ax_o3, x_l, y_bot_tri, r=0.055)
    ax_o3.text(x_l - 0.08, 0.68, r"$+B_z$", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INDIGO)

    t_top_p = np.deg2rad(np.linspace(54, 126, 30))
    rt_p = 1.24 * sc_bot * tri_r(t_top_p)
    ax_o3.plot(x_l + rt_p[:-2] * np.cos(t_top_p[:-2]), y_bot_tri + rt_p[:-2] * np.sin(t_top_p[:-2]),
               color=INDIGO, lw=1.55, solid_capstyle="round", zorder=7)
    add_arrow(ax_o3, (x_l + rt_p[-4] * np.cos(t_top_p[-4]), y_bot_tri + rt_p[-4] * np.sin(t_top_p[-4])),
              (x_l + rt_p[-1] * np.cos(t_top_p[-1]), y_bot_tri + rt_p[-1] * np.sin(t_top_p[-1])),
              color=INDIGO, lw=1.55, hl=3.6, hw=2.3, z=8)
    for a0, a1 in ((190, 234), (306, 350)):
        ta = np.deg2rad(np.linspace(a0, a1, 20))
        ra = 1.24 * sc_bot * tri_r(ta)
        ax_o3.plot(x_l + ra[:-2] * np.cos(ta[:-2]), y_bot_tri + ra[:-2] * np.sin(ta[:-2]),
                   color="#7C8BA1", lw=0.70, solid_capstyle="round", zorder=6)
        add_arrow(ax_o3, (x_l + ra[-4] * np.cos(ta[-4]), y_bot_tri + ra[-4] * np.sin(ta[-4])),
                  (x_l + ra[-1] * np.cos(ta[-1]), y_bot_tri + ra[-1] * np.sin(ta[-1])),
                  color="#7C8BA1", lw=0.70, hl=2.2, hw=1.4, z=7)

    tpp_l = ax_o3.text(x_l - 0.25, y_bot_tri + 0.28, r"$++$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tpp_l.set_path_effects(WHITE_HALO)
    add_arrow(ax_o3, (x_l - 0.04, y_bot_tri), (x_l - 0.44, y_bot_tri), color=ORANGE, lw=1.35, hl=3.5, hw=2.2, z=8)
    ax_o3.text(x_l, -1.24, r"$\langle\eta_x\rangle_{\mathcal{F}}<0$", ha="center", va="top",
               fontsize=7.1, color=ORANGE)

    # ---- Right: -B_z (CW, dashed slate/gray) ----
    draw_vivid_occupation(ax_o3, "x2_flight_neg", is_triangle=True, scale=sc_bot, cx=x_r, cy=y_bot_tri)
    draw_origin_reticle(ax_o3, x_r, y_bot_tri, r=0.055)
    ax_o3.text(x_r + 0.08, 0.68, r"$-B_z$", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=SLATE)

    t_top_n = np.deg2rad(np.linspace(126, 54, 30))
    rt_n = 1.24 * sc_bot * tri_r(t_top_n)
    ax_o3.plot(x_r + rt_n[:-2] * np.cos(t_top_n[:-2]), y_bot_tri + rt_n[:-2] * np.sin(t_top_n[:-2]),
               color=SLATE, lw=1.40, ls=(0, (2.6, 1.5)), solid_capstyle="round", zorder=7)
    add_arrow(ax_o3, (x_r + rt_n[-4] * np.cos(t_top_n[-4]), y_bot_tri + rt_n[-4] * np.sin(t_top_n[-4])),
              (x_r + rt_n[-1] * np.cos(t_top_n[-1]), y_bot_tri + rt_n[-1] * np.sin(t_top_n[-1])),
              color=SLATE, lw=1.40, hl=3.5, hw=2.2, z=8)
    for a0, a1 in ((350, 306), (234, 190)):
        ta = np.deg2rad(np.linspace(a0, a1, 20))
        ra = 1.24 * sc_bot * tri_r(ta)
        ax_o3.plot(x_r + ra[:-2] * np.cos(ta[:-2]), y_bot_tri + ra[:-2] * np.sin(ta[:-2]),
                   color="#94A3B8", lw=0.70, ls=(0, (2.2, 1.4)), solid_capstyle="round", zorder=6)
        add_arrow(ax_o3, (x_r + ra[-4] * np.cos(ta[-4]), y_bot_tri + ra[-4] * np.sin(ta[-4])),
                  (x_r + ra[-1] * np.cos(ta[-1]), y_bot_tri + ra[-1] * np.sin(ta[-1])),
                  color="#94A3B8", lw=0.70, hl=2.2, hw=1.4, z=7)

    tpp_r = ax_o3.text(x_r + 0.25, y_bot_tri + 0.28, r"$++$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=ORANGE_DARK, zorder=9)
    tpp_r.set_path_effects(WHITE_HALO)
    add_arrow(ax_o3, (x_r + 0.04, y_bot_tri), (x_r + 0.44, y_bot_tri), color=ORANGE, lw=1.35, hl=3.5, hw=2.2, z=8)
    ax_o3.text(x_r, -1.24, r"$\langle\eta_x\rangle_{\mathcal{F}}>0$", ha="center", va="top",
               fontsize=7.1, color=ORANGE)

    ax_o3.set_xlim(-3.15, 3.15)
    ax_o3.set_ylim(-1.66, 1.66)
    ax_o3.set_aspect("equal")
    ax_o3.axis("off")

    # ==================== ROW 3: SCATTERING & CURRENT ====================
    ax_r1 = axes_mm(fig, xs[0] + 2.0, 60.4, 44.0, 12.6)
    draw_clean_scattering_row(ax_r1, "a_down", r"$j_y^{(1)}$")

    ax_r2 = axes_mm(fig, xs[1] + 2.0, 60.4, 44.0, 12.6)
    draw_clean_scattering_row(ax_r2, "b_up", r"$j_y^{(2)}$")

    ax_r3 = axes_mm(fig, xs[2] + 2.0, 60.4, 44.0, 12.6)
    draw_clean_scattering_row(ax_r3, "c_left", r"$j_x^{(2)}$")

    # ==================== ROW 4: OSCILLATION SIGNAL ====================
    ax_w1 = axes_mm(fig, xs[0] + 1.5, 75.5, 45.0, 14.3)
    draw_waveform(ax_w1, "linear", r"$\Delta\sigma_{yy}^{(1)}$")

    ax_w2 = axes_mm(fig, xs[1] + 1.5, 75.5, 45.0, 14.3)
    draw_waveform(ax_w2, "even", r"$\Delta\sigma_{yyy}^{(2)}$")

    ax_w3 = axes_mm(fig, xs[2] + 1.5, 75.5, 45.0, 14.3)
    draw_waveform(ax_w3, "odd", r"$\Delta\sigma_{xxx}^{(2)}$")

    return fig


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
    doc = fitz.open(pdf_path)
    page = doc[0]
    safe_rect = fitz.Rect(page.rect.x0 + 1.5, page.rect.y0 + 1.5, page.rect.x1 - 1.5, page.rect.y1 - 1.5)
    div_pts = [y * 72.0 / 25.4 for y in ROW_DIVIDERS_MM]
    outside, overlaps, div_hits = [], [], []
    # 1. Check actual rendered PDF glyph spans against page margins and row dividers
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                txt = s["text"].strip()
                if not txt:
                    continue
                r = fitz.Rect(s["bbox"])
                if not safe_rect.contains(r):
                    outside.append((txt, [round(v, 1) for v in r]))
                for dy in div_pts:
                    if r.y0 - 0.8 <= dy <= r.y1 + 0.8:
                        div_hits.append((txt, round(dy, 1), [round(r.y0, 1), round(r.y1, 1)]))
    # 2. Check distinct text objects for overlap
    for i, a in enumerate(labels):
        ra = fitz.Rect(a["rect"])
        aa = fitz.Rect(ra.x0 + 0.35, ra.y0 + 0.35, ra.x1 - 0.35, ra.y1 - 0.35)
        for b in labels[i + 1:]:
            rb = fitz.Rect(b["rect"])
            bb = fitz.Rect(rb.x0 + 0.35, rb.y0 + 0.35, rb.x1 - 0.35, rb.y1 - 0.35)
            inter = aa & bb
            if not inter.is_empty and inter.get_area() > 0.4:
                overlaps.append((a["text"], b["text"], round(inter.get_area(), 2)))
    w_mm = page.rect.width * 25.4 / 72.0
    h_mm = page.rect.height * 25.4 / 72.0
    doc.close()
    return {"size_mm": (round(w_mm, 2), round(h_mm, 2)), "n_labels": len(labels),
            "outside": outside, "overlaps": overlaps, "div_hits": div_hits,
            "passed": not (outside or overlaps or div_hits)}


def main():
    fig = build_figure()
    OUT_ARC_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_ARC_PDF, dpi=600, facecolor="white")
    fig.savefig(OUT_ARC_SVG, dpi=600, facecolor="white")
    rep = audit_pdf(fig, OUT_ARC_PDF)
    plt.close(fig)
    print(f"Production Fig. 1: {rep['size_mm'][0]}x{rep['size_mm'][1]} mm | labels={rep['n_labels']} | passed={rep['passed']}")
    if rep["outside"]:
        print("  OUTSIDE:", rep["outside"])
    if rep["div_hits"]:
        print("  DIVIDER_HITS:", rep["div_hits"])
    if rep["overlaps"]:
        print("  OVERLAPS:", rep["overlaps"])
    if not rep["passed"]:
        raise SystemExit("Layout check failed!")


if __name__ == "__main__":
    main()
