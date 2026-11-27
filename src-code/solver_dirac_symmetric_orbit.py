#!/usr/bin/env python3
"""Symmetric-gauge warped Dirac Landau eigenstate and orbital multipole solver:
k-space versus real-space trigonal polarization of the warped Landau orbit
for B_z > 0 and B_z < 0 at native APS PRL 85 mm column width.

Layout (2 rows x 3 columns, native 85 mm x 106 mm):
  rows    : top = B_z > 0 (s_B = +1), bottom = B_z < 0 (s_B = -1)
  left    : exact semiclassical Fermi contour k_F(theta_k)/k_bar_F of the warped
            Dirac surface state with Zeeman mass. The B_z-odd 3rd harmonic
            delta k_3 = A_3(B_z) cos(3 theta_k) makes the three lobes protrude
            along +k_x, 120 deg, 240 deg (B_z > 0) or -k_x, 60 deg, 300 deg (B_z < 0)
            outside the isotropic circle |k| = k_bar_F (dotted).
  centre  : equal-aspect 90 deg Lorentz quarter-turn glyph
            eta = r - R = -s_B ell_B^2 (z_hat x k), rotating +k_x by -90 deg (CW)
            for B_z > 0 and -k_x by +90 deg (CCW) for B_z < 0 onto -y.
  right   : exact symmetric-gauge (m_g = 0) Landau eigenstate density
            |Psi_{alpha,0}(r; +-B_z)|^2 (identical, B_z-even) with its white-haloed
            density ridge (downward triangle), the exact unwarped Dirac spinor
            density-ridge circle r_max^(0) = 2.7523 ell_B (dotted, n = 4), and
            conventional charge-current circulation j_ch (CW for B_z > 0, CCW for B_z < 0).

Run with --recompute to rebuild the NPZ cache; otherwise the cache is loaded.
"""
from pathlib import Path
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fig1-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fig1-cache"))
import argparse
import time
import numpy as np
from scipy.optimize import brentq
import matplotlib
import matplotlib.text
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'src-code/data/fig1_landau_orbit_cache.npz'
OUT = ROOT / 'figures/fig1_schematic'
VERSION = 5

# Native APS PRL matched STIX serif typography
plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 8.8,
    'legend.frameon': False,
    'axes.linewidth': 0.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'path',
    'savefig.transparent': False,
})

INK = '#1F2937'
GREY = '#94A3B8'
MUTED = '#475569'
KCOL = '#C2410C'          # k-space contour / lobes (warm vermilion)
KFILL_BASE = '#FFF3E8'
KFILL_LOBE = '#FDBA8C'
RCOL = '#2E2366'          # real-space density ridge (deep indigo)
DENS_CMAP = LinearSegmentedColormap.from_list(
    'dens', ['#FFFFFF', '#F1EFFA', '#C8C0E8', '#8F7FD1', '#4E3D9C'])

N_LEVEL = 4               # Landau index of the displayed conduction orbit


# --------------------------------------------------------------------------
# Exact quantum and semiclassical calculations
# --------------------------------------------------------------------------
def unwarped_density_ridge(n=N_LEVEL, mass=6.0, zeeman=-2.0):
    """Exact position-density ridge radius r_max^(0)/ell_B of the unwarped (lambda_w=0)
    m_g=0 Dirac conduction spinor (|n-1, up>, |n, down>).
    """
    m_eff = zeeman - 1.0 / (2.0 * mass)
    eps = np.sqrt(2.0 * n + m_eff * m_eff)
    p = 0.5 * (1.0 + m_eff / eps)
    q = 1.0 - p
    x_peak = (
        n * (q - p)
        + np.sqrt(n * n * (q - p) ** 2 + 4.0 * q * p * n * (n - 1))
    ) / (2.0 * q)
    return float(np.sqrt(2.0 * x_peak))


def landau(s, n_basis=100, lam=.025, mass=6., zeeman=-2., n_level=N_LEVEL):
    """Exact finite Peierls matrix in the symmetric gauge for sgn(B_z) = s."""
    a = np.diag(np.sqrt(np.arange(1, n_basis)), 1).astype(complex)
    ad = a.conj().T
    pp, pm = (np.sqrt(2)*ad, np.sqrt(2)*a) if s == 1 else (np.sqrt(2)*a, np.sqrt(2)*ad)
    ep = -1j*np.sqrt(2)*ad if s == 1 else 1j*np.sqrt(2)*a
    px, py = (pp+pm)/2, (pp-pm)/(2j)
    ex, ey = (ep+ep.conj().T)/2, (ep-ep.conj().T)/(2j)
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.diag([1., -1.])
    H = (np.kron(px, sy)-np.kron(py, sx)
         + lam/2*np.kron(pp@pp@pp+pm@pm@pm, sz)
         + np.kron(px@px+py@py, np.eye(2))/(2*mass)
         + zeeman*s*np.kron(np.eye(n_basis), sz))
    energies, states = np.linalg.eigh(H)
    Eref = n_level/mass + np.sqrt(2*n_level+(zeeman-1/(2*mass))**2)
    idx = int(np.argmin(abs(energies-Eref)))
    return energies, states, idx, np.kron(ex, np.eye(2)), np.kron(ey, np.eye(2))


def eval_spinor_polar(vec, s, r, theta):
    """Evaluate two-component symmetric-gauge spinor (m_g = 0) at polar coordinates (r, theta)."""
    coeff = vec.reshape(-1, 2)
    r_arr = np.asarray(r, dtype=float)
    z = (r_arr / np.sqrt(2.0)) * np.exp(1j * s * theta) * 1j
    base = np.exp(-0.25 * r_arr * r_arr) / np.sqrt(2.0 * np.pi)
    psi0 = np.zeros_like(z, dtype=complex)
    psi1 = np.zeros_like(z, dtype=complex)
    for n in range(len(coeff)):
        psi0 = psi0 + coeff[n, 0] * base
        psi1 = psi1 + coeff[n, 1] * base
        base = base * z / np.sqrt(n + 1)
    return psi0, psi1


def wavefunction(state, s, r, theta):
    """Spinor position density for the m_g = 0 symmetric-gauge basis."""
    psi0, psi1 = eval_spinor_polar(state, s, r, theta)
    return np.abs(psi0)**2 + np.abs(psi1)**2


def _chiral_velocity_states(state, s, lam=.025, mass=6.):
    """Padded symmetric-gauge state and its velocity-operator actions v_x|Psi>, v_y|Psi>."""
    n_orig = len(state) // 2
    n_ext = n_orig + 4
    psi_ext = np.zeros(2 * n_ext, dtype=complex)
    psi_ext[:2 * n_orig] = state

    a = np.diag(np.sqrt(np.arange(1, n_ext)), 1).astype(complex)
    ad = a.conj().T
    pp, pm = (np.sqrt(2.0) * ad, np.sqrt(2.0) * a) if s == 1 else (np.sqrt(2.0) * a, np.sqrt(2.0) * ad)
    px, py = 0.5 * (pp + pm), (pp - pm) / (2j)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.diag([1.0, -1.0])
    i_osc, i_spin = np.eye(n_ext, dtype=complex), np.eye(2, dtype=complex)

    vx_op = np.kron(i_osc, sy) + np.kron(px, i_spin) / mass + 3.0 * lam * np.kron(px @ px - py @ py, sz)
    vy_op = -np.kron(i_osc, sx) + np.kron(py, i_spin) / mass - 3.0 * lam * np.kron(px @ py + py @ px, sz)
    return psi_ext, vx_op @ psi_ext, vy_op @ psi_ext


def chiral_current_field(state, s, r, theta, lam=.025, mass=6.):
    """Exact real-space velocity current j_n^chiral(r) = -e Re[Psi^dagger (v Psi)]
    in symmetric gauge (m_g = 0, e = hbar = v_F = 1). Returns (jx, jy).
    """
    psi_ext, vx_psi, vy_psi = _chiral_velocity_states(state, s, lam=lam, mass=mass)
    p0, p1 = eval_spinor_polar(psi_ext, s, r, theta)
    vx0, vx1 = eval_spinor_polar(vx_psi, s, r, theta)
    vy0, vy1 = eval_spinor_polar(vy_psi, s, r, theta)
    jx = -np.real(np.conj(p0) * vx0 + np.conj(p1) * vx1)
    jy = -np.real(np.conj(p0) * vy0 + np.conj(p1) * vy1)
    return jx, jy


def chiral_streamline(state, s, theta, r_flat=3.22, lam=.025, mass=6.):
    """Exact closed streamline r_flow(theta_r) of j_n^chiral(r) = -e Re[Psi^dagger (v Psi)]
    anchored at r(pi/2) = r_flat (in units of ell_B, with e = hbar = v_F = 1).
    """
    psi_ext, vx_psi, vy_psi = _chiral_velocity_states(state, s, lam=lam, mass=mass)

    def dr_dtheta(rv, tv):
        p0, p1 = eval_spinor_polar(psi_ext, s, rv, tv)
        vx0, vx1 = eval_spinor_polar(vx_psi, s, rv, tv)
        vy0, vy1 = eval_spinor_polar(vy_psi, s, rv, tv)
        jx = -np.real(np.conj(p0) * vx0 + np.conj(p1) * vx1)
        jy = -np.real(np.conj(p0) * vy0 + np.conj(p1) * vy1)
        jr = jx * np.cos(tv) + jy * np.sin(tv)
        jt = -jx * np.sin(tv) + jy * np.cos(tv)
        return float(rv * jr / jt)

    n_steps = len(theta) - 1
    th_loop = np.linspace(0.5 * np.pi, 2.5 * np.pi, n_steps + 1)
    r_loop = np.empty(n_steps + 1, dtype=float)
    r_loop[0] = r_flat
    for k in range(n_steps):
        tk = th_loop[k]
        dt = th_loop[k + 1] - tk
        rk = r_loop[k]
        k1 = dr_dtheta(rk, tk)
        k2 = dr_dtheta(rk + 0.5 * dt * k1, tk + 0.5 * dt)
        k3 = dr_dtheta(rk + 0.5 * dt * k2, tk + 0.5 * dt)
        k4 = dr_dtheta(rk + dt * k3, tk + dt)
        r_loop[k + 1] = rk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    th_wrapped = np.mod(th_loop[:-1], 2.0 * np.pi)
    order = np.argsort(th_wrapped)
    th_sorted = np.concatenate([th_wrapped[order], [th_wrapped[order[0]] + 2.0 * np.pi]])
    r_sorted = np.concatenate([r_loop[:-1][order], [r_loop[:-1][order[0]]]])
    return np.interp(theta, th_sorted, r_sorted)


def tensor_channels(E, U, idx, ex, ey, angles, E0=2.3, broadening=.08):
    """Contractions of D_{abc}(phi): [sum Re D, (Im w) Re D, (Re w) Im D]."""
    ops = [U.conj().T@op@U for op in (ex, ey)]
    d = 1/(E0-E+1j*broadening)
    ea = E0-E[idx]+1j*broadening
    w = 2*ea*d[None, :] - 2*ea**2*d[:, None]*d[None, :] + ea**2*d[:, None]**2
    tensors = np.empty((3, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                D = ops[i][idx, :, None]*ops[j]*ops[k][:, idx][None, :]
                tensors[:, i, j, k] = [D.real.sum(), (w.imag*D.real).sum(), (w.real*D.imag).sum()]
    u = np.array([np.cos(angles), np.sin(angles)])
    return np.einsum('tijk,ip,jp,kp->tp', tensors, u, u, u, optimize=True)


def band_energy(k, theta, s, lam=.025, mass=6., zeeman=-2.):
    """Semiclassical conduction-band dispersion including spinor offset, Zeeman, and orbital magnetic moment."""
    m = lam*k**3*np.cos(3*theta) + (zeeman - 0.5/mass)*s
    eps0 = k*k/(2*mass) + np.sqrt(k*k + m*m)
    dm_orb = -s * lam * k * np.cos(3*theta)
    return eps0 + dm_orb


def fermi_contour(E0, s, theta):
    return np.array([brentq(lambda k: band_energy(k, t, s) - E0, 1e-6, 20.) for t in theta])


def density_ridge(state, s, theta, r=np.linspace(1.2, 4.8, 1441)):
    """Radius of maximal position density r_max(theta_r) with parabolic refinement."""
    Rg, Tg = np.meshgrid(r, theta)
    rho = wavefunction(state, s, Rg, Tg)
    i = np.clip(rho.argmax(axis=1), 1, len(r)-2)
    rows = np.arange(len(theta))
    y0, y1, y2 = rho[rows, i-1], rho[rows, i], rho[rows, i+1]
    shift = 0.5*(y0-y2)/(y0-2*y1+y2)
    return r[i] + shift*(r[1]-r[0])


def harmonics(f, theta, m=3):
    """Fourier coefficients (cos m theta, sin m theta) excluding duplicate 2*pi endpoint."""
    t, g = theta[:-1], f[:-1]
    return np.array([2*np.mean(g*np.cos(m*t)), 2*np.mean(g*np.sin(m*t))])


def compute():
    xy = np.linspace(-5, 5, 401)
    X, Y = np.meshgrid(xy, xy)
    R, T = np.hypot(X, Y), np.arctan2(Y, X)
    angles = np.linspace(0, 2*np.pi, 721)
    densities, channels, eigvals, tails = [], [], [], []
    kF, ridge, flow, A3k, A3r = [], [], [], [], []
    for s in (1, -1):
        E, U, idx, ex, ey = landau(s)
        state = U[:, idx]
        densities.append(wavefunction(state, s, R, T))
        channels.append(tensor_channels(E, U, idx, ex, ey, angles))
        eigvals.append(E[idx])
        tails.append(np.sum(abs(state.reshape(-1, 2)[-20:])**2))
        k = fermi_contour(E[idx], s, angles)
        rr = density_ridge(state, s, angles)
        rf = chiral_streamline(state, s, angles)
        kbar = float(np.mean(k[:-1]))
        rbar = float(np.mean(rr[:-1]))
        kF.append(k)
        ridge.append(rr)
        flow.append(rf)
        A3k.append(harmonics(k/kbar, angles))
        A3r.append(harmonics(rr/rbar, angles))
    channels = np.array(channels)
    scales = np.max(abs(channels), axis=(0, 2))
    norm_channels = channels / scales[None, :, None]
    r0_unwarped = unwarped_density_ridge()
    return dict(version=VERSION, xy=xy, density=np.array(densities),
                angle=angles, channels=channels, norm_channels=norm_channels,
                channel_scales=scales,
                r0_unwarped=r0_unwarped,
                orbit_circle=np.array([r0_unwarped*np.cos(angles), r0_unwarped*np.sin(angles)]),
                fermi_k=np.array(kF), ridge_r=np.array(ridge), flow_r=np.array(flow),
                A3_k=np.array(A3k), A3_r=np.array(A3r),
                hall_angle=np.deg2rad(30.), eigenvalues=np.array(eigvals),
                basis_tail=np.array(tails), n_basis=100, lambda_w=.025,
                mass=6., zeeman=-2., energy_probe=2.3, broadening=.08)


# --------------------------------------------------------------------------
# Rendering helpers (Native 85 mm x 136 mm APS PRL Single-Column Format)
# --------------------------------------------------------------------------
INK = '#141A24'
MUTED = '#5A6575'
GRID = '#D0D8E2'
ODD_COL = '#B5381A'   # B_z-odd  (cos 3phi)
EVEN_COL = '#281E68'  # B_z-even (sin 3phi)
KFILL_BASE = '#F8F1ED'
KFILL_LOBE = '#F3C7B6'
DENS_CMAP = LinearSegmentedColormap.from_list(
    'dens_indigo', ['#FFFFFF', '#F2F1FA', '#D6D3EE', '#948EC9', '#4E4498', '#281E68'])


def arrow(ax, p0, p1, color, lw=0.95, ms=6.2, rad=0.0, z=5, ls='-'):
    cs = f'arc3,rad={rad}' if rad else 'arc3,rad=0'
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle=cs,
        arrowstyle=f'-|>,head_length={0.33*ms},head_width={0.21*ms}',
        lw=lw, linestyle=ls, color=color, shrinkA=0, shrinkB=0, zorder=z))


def frame(ax, lim, xlabel, ylabel, show_axes_labels=True):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor('#D0D7E2')
        s.set_linewidth(0.50)
    arrow(ax, (-0.92*lim, 0.0), (0.95*lim, 0.0), '#B8C4D4', lw=0.58, ms=4.5, z=2.0)
    arrow(ax, (0.0, -0.92*lim), (0.0, 0.95*lim), '#B8C4D4', lw=0.58, ms=4.5, z=2.0)
    if show_axes_labels:
        ax.text(0.93*lim, -0.06*lim, xlabel, ha='right', va='top', fontsize=8.4, color=MUTED)
        ax.text(0.07*lim, 0.94*lim, ylabel, ha='left', va='top', fontsize=8.4, color=MUTED)


def draw_kspace(ax, d, i):
    th = d['angle']
    k = d['fermi_k'][i]
    kn = k / np.mean(k[:-1])
    lim = 1.58
    frame(ax, lim, r'$k_x$', r'$k_y$', show_axes_labels=(i == 0))

    x, y = kn * np.cos(th), kn * np.sin(th)
    ax.fill(x, y, color=KFILL_BASE, lw=0, zorder=1.2, alpha=0.95)
    kn_protrude = np.maximum(kn, 1.0)
    ax.fill(kn_protrude * np.cos(th), kn_protrude * np.sin(th),
            color=KFILL_LOBE, lw=0, zorder=1.5, alpha=0.52)
    t = np.linspace(0, 2*np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), color='#FFFFFF', lw=0, zorder=1.6)
    ax.fill(np.cos(t), np.sin(t), color=KFILL_BASE, lw=0, zorder=1.6)

    # Isotropic reference circle |k| = k_bar_F
    ax.plot(np.cos(t), np.sin(t), color=MUTED, lw=0.55, ls=(0, (2.0, 2.0)), zorder=2.2)

    # B_z-even Lorentz-deflected quadrature (+sin 3theta_k: positive maxima at +30, +150, -90 deg)
    kn_rot = 1.0 + 0.145 * np.sin(3.0 * th)
    xr, yr = kn_rot * np.cos(th), kn_rot * np.sin(th)
    ax.plot(xr, yr, color=EVEN_COL, lw=0.95, ls=(0, (2.5, 1.5)), zorder=3.1)

    # Exact warped Fermi contour (B_z-odd, cos 3theta_k)
    line, = ax.plot(x, y, color=ODD_COL, lw=1.18, zorder=3.6)
    line.set_path_effects([pe.Stroke(linewidth=1.7, foreground='white'), pe.Normal()])

    # Three equivalent C_3 radial lobe indicators
    apex0 = 0.0 if i == 0 else np.pi
    for j, a in enumerate(apex0 + np.deg2rad([0, 120, 240])):
        kk = float(np.interp(a % (2*np.pi), th, kn))
        r_start = 0.58 if j == 0 else 0.72
        lw_lobe = 1.05 if j == 0 else 0.78
        arrow(ax, (r_start*np.cos(a), r_start*np.sin(a)),
              (kk*np.cos(a), kk*np.sin(a)), ODD_COL, lw=lw_lobe, ms=6.2 if j == 0 else 5.0, z=4.5)
        ax.plot(kk*np.cos(a), kk*np.sin(a), 'o', ms=2.2 if j == 0 else 1.7, color=ODD_COL, zorder=5)

    # Tangential Lorentz advection arc (CCW for B_z > 0, CW for B_z < 0)
    t_lor = np.deg2rad(np.linspace(3, 35, 30) if i == 0 else np.linspace(177, 145, 30))
    r_lor = 1.24
    xl, yl = r_lor * np.cos(t_lor), r_lor * np.sin(t_lor)
    ax.plot(xl[:-4], yl[:-4], color=EVEN_COL, lw=0.92, zorder=5)
    arrow(ax, (xl[-6], yl[-6]), (xl[-1], yl[-1]), EVEN_COL, lw=0.92, ms=5.6, z=5)

    ax.plot(0, 0, 'o', ms=1.7, color=INK, zorder=6)


def draw_rspace(ax, d, i, density_norm):
    xy, rho = d['xy'], d['density'][i]
    th = d['angle']
    lim = 4.82
    half_px = 0.5 * (xy[1] - xy[0])
    extent = [xy[0] - half_px, xy[-1] + half_px, xy[0] - half_px, xy[-1] + half_px]

    ax.imshow(rho, extent=extent, origin='lower', cmap=DENS_CMAP,
              norm=density_norm, interpolation='bilinear', rasterized=True, zorder=0)
    frame(ax, lim, r'$x$', r'$y$', show_axes_labels=(i == 0))

    # Exact unwarped Dirac spinor density-ridge reference circle r_max^(0) = 2.7523 ell_B
    ax.plot(*d['orbit_circle'], color=MUTED, lw=0.55, ls=(0, (2.0, 2.0)), zorder=3)

    # Exact warped Landau density ridge (B_z-even, sin 3theta_r)
    rr = d['ridge_r'][i]
    line, = ax.plot(rr*np.cos(th), rr*np.sin(th), color=EVEN_COL, lw=1.18, zorder=4.5)
    line.set_path_effects([pe.Stroke(linewidth=1.8, foreground='white'), pe.Normal()])

    # Three equivalent C_3 radial lobe indicators
    for j, a in enumerate(np.deg2rad([270, 30, 150])):
        r_ap = float(np.interp(a, th, rr))
        r_start = 1.55 if j == 0 else 1.95
        lw_lobe = 1.05 if j == 0 else 0.78
        arrow(ax, (r_start*np.cos(a), r_start*np.sin(a)),
              (r_ap*np.cos(a), r_ap*np.sin(a)), EVEN_COL, lw=lw_lobe, ms=6.2 if j == 0 else 5.0, z=5.5)
        ax.plot(r_ap*np.cos(a), r_ap*np.sin(a), 'o', ms=2.2 if j == 0 else 1.7, color=EVEN_COL, zorder=6)
    ax.plot(0, 0, 'o', ms=1.7, color=INK, zorder=6.5)

    # Three exact j_n^chiral streamline segments along the three flat sides
    clockwise = (i == 0)
    rf = d['flow_r'][i]
    for base_deg in (90, 210, 330):
        a0, a1 = (base_deg + 22, base_deg - 22) if clockwise else (base_deg - 22, base_deg + 22)
        t_arc = np.deg2rad(np.linspace(a0, a1, 35))
        r_arc = np.interp(np.mod(t_arc, 2*np.pi), th, rf)
        xj, yj = r_arc * np.cos(t_arc), r_arc * np.sin(t_arc)
        lw_c = 1.00 if base_deg == 90 else 0.80
        ms_c = 6.0 if base_deg == 90 else 5.0
        ax.plot(xj[:-4], yj[:-4], color=ODD_COL, lw=lw_c, solid_capstyle='round', zorder=6)
        arrow(ax, (xj[-6], yj[-6]), (xj[-1], yj[-1]), ODD_COL, lw=lw_c, ms=ms_c, z=6)


def draw_bridge(ax, i):
    """Equal-aspect quarter-circle (90 deg) geometric rotation glyph."""
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect('equal')
    ax.axis('off')
    cw = (i == 0)

    x_init = 0.86 if cw else -0.86
    ax.plot([0, x_init], [0, 0], color=ODD_COL, lw=1.0, ls=(0, (2.2, 1.6)), zorder=2)
    ax.plot(x_init, 0, 'o', ms=2.2, color=ODD_COL, zorder=3)

    arrow(ax, (0, 0), (0, -0.90), EVEN_COL, lw=1.15, ms=6.2, z=4)
    ax.plot(0, 0, 'o', ms=1.7, color=INK, zorder=5)

    t = np.deg2rad(np.linspace(0, -86, 40) if cw else np.linspace(180, 266, 40))
    r_arc = 0.62
    xa, ya = r_arc * np.cos(t), r_arc * np.sin(t)
    ax.plot(xa[:-4], ya[:-4], color=INK, lw=0.88, zorder=3)
    arrow(ax, (xa[-6], ya[-6]), (xa[-1], ya[-1]), INK, lw=0.88, ms=5.6, z=3)

    ax.text(0.0, 0.82, r'$-90^\circ$' if cw else r'$+90^\circ$',
            ha='center', va='center', fontsize=8.6, color=INK)


def draw_polar_rose(ax, mode):
    """Scalar angular harmonic rose |f(phi)| with solid (+) and dashed (-) lobes."""
    lim = 1.26
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.axis('off')

    t = np.linspace(0, 2*np.pi, 721)
    for r_ref in (0.5, 1.0):
        ax.plot(r_ref*np.cos(t), r_ref*np.sin(t), color='#E5EBF2', lw=0.50, zorder=1)
    ax.plot([-1.08, 1.08], [0, 0], color=GRID, lw=0.55, zorder=1)
    ax.plot([0, 0], [-1.08, 1.08], color=GRID, lw=0.55, zorder=1)

    val = np.cos(3.0 * t) if mode == 'odd' else np.sin(3.0 * t)
    col = ODD_COL if mode == 'odd' else EVEN_COL

    pos_mask = val >= 0
    neg_mask = val <= 0
    xp, yp = np.abs(val) * np.cos(t), np.abs(val) * np.sin(t)

    ax.fill(np.where(pos_mask, xp, 0.0), np.where(pos_mask, yp, 0.0),
            color=col, alpha=0.22, lw=0, zorder=2)
    ax.plot(np.where(pos_mask, xp, np.nan), np.where(pos_mask, yp, np.nan),
            color=col, lw=1.22, zorder=4)
    ax.plot(np.where(neg_mask, xp, np.nan), np.where(neg_mask, yp, np.nan),
            color=col, lw=0.92, ls=(0, (2.2, 1.6)), zorder=3.5)


def draw_legend_item(fig, x_center, y, text, color, dashed=False):
    ls = (0, (2.2, 1.4)) if dashed else '-'
    fig.lines.append(matplotlib.lines.Line2D(
        [x_center - 0.175, x_center - 0.115], [y, y],
        transform=fig.transFigure, color=color, lw=1.25, ls=ls))
    fig.text(x_center - 0.100, y, text, ha='left', va='center', fontsize=8.2, color=color)


def render(d):
    W_MM, H_MM = 85.0, 122.0
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), dpi=600)

    pw = 31.0 / W_MM
    ph = 31.0 / H_MM
    xk = 2.5 / W_MM
    xr = 51.5 / W_MM
    xb = xk + pw
    bw = xr - xb

    y_top = 0.672
    y_mid = 0.392
    density_norm = Normalize(vmin=0.0, vmax=float(np.max(d['density'])) * 1.15)

    rows = [
        (0, y_top, r'$B_z > 0$'),
        (1, y_mid, r'$B_z < 0$'),
    ]
    for i, y, row_title in rows:
        axk = fig.add_axes([xk, y, pw, ph])
        axr = fig.add_axes([xr, y, pw, ph])
        axb = fig.add_axes([xb, y + 0.08*ph, bw, 0.84*ph])
        draw_kspace(axk, d, i)
        draw_rspace(axr, d, i, density_norm)
        draw_bridge(axb, i)
        fig.text(0.50, y + ph + 0.005, row_title,
                 ha='center', va='bottom', fontsize=8.8, color=INK)

    # Clean, minimal column headers
    fig.text(0.015, 0.985, '(a)', ha='left', va='top', fontsize=9.6, fontweight='bold', color=INK)
    fig.text(xk + pw/2 + 0.015, 0.985, r'$\mathbf{k}$-space',
             ha='center', va='top', fontsize=9.4, color=INK)
    fig.text(xr - 0.015, 0.985, '(b)', ha='left', va='top', fontsize=9.6, fontweight='bold', color=INK)
    fig.text(xr + pw/2 + 0.015, 0.985, r'$\mathbf{r}$-space',
             ha='center', va='top', fontsize=9.4, color=INK)

    # Concise, symbol-free 2-word visual keys with line swatches
    draw_legend_item(fig, 0.24, 0.360, 'Fermi contour', ODD_COL, dashed=False)
    draw_legend_item(fig, 0.24, 0.328, 'Lorentz shift', EVEN_COL, dashed=True)

    draw_legend_item(fig, 0.76, 0.360, 'Orbit density', EVEN_COL, dashed=False)
    draw_legend_item(fig, 0.76, 0.328, 'Chiral current', ODD_COL, dashed=False)

    # Subtle horizontal separator before bottom polar module
    fig.lines.append(matplotlib.lines.Line2D(
        [0.04, 0.96], [0.298, 0.298], transform=fig.transFigure,
        color='#D8E0EA', lw=0.60))

    # Bottom row: Polar 2nd-order signal module (c) and (d) with generous gap below headers
    y_pol = 0.036
    ph_pol = 24.5 / H_MM
    pw_pol = 24.5 / W_MM
    xk_pol = xk + 0.5 * (pw - pw_pol)
    xr_pol = xr + 0.5 * (pw - pw_pol)

    fig.text(0.015, 0.282, '(c)', ha='left', va='top', fontsize=9.6, fontweight='bold', color=INK)
    fig.text(xk + 0.5 * pw + 0.022, 0.284, r'$\sigma_\parallel^{(2)}$: $B_z$-odd ($\cos\,3\phi$)',
             ha='center', va='top', fontsize=8.4, color=ODD_COL)
    fig.text(xr - 0.015, 0.282, '(d)', ha='left', va='top', fontsize=9.6, fontweight='bold', color=INK)
    fig.text(xr + 0.5 * pw + 0.022, 0.284, r'$\sigma_\parallel^{(2)}$: $B_z$-even ($\sin\,3\phi$)',
             ha='center', va='top', fontsize=8.4, color=EVEN_COL)

    ax_po = fig.add_axes([xk_pol, y_pol, pw_pol, ph_pol])
    ax_pe = fig.add_axes([xr_pol, y_pol, pw_pol, ph_pol])
    draw_polar_rose(ax_po, 'odd')
    draw_polar_rose(ax_pe, 'even')

    # Single shared bottom key
    fig.text(0.50, 0.008, r'Solid lobe: $+$      Dashed lobe: $-$',
             ha='center', va='bottom', fontsize=8.2, color=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix('.pdf'), dpi=600)
    fig.savefig(OUT.with_suffix('.svg'), dpi=600)
    return fig


def check_overlaps(fig):
    """Report pairwise bounding-box overlaps between text artists."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    bad = [(a, b) for i, (a, ba) in enumerate(boxes) for (b, bb) in boxes[i+1:] if ba.overlaps(bb)]
    W, H = fig.bbox.width, fig.bbox.height
    out = [s for s, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
    print('text overlaps:', bad if bad else 'none', '| outside canvas:', out if out else 'none')


def report(d):
    print(f'Unwarped Dirac spinor density ridge r_max^(0) = {float(d["r0_unwarped"]):.6f} ell_B')
    for i, lab in enumerate(('B_z > 0', 'B_z < 0')):
        ck, sk = d['A3_k'][i]
        cr, sr = d['A3_r'][i]
        kbar = float(np.mean(d['fermi_k'][i][:-1]))
        rbar = float(np.mean(d['ridge_r'][i][:-1]))
        print(f'{lab}: E = {d["eigenvalues"][i]:.5f}, k_bar_F = {kbar:.6f}, '
              f'A3 cos(3th_k) = {ck:+.4f} (sin {sk:+.1e}); ridge r_bar = {rbar:.6f}, '
              f'cos(3th_r) = {cr:+.1e}, sin(3th_r) = {sr:+.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recompute', action='store_true',
                        help='recompute the Peierls data and overwrite the cache')
    args = parser.parse_args()
    start = time.perf_counter()
    if args.recompute or not CACHE.exists():
        data = compute()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, **data)
        print(f'Computed and saved {CACHE}')
    else:
        with np.load(CACHE, allow_pickle=False) as archive:
            data = dict(archive)
        if int(data['version']) != VERSION:
            data = compute()
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(CACHE, **data)
            print(f'Upgraded cache to v{VERSION} at {CACHE}')
        else:
            print(f'Loaded cached data from {CACHE}')
    report(data)
    fig = render(data)
    check_overlaps(fig)
    fig.savefig(Path(tempfile.gettempdir()) / 'fig1_preview.png', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT.with_suffix(".pdf")} and {OUT.with_suffix(".svg")} '
          f'in {time.perf_counter()-start:.2f} s')


if __name__ == '__main__':
    main()
