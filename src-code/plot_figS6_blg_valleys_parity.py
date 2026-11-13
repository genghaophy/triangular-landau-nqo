#!/usr/bin/env python3
"""Supplemental Figure S6: independently computed, spin-free Bernal BLG.

``build_s5`` returns a Matplotlib figure and JSON-serializable diagnostics. It
never saves the figure, launches another script, or reads a legacy response
cache. All four bands, both valleys, and the entire finite LL basis enter the
manuscript Eq. (2) dipole loop. Opposite gates are always computed separately.

The panel axes use the unified crystal coordinate frame (x || zigzag, y || armchair)
matching Fig. 3 of the main text and Fig. S5 (`AXIS_ROTATION = 0.0`). For B_z > 0 and
U_0 > 0, this puts the +K/-K resonant Landau density apex along -y/+y.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import time

SRC = Path(__file__).resolve().parent
# Keep automatically generated Matplotlib configuration in the system temp directory.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'nqo-mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'nqo-cache'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.special import gammaln

from solver_blg_continuum_landau import (
    build_blg_landau_hamiltonian,
    cyclotron_coordinates,
    dipole_loop_sigma2,
)

B_EV2_PER_T = 6.582119569e-4  # vF=10^6 m/s; internal B=B_T*constant
MU, GAMMA, V3, U0 = .075, .0022, .12, .060
RED, BLUE, BLACK = '#B91C1C', '#1E40AF', '#141A24'
SLATE, GRID = '#64748B', '#CBD5E1'
AXIS_ROTATION = 0.0
plt.rcParams['legend.frameon'] = False


def _observables(N: int, invB: float, U: float,
                 phis=(0., np.pi / 6), field_sign=1):
    """Raw independently summed valleys in the declared common panel axes.

    The linear observable is the same spectral velocity bubble used in the
    source verifier. No energy window, parity projection, or incomplete
    selection of resonant states is used in either observable.
    """
    B = field_sign / invB
    ex0, ey0 = cyclotron_coordinates(N, B)
    # R(AXIS_ROTATION) maps both physical vector operators to the displayed axes (identity for AXIS_ROTATION = 0).
    ca, sa = np.cos(AXIS_ROTATION), np.sin(AXIS_ROTATION)
    ex, ey = ca * ex0 + sa * ey0, -sa * ex0 + ca * ey0
    s1, s2 = np.zeros(len(phis)), np.zeros(len(phis))
    for tau in (1, -1):
        H, vx0, vy0 = build_blg_landau_hamiltonian(N, B, tau, U, v3=V3)
        E, C = np.linalg.eigh(H)
        vx, vy = ca * vx0 + sa * vy0, -sa * vx0 + ca * vy0
        ex_e, ey_e = C.conj().T @ ex @ C, C.conj().T @ ey @ C
        vx_e, vy_e = C.conj().T @ vx @ C, C.conj().T @ vy @ C
        A = GAMMA / np.pi / ((MU - E)**2 + GAMMA**2)
        for j, phi in enumerate(phis):
            c, s = np.cos(phi), np.sin(phi)
            eta = c * ex_e + s * ey_e
            velocity = c * vx_e + s * vy_e
            s1[j] += abs(B) / (2 * np.pi) * np.sum(
                abs(velocity)**2 * np.outer(A, A))
            s2[j] += dipole_loop_sigma2(E, eta, B, MU, GAMMA)
    return s1, s2


def _densities(N=48, invB=205.):
    """Actual m=0 symmetric-gauge spinors, with one common axes convention.

    With source cyclotron coordinates eta_x=i(a-a^dag)lB/sqrt(2),
    eta_y=-(a+a^dag)lB/sqrt(2), the exact m=0 symmetric-gauge Fock basis
    (matching SM Eq. sm_sym_gauge_ladders, P_0 r P_0 = eta P_0) is
    (+i)^n exp(+in theta_source) r^n exp(-r^2/4)/sqrt(2pi 2^n n!), with
    theta_source = theta_panel + AXIS_ROTATION (theta_panel for AXIS_ROTATION = 0).
    """
    xy = np.linspace(-7.5, 7.5, 301)
    X, Y = np.meshgrid(xy, xy)
    r, theta = np.hypot(X, Y), np.arctan2(Y, X)
    theta_source = theta + AXIS_ROTATION
    densities, metadata = [], []
    fock = []
    for n in range(N):
        radial = np.exp(n * np.log(np.maximum(r, 1e-300))
                        - .5 * (n * np.log(2) + gammaln(n + 1))
                        - r*r/4 - .5 * np.log(2*np.pi))
        fock.append(radial * (1j)**n * np.exp(1j*n*theta_source))
    fock = np.asarray(fock)
    dx = float(xy[1] - xy[0])
    for tau in (1, -1):
        H, _, _ = build_blg_landau_hamiltonian(N, 1/invB, tau, U0, v3=V3)
        E, C = np.linalg.eigh(H)
        idx = int(np.argmin(abs(E-MU)))
        coefficients = C[:, idx].reshape(4, N)  # component-major ordering
        psi = np.einsum('cn,nxy->cxy', coefficients, fock, optimize=True)
        density = np.sum(abs(psi)**2, axis=0)
        q3 = np.sum(density * r**3 * np.exp(3j*theta)) / np.sum(density*r**3)
        densities.append(density)
        metadata.append(dict(
            valley=int(tau), selected_index=idx, energy_eV=float(E[idx]),
            resonant_selection='closest eigenenergy to mu, independently in each valley',
            density_integral=float(density.sum()*dx*dx),
            last_six_LL_weight=float(np.sum(abs(coefficients[:, -6:])**2)),
            third_angular_moment_real=float(q3.real),
            third_angular_moment_imag=float(q3.imag),
            apex_rays_degrees=[float((np.rad2deg(np.angle(q3))/3 + 120*k)
                                      % 360) for k in range(3)],
        ))
    return xy, np.asarray(densities), metadata


def _relative(a, reference):
    return float(np.max(abs(a)) / max(float(np.max(abs(reference))), 1e-30))


def _data_key():
    """Hash numerical code/parameters independently of figure layout."""
    h = hashlib.sha256((SRC / 'solver_blg_continuum_landau.py').read_bytes())
    h.update(json.dumps([MU, GAMMA, V3, U0, AXIS_ROTATION], sort_keys=True).encode())
    for function in (_observables, _densities, _compute_data):
        h.update(inspect.getsource(function).encode())
    return h.hexdigest()


def _compute_data():
    """Each gate and field cell is diagonalized independently."""
    invB = np.linspace(185., 355., 121)
    gates_c = np.array([U0, 0., -U0])
    cuts = np.array([[_observables(48, float(q), float(u))[1]
                      for q in invB] for u in gates_c])
    # The exact source figure's selected field, rather than a fit here.
    gate_invB = 316.75
    gates_d = np.linspace(-.080, .080, 81)
    gates_d[len(gates_d)//2] = 0.
    gate_data = {}
    for N in (48, 96):
        values = [_observables(N, gate_invB, float(u), phis=(0.,))
                  for u in gates_d]
        gate_data[N] = np.array([[s1[0], s2[0]] for s1, s2 in values])
    xy, densities, state_meta = _densities()
    # These diagnostic points do not supply plotted response values.
    sign_checks = {str(sign): _observables(48, gate_invB, U0,
                     field_sign=sign)[1] for sign in (1, -1)}
    return dict(invB=invB, gates_c=gates_c, cuts=cuts,
                gate_invB=gate_invB, gates_d=gates_d,
                gate48=gate_data[48], gate96=gate_data[96], xy=xy,
                densities=densities, state_meta_json=json.dumps(state_meta),
                positive_B=sign_checks['1'], negative_B=sign_checks['-1'])


def _data(recompute=False):
    path = SRC / 'data' / 'figS6_blg_valleys_cache.npz'
    key = _data_key()
    if path.exists() and not recompute:
        with np.load(path, allow_pickle=False) as cache:
            if str(cache['numerical_key']) == key:
                return {k: cache[k] for k in cache.files}, dict(
                    used=True, path=str(path), numerical_key=key)
    started = time.monotonic()
    data = _compute_data()
    data['numerical_key'] = key
    data['computation_seconds'] = float(time.monotonic()-started)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    return data, dict(used=False, path=str(path), numerical_key=key)


def build_s5(recompute=False):
    """Build the four-panel S5 figure and return ``(figure, diagnostics)``.

    This normally takes tens of seconds on the local M4. It performs fresh
    response calculations unless its own numerical-code-versioned cache is
    available. ``recompute=True`` refreshes every independently computed cell.
    Legacy main-figure caches are never used.
    """
    started = time.monotonic()
    with plt.rc_context({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'font.size': 9.8, 'axes.labelsize': 10.2, 'axes.titlesize': 10.9,
        'xtick.labelsize': 9.2, 'ytick.labelsize': 9.2,
        'legend.fontsize': 8.8, 'legend.frameon': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'axes.linewidth': .90,
        'axes.edgecolor': BLACK, 'text.color': BLACK,
        'axes.labelcolor': BLACK, 'xtick.color': BLACK, 'ytick.color': BLACK,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 3.6, 'ytick.major.size': 3.6,
        'xtick.major.width': .80, 'ytick.major.width': .80,
        'xtick.major.pad': 3.2, 'ytick.major.pad': 3.2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': True,
    }):
        data, cache_meta = _data(recompute)
        invB, gates_c, cuts = data['invB'], data['gates_c'], data['cuts']
        gate_invB, gates_d = float(data['gate_invB']), data['gates_d']
        gate_data = {48: data['gate48'], 96: data['gate96']}
        xy, densities = data['xy'], data['densities']
        state_meta = json.loads(str(data['state_meta_json']))
        sign_checks = {'1': data['positive_B'], '-1': data['negative_B']}

        fig = plt.figure(figsize=(10, 8), facecolor='white')
        gs = fig.add_gridspec(2, 2, left=.085, right=.925, bottom=.095,
                             top=.935, wspace=.29, hspace=.41,
                             height_ratios=[1., 1.])
        axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        dmax = float(np.max(densities))
        for ax, density, metadata, panel, valley, apex in zip(
                (axa, axb), densities, state_meta, ('(a)', '(b)'),
                ('+K', '-K'), ('-y', '+y')):
            ax.set_facecolor(plt.get_cmap('YlGnBu')(0.0))
            im = ax.imshow(density/dmax, extent=[xy[0], xy[-1], xy[0], xy[-1]],
                           origin='lower', cmap='YlGnBu', vmin=0, vmax=1,
                           interpolation='bilinear', rasterized=True)
            ax.set_title(rf'$\mathbf{{{panel}}}$  ${valley}$, apex ${apex}$', loc='left', pad=7, color=BLACK)
            ax.text(.03, .97, r'$U_0=+60\ \mathrm{meV}$' + '\n'
                    + rf'$E={metadata["energy_eV"]*1e3:.2f}\ \mathrm{{meV}}$',
                    transform=ax.transAxes, ha='left', va='top', fontsize=9.2, color=BLACK)
            ax.set_xlabel(r"$x/\ell_B$")
            ax.set_ylabel(r"$y/\ell_B$")
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-5, 0, 5])
            ax.set_aspect('equal')
            ax.tick_params(direction='in', top=True, right=True)
        # A common absolute density scale preserves the two valleys' amplitude
        # difference; each map is not independently contrast-normalized.
        cbax = fig.add_axes([.945, .59, .014, .28])
        cb = fig.colorbar(im, cax=cbax, ticks=[0, .5, 1])
        cb.ax.tick_params(labelsize=8.8, length=2.8, width=.75, direction='in')
        cb.outline.set_linewidth(.85)
        cb.ax.set_title(r'$\rho/\rho_{\max}$', fontsize=9.6, pad=8, color=BLACK)

        xfield = invB * B_EV2_PER_T
        cut_scale = float(np.max(abs(cuts)))
        gate_offsets = np.array([2.5, 0., -2.5])
        for values, color, offset, gate in zip(cuts, (RED, SLATE, BLUE),
                                               gate_offsets, gates_c):
            axc.axhline(offset, color=GRID, lw=.6, zorder=0)
            axc.plot(xfield, values[:, 0]/cut_scale+offset, color=color, lw=1.5)
            axc.plot(xfield, values[:, 1]/cut_scale+offset, color=color, lw=1.5,
                     ls=(0, (4, 2)))
            axc.text(xfield[0]+.003, offset-.59 if gate < 0 else offset+.59,
                     rf'$U_0={gate*1e3:+.0f}\ \mathrm{{meV}}$' if gate else r'$U_0=0$',
                     color=color, ha='left', va='center', fontsize=9.2)
        axc.set_title(r'$\mathbf{(c)}$  Gate-cut waterfall, $B_z>0$', loc='left', pad=7, color=BLACK)
        axc.set_xlabel(r'$1/B_z\ (\mathrm{T}^{-1})$')
        axc.set_ylabel(r'$\sigma_\parallel^{(2)}/\sigma_{\max}^{(2)}$ + offset')
        axc.set_xlim(xfield[[0, -1]])
        axc.set_xticks([0.14, 0.16, 0.18, 0.20, 0.22])
        axc.set_ylim(-3.65, 3.85)
        axc.set_yticks([-2.5, 0.0, 2.5])
        axc.legend(handles=[
            Line2D([], [], color=BLACK, lw=1.5, label=r'$\phi=0^\circ$'),
            Line2D([], [], color=BLACK, lw=1.5, ls=(0, (4, 2)), label=r'$30^\circ$')],
            loc='upper right', ncol=2, frameon=False, fontsize=8.8,
            columnspacing=.9, handlelength=1.5, handletextpad=.4)

        linear_scale = float(np.max(abs(gate_data[96][:, 0])))
        nonlinear_scale = float(np.max(abs(gate_data[96][:, 1])))
        for N, linestyle, width in ((48, '-', 1.8), (96, (0, (4, 2)), 1.15)):
            axd.plot(gates_d*1e3, gate_data[N][:, 1]/nonlinear_scale,
                     color=RED, ls=linestyle, lw=width)
            axd.plot(gates_d*1e3, gate_data[N][:, 0]/linear_scale,
                     color=BLUE, ls=linestyle, lw=width)
        axd.axhline(0, color=GRID, lw=.6, zorder=0)
        axd.axvline(0, color=GRID, lw=.6, zorder=0)
        axd.set_title(r'$\mathbf{(d)}$  Gate parity and Landau cutoff', loc='left', pad=7, color=BLACK)
        axd.set_xlabel(r'$U_0\ (\mathrm{meV})$')
        axd.set_ylabel('Response / own maximum')
        axd.set_xlim(-80, 80)
        axd.set_xticks([-80, -40, 0, 40, 80])
        axd.set_ylim(-1.12, 1.65)
        axd.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        axd.legend(handles=[
            Line2D([], [], color=RED, lw=1.5, label=r'$\sigma^{(2)}$'),
            Line2D([], [], color=BLUE, lw=1.5, label=r'$\sigma^{(1)}$'),
            Line2D([], [], color=BLACK, lw=1.5, label=r'$N_{\rm LL}=48$'),
            Line2D([], [], color=BLACK, lw=1.2, ls=(0, (4, 2)),
                   label=r'$N_{\rm LL}=96$')],
            ncol=2, loc='upper center', frameon=False, fontsize=8.8,
            columnspacing=1.3, handlelength=1.8, handletextpad=.5)
        for ax in (axc, axd):
            ax.tick_params(direction='in', top=True, right=True)
        fig.text(.73, .025,
                 rf'(d): $B_z={1/gate_invB/B_EV2_PER_T:.2f}$ T, $\phi=0^\circ$',
                 ha='center', va='center', fontsize=9.2, color=BLACK)
        fig.text(.085, .025,
                 r'$m_{\rm orb,z}^{(\tau_v)}\propto\tau_vU_0$: valleys cancel at $U_0=0$.',
                 ha='left', va='center', fontsize=9.2, color=BLACK)

    diagnostics = dict(
        figure='S6', builder='supplemental_s6.build_s5',
        source_sha256={name: hashlib.sha256((SRC/name).read_bytes()).hexdigest()
                       for name in ('plot_figS6_blg_valleys_parity.py',
                         'solver_blg_continuum_landau.py')},
        computation='Independent diagonalization at every gate/field/cutoff; own numerical-source-versioned cache only',
        cache=cache_meta,
        fresh_computation_seconds=float(data['computation_seconds']),
        response_formula='Manuscript Eq. (2), full weighted three-step cyclotron dipole loop',
        linear_formula='|B|/(2pi) sum_ab |v_u,ab|^2 A_a A_b',
        model=dict(mu_eV=MU, Gamma_eV=GAMMA, v3_over_vF=V3,
                   gamma1_eV=.40, spin_Zeeman=0, SOC=0, valleys=[1, -1]),
        units=dict(internal='e=hbar=vF=1; energies in eV',
                   B_internal_per_tesla=B_EV2_PER_T, physical_vF_m_per_s=1.e6),
        basis=dict(component_major=['A1', 'B2', 'A2', 'B1'],
                   m_guiding_center=0, symmetric_gauge='A=B cross r/2',
                   common_panel_axis_rotation_radians=AXIS_ROTATION,
                   coordinate_mapping='x_panel=x_source; y_panel=y_source (unified crystal frame x||zigzag, y||armchair)',
                   dipole_velocity_mapping='identity R(0) in unified crystal frame',
                   fock_function_source='(+i)^n exp(+in theta_source) r^n exp(-r^2/4)/sqrt(2pi 2^n n!)',
                   theta_source='theta_panel'),
        density=dict(N_LL=48, invB_internal=205.,
                     B_tesla=float(1/205./B_EV2_PER_T), U_eV=U0,
                     states=state_meta, shared_density_max=dmax,
                     map_normalization='both densities share one maximum'),
        cut_grid=dict(N_LL=48, invB_internal=invB.tolist(),
                      gate_eV=gates_c.tolist(), angle_degrees=[0, 30],
                      raw_sigma2=cuts.tolist(), common_scale=cut_scale,
                      displayed_offsets=gate_offsets.tolist()),
        gate_grid=dict(invB_internal=gate_invB,
                       B_tesla=float(1/gate_invB/B_EV2_PER_T),
                       gate_eV=gates_d.tolist(), angle_degrees=0,
                       N_LL=[48, 96],
                       full_state_counts=[192, 384],
                       raw_sigma1_sigma2={str(N): values.tolist()
                                         for N, values in gate_data.items()},
                       normalization=dict(linear=linear_scale, nonlinear=nonlinear_scale)),
        convergence=dict(
            sigma1_48_to_96_over_96_peak=_relative(
                gate_data[48][:, 0]-gate_data[96][:, 0], gate_data[96][:, 0]),
            sigma2_48_to_96_over_96_peak=_relative(
                gate_data[48][:, 1]-gate_data[96][:, 1], gate_data[96][:, 1]),
            virtual_states='all four bands and all oscillator states below each cutoff',
            complete_multiplets='no individual energy eigenstates discarded; complete finite 4xN_LL space'),
        parity=dict(
            independently_computed_gate_signs=True,
            no_gate_or_field_parity_projection=True,
            cuts_gate_reversal_relative=_relative(cuts[0]+cuts[2], cuts),
            cuts_U0_node_relative=_relative(cuts[1], cuts),
            gate_nonlinear_odd_relative={str(N): _relative(v[:, 1]+v[::-1, 1], v[:, 1])
                                         for N, v in gate_data.items()},
            gate_linear_even_relative={str(N): _relative(v[:, 0]-v[::-1, 0], v[:, 0])
                                       for N, v in gate_data.items()},
            gate_U0_raw={str(N): dict(sigma1=float(v[len(gates_d)//2, 0]),
                                      sigma2=float(v[len(gates_d)//2, 1]))
                         for N, v in gate_data.items()},
            independently_computed_signed_B_sigma2={k: v.tolist() for k, v in sign_checks.items()},
            phi0_field_odd_relative=_relative(sign_checks['1'][0]+sign_checks['-1'][0], cuts),
            phi30_field_even_relative=_relative(sign_checks['1'][1]-sign_checks['-1'][1], cuts)),
        limitations=[
            'N_LL=48 versus 96 is a finite-cutoff check, not an extrapolation to infinite cutoff.',
            'The linear response is the source spectral bubble with constant broadening; disorder vertex corrections are absent.',
            'Panels (a,b) show separate resonant m=0 states at finite bias and their energies differ; they are not an inversion-related degenerate pair.',
            'Panel (d) uses separate positive normalization constants for the two observables; their absolute magnitudes cannot be compared on this axis.',
            'No boundary, strain, spin, or spin-orbit effects are included in the continuum model.'
        ],
        elapsed_seconds=float(time.monotonic()-started),
    )
    return fig, diagnostics


build_figS6 = build_s5
