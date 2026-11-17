"""Numerical S4 checks: Hall inversion, decay, projected SCBA and angular ladder.

``build_s4()`` returns a Figure and a JSON-serializable diagnostics dictionary.
It performs no file writes.  The SCBA calculation is an explicitly projected,
locally equally spaced conduction-Landau-level model, rather than the full
spin-resolved conserving nonlinear SCBA calculation asserted in the manuscript.
See the returned limitations before interpreting the disorder comparison.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from scipy.constants import elementary_charge as E_CHARGE, hbar, k, m_e
from scipy.optimize import brentq

from solver_hall_resistivity import angular_resistivity


plt.rcParams["legend.frameon"] = False

_SRC = Path(__file__).resolve().parent
_INK = "#141A24"
_GRID = "#CBD5E1"
_BLUE = "#1E40AF"      # Royal blue (linear SdH, bare source, SCBA DOS)
_RED = "#B91C1C"       # Crimson red (nonlinear rho^(2), ladder)
_INDIGO = "#281E68"    # Deep indigo (constant-Gamma loop, matching Fig. 2b Eq. 2)
_GREEN = "#0F766E"     # Muted viridian teal (smooth conv., SCBA loop matching Fig. 2b)
_GOLD = "#B45309"      # Warm amber (intrinsic sigma^(2), rho^(2) node trajectory)
_GRAY = "#64748B"      # Slate gray (constant-Gamma DOS)

_HOUSE_DIV_CMAP = LinearSegmentedColormap.from_list(
    "house_div",
    ["#1E3A8A", "#2563EB", "#93C5FD", "#FFFFFF", "#FCA5A5", "#DC2626", "#991B1B"],
)


def _two_carrier_conductivity(field):
    """Two-carrier Hall conductivity H = sigma_yx = -sigma_xy for sigma1 = [[S, -H], [H, S]] (SI)."""
    field = np.asarray(field)
    n1, mu1, n2, mu2 = 2.99e17, 0.1198, 2.31e16, -0.3813
    s = E_CHARGE * (n1 * abs(mu1) / (1 + (mu1 * field) ** 2)
                    + n2 * abs(mu2) / (1 + (mu2 * field) ** 2))
    # p-type holes (q=+e, mu1>0) have sigma_yx < 0; n-type electrons (q=-e, mu2<0) have sigma_yx > 0.
    h = E_CHARGE * (-n1 * mu1**2 * field / (1 + (mu1 * field) ** 2)
                    + n2 * mu2**2 * field / (1 + (mu2 * field) ** 2))
    return s, h


def _decay_factors(inverse_field, mass_ratio=0.1257, dingle_t=10.22,
                   temperature_k=2.0):
    """Factor hierarchy in the current figure-3 script, without fitted powers."""
    inverse_field = np.asarray(inverse_field)
    field = 1 / inverse_field
    width_ratio = dingle_t * inverse_field / (2 * np.pi)
    thermal_arg = 2 * np.pi**2 * k * temperature_k * mass_ratio * m_e * inverse_field / (hbar * E_CHARGE)
    thermal = np.ones_like(thermal_arg)
    np.divide(thermal_arg, np.sinh(thermal_arg), out=thermal,
              where=np.abs(thermal_arg) > 1e-12)
    dingle = np.exp(-dingle_t * inverse_field)
    prefactor = field**-2 * width_ratio / ((1 + width_ratio**2) * (1 + 4 * width_ratio**2))
    s, h = _two_carrier_conductivity(field)
    conversion = np.hypot(s, h) ** -3
    return {"R_D": dingle, "R_T": thermal, "K_1": prefactor,
            "conversion": conversion, "linear": field**2 * thermal * dingle,
            "conductivity": prefactor * thermal * dingle,
            "resistivity": prefactor * thermal * dingle * conversion}


def _slope(x, positive_amplitude):
    return float(-np.polyfit(x, np.log(positive_amplitude), 1)[0])


def _sigma2_tensor(coefficient):
    """j_+ = K E_-^2, with sigma2 symmetric in its input legs."""
    co, ce = np.real(coefficient), np.imag(coefficient)
    return np.array([[[co, ce], [ce, -co]],
                     [[ce, -co], [-co, -ce]]])


def _tensor_check(s, h, coefficient, angles):
    rho = np.linalg.inv(np.array([[s, -h], [h, s]]))
    rho2 = -np.einsum("ad,def,eb,fc->abc", rho,
                      _sigma2_tensor(coefficient), rho, rho)
    vectors = np.column_stack((np.cos(angles), np.sin(angles)))
    direct = np.einsum("pa,abc,pb,pc->p", vectors, rho2, vectors, vectors)
    analytic = angular_resistivity(coefficient, s, h, angles)["rho2_parallel"]
    return float(np.max(np.abs(direct - analytic)) / np.max(np.abs(analytic)))


def _scalar_scba(energy_mev, hw_mev, phase, gamma_mev,
                 eta_fraction=1e-3, tolerance=2e-10, max_iterations=6000):
    r"""Retarded SCBA for an infinite equally spaced local Landau ladder.

    Sigma = W_B sum_n [E+i eta-(n-phase)hw-Sigma]^-1,
    W_B = Gamma_0 hw/pi.  The symmetric infinite sum is evaluated exactly:
    Sigma = Gamma_0 cot(pi*((E+i eta-Sigma)/hw+phase)).
    Gamma_0 is the zero-field continuum half-width, not a fitted SCBA width.
    """
    energy_mev, hw_mev, phase = np.broadcast_arrays(energy_mev, hw_mev, phase)
    eta = eta_fraction * gamma_mev
    sigma = np.full(energy_mev.shape, -1j * gamma_mev, dtype=complex)
    change = np.inf
    for iteration in range(max_iterations):
        target = gamma_mev / np.tan(np.pi * ((energy_mev + 1j * eta - sigma) / hw_mev + phase))
        updated = 0.6 * sigma + 0.4 * target
        change = float(np.max(np.abs(updated - sigma)) / gamma_mev)
        sigma = updated
        if change < tolerance:
            break
    residual = np.max(np.abs(sigma - gamma_mev / np.tan(
        np.pi * ((energy_mev + 1j * eta - sigma) / hw_mev + phase)))) / gamma_mev
    if residual > 2e-7 or np.max(sigma.imag) > 0:
        raise RuntimeError(f"SCBA did not converge to a retarded solution: {residual:g}")
    return sigma, {"iterations": iteration + 1,
                   "relative_fixed_point_residual": float(residual),
                   "max_imaginary_self_energy_meV": float(np.max(sigma.imag)),
                   "eta_meV": float(eta)}


def _spectral_loop(field, hw_mev, phase, sigma_mev, eta_mev, half_cutoff=40):
    """Leading-in-warping three-step loop of derivation/03, at E=mu, T=0.

    The local intraband vertices have v_(n+1,n)=exp(-i phi)/2 and
    delta_v_(n+2,n)=-(B/10 T)exp(i phi).  Their six closed triangle paths
    are summed explicitly, with the Fermi-sea-subtracted A_a d_b^2 d_c kernel.
    Overall material constants cancel in the common normalization of each
    comparison.  Contact terms are the subleading O(1/n_F) terms omitted in
    the provided semiclassical conduction-band reduction.
    """
    field, hw_mev, phase, sigma_mev = np.broadcast_arrays(field, hw_mev, phase, sigma_mev)
    levels = np.arange(-half_cutoff, half_cutoff + 1)
    propagators = 1 / (1j * eta_mev - (levels[None, :] - phase[:, None]) * hw_mev[:, None]
                       - sigma_mev[:, None])
    spectral = -propagators.imag / np.pi
    dos = hw_mev * np.sum(spectral, axis=1)

    def loop(angle):
        answer = np.zeros(field.shape, dtype=complex)
        for step_ab in (-2, -1, 1, 2):
            for step_bc in (-2, -1, 1, 2):
                step_ca = -step_ab - step_bc
                if sorted((abs(step_ab), abs(step_bc), abs(step_ca))) != [1, 1, 2]:
                    continue
                ia = np.arange(2, len(levels) - 2)
                ib, ic = ia + step_ab, ia + step_ab + step_bc
                valid = (ic >= 0) & (ic < len(levels))
                ia, ib, ic = ia[valid], ib[valid], ic[valid]

                def vertex(step):
                    if abs(step) == 1:
                        return 0.5 * np.exp(-1j * np.sign(step) * angle)
                    return -(field / 10) * np.exp(1j * np.sign(step) * angle)

                product = vertex(-step_ab) * vertex(-step_bc) * vertex(-step_ca)
                answer += product * np.sum(spectral[:, ia] * propagators[:, ib]**2
                                            * propagators[:, ic], axis=1)
        # B is the Landau degeneracy; the second-neighbour vertex supplies
        # the other B in the semiclassical B^-2 loop prefactor.
        return -2 * field * answer.real

    return dos, loop(0.0), loop(np.pi / 6)


def _angular_ladder(n_angles=144):
    """Solve the charge-neutral s-wave scalar-impurity Dirac angular ladder.

    Projecting scalar point disorder onto an unwarped Dirac conduction spinor
    gives K(theta,theta')=[1+cos(theta-theta')]/(2 pi), with eigenvalues
    1, 1/2, 1/2 in l=0,+1,-1 and zero otherwise.  A uniform rank-one projector
    fixes the conserved density mode while solving (I-K)Gamma=source on the
    zero-mean sector.  The pure isotropic s-wave kernel is tested separately.
    """
    angle = np.arange(n_angles) * 2 * np.pi / n_angles
    p0 = np.ones((n_angles, n_angles)) / n_angles
    overlap = (1 + np.cos(angle[:, None] - angle[None, :])) / n_angles
    # Multiple independent right-hand sides, solved together numerically.
    source = np.column_stack((np.cos(angle), np.sin(angle),
                              np.cos(3 * angle), np.sin(3 * angle)))
    dressed = np.linalg.solve(np.eye(n_angles) - overlap + p0, source)
    isotropic = np.linalg.solve(np.eye(n_angles) - p0 + p0, source[:, 2:])
    residual = (np.eye(n_angles) - overlap) @ dressed - source
    harmonics = np.arange(-6, 7)
    fourier = np.exp(-1j * angle[:, None] * harmonics[None, :]) / n_angles
    ladder_fourier = fourier.T @ overlap @ fourier.conj() * n_angles
    l3 = np.where(np.abs(harmonics) == 3)[0]
    source_fourier = fourier.T @ dressed[:, 2:]
    outside = np.abs(harmonics) != 3
    report = {
        "kernel": "[1+cos(theta-theta')]/N from the scalar short-range Dirac spinor overlap",
        "pure_s_wave_kernel": "1/N; l=0 density mode fixed to zero",
        "angle_points": n_angles,
        "relative_equation_residual": float(np.max(np.abs(residual))),
        "l1_vertex_enhancement": float(np.linalg.norm(dressed[:, 0]) / np.linalg.norm(source[:, 0])),
        "l3_vertex_enhancement": float(np.linalg.norm(dressed[:, 2]) / np.linalg.norm(source[:, 2])),
        "l3_kernel_column_max": float(np.max(np.abs(ladder_fourier[:, l3]))),
        "l3_forbidden_harmonic_max": float(np.max(np.abs(source_fourier[outside]))),
        "pure_s_wave_l3_change_max": float(np.max(np.abs(isotropic - source[:, 2:]))),
        "angular_source": "cos(3 phi) and sin(3 phi), solved as independent right-hand sides",
    }
    return angle, source[:, 2:], dressed[:, 2:], report


def build_s4():
    """Return the 10 x 8 inch S4 figure and primary-artifact diagnostics."""
    with np.load(_SRC / "data" / "fig2_alpha_sn_decay_cache.npz") as archive:
        prior = {name: np.array(archive[name]) for name in (
            "invB_env", "env_1", "env_2", "env_sig_full", "env_smooth_R",
            "slope_B1", "slope_B2", "slope_sig_full", "slope_smooth_R",
            "meta_vF", "meta_EF_meV", "meta_eta_meV", "meta_T_base", "meta_F_sdh",
            "meta_mu_b", "meta_sigma_b0", "meta_sha256_generator_script")}
    with np.load(_SRC / "data" / "figS4_scba_vertex_cache.npz") as scba_arch:
        full_scba = {name: np.array(scba_arch[name]) for name in (
            "invB_grid", "osc2_eta", "osc2_scba", "invB_env", "env_1w_scba",
            "env_2w_eta", "env_2w_scba", "s1_fit", "s2_eta_fit", "s2_scba_fit",
            "phi_deg", "sig2_ang_eta", "sig2_ang_scba", "rel_err_3phi_scba")}
    x = np.linspace(float(prior["invB_env"][0]), float(prior["invB_env"][-1]), 241)
    field = 1 / x
    factors = _decay_factors(x)
    slopes = {name: _slope(x, factors[name]) for name in
              ("R_D", "R_T", "K_1", "conversion", "linear", "conductivity", "resistivity")}
    current_ratio = slopes["resistivity"] / slopes["linear"]
    prior_slope1 = float(prior["slope_B1"])
    prior_slope2 = float(prior["slope_B2"])
    prior_slope_smooth = float(prior["slope_smooth_R"])
    prior_slope_sig = float(prior["slope_sig_full"])
    prior_ratio = prior_slope2 / prior_slope1

    # Full p=1 parity quadratures of the manuscript, before Hall conversion.
    # Overall lambda_w G is arbitrary because panel (a) is normalized.
    g = 10.22 * x / (2 * np.pi)
    frequency = float(prior["meta_F_sdh"])
    phase = 2 * np.pi * frequency * x
    # Exact Eq. (3) common-phase p=1 harmonic channels (V_2 < 0 on Dirac surface at zeta < 1)
    chi_o = -g * np.sin(phase)
    chi_e = -(1.0 + 2.0 * g * g) * np.sin(phase)
    coefficient = (chi_o + 1j * chi_e) * factors["conductivity"]
    s, h = _two_carrier_conductivity(field)
    theta = np.arctan2(h, s)
    angular_deg = np.linspace(0, 120, 361)
    rho_map = angular_resistivity(coefficient[:, None], s[:, None], h[:, None],
                                  np.deg2rad(angular_deg)[None, :])["rho2_parallel"]
    rho_map /= np.max(np.abs(rho_map))
    base_coeff = (-g + 1j * (-(1.0 + 2.0 * g * g)))
    sigma_nodes = np.mod((np.angle(base_coeff) + np.pi / 2) / 3, np.pi / 3)
    rho_nodes = np.mod((np.angle(base_coeff) + theta + np.pi / 2) / 3, np.pi / 3)
    root_errors, inversion_errors = [], []
    for index in range(0, len(x), 17):
        if abs(np.sin(phase[index])) < 0.08:
            continue
        co, si, hi, th = coefficient[index], s[index], h[index], theta[index]
        expected_sigma = (np.angle(co) + np.pi / 2) / 3
        expected_rho = expected_sigma + th / 3
        numerical_root = brentq(lambda angle: float(angular_resistivity(
            co, si, hi, angle)["rho2_parallel"]), expected_rho - 0.15, expected_rho + 0.15,
            xtol=1e-14)
        root_errors.append(numerical_root - expected_sigma - th / 3)
        inversion_errors.append(_tensor_check(si, hi, co, np.linspace(0, 2 * np.pi, 37)))

    # Projected SCBA uses the prior microscopic LL data parameters, explicitly
    # distinct from the experimental fit above; no parameters are adjusted.
    v_fermi = float(prior["meta_vF"])
    ef_mev = float(prior["meta_EF_meV"])
    prior_mass = ef_mev * 1e-3 * E_CHARGE / v_fermi**2
    gamma = float(prior["meta_eta_meV"])
    xc = np.linspace(x[0], x[-1], 181)
    bc = 1 / xc
    hw = hbar * E_CHARGE * bc / prior_mass / E_CHARGE * 1e3
    local_phase = np.mod(frequency * xc, 1)
    self_energy, scba_report = _scalar_scba(np.zeros_like(xc), hw, local_phase, gamma)
    eta = scba_report["eta_meV"]
    dos_scba, odd_scba, even_scba = _spectral_loop(bc, hw, local_phase, self_energy, eta)
    dos_const, odd_const, even_const = _spectral_loop(
        bc, hw, local_phase, np.full_like(xc, -1j * gamma, dtype=complex), eta)
    # Actual cutoff and regularization checks, not asserted convergence.
    check_indices = np.arange(0, len(xc), 12)
    _, odd_long, even_long = _spectral_loop(
        bc[check_indices], hw[check_indices], local_phase[check_indices],
        self_energy[check_indices], eta, half_cutoff=64)
    sigma_reg, reg_report = _scalar_scba(
        np.zeros_like(check_indices, dtype=float), hw[check_indices],
        local_phase[check_indices], gamma, eta_fraction=5e-4)
    _, odd_reg, even_reg = _spectral_loop(
        bc[check_indices], hw[check_indices], local_phase[check_indices],
        sigma_reg, reg_report["eta_meV"])
    loop_scale = max(np.max(np.abs(even_scba)), np.max(np.abs(even_const)))
    cutoff_error = max(np.max(np.abs(odd_long - odd_scba[check_indices])),
                       np.max(np.abs(even_long - even_scba[check_indices]))) / loop_scale
    regulator_change = max(np.max(np.abs(odd_reg - odd_scba[check_indices])),
                           np.max(np.abs(even_reg - even_scba[check_indices]))) / loop_scale

    angle, bare, dressed, ladder_report = _angular_ladder()
    # Apply the actually solved angular vertices to a B-dependent source.
    # This checks decay preservation in THIS projected angular model only.
    amplitude_matrix = np.column_stack((factors["resistivity"], factors["resistivity"] * 0.35))
    bare_trace = amplitude_matrix @ bare.T
    dressed_trace = amplitude_matrix @ dressed.T
    bare_envelope = np.sqrt(np.mean(bare_trace**2, axis=1))
    dressed_envelope = np.sqrt(np.mean(dressed_trace**2, axis=1))
    ladder_report.update({
        "bare_decay_slope_T": _slope(x, bare_envelope),
        "dressed_decay_slope_T": _slope(x, dressed_envelope),
        "envelope_ratio_max_deviation": float(np.max(np.abs(dressed_envelope / bare_envelope - 1))),
    })

    style = {"font.family": "STIXGeneral",
             "mathtext.fontset": "stix", "font.size": 9.8, "axes.labelsize": 10.2,
             "axes.titlesize": 10.4, "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
             "legend.fontsize": 8.5, "legend.frameon": False, "axes.linewidth": 0.90,
             "axes.edgecolor": _INK, "text.color": _INK,
             "axes.labelcolor": _INK, "xtick.color": _INK, "ytick.color": _INK,
             "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
             "ytick.right": True, "xtick.major.size": 3.6, "ytick.major.size": 3.6,
             "xtick.major.width": 0.80, "ytick.major.width": 0.80,
             "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
             "xtick.minor.width": 0.60, "ytick.minor.width": 0.60,
             "xtick.major.pad": 3.2, "ytick.major.pad": 3.2,
             "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.subplots_adjust(left=0.085, right=0.975, bottom=0.095, top=0.915,
                            wspace=0.29, hspace=0.44)
        for idx_p, (label, ax) in enumerate(zip("abcd", axes.flat)):
            y_lbl = 1.115 if idx_p < 2 else 1.035
            ax.text(-0.15, y_lbl, f"({label})", transform=ax.transAxes,
                    fontsize=11.2, fontweight="bold", va="bottom", color=_INK)
        ax = axes[0, 0]
        image = ax.pcolormesh(x, angular_deg, rho_map.T, cmap=_HOUSE_DIV_CMAP, vmin=-1, vmax=1,
                             rasterized=True, shading="auto")
        halo_eff = [pe.Stroke(linewidth=2.7, foreground="white"), pe.Normal()]
        for nodes, color, line, lw_n, name in (
            (sigma_nodes, _INK, "--", 1.30, r"$\sigma^{(2)}$ nodes"),
            (rho_nodes, _GREEN, "-", 1.50, r"$\rho^{(2)}$ nodes"),
        ):
            for offset in (0, 60):
                y_node = np.rad2deg(nodes) + offset
                y_node = np.where(np.r_[False, np.abs(np.diff(y_node)) > 25], np.nan, y_node)
                ln_node, = ax.plot(x, y_node, line, color=color, lw=lw_n, zorder=4,
                                   label=name if offset == 0 else None)
                ln_node.set_path_effects(halo_eff)
        ax.set(xlabel=r"$1/B_z$ (T$^{-1}$)", ylabel=r"Current angle $\phi$ (deg)",
               xlim=(x[0], x[-1]), ylim=(0, 120))
        ax.set_title(r"Hall inversion: $\Delta\phi_{\rm node}=\theta_H/3$", loc="left", pad=22)
        ax.set_xticks([0.12, 0.14, 0.16, 0.18, 0.20])
        ax.set_yticks([0, 30, 60, 90, 120])
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005),
                  ncol=2, fontsize=8.5, labelcolor=_INK, handlelength=1.6, columnspacing=1.2)
        # A compact external color key leaves the map's entire field range clear.
        cax = ax.inset_axes([0.0, -0.255, 0.44, 0.032])
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
        colorbar.ax.tick_params(direction="in", labelsize=8.8, length=2.6, width=0.75)
        colorbar.outline.set_linewidth(0.85)
        ax.text(0.49, -0.245, r"$\rho_\parallel^{(2)}/\max|\rho_\parallel^{(2)}|$",
                transform=ax.transAxes, fontsize=9.2, va="center", color=_INK)

        ax = axes[0, 1]
        invB_e = prior["invB_env"]
        ax.semilogy(invB_e, prior["env_sig_full"] / prior["env_sig_full"][0], "d-.",
                    color=_GOLD, ms=3.2, markevery=2, lw=1.45, label=r"Intrinsic $\Delta\sigma_\parallel^{(2)}$")
        ax.semilogy(invB_e, prior["env_smooth_R"] / prior["env_smooth_R"][0], "^:",
                    color=_GREEN, ms=3.5, markevery=(0, 2), mfc="white", mew=0.95,
                    lw=1.45, label=r"Smooth $(\bar{r}^2+\bar{h}^2)^{3/2}$ conv.")
        ax.semilogy(invB_e, prior["env_2"] / prior["env_2"][0], "s--",
                    color=_RED, ms=3.3, markevery=(1, 2), lw=1.55,
                    label=r"Full $\Delta\rho_\parallel^{(2)}$ ($0.62\,\Lambda_B^{(1)}$)")
        ax.semilogy(invB_e, prior["env_1"] / prior["env_1"][0], "o--",
                    color=_BLUE, ms=3.3, markevery=2, mfc="white", mew=0.95,
                    lw=1.45, label=r"Linear SdH $\Delta\rho_{xx}^{(1)}$ ($\Lambda_B^{(1)}$)")
        env_exp_ref = np.exp(-0.58 * prior_slope1 * (x - invB_e[0]))
        ax.semilogy(x, env_exp_ref, ":", color=_INK, lw=1.6,
                    label=r"Exp. $\alpha$-Sn ($0.58\,\Lambda_B^{(1)}$)")
        ax.set(xlabel=r"$1/B_z$ (T$^{-1}$)", ylabel="Normalized envelope",
               xlim=(x[0], x[-1]), ylim=(0.055, 3.3))
        ax.set_xticks([0.12, 0.14, 0.16, 0.18, 0.20])
        ax.tick_params(axis="y", which="minor", direction="in", right=True, length=2.0, width=0.60)
        ax.set_title(r"Decay hierarchy in $\alpha$-Sn(111) ($B_0=9.8$ T)", loc="left", pad=22)
        ax.legend(frameon=False, loc="lower left", ncol=1, fontsize=8.1,
                  labelspacing=0.28, handlelength=1.7)
        ax.text(0.97, 0.94, rf"$\Lambda_B^{{(2)}}/\Lambda_B^{{(1)}}={prior_ratio:.2f}$ (Exp. $0.58$)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.8, color=_INK)

        ax = axes[1, 0]
        # Traces share normalizations across disorder models. The upper pair
        # is offset solely to separate the DOS and nonlinear spectral tests.
        dos_scale = max(np.max(dos_scba), np.max(dos_const))
        ax.plot(xc, dos_const / dos_scale + 1.7, "--", color=_GRAY, lw=1.35,
                label=r"Constant $\Gamma$: DOS")
        ax.plot(xc, dos_scba / dos_scale + 1.7, color=_BLUE, lw=1.55, label="SCBA: DOS")
        ax.plot(xc, even_const / loop_scale, "--", color=_INDIGO, lw=1.35,
                label=r"Constant $\Gamma$: loop")
        ax.plot(xc, even_scba / loop_scale, color=_GREEN, lw=1.55, label="SCBA: loop")
        ax.axhline(1.7, color=_GRID, lw=0.6)
        ax.axhline(0, color=_GRID, lw=0.6)
        ax.text(0.02, 0.82, "DOS + 1.7", transform=ax.transAxes, fontsize=9.0, color=_INK)
        ax.text(0.02, 0.44, r"$\sigma^{(2)}(\phi=30^\circ)$", transform=ax.transAxes, fontsize=9.0, color=_INK)
        ax.set(xlabel=r"$1/B_z$ (T$^{-1}$)", ylabel="Normalized spectral responses",
               xlim=(x[0], x[-1]), ylim=(-1.22, 3.95))
        ax.set_xticks([0.12, 0.14, 0.16, 0.18, 0.20])
        ax.set_yticks([-1, 0, 1, 2, 3])
        ax.set_title(r"SCBA vs. constant-$\Gamma$ spectral comparison", loc="left", pad=7)
        ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.2,
                  handlelength=1.5, columnspacing=0.8, labelspacing=0.2)

        ax = axes[1, 1]
        response = bare[:, 0] + 0.35 * bare[:, 1]
        response_ladder = dressed[:, 0] + 0.35 * dressed[:, 1]
        response /= np.max(np.abs(response))
        response_ladder /= np.max(np.abs(bare[:, 0] + 0.35 * bare[:, 1]))
        ax.plot(np.rad2deg(angle), response, color=_BLUE, lw=1.7, label=r"Bare $3\phi$ source")
        ax.plot(np.rad2deg(angle)[::5], response_ladder[::5], "o", mfc="white",
                mec=_RED, ms=4.2, mew=0.95, label="Solved Bethe–Salpeter ladder")
        ax.axhline(0, color=_GRID, lw=0.6)
        ax.set(xlabel=r"Current angle $\phi$ (deg)", ylabel="Normalized nonlinear vertex",
               xlim=(0, 360), ylim=(-1.22, 1.68))
        ax.set_title("Short-range Bethe–Salpeter angular ladder", loc="left", pad=7)
        ax.set_xticks([0, 60, 120, 180, 240, 300, 360])
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax.text(0.98, 0.94, r"$\mathcal{K}_{\ell,\pm3}=0$",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.8, color=_INK)

    diagnostics = {
        "figure": "S4", "size_inches": [10, 8], "axis_label_font_points": 10,
        "sources": ["manuscript_triangular_nqo.tex: eq:nllk and eq:rho2",
                    "derivation/03_quantum_liouville_and_nonlinear_LK_formula.md",
                    "derivation/04_tensor_conversion_hall_rotation_and_scba.md",
                    "src-code/plot_fig3_ti_phase_exp.py",
                    "src-code/solver_hall_resistivity.py",
                    "src-code/data/fig2_alpha_sn_decay_cache.npz",
                    "src-code/data/figS4_scba_vertex_cache.npz"],
        "hall_inversion": {
            "conductivity_convention": "sigma1=[[S,-H],[H,S]], K=chi_o+i chi_e",
            "field_range_T": [float(field.min()), float(field.max())],
            "max_relative_tensor_inversion_error": float(max(inversion_errors)),
            "max_numerical_node_shift_error_degrees": float(np.rad2deg(max(abs(np.array(root_errors))))),
            "theta_H_degrees_range": [float(np.rad2deg(theta.min())), float(np.rad2deg(theta.max()))],
            "map_frequency_T": frequency,
        },
        "decay": {
            "inverse_field_fit_range_T^-1": [float(x[0]), float(x[-1])],
            "intrinsic_conductivity_slope_T": prior_slope_sig,
            "smooth_conversion_slope_T": prior_slope_smooth,
            "linear_slope_T": prior_slope1,
            "nonlinear_slope_T": prior_slope2,
            "nonlinear_to_linear_slope_ratio": float(prior_ratio),
            "experimental_slope_ratio": 0.58,
            "parameters": {"v_F_m_s": v_fermi, "E_F_meV": ef_mev,
                           "derived_mass_over_me": float(prior_mass / m_e),
                           "Gamma_meV": gamma, "temperature_K": float(prior["meta_T_base"]),
                           "F_T": frequency, "bulk_mobility_m2_Vs": float(prior["meta_mu_b"]),
                           "bulk_sigma0_S": float(prior["meta_sigma_b0"])},
        },
        "scba": {
            "local_ladder_model": "Scalar white-noise self-consistency on an infinite locally equally spaced conduction LL ladder; symmetric cotangent sum",
            "full_2spinor_scba": {
                "s1_scba_slope_T": float(full_scba["s1_fit"]),
                "s2_const_eta_slope_T": float(full_scba["s2_eta_fit"]),
                "s2_scba_slope_T": float(full_scba["s2_scba_fit"]),
                "s2_scba_over_const_eta_ratio": float(full_scba["s2_scba_fit"]) / float(full_scba["s2_eta_fit"]),
                "s2_scba_over_s1_scba_ratio": float(full_scba["s2_scba_fit"]) / float(full_scba["s1_fit"]),
                "rel_err_3phi_scba": float(full_scba["rel_err_3phi_scba"]),
            },
            "Gamma0_meV": gamma, "mass_over_me": float(prior_mass / m_e),
            "temperature_K": 0.0, "F_T": frequency,
            "solver": scba_report,
            "cutoff_check": {"half_cutoffs_compared": [40, 64], "tested_field_points": len(check_indices),
                             "max_loop_change_over_display_scale": float(cutoff_error)},
            "regulator_check": {"eta_over_Gamma_compared": [1e-3, 5e-4],
                                "max_loop_change_over_display_scale": float(regulator_change),
                                "smaller_eta_solver": reg_report},
        },
        "angular_ladder": ladder_report,
    }
    return fig, diagnostics


build_figS4 = build_s4
