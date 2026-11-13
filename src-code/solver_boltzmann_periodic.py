#!/usr/bin/env python3
"""Periodic, full-Lorentz Boltzmann solver for the pure-orbital Dirac band.

The band energy and all first/second derivatives are imported unchanged from
the existing PRL engine.  Two periodic resolvents and their energy derivative
are solved directly.  No DOS multiplier, harmonic response fit, or empirical
magnetic damping is used.  The collision time is constant.

``repository`` uses the engine's epsilon=d-m B, m=+e lambda k cos(3 theta)/hbar
at weak warping.  ``literal_negative_moment`` reverses m in epsilon while
keeping the Berry curvature of the stated Hamiltonian unchanged.

Results are single-surface sheet coefficients, j_u^(2)=sigma_uuu^(2) E_u^2,
in A m / V^2.  Angles label the applied electric field, not open-circuit
current.  The XCN result includes the first-order wavepacket phase measure
and its associated equations of motion, not higher-order wavepacket terms.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path
import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.linalg import lu_factor, lu_solve

_spec = importlib.util.spec_from_file_location(
    "orbital_full_engine", Path(__file__).resolve().parent / "solver_dirac_band_geometry.py")
ENGINE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ENGINE)
E_CHG, HBAR, KB = ENGINE.E_CHG, ENGINE.HBAR, ENGINE.K_B


@functools.lru_cache(maxsize=16)
def angular_grid(ntheta):
    """Uniform periodic nodes and their Fourier differentiation matrix."""
    if ntheta < 12 or ntheta % 6:
        raise ValueError("ntheta must be an even multiple of 3, at least 12")
    theta = 2 * np.pi * np.arange(ntheta) / ntheta
    delta = np.arange(ntheta)[:, None] - np.arange(ntheta)[None, :]
    off = delta != 0
    derivative = np.zeros((ntheta, ntheta))
    derivative[off] = (0.5 * (-1.) ** delta[off]
                       / np.tan(np.pi * delta[off] / ntheta))
    radial = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    # Opposite nodes use exact negation, preserving paired quadrature.
    radial[ntheta // 2:] = -radial[:ntheta // 2]
    return theta, radial, derivative


def energy_nodes(p, energy_order=12):
    """Dimensionless energy nodes weighted by -dF/dy, y=epsilon/mu."""
    thermal = KB * p.get("T", 0.) / p["mu_J"]
    if thermal <= 0:
        return np.array([1.]), np.array([1.])
    # Four panels suffice because this solver integrates only F', not F''.
    edges = np.array([-28., -8., 0., 8., 28.])
    node, weight = np.polynomial.legendre.leggauss(energy_order)
    xx = ((edges[1:] + edges[:-1])[:, None] / 2
          + np.diff(edges)[:, None] * node / 2).ravel()
    ww = (np.diff(edges)[:, None] * weight / 2).ravel()
    fprime = np.exp(-abs(xx)) / (1 + np.exp(-abs(xx))) ** 2
    yy = 1 + thermal * xx
    if np.any(yy <= 0):
        raise ValueError("Thermal quadrature crosses the Dirac point")
    return yy, ww * fprime


def _band(r, radial, field, p, moment_sign):
    """Dimensionless energy, gradient, Hessian at r=k/k0."""
    mu = p["mu_J"]
    k0 = mu / (HBAR * p["vF"])
    kx, ky = k0 * r * radial[:, 0], k0 * r * radial[:, 1]
    full = ENGINE.band_derivatives(kx, ky, field, 0., 1, p)
    if moment_sign != 1:
        bare = ENGINE.band_derivatives(kx, ky, field, 0., 0, p)
        full = tuple(a + moment_sign * (b - a) for a, b in zip(bare, full))
    return full[0] / mu, full[1] * k0 / mu, full[2] * k0 ** 2 / mu


def contour(y, field, p, radial, moment_sign=1):
    """Monotone positive radial solution and analytic energy derivatives."""
    r = np.full(len(radial), y, dtype=float)
    for unused in range(24):
        ee, gg, hh = _band(r, radial, field, p, moment_sign)
        slope = np.einsum("ni,ni->n", gg, radial)
        if np.any(slope <= 0):
            raise ValueError("Nonmonotone energy contour requires multiroot integration")
        step = (ee - y) / slope
        r -= step
        if np.any(r <= 0):
            raise ValueError("Contour root left the positive-radius branch")
        if np.max(abs(step)) < 3e-14:
            break
    else:
        raise RuntimeError("Contour Newton iteration did not converge")
    ee, gg, hh = _band(r, radial, field, p, moment_sign)
    slope = np.einsum("ni,ni->n", gg, radial)
    hradial = np.einsum("nij,nj->ni", hh, radial)
    curvature = np.einsum("ni,ni->n", hradial, radial)
    jac = r / slope
    jac_y = (slope - r * curvature) / slope ** 3
    gradient_y = hradial / slope[:, None]
    return r, gg, gradient_y, jac, jac_y, float(np.max(abs(ee - y)))


def leading_lambda(field, phi_deg, p, model="ordinary"):
    """T=0 exact-in-omega*tau, first-order-in-lambda analytical benchmark."""
    beta = E_CHG * field * p["tau"] * p["vF"] ** 2 / p["mu_J"]
    denominator = (1 + beta ** 2) ** 2 * (1 + 4 * beta ** 2) ** 2
    scale = E_CHG ** 4 * p["tau"] ** 2 * p["lambda_Jm3"] / (16 * np.pi * HBAR ** 4)
    aa = 5 * (1 + 15 * beta ** 2 + 20 * beta ** 4) / denominator
    bb = -10 * beta * (3 + 22 * beta ** 2 + 16 * beta ** 4) / denominator
    if model == "xcn":
        aa *= 6 / 5
        bb *= 6 / 5
    elif model != "ordinary":
        raise ValueError("model must be ordinary or xcn")
    angle = 3 * np.deg2rad(np.asarray(phi_deg))
    return scale * field * (aa * np.cos(angle) + bb * np.sin(angle))


def evaluate(B_T, phi_deg, p=None, ntheta=96, energy_order=12,
             convention="repository", models=("ordinary", "xcn"),
             formulation="adjoint"):
    """Solve both ordinary and XCN periodic kinetic equations at signed B.

    Returns ``ordinary_SI`` / ``xcn_SI`` arrays with the same shape as phi_deg
    and a diagnostic dictionary.  ``p`` follows ENGINE.parameters(); tau is
    used directly, and mc is derived from mu/vF^2 rather than trusted from a
    potentially stale dictionary.  The exact warped contour controls the
    local Lorentz frequency.
    """
    if p is None:
        p = ENGINE.parameters()
    thermal = KB * p.get("T", 0.) / p["mu_J"]
    if formulation not in ("adjoint", "direct"):
        raise ValueError("formulation must be adjoint or direct")
    if formulation == "direct" and thermal <= 0:
        raise ValueError("The direct F'/F'' verification requires T > 0")
    if convention == "repository":
        moment_sign = 1
    elif convention == "literal_negative_moment":
        moment_sign = -1
    else:
        raise ValueError("Unknown orbital-moment convention")
    for model in models:
        if model not in ("ordinary", "xcn"):
            raise ValueError("Unknown model " + model)
    original_shape = np.asarray(phi_deg).shape
    angles = np.deg2rad(np.atleast_1d(phi_deg).ravel())
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    theta, radial, derivative = angular_grid(ntheta)
    sin_alpha = (radial[:, 1, None] * directions[None, :, 0]
                 - radial[:, 0, None] * directions[None, :, 1])
    cosine3 = radial[:, 0] ** 3 - 3 * radial[:, 0] * radial[:, 1] ** 2
    mu, vf, tau = p["mu_J"], p["vF"], p["tau"]
    k0 = mu / (HBAR * vf)
    warp = p["lambda_Jm3"] * k0 ** 3 / mu
    beta = E_CHG * B_T * tau * vf ** 2 / mu
    berry_scale = E_CHG * HBAR * vf ** 2 * B_T / mu ** 2 * warp
    prefactor = -E_CHG ** 3 * tau ** 2 * vf / (2 * np.pi * HBAR ** 2)
    yy, energy_weights = energy_nodes(p, energy_order)
    outputs = {key: np.zeros(len(angles)) for key in models}
    max_root_residual = 0.
    max_equation_residual = 0.
    min_measure = np.inf
    min_radial_slope = np.inf
    identity = np.eye(ntheta)
    for y, weight in zip(yy, energy_weights):
        r, gradient, gradient_y, jac, jac_y, residual = contour(
            y, B_T, p, radial, moment_sign)
        max_root_residual = max(max_root_residual, residual)
        min_radial_slope = min(min_radial_slope, float(np.min(r / jac)))
        projected = gradient @ directions.T
        projected_y = gradient_y @ directions.T
        angle_drift = -sin_alpha / r[:, None]
        warping_square = warp ** 2 * r ** 4 * cosine3 ** 2
        phase = 1 + berry_scale * cosine3 / (1 + warping_square) ** 1.5
        phase_y = (-6 * berry_scale * warp ** 2 * r ** 2 * jac * cosine3 ** 3
                   / (1 + warping_square) ** 2.5)
        min_measure = min(min_measure, float(np.min(phase)))
        for model in models:
            if model == "ordinary":
                inverse_phase = np.ones(ntheta)
                inverse_phase_y = np.zeros(ntheta)
            else:
                if np.any(phase <= 0):
                    raise ValueError("XCN phase-space measure is not positive")
                inverse_phase = 1 / phase
                inverse_phase_y = -phase_y / phase ** 2
            rate = beta * inverse_phase / jac
            rate_y = beta * (inverse_phase_y / jac
                            - inverse_phase * jac_y / jac ** 2)
            source = inverse_phase[:, None] * projected
            source_y = (inverse_phase_y[:, None] * projected
                        + inverse_phase[:, None] * projected_y)
            plus = identity + rate[:, None] * derivative
            plus_lu = lu_factor(plus, check_finite=False)
            aplus = lu_solve(plus_lu, source, check_finite=False)
            if formulation == "adjoint":
                minus = identity - rate[:, None] * derivative
                minus_lu = lu_factor(minus, check_finite=False)
                aminus = lu_solve(minus_lu, source, check_finite=False)
                aminus_theta = derivative @ aminus
                aminus_y = lu_solve(minus_lu,
                    source_y + rate_y[:, None] * aminus_theta,
                    check_finite=False)
                # This adjoint identity uses the exact measure J*D.  The
                # divergence-free electric derivative moves onto the current
                # vertex, eliminating all Fermi second derivatives.
                integrand = (jac[:, None] * aplus
                             * (projected * aminus_y + angle_drift * aminus_theta))
            else:
                # Independent unreduced distribution recursion retains both
                # F' and F''.  energy_weights already contain -F', so the
                # F'' term is multiplied by F''/(-F') here.
                aplus_theta = derivative @ aplus
                aplus_y = lu_solve(plus_lu,
                    source_y - rate_y[:, None] * aplus_theta,
                    check_finite=False)
                fpp_over_minus_fp = np.tanh((y - 1) / (2 * thermal)) / thermal
                rhs2 = inverse_phase[:, None] * (
                    -projected * aplus_y - angle_drift * aplus_theta
                    + projected * aplus * fpp_over_minus_fp)
                distribution2 = lu_solve(plus_lu, rhs2, check_finite=False)
                integrand = jac[:, None] * projected * distribution2
            half = ntheta // 2
            angular_average = np.sum(integrand[:half] + integrand[half:], axis=0) / ntheta
            outputs[model] += prefactor * weight * angular_average
            scale = max(float(np.max(abs(source))), 1e-300)
            max_equation_residual = max(max_equation_residual,
                float(np.max(abs(plus @ aplus - source)) / scale))
            if formulation == "adjoint":
                max_equation_residual = max(max_equation_residual,
                    float(np.max(abs(minus @ aminus - source)) / scale))
    result = {model + "_SI": value.reshape(original_shape)
              for model, value in outputs.items()}
    result["diagnostics"] = dict(
        ntheta=ntheta, energy_order_per_panel=energy_order,
        energy_nodes=len(yy), thermal_weight_sum=float(np.sum(energy_weights)),
        max_contour_energy_relative_residual=max_root_residual,
        max_periodic_equation_relative_residual=max_equation_residual,
        min_XCN_phase_measure=min_measure,
        min_dimensionless_radial_slope=min_radial_slope,
        omega_c_tau_unwarped=float(beta),
        weak_warping_parameter=float(warp),
        mc_unwarped_kg=float(mu / vf ** 2),
        convention=convention,
        formulation=formulation,
        higher_order_wavepacket_terms_included=False,
    )
    return result


def verification_report(p=None):
    """Reproduce independent recursion, convergence, symmetry, and limits.

    This routine only returns evidence; it does not alter or symmetrize any
    response array.  The first-order-lambda comparison intentionally uses a
    much smaller lambda so that its truncation error is separately visible.
    """
    if p is None:
        p = ENGINE.parameters()
    p = dict(p)
    phi = np.array([0., 15., 30., 45., 60., 90.])
    report = {}
    models = ("ordinary", "xcn")

    def relative(a, b):
        return float(np.max(abs(a - b)) / max(np.max(abs(b)), 1e-30))

    refinement = {}
    for field in (.01, 1., 5., 10.):
        base = evaluate(field, phi, p, 96, 12)
        fine = evaluate(field, phi, p, 144, 20)
        refinement[str(field)] = {
            model: relative(base[model + "_SI"], fine[model + "_SI"])
            for model in models}
    report["spectral_and_thermal_refinement_relative_error"] = refinement
    direct = {}
    for field in (.1, 1., 10.):
        adjoint = evaluate(field, phi, p, 96, 24)
        unreduced = evaluate(field, phi, p, 96, 24, formulation="direct")
        direct[str(field)] = {
            model: relative(adjoint[model + "_SI"], unreduced[model + "_SI"])
            for model in models}
    report["direct_Fprime_Fdoubleprime_vs_adjoint_relative_error"] = direct
    pp = dict(p)
    pp["T"] = 0.
    pp["lambda_Jm3"] *= .001
    leading = {}
    for field in (.01, 1., 5.):
        numerical = evaluate(field, phi, pp, 96, 12)
        leading[str(field)] = {
            model: relative(numerical[model + "_SI"],
                            leading_lambda(field, phi, pp, model))
            for model in models}
    report["lambda_over_1000_exact_beta_analytic_relative_error"] = leading
    positive = evaluate(5., phi, p, 144, 20)
    negative = evaluate(-5., phi, p, 144, 20)
    angular = {}
    parity = {}
    for model in models:
        vp, vn = positive[model + "_SI"], negative[model + "_SI"]
        reference = vp[0] * np.cos(3 * np.deg2rad(phi)) + vp[2] * np.sin(3 * np.deg2rad(phi))
        angular[model] = relative(vp, reference)
        parity[model] = dict(
            cosine_B_odd_relative_error=float(abs(vp[0] + vn[0]) / abs(vp[0])),
            sine_B_even_relative_error=float(abs(vp[2] - vn[2]) / abs(vp[2])))
    report["direct_angular_projection_C3_relative_error"] = angular
    report["signed_fields_computed_independently"] = parity
    zero = evaluate(0., phi, p, 96, 16)
    pp = dict(p)
    pp["lambda_Jm3"] = 0.
    inversion = evaluate(5., phi, pp, 96, 16)
    report["Bzero_max_absolute_SI"] = {
        model: float(np.max(abs(zero[model + "_SI"]))) for model in models}
    report["lambda_zero_max_absolute_SI"] = {
        model: float(np.max(abs(inversion[model + "_SI"]))) for model in models}
    pp = dict(p)
    pp["T"] = 0.
    pp["lambda_Jm3"] *= .001
    field = .01
    negative_m = evaluate(field, [0., 30.], pp,
        convention="literal_negative_moment")
    scale = E_CHG ** 4 * pp["tau"] ** 2 * pp["lambda_Jm3"] / (16 * np.pi * HBAR ** 4)
    beta = E_CHG * field * pp["tau"] * pp["vF"] ** 2 / pp["mu_J"]
    report["literal_negative_moment_weak_coefficients"] = {
        model: dict(cosine=float(negative_m[model + "_SI"][0] / (scale * field)),
                    sine_over_omega_tau=float(negative_m[model + "_SI"][1] / (scale * field * beta)))
        for model in models}
    report["passed"] = bool(
        max(v for row in refinement.values() for v in row.values()) < 2e-7
        and max(v for row in direct.values() for v in row.values()) < 2e-7
        and max(v for row in leading.values() for v in row.values()) < 3e-6
        and max(angular.values()) < 1e-10
        and max(v for row in parity.values() for v in row.values()) < 1e-10
        and max(report["Bzero_max_absolute_SI"].values()) < 1e-20
        and max(report["lambda_zero_max_absolute_SI"].values()) < 1e-20)
    return report


if __name__ == "__main__":
    import json
    import sys
    if "--verify" in sys.argv:
        print(json.dumps(verification_report(), indent=2))
        raise SystemExit()
    p = ENGINE.parameters()
    for field in (0.01, 1., 5.):
        out = evaluate(field, [0., 30., 60., 90.], p)
        print(json.dumps({"B_T": field, **{
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in out.items()}}, indent=2))
