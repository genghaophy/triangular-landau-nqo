"""Projected scalar SCBA self-energy and Dirac Bethe-Salpeter angular ladder.

Implements the disorder-theory verification benchmarks accompanying Main Text
Fig. 2(b) and Supplemental Material Sec. S3 C (Fig. S4):
  1. ``solve_scalar_scba_landau``: Exact self-consistent Born approximation (SCBA)
     fixed-point solver on an infinite equally spaced local Landau ladder via
     the analytic cotangent summation Sigma = Gamma_0 cot(pi ((E + i eta - Sigma)/hw + phase)).
  2. ``eval_projected_scba_loop``: Six-path leading-in-warping three-step triangle
     loop evaluated with the SCBA-dressed propagators.
  3. ``solve_dirac_angular_ladder``: Charge-neutral s-wave scalar-impurity Dirac
     Bethe-Salpeter vertex equation demonstrating that the l = 1 transport vertex
     is enhanced by a factor of 2 while the l = 3 trigonal-warping harmonics
     (cos 3 phi, sin 3 phi) receive strictly zero vertex renormalization.
"""

from __future__ import annotations

import numpy as np


def solve_scalar_scba_landau(
    energy_mev: float | np.ndarray,
    hw_mev: float | np.ndarray,
    phase: float | np.ndarray,
    gamma_mev: float,
    eta_fraction: float = 1e-3,
    tolerance: float = 2e-10,
    max_iterations: int = 6000,
) -> tuple[np.ndarray, dict[str, float | int]]:
    r"""Solve the retarded scalar SCBA self-energy on an infinite Landau ladder.

    Solves the exact closed-form infinite-sum fixed-point equation [Ando & Uemura 1974;
    SM Sec. S3 C]:
        Sigma = W_B sum_n [E + i eta - (n - phase) hw - Sigma]^{-1}
              = Gamma_0 cot(pi * ((E + i eta - Sigma) / hw + phase)),
    where ``W_B = Gamma_0 hw / pi`` and ``Gamma_0 = gamma_mev`` is the zero-field
    continuum broadening half-width.
    """
    energy_mev, hw_mev, phase = np.broadcast_arrays(
        np.asarray(energy_mev, dtype=float),
        np.asarray(hw_mev, dtype=float),
        np.asarray(phase, dtype=float),
    )
    if (
        not np.all(np.isfinite(energy_mev))
        or not np.all(np.isfinite(hw_mev))
        or not np.all(np.isfinite(phase))
        or not np.isfinite(gamma_mev)
        or not np.isfinite(eta_fraction)
    ):
        raise ValueError("SCBA inputs must all be finite.")
    if np.any(hw_mev <= 0.0) or gamma_mev <= 0.0 or eta_fraction <= 0.0:
        raise ValueError("Require hw_mev > 0, gamma_mev > 0, and eta_fraction > 0.")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")

    eta = eta_fraction * gamma_mev
    sigma = np.full(energy_mev.shape, -1j * gamma_mev, dtype=np.complex128)
    for iteration in range(max_iterations):
        target = gamma_mev / np.tan(np.pi * ((energy_mev + 1j * eta - sigma) / hw_mev + phase))
        updated = 0.6 * sigma + 0.4 * target
        if not np.all(np.isfinite(updated)):
            raise RuntimeError("SCBA iteration encountered nonfinite values.")
        change = float(np.max(np.abs(updated - sigma)) / gamma_mev)
        sigma = updated
        if change < tolerance:
            break
    residual = float(
        np.max(
            np.abs(
                sigma
                - gamma_mev / np.tan(np.pi * ((energy_mev + 1j * eta - sigma) / hw_mev + phase))
            )
        )
        / gamma_mev
    )
    if (
        not np.isfinite(residual)
        or not np.all(np.isfinite(sigma))
        or residual > 2e-7
        or float(np.max(sigma.imag)) > 0.0
    ):
        raise RuntimeError(f"SCBA did not converge to a retarded solution: residual={residual:g}")
    return sigma, {
        "iterations": iteration + 1,
        "relative_fixed_point_residual": residual,
        "max_imaginary_self_energy_meV": float(np.max(sigma.imag)),
        "eta_meV": float(eta),
    }


def eval_projected_scba_loop(
    field: np.ndarray,
    hw_mev: np.ndarray,
    phase: np.ndarray,
    sigma_mev: np.ndarray,
    eta_mev: float,
    half_cutoff: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the positive-field six-path frozen-vertex triangle loop with SCBA propagators.

    Implements the normalized ``B_z > 0`` projected SCBA benchmark of Main Text Fig. 2(b)
    and SM Sec. S3 C / Fig. S4(c) at E = mu, T = 0, summing the six closed three-step
    Landau-level paths with ``(|da|, |db|, |dc|)`` permuting ``(1, 1, 2)``
    [SM Eqs. (S32)-(S33)]. Uses dimensionless frozen local vertices
    ``v_{n+1,n} = exp(-i phi)/2`` and ``delta v_{n+2,n} = -(B / 10 T) exp(i phi)``
    (overall material constants cancel in normalized comparisons; subleading O(1/n_F)
    contact terms are omitted).

    Parameters
    ----------
    field, hw_mev, phase, sigma_mev : 1D ndarray (broadcastable)
        Positive magnetic fields ``field > 0`` (in Tesla), Landau spacings ``hw_mev > 0``,
        oscillation phase offsets, and retarded SCBA self-energies ``sigma_mev``.
    eta_mev : float
        Positive infinitesimal regularization matching ``solve_scalar_scba_landau``.
    half_cutoff : int, default 40
        Half-width of the symmetric local Landau-level window ``-half_cutoff .. +half_cutoff``.

    Returns
    -------
    dos, loop_phi0, loop_phi30deg : tuple of 1D ndarray
    """
    field, hw_mev, phase, sigma_mev = np.broadcast_arrays(
        np.asarray(field, dtype=float),
        np.asarray(hw_mev, dtype=float),
        np.asarray(phase, dtype=float),
        np.asarray(sigma_mev, dtype=np.complex128),
    )
    if field.ndim != 1:
        raise ValueError(f"eval_projected_scba_loop expects 1D broadcastable arrays, got ndim={field.ndim}")
    if (
        not np.all(np.isfinite(field))
        or not np.all(np.isfinite(hw_mev))
        or not np.all(np.isfinite(phase))
        or not np.all(np.isfinite(sigma_mev))
        or not np.isfinite(eta_mev)
    ):
        raise ValueError("Projected SCBA loop inputs must all be finite.")
    if np.any(field <= 0.0) or np.any(hw_mev <= 0.0) or eta_mev <= 0.0:
        raise ValueError("Projected SCBA benchmark requires positive field > 0, hw_mev > 0, and eta_mev > 0.")
    if half_cutoff < 2:
        raise ValueError(f"half_cutoff must be >= 2 for three-step triangle loops, got {half_cutoff}")
    if np.any(sigma_mev.imag > 0.0):
        raise ValueError("Projected SCBA loop requires retarded self-energies with Im(sigma_mev) <= 0.")
    levels = np.arange(-half_cutoff, half_cutoff + 1)
    propagators = 1.0 / (
        1j * eta_mev - (levels[None, :] - phase[:, None]) * hw_mev[:, None] - sigma_mev[:, None]
    )
    spectral = -propagators.imag / np.pi
    dos = hw_mev * np.sum(spectral, axis=1)

    def _loop(angle: float) -> np.ndarray:
        answer = np.zeros(field.shape, dtype=np.complex128)
        for step_ab in (-2, -1, 1, 2):
            for step_bc in (-2, -1, 1, 2):
                step_ca = -step_ab - step_bc
                if sorted((abs(step_ab), abs(step_bc), abs(step_ca))) != [1, 1, 2]:
                    continue
                ia = np.arange(2, len(levels) - 2)
                ib, ic = ia + step_ab, ia + step_ab + step_bc
                valid = (ic >= 0) & (ic < len(levels))
                ia, ib, ic = ia[valid], ib[valid], ic[valid]

                def _vertex(step: int) -> complex:
                    if abs(step) == 1:
                        return 0.5 * np.exp(-1j * np.sign(step) * angle)
                    return -(field / 10.0) * np.exp(1j * np.sign(step) * angle)

                product = _vertex(-step_ab) * _vertex(-step_bc) * _vertex(-step_ca)
                answer += product * np.sum(
                    spectral[:, ia] * (propagators[:, ib] ** 2) * propagators[:, ic], axis=1
                )
        return -2.0 * field * answer.real

    return dos, _loop(0.0), _loop(np.pi / 6.0)


def solve_dirac_angular_ladder(
    n_angles: int = 144,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int | str]]:
    """Solve the short-range scalar-impurity Dirac Bethe-Salpeter angular ladder [Fig. S4(d)].

    The Dirac spinor overlap kernel ``K(theta, theta') = [1 + cos(theta - theta')] / (2 pi)``
    has eigenvalues ``1`` (l = 0), ``1/2`` (l = +/-1), and strictly ``0`` for all
    ``|l| >= 2``. Consequently, l = 1 linear transport currents are enhanced by a factor of 2,
    while l = 3 nonlinear harmonics (cos 3 phi, sin 3 phi) have unit vertex renormalization.
    """
    angle = np.arange(n_angles) * 2.0 * np.pi / n_angles
    p0 = np.ones((n_angles, n_angles)) / n_angles
    overlap = (1.0 + np.cos(angle[:, None] - angle[None, :])) / n_angles
    source = np.column_stack(
        (np.cos(angle), np.sin(angle), np.cos(3.0 * angle), np.sin(3.0 * angle))
    )
    dressed = np.linalg.solve(np.eye(n_angles) - overlap + p0, source)
    isotropic = np.linalg.solve(np.eye(n_angles) - p0 + p0, source[:, 2:])
    residual = (np.eye(n_angles) - overlap) @ dressed - source

    harmonics = np.arange(-6, 7)
    fourier = np.exp(-1j * angle[:, None] * harmonics[None, :]) / n_angles
    ladder_fourier = fourier.T @ overlap @ fourier.conj() * n_angles
    l3 = np.where(np.abs(harmonics) == 3)[0]
    source_fourier = fourier.T @ dressed[:, 2:]
    outside = np.abs(harmonics) != 3

    report: dict[str, float | int | str] = {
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
