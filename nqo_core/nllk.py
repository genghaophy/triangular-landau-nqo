"""Closed-form Nonlinear Lifshitz-Kosevich (NLLK) formula and Hall-bar inversion.

Implements Main Text Eqs. (6), (7), and (9), and End Matter Table II:
  - Thermal damping factor R_T(x) = x / sinh(x)
  - Closed-form single-pocket NLLK formula for warped Dirac cones
  - Universal broadening washout factor R_wash(tilde_Gamma) and channel ratio
    |Delta chi_o / Delta chi_e| = tilde_Gamma / (1 + 2 tilde_Gamma^2)
  - Exact constant-current C_3 Hall-bar resistivity tensor inversion rotating
    all six angular nodes by Delta phi_node = theta_H / 3 [Main Text Eq. (7)]
"""

from __future__ import annotations

import numpy as np


def lifshitz_kosevich_thermal(x: float | np.ndarray) -> np.ndarray:
    """Lifshitz-Kosevich thermal damping factor R_T(x) = x / sinh(x), with R_T(0) = 1.

    Uses the overflow-free exponential form ``2 |x| exp(-|x|) / (1 - exp(-2|x|))``
    for ``|x| > 1e-5`` and the Taylor series ``1 - x^2 / 6`` near zero, preserving
    ``0 <= R_T(x) <= 1`` for all real inputs (including huge ``|x|``) and propagating
    ``NaN`` cleanly.
    """
    x_arr = np.asarray(x, dtype=float)
    ax = np.abs(x_arr)
    out = np.full_like(x_arr, np.nan, dtype=float)

    small = ax <= 1e-5
    mid = (ax > 1e-5) & (ax < 750.0)
    huge = ax >= 750.0
    if np.any(small):
        xs = ax[small]
        out[small] = 1.0 - (xs * xs) / 6.0
    if np.any(mid):
        xl = ax[mid]
        em = np.exp(-xl)
        out[mid] = (2.0 * xl * em) / (-np.expm1(-2.0 * xl))
    if np.any(huge):
        # For |x| >= 750, 2|x| exp(-|x|) < 1e-322 (exact underflow to 0.0 without 2*|x| overflow).
        out[huge] = 0.0
    return out


def nllk_broadening_ratios(
    tilde_Gamma: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Universal broadening ratios of the single-pocket NLLK formula [Table II, Eq. (6)].

    Parameters
    ----------
    tilde_Gamma : float or ndarray
        Dimensionless Landau broadening tilde_Gamma = Gamma / (hbar |omega_c|).

    Returns
    -------
    R_wash, chi_ratio : tuple of ndarray
        - ``R_wash = g^2 (3 + 4 g^2) / [(1 + g^2)(1 + 4 g^2)]``:
          fractional opposition of cyclotron evolution (Term II-b) against static
          octupole injection (Term II-a) along E || y [SM Eq. (S46)].
        - ``chi_ratio = g / (1 + 2 g^2)``:
          magnitude ratio ``|Delta chi_o / Delta chi_e|`` between the B_z-odd and
          B_z-even oscillation channels [Main Text Eq. (6)].
    """
    g = np.asarray(tilde_Gamma, dtype=float)
    g2 = g * g
    R_wash = g2 * (3.0 + 4.0 * g2) / ((1.0 + g2) * (1.0 + 4.0 * g2))
    chi_ratio = g / (1.0 + 2.0 * g2)
    return R_wash, chi_ratio


def nllk_dirac_dimensionless(
    invB: float | np.ndarray,
    mu: float = float(np.sqrt(80.0)),
    lam_w: float = 2.0e-5,
    temperature: float = 0.0,
    gamma: float = 0.04,
    zeta: float = 0.0,
    phi: float = 0.0,
    pmax: int = 24,
) -> np.ndarray:
    """Closed-form NLLK formula [Main Text Eqs. (6) & (9)] for a linear warped Dirac cone.

    Evaluated in dimensionless units ``e = hbar = v_F = 1`` with zero band curvature
    (``1 / m^* = 0``), where:
        F = mu^2 / 2,   hbar |omega_c| = |B_z| / mu,   gamma_B = 0 (Dirac Berry phase pi),
        V_1 = 1 / 2,    V_2 = -lam_w * |B_z| * (1 - zeta),   zeta = Delta_Z / (hbar omega_c).

    Parameters
    ----------
    invB : float or ndarray
        Signed inverse perpendicular magnetic field 1 / B_z.
    mu : float
        Fermi energy (> 0).
    lam_w : float
        Hexagonal warping parameter lambda_w.
    temperature : float, default 0.0
        Thermal energy k_B T in the same units as ``mu`` and ``gamma``.
    gamma : float, default 0.04
        Constant level broadening half-width Gamma = hbar / (2 tau_q).
    zeta : float, default 0.0
        Zeeman-to-cyclotron ratio g_z m_c / (4 m_e); crossing zeta = 1 flips phase by pi.
    phi : float, default 0.0
        Electric-field angle in radians: ``phi = 0`` is ``E || x`` (``+chi_o``),
        ``phi = pi/6`` is a symmetry-equivalent C_{3v} mirror-normal axis (``+chi_e``),
        and ``phi = pi/2`` is ``E || y`` (``-chi_e``).
    pmax : int, default 24
        Maximum Poisson harmonic index p = 1 .. pmax.

    Returns
    -------
    ndarray
        Oscillatory second-order conductivity Delta sigma_parallel^(2)(1/B_z).
    """
    invB_arr = np.asarray(invB, dtype=float)
    B = 1.0 / invB_arr
    sB = np.sign(B)
    frequency = 0.5 * (mu ** 2)
    hw = np.abs(B) / mu
    g = gamma / hw
    lamT = 2.0 * (np.pi ** 2) * temperature / hw

    value = np.zeros_like(B, dtype=float)
    for p in range(1, pmax + 1):
        # Main Text Eq. (6) + Eq. (9): 6 p V_1^2 V_2 = 6 p (1/4) (-lam_w |B| (1-zeta))
        # divided by l_B^2 = 1/|B| gives -1.5 * B^2 * p * lam_w * (1 - zeta).
        kp = 1.5 * (B ** 2) * p * lam_w * (1.0 - zeta) * g / (
            (hw ** 4) * (1.0 + g * g) * (1.0 + 4.0 * g * g)
        )
        ang = sB * g * np.cos(3.0 * phi) + (1.0 + 2.0 * g * g) * np.sin(3.0 * phi)
        phase = 2.0 * np.pi * p * frequency * np.abs(invB_arr)
        value -= lifshitz_kosevich_thermal(p * lamT) * np.exp(-2.0 * np.pi * p * g) * kp * ang * np.sin(phase)
    return value


def nonlinear_resistivity(
    K: complex | np.ndarray,
    S: float | np.ndarray,
    H: float | np.ndarray,
) -> np.ndarray:
    """Exact second-order C_3 Hall-bar resistivity coefficient R [Main Text Eq. (7)].

    Conventions:
      - Linear conductivity tensor: sigma^(1) = [[S, -H], [H, S]] (z = S + i H).
      - Complex nonlinear current: j_+ = z E_+ + K E_-^2 (K = chi_o + i chi_e).
      - Exact constant-current inversion to O(J^2): E_+^(2) = R J_-^2 with
            R = -K (S + i H) / (S^2 + H^2)^2.
    """
    S_arr = np.asarray(S)
    H_arr = np.asarray(H)
    norm2 = S_arr * S_arr + H_arr * H_arr
    if np.any(norm2 == 0):
        raise ValueError("The linear conductivity must be invertible (S^2 + H^2 > 0).")
    return -np.asarray(K) * (S_arr + 1j * H_arr) / (norm2 ** 2)


def angular_resistivity(
    K: complex | np.ndarray,
    S: float | np.ndarray,
    H: float | np.ndarray,
    phi: float | np.ndarray,
) -> dict[str, np.ndarray]:
    """Linear and quadratic longitudinal/transverse resistivities for current J along phi.

    Implements Main Text Eq. (7): the Hall angle ``theta_H = arctan2(H, S)`` rotates
    all six angular nodes of ``rho2_parallel(phi)`` by ``Delta phi_node = theta_H / 3``
    while preserving both magnetic-field parities.
    """
    S_arr = np.asarray(S)
    H_arr = np.asarray(H)
    norm2 = S_arr ** 2 + H_arr ** 2
    R = nonlinear_resistivity(K, S_arr, H_arr)
    projected = R * np.exp(-3j * np.asarray(phi))
    return {
        "rho1_parallel": S_arr / norm2,
        "rho1_perp": -H_arr / norm2,
        "rho2_parallel": projected.real,
        "rho2_perp": projected.imag,
        "R": R,
        "theta_H": np.arctan2(H_arr, S_arr),
    }


def drude_nonlinear_resistivity(
    K: complex | np.ndarray,
    sigma0: float | np.ndarray,
    beta: float | np.ndarray,
) -> np.ndarray:
    """Specialization of ``nonlinear_resistivity`` to pure Drude conductivity (S + i H = sigma_0 / (1 - i beta))."""
    sigma0_arr = np.asarray(sigma0)
    if np.any(sigma0_arr == 0):
        raise ValueError("sigma0 must be nonzero.")
    beta_arr = np.asarray(beta)
    return -np.asarray(K) * (1.0 + beta_arr * beta_arr) * (1.0 + 1j * beta_arr) / (sigma0_arr ** 3)
