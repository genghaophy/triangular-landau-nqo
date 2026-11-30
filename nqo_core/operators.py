"""Magnetic-field operator algebra, symmetric-gauge wavefunctions, and generalized parity.

This module implements the foundational Landau-level operators used throughout the
manuscript:

    Nonlinear Quantum Oscillations from Triangular Landau Orbits
    H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

Conventions (Main Text, Sec. "Nonlinear conductivity in quantized Landau levels";
Supplemental Material Secs. S1 and S2):
  - Magnetic field is perpendicular to the 2D plane: B = B_z e_z with sign
    s_B = sign(B_z) in {+1, -1} and magnetic length l_B = sqrt(hbar / (e |B_z|)).
  - Kinetic momentum Pi = -i hbar grad + e A satisfies [Pi_x, Pi_y] = -i s_B hbar^2 / l_B^2.
  - Relative cyclotron coordinate eta = -s_B (l_B^2 / hbar) (e_z x Pi), i.e.
      eta_x = +s_B (l_B^2 / hbar) Pi_y,   eta_y = -s_B (l_B^2 / hbar) Pi_x,
    satisfying [eta_x, eta_y] = -i s_B l_B^2 and [eta_a, Pi_b] = +i hbar delta_{ab}.
  - Unless noted otherwise, operators in this module are returned in hbar = 1 units
    with explicit magnetic length ``lB`` (default ``lB = 1.0``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import gammaln

# Exact CODATA 2018 / SI constants (matching manuscript tables and solvers)
E_CHARGE: float = 1.602176634e-19  # C
HBAR: float = 1.054571817e-34      # J * s
K_BOLTZMANN: float = 1.380649e-23  # J / K
M_ELECTRON: float = 9.1093837015e-31  # kg


def fock_ladder(n_osc: int) -> tuple[np.ndarray, np.ndarray]:
    """Build truncated harmonic-oscillator annihilation and creation matrices.

    Parameters
    ----------
    n_osc : int
        Number of oscillator levels ``|0>, |1>, ..., |n_osc - 1>``.

    Returns
    -------
    a, a_dag : tuple of ndarray, shape (n_osc, n_osc)
        Matrices satisfying ``a |nu> = sqrt(nu) |nu - 1>`` and
        ``[a, a_dag] = I`` on the interior subspace ``0 <= nu < n_osc - 1``.
    """
    if n_osc < 2:
        raise ValueError(f"n_osc must be >= 2, got {n_osc}")
    a = np.zeros((n_osc, n_osc), dtype=np.complex128)
    idx = np.arange(n_osc - 1)
    a[idx, idx + 1] = np.sqrt(idx + 1.0)
    return a, a.conj().T


def kinetic_and_cyclotron_operators(
    n_osc: int,
    sB: int = +1,
    lB: float = 1.0,
) -> dict[str, np.ndarray]:
    """Construct magnetic kinetic momentum Pi and cyclotron coordinate eta matrices.

    Implements Main Text (Sec. "Nonlinear conductivity in quantized Landau levels")
    and SM Eqs. (S1)-(S2) in hbar = 1 units:
      - For s_B = +1: Pi_- = (sqrt(2) / l_B) a,     Pi_+ = (sqrt(2) / l_B) a_dag
      - For s_B = -1: Pi_+ = (sqrt(2) / l_B) a,     Pi_- = (sqrt(2) / l_B) a_dag
      - Pi_x = (Pi_+ + Pi_-) / 2,                   Pi_y = -i (Pi_+ - Pi_-) / 2
      - eta_x = +s_B l_B^2 Pi_y,                    eta_y = -s_B l_B^2 Pi_x

    On the finite ``n_osc`` basis, the commutator satisfies
    ``[Pi_x, Pi_y] = -i (s_B / l_B^2) (I - n_osc |n_osc - 1><n_osc - 1|)``,
    i.e., the continuum algebra holds on the interior subspace ``0 <= nu < n_osc - 1``.

    Parameters
    ----------
    n_osc : int
        Harmonic-oscillator basis truncation.
    sB : int, default +1
        Sign of the perpendicular magnetic field B_z (+1 or -1).
    lB : float, default 1.0
        Magnetic length l_B > 0 in the chosen length units.

    Returns
    -------
    dict[str, ndarray]
        Dictionary with keys ``a``, ``ad``, ``Pi_p``, ``Pi_m``, ``Pi_x``,
        ``Pi_y``, ``eta_x``, and ``eta_y`` (all shape ``(n_osc, n_osc)``).
    """
    if sB not in (-1, +1):
        raise ValueError(f"sB must be +1 or -1, got {sB}")
    if lB <= 0.0:
        raise ValueError(f"lB must be positive, got {lB}")

    a, ad = fock_ladder(n_osc)
    scale_pi = np.sqrt(2.0) / lB
    if sB == +1:
        Pi_m = scale_pi * a
        Pi_p = scale_pi * ad
    else:
        Pi_p = scale_pi * a
        Pi_m = scale_pi * ad

    Pi_x = 0.5 * (Pi_p + Pi_m)
    Pi_y = -0.5j * (Pi_p - Pi_m)
    eta_x = (+sB * (lB ** 2)) * Pi_y
    eta_y = (-sB * (lB ** 2)) * Pi_x
    return {
        "a": a,
        "ad": ad,
        "Pi_p": Pi_p,
        "Pi_m": Pi_m,
        "Pi_x": Pi_x,
        "Pi_y": Pi_y,
        "eta_x": eta_x,
        "eta_y": eta_y,
    }


def directional_operator(op_x: np.ndarray, op_y: np.ndarray, phi: float) -> np.ndarray:
    """Project a 2D vector operator onto electric-field direction e_phi = (cos phi, sin phi)."""
    return np.cos(phi) * op_x + np.sin(phi) * op_y


def symmetric_gauge_basis(
    X: np.ndarray,
    Y: np.ndarray,
    n_osc: int,
    sB: int = +1,
    lB: float = 1.0,
) -> np.ndarray:
    """Evaluate symmetric-gauge m = 0 oscillator wavefunctions phi_nu^(sB)(x, y) [SM Eq. (S24)].

    In polar coordinates (r, theta_r) around the guiding center R = 0,
        phi_nu^(sB)(r, theta_r) = i^nu exp(i s_B nu theta_r) R_nu(r / l_B) / l_B,
        R_nu(rho) = (2 pi nu!)^(-1/2) (rho / sqrt(2))^nu exp(-rho^2 / 4).

    Log-gamma evaluation avoids floating-point overflow for large n_osc.

    Parameters
    ----------
    X, Y : ndarray
        2D coordinate grids of identical shape in the same length units as ``lB``.
    n_osc : int
        Number of oscillator states nu = 0 .. n_osc - 1.
    sB : int, default +1
        Magnetic-field sign (+1 or -1).
    lB : float, default 1.0
        Magnetic length.

    Returns
    -------
    phis : ndarray, shape (n_osc, *X.shape), complex128
        Normalized real-space oscillator wavefunctions.
    """
    if sB not in (-1, +1):
        raise ValueError(f"sB must be +1 or -1, got {sB}")
    if lB <= 0.0:
        raise ValueError(f"lB must be positive, got {lB}")

    rho = np.hypot(X, Y) / lB
    th = np.arctan2(Y, X)
    rho2 = rho * rho
    phis = np.zeros((n_osc,) + X.shape, dtype=np.complex128)
    inv_lB = 1.0 / lB
    for nu in range(n_osc):
        if nu == 0:
            R_nu = np.exp(-0.25 * rho2) / np.sqrt(2.0 * np.pi)
        else:
            log_R = (
                -0.5 * np.log(2.0 * np.pi)
                - 0.5 * gammaln(nu + 1.0)
                + nu * np.log(np.maximum(rho, 1e-30) / np.sqrt(2.0))
                - 0.25 * rho2
            )
            R_nu = np.exp(log_R)
        phis[nu] = (1j ** nu) * np.exp(1j * sB * nu * th) * (R_nu * inv_lB)
    return phis


def project_operator_to_realspace(
    O_red: np.ndarray,
    keep: Sequence[int],
    phis: np.ndarray,
    n_internal: int,
    n_osc: int,
) -> np.ndarray:
    """Project a reduced (spin/sublattice x oscillator) density operator onto real space.

    Traces over the ``n_internal`` internal components (e.g., 2 spin states for
    warped Dirac or 4 sublattices for Bernal BLG) and evaluates:
        rho(x, y) = sum_{mu, nu} O_orb[mu, nu] phi_mu(x, y) phi_nu^*(x, y).
    """
    dim = n_internal * n_osc
    O_full = np.zeros((dim, dim), dtype=np.complex128)
    O_full[np.ix_(keep, keep)] = O_red
    O_orb = sum(
        O_full[s * n_osc : (s + 1) * n_osc, s * n_osc : (s + 1) * n_osc]
        for s in range(n_internal)
    )
    return np.einsum("mn,mxy,nxy->xy", O_orb, phis, phis.conj(), optimize=True).real


def oscillator_parity_operator(
    n_osc: int,
    n_internal: int = 1,
    keep: Sequence[int] | None = None,
) -> np.ndarray:
    """Construct the oscillator parity operator I_{n_internal} (x) (-1)^n_hat.

    Acts as in-plane C_{2z} on the cyclotron coordinates:
        (-1)^n_hat eta_parallel (-1)^n_hat = -eta_parallel.
    """
    parity_orb = np.diag((-1.0) ** np.arange(n_osc)).astype(np.complex128)
    P_full = np.kron(np.eye(n_internal, dtype=np.complex128), parity_orb)
    if keep is not None:
        return P_full[np.ix_(keep, keep)]
    return P_full


def check_generalized_parity(
    H: np.ndarray,
    eta_op: np.ndarray,
    U_internal: np.ndarray,
    n_osc: int,
    keep: Sequence[int] | None = None,
    tol: float = 1e-11,
) -> dict[str, float | bool]:
    """Test whether P_tilde = U_internal (x) (-1)^n_hat forbids sigma_parallel^(2) [Table I].

    Any involutory operator P_tilde = U (-1)^n_hat (U^2 = I, [U, eta_parallel] = 0)
    commuting with H_B flips every cubic eta_parallel trace by (-1)^3 = -1 and forces
    sigma_parallel^(2) = 0 identically (Main Text Sec. "Parity selection rule";
    SM Sec. S2, Eq. (S22)).

    Parameters
    ----------
    H : ndarray
        Landau-level Hamiltonian matrix (possibly truncated via ``keep``).
    eta_op : ndarray
        Cyclotron coordinate matrix eta_parallel in the same basis as ``H``.
    U_internal : ndarray, shape (n_internal, n_internal)
        Internal unitary involution acting on spin/sublattice/valley degrees of freedom.
    n_osc : int
        Oscillator truncation per internal component.
    keep : sequence of int, optional
        Kept basis indices if ``H`` uses a paired-multiplet cutoff.
    tol : float, default 1e-11
        Relative Frobenius tolerance for symmetry satisfaction.

    Returns
    -------
    dict
        ``comm_H_rel``, ``anticomm_eta_rel``, ``involution_err``, and
        ``forbids_sigma2`` (True iff all three residuals are below ``tol``).
    """
    parity_orb = np.diag((-1.0) ** np.arange(n_osc)).astype(np.complex128)
    P_full = np.kron(np.asarray(U_internal, dtype=np.complex128), parity_orb)
    P_tilde = P_full[np.ix_(keep, keep)] if keep is not None else P_full

    norm_H = max(float(np.linalg.norm(H)), 1e-30)
    norm_eta = max(float(np.linalg.norm(eta_op)), 1e-30)
    comm_H_rel = float(np.linalg.norm(P_tilde @ H - H @ P_tilde) / norm_H)
    anticomm_eta_rel = float(np.linalg.norm(P_tilde @ eta_op + eta_op @ P_tilde) / norm_eta)
    involution_err = float(np.linalg.norm(P_tilde @ P_tilde - np.eye(P_tilde.shape[0])))

    return {
        "comm_H_rel": comm_H_rel,
        "anticomm_eta_rel": anticomm_eta_rel,
        "involution_err": involution_err,
        "forbids_sigma2": bool(
            comm_H_rel < tol and anticomm_eta_rel < tol and involution_err < tol
        ),
    }
