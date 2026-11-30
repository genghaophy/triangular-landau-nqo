"""Canonical Landau-level Hamiltonians for C_{3v} nonlinear quantum oscillations.

Implements the two flagship continuum models analyzed in the manuscript:
  1. Hexagonally warped topological Dirac surface state [Main Text Eq. (8),
     SM Eq. (S59)], realized in alpha-Sn(111) and Bi_2Se_3(111):
         H_B = (Pi^2 / 2m^*) sigma_0 + v_F (Pi_x sigma_y - Pi_y sigma_x)
               + [(lambda_w / 2 hbar^3) (Pi_+^3 + Pi_-^3) + Delta_Z] sigma_z.
  2. Four-band continuum Bernal (AB-stacked) bilayer graphene (BLG)
     [End Matter Eq. (C1), SM Eq. (S73)] in basis (A_1, B_2, A_2, B_1)^T:
         H_BLG^(tau_v) = [[+U_0/2, v_3 pi^dag, 0,         v_F pi    ],
                          [v_3 pi, -U_0/2,     v_F pi^dag, 0        ],
                          [0,      v_F pi,     -U_0/2,     gamma_1  ],
                          [v_F pi^dag, 0,      gamma_1,    +U_0/2   ]],
     where pi = tau_v Pi_x + i Pi_y and tau_v in {+1, -1} labels the K_+/- valleys.

Why paired-multiplet cutoffs matter:
  In finite harmonic-oscillator truncation (nu = 0 .. N_osc - 1), keeping a naive
  rectangular block leaves unpaired UV boundary orbitals (1 in Dirac, 4 in 4-band BLG)
  that generate artificial zero-energy modes (1 in Dirac; 2 zero modes plus 2 isolated
  +/-gamma_1 dimer states in 4-band BLG) inside the physical Landau spectrum. Using
  ``paired_cutoff=True`` removes those exact unpaired UV boundary indices so every kept
  unwarped multiplet closes cleanly; when warping couples across the boundary, low-energy
  eigenvalues converge systematically as ``N_osc`` increases (see SM Subsec. S4 B).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .operators import (
    E_CHARGE,
    HBAR,
    directional_operator,
    kinetic_and_cyclotron_operators,
    project_operator_to_realspace,
)


@dataclass(frozen=True)
class LandauSystem:
    """Diagonalized Landau-level system with consistent cyclotron operators.

    Attributes
    ----------
    evals : ndarray, shape (dim,)
        Sorted Landau-level eigenvalues E_alpha.
    evecs : ndarray, shape (dim, dim), complex128
        Columns are normalized eigenstates |alpha> in the (possibly truncated)
        component-major basis.
    eta_x, eta_y : ndarray, shape (dim, dim), complex128
        Cyclotron coordinate operators in the same basis as ``H``.
    H : ndarray, shape (dim, dim), complex128
        Hamiltonian matrix prior to diagonalization.
    keep : list[int]
        Kept indices inside the full ``(n_internal * n_osc)`` basis.
    n_osc : int
        Oscillator truncation per internal component.
    n_internal : int
        Number of internal spin/sublattice components (2 for Dirac, 4 for BLG).
    sB : int
        Magnetic-field sign (+1 or -1).
    lB : float
        Magnetic length used in ``eta_x`` and ``eta_y``.
    units : str
        Human-readable description of energy and length units.
    params : dict[str, Any]
        Model parameter metadata.
    """

    evals: np.ndarray
    evecs: np.ndarray
    eta_x: np.ndarray
    eta_y: np.ndarray
    H: np.ndarray
    keep: list[int]
    n_osc: int
    n_internal: int
    sB: int
    lB: float
    units: str
    params: dict[str, Any] = field(default_factory=dict)

    def eta_dir(self, phi: float) -> np.ndarray:
        """Cyclotron coordinate eta_parallel(phi) = cos(phi) eta_x + sin(phi) eta_y."""
        return directional_operator(self.eta_x, self.eta_y, phi)

    def eta_eigenbasis(self, phi: float) -> np.ndarray:
        """Matrix elements <alpha | eta_parallel(phi) | beta> in the eigenbasis."""
        eta = self.eta_dir(phi)
        return self.evecs.conj().T @ eta @ self.evecs

    def eigenstate_density(self, state_idx: int, phis: np.ndarray) -> np.ndarray:
        """Real-space probability density |Psi_alpha(r)|^2 in the m = 0 guiding-center sector."""
        psi = self.evecs[:, state_idx]
        return project_operator_to_realspace(
            np.outer(psi, psi.conj()),
            self.keep,
            phis,
            self.n_internal,
            self.n_osc,
        )

    def octupole_moment(self, state_idx: int, phi: float = 0.5 * np.pi) -> float:
        """Static orbital octupole <alpha | eta_parallel(phi)^3 | alpha> [Main Text Eq. (5)]."""
        psi = self.evecs[:, state_idx]
        eta = self.eta_dir(phi)
        eta3 = eta @ eta @ eta
        return float(np.real(psi.conj() @ eta3 @ psi))


def build_warped_dirac_system(
    n_osc: int = 80,
    lam_w: float = 0.025,
    sB: int = +1,
    B: float = 1.0,
    delta_z: float = 0.0,
    inv_mstar: float = 0.0,
    paired_cutoff: bool = True,
) -> LandauSystem:
    """Build and diagonalize the warped Dirac Landau Hamiltonian [Main Text Eq. (8)].

    Uses natural units ``e = hbar = v_F = 1`` with magnetic field magnitude ``B > 0``
    and sign ``sB in {+1, -1}`` (so ``l_B = 1 / sqrt(B)``; setting ``B = 1.0`` gives
    ``l_B = 1.0``).

    Basis order is spin-major: ``(|up, 0>, ..., |up, N-1>, |dn, 0>, ..., |dn, N-1>)``.
    In this basis:
        H_up_dn = -i Pi_-,   H_dn_up = +i Pi_+,
        H_warp  = +0.5 * lam_w * (Pi_+^3 + Pi_-^3) * sigma_z.

    Parameters
    ----------
    n_osc : int, default 80
        Oscillator truncation per spin component.
    lam_w : float, default 0.025
        Hexagonal warping strength in natural units.
    sB : int, default +1
        Sign of perpendicular field B_z (+1 or -1).
    B : float, default 1.0
        Positive magnetic field magnitude |B_z| > 0 in natural units.
    delta_z : float, default 0.0
        Zeeman splitting Delta_Z = g_z mu_B B_z / 2 in natural energy units.
    inv_mstar : float, default 0.0
        Inverse band curvature mass 1 / m^* (particle-hole asymmetry term Pi^2 / 2m^*).
    paired_cutoff : bool, default True
        If True, drop the single unpaired UV boundary spinor component
        (``n_osc - 1`` for sB = +1, ``2*n_osc - 1`` for sB = -1) to eliminate
        the spurious UV zero mode.

    Returns
    -------
    LandauSystem
    """
    if B <= 0.0:
        raise ValueError(f"Magnetic field magnitude B must be > 0, got {B}")
    lB = 1.0 / np.sqrt(B)
    ops = kinetic_and_cyclotron_operators(n_osc, sB=sB, lB=lB)
    Pi_p, Pi_m = ops["Pi_p"], ops["Pi_m"]
    Pi_x, Pi_y = ops["Pi_x"], ops["Pi_y"]
    eta_x_orb, eta_y_orb = ops["eta_x"], ops["eta_y"]

    dim = 2 * n_osc
    H = np.zeros((dim, dim), dtype=np.complex128)
    H[:n_osc, n_osc:] = -1j * Pi_m
    H[n_osc:, :n_osc] = +1j * Pi_p

    Hw_orb = 0.5 * lam_w * (Pi_p @ Pi_p @ Pi_p + Pi_m @ Pi_m @ Pi_m)
    H[:n_osc, :n_osc] += Hw_orb
    H[n_osc:, n_osc:] -= Hw_orb

    if delta_z != 0.0:
        eye_n = np.eye(n_osc, dtype=np.complex128)
        H[:n_osc, :n_osc] += delta_z * eye_n
        H[n_osc:, n_osc:] -= delta_z * eye_n

    if inv_mstar != 0.0:
        # Exact oscillator curvature operator [SM Eq. (S62)]:
        # Pi^2 / (2 m^*) = (|B| / m^*) (n_hat + 1/2), avoiding the boundary truncation
        # defect of squaring projected Pi_x, Pi_y matrices at nu = n_osc - 1.
        H_quad = np.diag((inv_mstar * B) * (np.arange(n_osc, dtype=float) + 0.5)).astype(
            np.complex128
        )
        H[:n_osc, :n_osc] += H_quad
        H[n_osc:, n_osc:] += H_quad

    if paired_cutoff:
        drop = (n_osc - 1) if sB == +1 else (2 * n_osc - 1)
        keep = [i for i in range(dim) if i != drop]
    else:
        keep = list(range(dim))

    zero = np.zeros_like(eta_x_orb)
    eta_x_full = np.block([[eta_x_orb, zero], [zero, eta_x_orb]])
    eta_y_full = np.block([[eta_y_orb, zero], [zero, eta_y_orb]])

    H_red = H[np.ix_(keep, keep)]
    eta_x = eta_x_full[np.ix_(keep, keep)]
    eta_y = eta_y_full[np.ix_(keep, keep)]
    evals, evecs = np.linalg.eigh(H_red)

    return LandauSystem(
        evals=evals,
        evecs=evecs,
        eta_x=eta_x,
        eta_y=eta_y,
        H=H_red,
        keep=keep,
        n_osc=n_osc,
        n_internal=2,
        sB=sB,
        lB=lB,
        units="natural (e = hbar = v_F = 1)",
        params={
            "model": "warped_dirac",
            "n_osc": n_osc,
            "lam_w": lam_w,
            "sB": sB,
            "B": B,
            "delta_z": delta_z,
            "inv_mstar": inv_mstar,
            "paired_cutoff": paired_cutoff,
        },
    )


def blg_4band_k_hamiltonian(
    kx: float,
    ky: float,
    tau_v: int,
    U0: float,
    vF: float = 1.0,
    v3: float = 0.12,
    gamma1: float = 0.40,
) -> np.ndarray:
    """Zero-field 4-band continuum BLG Bloch Hamiltonian in basis (A_1, B_2, A_2, B_1)^T."""
    if tau_v not in (-1, +1):
        raise ValueError(f"tau_v must be +1 or -1, got {tau_v}")
    pi = tau_v * kx + 1j * ky
    pi_dag = tau_v * kx - 1j * ky
    return np.array(
        [
            [0.5 * U0, v3 * pi_dag, 0.0, vF * pi],
            [v3 * pi, -0.5 * U0, vF * pi_dag, 0.0],
            [0.0, vF * pi, -0.5 * U0, gamma1],
            [vF * pi_dag, 0.0, gamma1, 0.5 * U0],
        ],
        dtype=np.complex128,
    )


def _assemble_blg_4band_matrix(
    n_osc: int,
    E0_scale: float,
    v3_scale: float,
    gamma1: float,
    U0: float,
    tau_v: int,
    sB: int,
    lB_eta: float,
    paired_cutoff: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Shared 4-band BLG Landau Hamiltonian builder [End Matter Eq. (C1)].

    Here ``E0_scale = hbar v_F / l_B`` and ``v3_scale = hbar v_3 / l_B`` in the chosen
    energy units, while ``eta_x, eta_y`` are scaled by ``lB_eta`` (set ``lB_eta = 1.0``
    for dimensionless spatial coordinates eta / l_B, or ``lB_eta = 1 / sqrt(|B|)`` in
    natural e = hbar = v_F = 1 units).
    """
    if tau_v not in (-1, +1):
        raise ValueError(f"tau_v must be +1 or -1, got {tau_v}")
    if sB not in (-1, +1):
        raise ValueError(f"sB must be +1 or -1, got {sB}")

    ops = kinetic_and_cyclotron_operators(n_osc, sB=sB, lB=1.0)
    Pi_x, Pi_y = ops["Pi_x"], ops["Pi_y"]
    eta_x_orb = lB_eta * ops["eta_x"]
    eta_y_orb = lB_eta * ops["eta_y"]

    pi_op = tau_v * Pi_x + 1j * Pi_y
    pi_dag = pi_op.conj().T

    Z = np.zeros((n_osc, n_osc), dtype=np.complex128)
    I = np.eye(n_osc, dtype=np.complex128)
    H = np.block(
        [
            [+0.5 * U0 * I, v3_scale * pi_dag, Z, E0_scale * pi_op],
            [v3_scale * pi_op, -0.5 * U0 * I, E0_scale * pi_dag, Z],
            [Z, E0_scale * pi_op, -0.5 * U0 * I, gamma1 * I],
            [E0_scale * pi_dag, Z, gamma1 * I, +0.5 * U0 * I],
        ]
    )

    eye4 = np.eye(4, dtype=np.complex128)
    eta_x_full = np.kron(eye4, eta_x_orb)
    eta_y_full = np.kron(eye4, eta_y_orb)

    dim = 4 * n_osc
    if paired_cutoff:
        # Complete (A1_nu, B2_{nu-2}, A2_{nu-1}, B1_{nu-1}) multiplets (tau_v * sB = +1)
        # or mirror partner (tau_v * sB = -1), leaving 0 spurious UV boundary zero modes.
        if tau_v * sB == +1:
            keep = (
                list(range(0, n_osc))
                + list(range(n_osc, 2 * n_osc - 2))
                + list(range(2 * n_osc, 3 * n_osc - 1))
                + list(range(3 * n_osc, 4 * n_osc - 1))
            )
        else:
            keep = (
                list(range(0, n_osc - 2))
                + list(range(n_osc, 2 * n_osc))
                + list(range(2 * n_osc, 3 * n_osc - 1))
                + list(range(3 * n_osc, 4 * n_osc - 1))
            )
    else:
        keep = list(range(dim))

    return H[np.ix_(keep, keep)], eta_x_full[np.ix_(keep, keep)], eta_y_full[np.ix_(keep, keep)], keep


def build_blg_4band_si(
    n_osc: int = 64,
    v3_ratio: float = 0.12,
    gamma1: float = 0.40,
    U0: float = 0.060,
    B_T: float = 7.41,
    vF: float = 1.0e6,
    tau_v: int = +1,
    sB: int = +1,
    paired_cutoff: bool = True,
) -> LandauSystem:
    """Build 4-band Bernal BLG Landau system in realistic SI/eV parameters [End Matter Eq. (C1)].

    Energies are in **eV** and cyclotron operators ``eta_x, eta_y`` are returned in
    dimensionless magnetic-length units ``eta / l_B`` (matching SM Table S4 and Fig. S8).
    The physical magnetic length in meters is stored in ``system.params["lB_m"]``.
    To convert reduced loop values ``K_red`` from ``eval_sigma2_terms_eigenbasis`` into
    SI 2D sheet conductivity [A * m / V^2] per modeled spin/valley sector, use
    ``nqo_core.quantum_kinetic.reduced_eV_lB_to_si_sigma2(K_red, system.params["lB_m"])``.

    Parameters
    ----------
    n_osc : int, default 64
        Oscillator truncation per sublattice.
    v3_ratio : float, default 0.12
        Trigonal warping velocity ratio v_3 / v_F.
    gamma1 : float, default 0.40
        Interlayer dimer hopping gamma_1 in eV.
    U0 : float, default 0.060
        Interlayer electrostatic gate bias U_0 in eV (breaks inversion P when U_0 != 0).
    B_T : float, default 7.41
        Perpendicular magnetic field magnitude |B_z| in Tesla (> 0).
    vF : float, default 1.0e6
        Intralayer Fermi velocity in m/s.
    tau_v : int, default +1
        Valley index (+1 for K_+, -1 for K_-).
    sB : int, default +1
        Sign of perpendicular field B_z (+1 or -1).
    paired_cutoff : bool, default True
        Use paired-quadruplet cutoff removing all 4 unpaired UV boundary orbitals.

    Returns
    -------
    LandauSystem
    """
    if B_T <= 0.0:
        raise ValueError(f"B_T must be positive, got {B_T}")
    lB_m = float(np.sqrt(HBAR / (E_CHARGE * B_T)))
    E0_eV = float((HBAR * vF / lB_m) / E_CHARGE)
    v3_eV = v3_ratio * E0_eV

    H_red, eta_x, eta_y, keep = _assemble_blg_4band_matrix(
        n_osc=n_osc,
        E0_scale=E0_eV,
        v3_scale=v3_eV,
        gamma1=gamma1,
        U0=U0,
        tau_v=tau_v,
        sB=sB,
        lB_eta=1.0,
        paired_cutoff=paired_cutoff,
    )
    evals, evecs = np.linalg.eigh(H_red)
    return LandauSystem(
        evals=evals,
        evecs=evecs,
        eta_x=eta_x,
        eta_y=eta_y,
        H=H_red,
        keep=keep,
        n_osc=n_osc,
        n_internal=4,
        sB=sB,
        lB=1.0,
        units="energies in eV, eta in units of l_B",
        params={
            "model": "blg_4band_si",
            "n_osc": n_osc,
            "v3_ratio": v3_ratio,
            "gamma1": gamma1,
            "U0": U0,
            "B_T": B_T,
            "vF": vF,
            "lB_m": lB_m,
            "E0_eV": E0_eV,
            "tau_v": tau_v,
            "sB": sB,
            "paired_cutoff": paired_cutoff,
        },
    )


def build_blg_4band_natural(
    n_ll: int = 48,
    B: float = 0.0035,
    tau_v: int = +1,
    U0: float = 0.06,
    vF: float = 1.0,
    v3: float = 0.12,
    gamma1: float = 0.40,
    paired_cutoff: bool = False,
) -> tuple[LandauSystem, np.ndarray, np.ndarray]:
    """Build 4-band Bernal BLG Landau system in e = hbar = v_F = 1 units (energies in eV).

    Matches ``src-code/solver_blg_continuum_landau.py`` (signed ``B != 0`` in eV^2,
    ``l_B = 1 / sqrt(|B|)``) and also returns analytic velocity matrices ``(vx, vy)``.
    """
    if B == 0.0:
        raise ValueError("B must be nonzero")
    sB = +1 if B > 0.0 else -1
    lB = 1.0 / np.sqrt(abs(B))
    E0_scale = vF / lB
    v3_scale = v3 / lB

    H_red, eta_x, eta_y, keep = _assemble_blg_4band_matrix(
        n_osc=n_ll,
        E0_scale=E0_scale,
        v3_scale=v3_scale,
        gamma1=gamma1,
        U0=U0,
        tau_v=tau_v,
        sB=sB,
        lB_eta=lB,
        paired_cutoff=paired_cutoff,
    )
    evals, evecs = np.linalg.eigh(H_red)

    I_ll = np.eye(n_ll, dtype=np.complex128)
    Z_ll = np.zeros((n_ll, n_ll), dtype=np.complex128)
    vx_full = tau_v * np.block(
        [
            [Z_ll, v3 * I_ll, Z_ll, vF * I_ll],
            [v3 * I_ll, Z_ll, vF * I_ll, Z_ll],
            [Z_ll, vF * I_ll, Z_ll, Z_ll],
            [vF * I_ll, Z_ll, Z_ll, Z_ll],
        ]
    )
    vy_full = np.block(
        [
            [Z_ll, -1j * v3 * I_ll, Z_ll, 1j * vF * I_ll],
            [1j * v3 * I_ll, Z_ll, -1j * vF * I_ll, Z_ll],
            [Z_ll, 1j * vF * I_ll, Z_ll, Z_ll],
            [-1j * vF * I_ll, Z_ll, Z_ll, Z_ll],
        ]
    )
    vx = vx_full[np.ix_(keep, keep)]
    vy = vy_full[np.ix_(keep, keep)]

    system = LandauSystem(
        evals=evals,
        evecs=evecs,
        eta_x=eta_x,
        eta_y=eta_y,
        H=H_red,
        keep=keep,
        n_osc=n_ll,
        n_internal=4,
        sB=sB,
        lB=lB,
        units="natural (e = hbar = v_F = 1, energies in eV)",
        params={
            "model": "blg_4band_natural",
            "n_ll": n_ll,
            "B": B,
            "tau_v": tau_v,
            "U0": U0,
            "vF": vF,
            "v3": v3,
            "gamma1": gamma1,
            "paired_cutoff": paired_cutoff,
        },
    )
    return system, vx, vy
