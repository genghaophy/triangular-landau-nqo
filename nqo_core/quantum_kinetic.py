"""Length-gauge quantum kinetic engine for nonlinear quantum oscillations (NQOs).

Implements the exact microscopic transport equations of:

    Nonlinear Quantum Oscillations from Triangular Landau Orbits
    H. Geng, G. Y. Qi, K. X. Jia, L. Sheng, and D. Y. Xing

Equation map:
  - Main Text Eq. (1): Stationary length-gauge quantum kinetic equation
        [H_B + F eta_parallel, rho_F] - 2 i Gamma (rho_F - rho_inj) = 0,
    where F = e E_parallel and Gamma = hbar / (2 tau_q).
  - Main Text Eq. (2): Exact guiding-center master identity
        j_parallel = (e / (2 pi l_B^2 tau_q)) (<eta_parallel>_inj - <eta_parallel>_F).
  - End Matter Eq. (A1): Linear Kubo-Greenwood / guiding-center diffusion limit
        sigma_parallel^(1) = (e^2 / (2 pi l_B^2 tau_q)) int dE (-f_0')
                             [Tr(eta^2 A_0) - (Gamma/pi) Tr(eta G_0^r eta G_0^a)].
  - Main Text Eq. (3) & SM Eqs. (S11)-(S18), (S38)-(S40): Exact second-order
    decomposition into orbital deformation (Term I), static-octupole local
    injection (Term II-a), and steady-state cyclotron circulation (Term II-b):
        sigma_parallel^(2) = sigma_I + sigma_{II-a} + sigma_{II-b},
    equivalent to the compact three-step electric-dipole loop ``dipole_loop_sigma2``.
  - End Matter Appendix B (Fig. 4) & SM Fig. S8: Real-space local-filling kernel
    delta rho_{inj,sym}^(2) vs steady-state kernel delta rho_F^(2).
  - End Matter Table II & SM Table S4: Joint harmonic + linear-drift regression
    over an E_n-centered Landau cell.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .operators import E_CHARGE, HBAR, project_operator_to_realspace


def reduced_eV_lB_to_si_sigma2(
    K_red: float | np.ndarray,
    lB_m: float,
) -> float | np.ndarray:
    """Convert reduced (eV, eta/l_B) Eq. (3) output to SI 2D sheet conductivity [A m / V^2].

    When ``eval_sigma2_terms_eigenbasis`` is evaluated on a system whose energies and
    broadening are in **eV** and whose cyclotron coordinates are dimensionless
    ``eta / l_B`` (such as ``build_blg_4band_si``), the returned reduced quantity
    ``K_red`` has units ``eV^-1``. Multiplying by
        e^3 * l_B / (2 pi * hbar * J_per_eV) = e^2 * l_B / (2 pi * hbar)
    restores the exact SI sheet conductivity [A * m / V^2] per modeled spin/valley
    sector (before summing over spin/valley degeneracies).
    """
    if not np.isfinite(lB_m) or lB_m <= 0.0:
        raise ValueError(f"lB_m must be finite and positive, got {lB_m}")
    # Since J_per_eV = E_CHARGE [J / eV], e^3 / J_per_eV simplifies to e^2.
    factor = (E_CHARGE ** 2 * lB_m) / (2.0 * np.pi * HBAR)
    out = factor * np.asarray(K_red, dtype=float)
    return float(out) if np.ndim(K_red) == 0 else out


def _fermi_dirac(x: np.ndarray) -> np.ndarray:
    """Overflow-safe Fermi-Dirac function 1 / (exp(x) + 1)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0.0
    ez_pos = np.exp(-x[pos])
    out[pos] = ez_pos / (1.0 + ez_pos)
    ez_neg = np.exp(x[~pos])
    out[~pos] = 1.0 / (1.0 + ez_neg)
    return out


def _composite_thermal_quadrature(
    E_min: float,
    E_max: float,
    centers: Sequence[float],
    T: float,
    n_quad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre grid resolving every shifted Fermi edge at arbitrary low T.

    Clusters nearby Fermi-edge centers ``E_c in {mu} U {mu + E_field * eta_k}`` within
    ``6 T`` (avoiding redundant sliver panels when ``T`` is moderate) while preserving
    dedicated high-order panels around every isolated Fermi step when ``T`` is small.
    """
    if E_max <= E_min:
        raise ValueError(f"Require E_max > E_min, got [{E_min}, {E_max}]")
    if n_quad < 16:
        raise ValueError(f"n_quad must be >= 16, got {n_quad}")

    # Single-linkage cluster Fermi-edge centers separated by <= 6*T
    sorted_c = sorted(float(c) for c in centers)
    clusters: list[tuple[float, float]] = []
    for c in sorted_c:
        if not clusters or c - clusters[-1][1] > 6.0 * T:
            clusters.append((c, c))
        else:
            clusters[-1] = (clusters[-1][0], c)

    # Place nested thermal transition breakpoints around each cluster
    raw_breaks = [E_min, E_max]
    for c_lo, c_hi in clusters:
        c_mid = 0.5 * (c_lo + c_hi)
        pts = (
            c_lo - 32.0 * T,
            c_lo - 12.0 * T,
            c_lo,
            c_mid,
            c_hi,
            c_hi + 12.0 * T,
            c_hi + 32.0 * T,
        )
        for pt in pts:
            if E_min < pt < E_max:
                raw_breaks.append(pt)
    raw_breaks.sort()

    tol_merge = max(1e-12 * max(1.0, abs(E_max - E_min)), 1e-6 * T)
    merged = [raw_breaks[0]]
    for b in raw_breaks[1:]:
        if b - merged[-1] > tol_merge:
            merged.append(b)
    if merged[-1] < E_max:
        merged[-1] = E_max

    panels = [(a, b) for a, b in zip(merged[:-1], merged[1:]) if b > a]
    n_per = max(16, int(np.ceil(n_quad / max(len(panels), 1))))
    base_nodes, base_weights = np.polynomial.legendre.leggauss(n_per)

    E_chunks = []
    w_chunks = []
    for a, b in panels:
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        E_chunks.append(half * base_nodes + mid)
        w_chunks.append(half * base_weights)
    return np.concatenate(E_chunks), np.concatenate(w_chunks)


def eval_length_gauge_master_current(
    H: np.ndarray,
    eta_op: np.ndarray,
    E_field: float,
    mu: float,
    Gamma: float,
    T: float,
    E_min: float | None = None,
    E_max: float | None = None,
    n_quad: int = 256,
    B_abs: float = 1.0,
) -> dict[str, float]:
    """Direct nonperturbative evaluation of Main Text Eqs. (1)-(2) at finite electric field.

    Diagonalizes ``H_LG = H + E_field * eta_op`` (in e = hbar = 1 units) and integrates:
        rho_F     = (Gamma / pi) int dE G_F^r(E) f_0(E - E_field * eta_op) G_F^a(E),
        <eta>_inj = int dE Tr[eta A_F(E) f_0(E - E_field * eta_op)],
        <eta>_F   = Tr[eta rho_F],
        j_parallel = (|B| / (2 pi)) * (2 Gamma) * (<eta>_inj - <eta>_F).

    Because equilibrium ``f_0(E)`` cancels identically between ``<eta>_inj`` and
    ``<eta>_F``, this function subtracts ``f_0(E)`` inside the integrand and uses
    composite Gauss-Legendre panels anchored around the thermal step at ``mu`` and
    ``mu +/- |E_field| max(|eta|)``, remaining accurate even at very low ``T``.

    Useful for first-principles Physical TDD checks: since
    ``j_parallel(E) = sigma^(1) E + sigma^(2) E^2 + ...``, evaluating
    ``(1/2) d^2 j_parallel / dE^2 |_{E=0}`` directly recovers Eq. (3) without
    invoking any perturbative algebra.
    """
    if T <= 0.0:
        raise ValueError("Nonperturbative thermal evaluation requires T > 0.")
    if Gamma <= 0.0:
        raise ValueError(f"Gamma must be positive, got {Gamma}")

    H_lg = H + E_field * eta_op
    evals_lg, U_lg = np.linalg.eigh(H_lg)

    # Spectral decomposition of eta_op to evaluate the matrix function f_0(E - F * eta)
    eta_vals, W_eta = np.linalg.eigh(eta_op)
    eta_lg = U_lg.conj().T @ eta_op @ U_lg
    # Overlap M_{alpha, k} = <alpha_LG | k_eta>
    M = U_lg.conj().T @ W_eta

    shift_span = abs(E_field) * float(np.max(np.abs(eta_vals)))
    auto_half = shift_span + 36.0 * T
    lo = (mu - auto_half) if E_min is None else float(E_min)
    hi = (mu + auto_half) if E_max is None else float(E_max)
    edge_centers = [mu] + [float(mu + E_field * ev) for ev in eta_vals]
    E_grid, w_grid = _composite_thermal_quadrature(lo, hi, edge_centers, T, n_quad)

    eta_inj = 0.0
    eta_F = 0.0
    for E_val, w_val in zip(E_grid, w_grid):
        # Subtract equilibrium f_0(E) which cancels identically in <eta>_inj - <eta>_F
        df_k = _fermi_dirac((E_val - E_field * eta_vals - mu) / T) - _fermi_dirac((E_val - mu) / T)
        if np.max(np.abs(df_k)) < 1e-16:
            continue
        Gr = 1.0 / (E_val - evals_lg + 1j * Gamma)
        Ga = Gr.conj()
        A_diag = (Gamma / np.pi) * (Gr * Ga).real

        # f_mat_lg = M diag(df_k) M^dag in the H_LG eigenbasis
        f_lg = (M * df_k[None, :]) @ M.conj().T
        # <eta>_inj = Tr[eta_lg A_diag f_lg]
        eta_inj += w_val * float(np.real(np.sum((eta_lg * A_diag[None, :]) * f_lg.T)))
        # <eta>_F = (Gamma / pi) Tr[eta_lg Gr f_lg Ga] = (Gamma/pi) sum_{ab} (Ga_a eta_ab Gr_b) f_ba
        eta_F += w_val * (Gamma / np.pi) * float(
            np.real(np.sum((Ga[:, None] * eta_lg * Gr[None, :]) * f_lg.T))
        )

    pref = (abs(B_abs) / (2.0 * np.pi)) * (2.0 * Gamma)
    j_par = pref * (eta_inj - eta_F)
    return {"j_par": j_par, "eta_inj": eta_inj, "eta_F": eta_F}


def eval_sigma1_kubo_ando(
    evals: np.ndarray,
    evecs: np.ndarray,
    eta_op: np.ndarray,
    E_arr: np.ndarray,
    Gamma: float,
    B_abs: float = 1.0,
) -> np.ndarray:
    """Evaluate T = 0 linear conductivity via the guiding-center identity [End Matter Eq. (A1)].

    Computes (in e = hbar = 1 units, with 1 / tau_q = 2 Gamma):
        sigma_parallel^(1)(E) = (|B_z| / (2 pi)) * (2 Gamma) *
            [Tr(eta^2 A_0(E)) - (Gamma / pi) Tr(eta G_0^r(E) eta G_0^a(E))].
    """
    X = evecs.conj().T @ eta_op @ evecs
    X2_diag = np.einsum("ij,ji->i", X, X).real
    X_abs2 = np.abs(X) ** 2

    E_vec = np.atleast_1d(np.asarray(E_arr, dtype=float))
    out = np.empty(E_vec.shape, dtype=float)
    pref = (abs(B_abs) / (2.0 * np.pi)) * (2.0 * Gamma)
    for idx, E in enumerate(E_vec):
        Gr = 1.0 / (E - evals + 1j * Gamma)
        Ga = Gr.conj()
        A = (Gamma / np.pi) * (Gr * Ga).real
        tr_inj = float(np.dot(A, X2_diag))
        tr_cyc = (Gamma / np.pi) * float(np.real(np.dot(Ga, X_abs2 @ Gr)))
        out[idx] = pref * (tr_inj - tr_cyc)
    return out


def eval_sigma2_terms_eigenbasis(
    evals: np.ndarray,
    evecs: np.ndarray,
    eta_op: np.ndarray,
    E_arr: np.ndarray,
    Gamma: float,
) -> dict[str, np.ndarray | float]:
    """Evaluate Term I, Term II-a, Term II-b, and Total of Main Text Eq. (3) at T = 0.

    Returns the four energy-resolved kernels across ``E_arr`` (stripping the areal
    degeneracy prefactor ``e^3 / (2 pi l_B^2)`` with ``hbar = 1``; multiply by
    ``|B_z| / (2 pi)`` to match ``dipole_loop_sigma2``):

      - ``term_I``   [SM Eq. (S38)]: Orbital deformation d sigma^(1)[H_B + e E eta] / dE|_0.
      - ``term_IIa`` [SM Eq. (S39)]: Static-octupole injection Gamma * sum_a A'_a <eta^3>_a.
      - ``term_IIb`` [SM Eq. (S40)]: Steady-state cyclotron circulation.
      - ``total``    [SM Eq. (S14)]: Reduced single-trace total; algebraically satisfies
        ``term_I + term_IIa + term_IIb == total`` up to floating-point roundoff
        (reported directly via ``max_identity_err``).
    """
    X = evecs.conj().T @ eta_op @ evecs
    X2 = X @ X
    X3_diag = np.einsum("ij,ji->i", X, X2).real
    dE_mat = evals[:, None] - evals[None, :]
    V = 1j * dE_mat * X
    W_IIb = X * (X2.T)

    E_vec = np.atleast_1d(np.asarray(E_arr, dtype=float))
    nE = len(E_vec)
    S_I = np.zeros(nE, dtype=float)
    S_IIa = np.zeros(nE, dtype=float)
    S_IIb = np.zeros(nE, dtype=float)
    S_Q = np.zeros(nE, dtype=float)

    for idx, E in enumerate(E_vec):
        z = (E - evals) + 1j * Gamma
        Gr = 1.0 / z
        Ga = Gr.conj()
        A = (Gamma / np.pi) * (Gr * Ga).real
        dA = -(2.0 * Gamma / np.pi) * (E - evals) / (((E - evals) ** 2 + Gamma ** 2) ** 2)

        M1 = (V * Gr[None, :]) @ (X * Gr[None, :])
        diag_I = np.einsum("ac,ca->a", M1, V)
        S_I[idx] = -2.0 * np.imag(np.dot(A, diag_I))

        S_IIa[idx] = Gamma * np.dot(dA, X3_diag)

        Gr2 = Gr * Gr
        Ga2 = Ga * Ga
        val_IIb = np.dot(Ga, W_IIb @ Gr2) + np.dot(Ga2, W_IIb @ Gr)
        S_IIb[idx] = (Gamma ** 2 / np.pi) * np.real(val_IIb)

        t1 = np.dot(Ga, np.einsum("ac,ca->a", M1, X))
        t2 = np.dot(Ga, (V * (X2.T)) @ Gr2)
        S_Q[idx] = -(2.0 * Gamma / np.pi) * np.real(t1 - 0.5 * t2)

    max_err = float(np.max(np.abs((S_I + S_IIa + S_IIb) - S_Q)))
    return {
        "term_I": S_I,
        "term_IIa": S_IIa,
        "term_IIb": S_IIb,
        "total": S_Q,
        "max_identity_err": max_err,
    }


def dipole_loop_sigma2(
    evals: np.ndarray,
    eta_eig: np.ndarray,
    B: float,
    energies: float | np.ndarray,
    Gamma: float,
) -> float | np.ndarray:
    """Compact three-step electric-dipole loop for Main Text Eq. (3) [SM Eqs. (S16)-(S18)].

    Evaluates the full T = 0 second-order longitudinal conductivity kernel including
    the Landau degeneracy prefactor ``|B| / (2 pi)`` (e = hbar = 1 units), summing
    over all eigenstates ``alpha, beta, gamma`` in the finite Landau basis with no
    intraband projection or symmetry pre-filtering.

    Algebraically identical to ``(|B| / (2 pi)) * eval_sigma2_terms_eigenbasis(...)["total"]``
    to machine precision (~1e-16).

    Parameters
    ----------
    evals : ndarray, shape (dim,)
        Landau-level eigenvalues.
    eta_eig : ndarray, shape (dim, dim)
        Cyclotron coordinate matrix ``U^dag eta_parallel U`` in the eigenbasis.
    B : float
        Signed or unsigned magnetic field (only ``|B|`` enters the areal degeneracy).
    energies : float or 1D ndarray
        Single Fermi energy or array of quadrature energy nodes.
    Gamma : float
        Level broadening half-width Gamma = hbar / (2 tau_q) > 0.

    Returns
    -------
    float or ndarray
        Scalar if ``energies`` is scalar, otherwise 1D ndarray of shape ``(len(energies),)``.
    """
    is_scalar = np.ndim(energies) == 0
    E_vec = np.atleast_1d(np.asarray(energies, dtype=float))
    P = (eta_eig @ eta_eig) * eta_eig.T
    pref = abs(B) / (2.0 * np.pi)
    out = np.empty(len(E_vec), dtype=float)
    for idx, E in enumerate(E_vec):
        eps = E - evals + 1j * Gamma
        d = 1.0 / eps
        A = -d.imag / np.pi
        R = eta_eig * d[None, :]
        loop = (
            2.0 * eps * (P @ d)
            - 2.0 * (eps ** 2) * np.sum((R @ R) * eta_eig.T, axis=1)
            + (eps ** 2) * (P.T @ (d * d))
        )
        out[idx] = pref * float(np.dot(A, loop.imag))
    return float(out[0]) if is_scalar else out


def eval_realspace_flank_densities(
    evals: np.ndarray,
    evecs: np.ndarray,
    eta_op: np.ndarray,
    keep: Sequence[int],
    phis: np.ndarray,
    n_internal: int,
    n_osc: int,
    E_level: float,
    hwc: float,
    tilde_Gamma: float,
    dE: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Evaluate real-space local-filling vs steady-state density kernels [End Matter Fig. 4, SM Fig. S8].

    On the rising flank ``mu = E_level - min(0.58 * Gamma, 0.25 * hbar*omega_c)``
    (where A'(mu) > 0), evaluates the two Hermitian real-space operator derivatives
    appearing in Term II of Main Text Eq. (3) and End Matter Appendix B:
        delta rho_{inj,sym}^(2)(mu) = d/dE [ 1/2 {eta^2, A_0(E)} ]_{E=mu},
        delta rho_F^(2)(mu)         = d/dE [ (Gamma/pi) G_0^r(E) eta^2 G_0^a(E) ]_{E=mu},
    projects both onto real space using ``phis``, and computes their exact longitudinal
    centroids ``<eta>_inj = Tr[eta * O_inj]`` and ``<eta>_F = Tr[eta * O_F]``.

    By default (``dE=None``), exact analytical resolvent derivatives
    ``dG^{r,a}/dE = -(G^{r,a})^2`` are used, making the result scale-invariant and
    exact across both dimensionless and SI/eV energy units at any linewidth ``Gamma``.
    Passing an explicit positive ``dE`` falls back to central finite differences.
    """
    if hwc <= 0.0 or tilde_Gamma <= 0.0:
        raise ValueError(f"Require hwc > 0 and tilde_Gamma > 0, got hwc={hwc}, tilde_Gamma={tilde_Gamma}")
    gamma = tilde_Gamma * hwc
    mu = E_level - min(0.58 * gamma, 0.25 * hwc)
    e2 = eta_op @ eta_op

    if dE is None:
        Gr_d = 1.0 / (mu - evals + 1j * gamma)
        Ga_d = Gr_d.conj()
        dA_d = -(2.0 * gamma / np.pi) * (mu - evals) / (((mu - evals) ** 2 + gamma ** 2) ** 2)
        Gr = (evecs * Gr_d) @ evecs.conj().T
        Ga = (evecs * Ga_d) @ evecs.conj().T
        Gr2 = (evecs * (Gr_d * Gr_d)) @ evecs.conj().T
        Ga2 = (evecs * (Ga_d * Ga_d)) @ evecs.conj().T
        dA0 = (evecs * dA_d) @ evecs.conj().T
        O_inj = 0.5 * (e2 @ dA0 + dA0 @ e2)
        O_F = -(gamma / np.pi) * (Gr2 @ e2 @ Ga + Gr @ e2 @ Ga2)
    else:
        if dE <= 0.0:
            raise ValueError(f"Finite-difference step dE must be positive, got {dE}")

        def _kernels_at_energy(E: float) -> tuple[np.ndarray, np.ndarray]:
            Gr_d = 1.0 / (E - evals + 1j * gamma)
            Ga_d = Gr_d.conj()
            A_d = (gamma / np.pi) * (Gr_d * Ga_d).real
            Gr = (evecs * Gr_d) @ evecs.conj().T
            Ga = (evecs * Ga_d) @ evecs.conj().T
            A0 = (evecs * A_d) @ evecs.conj().T
            return 0.5 * (e2 @ A0 + A0 @ e2), (gamma / np.pi) * (Gr @ e2 @ Ga)

        ip, fp = _kernels_at_energy(mu + dE)
        im, fm = _kernels_at_energy(mu - dE)
        O_inj = (ip - im) / (2.0 * dE)
        O_F = (fp - fm) / (2.0 * dE)

    rho_inj = project_operator_to_realspace(O_inj, keep, phis, n_internal, n_osc)
    rho_F = project_operator_to_realspace(O_F, keep, phis, n_internal, n_osc)
    eta_inj = float(np.real(np.trace(eta_op @ O_inj)))
    eta_F = float(np.real(np.trace(eta_op @ O_F)))
    return {
        "rho_inj": rho_inj,
        "rho_F": rho_F,
        "eta_inj": eta_inj,
        "eta_F": eta_F,
        "mu": float(mu),
        "gamma": float(gamma),
    }


def decompose_landau_cell(
    evals: np.ndarray,
    evecs: np.ndarray,
    eta_x: np.ndarray,
    eta_y: np.ndarray,
    E_prev: float,
    E_curr: float,
    E_next: float,
    tilde_Gamma_list: Sequence[float],
    N_E: int = 128,
    M_harm: int = 24,
) -> dict:
    """Decompose Terms I, II-a, II-b across tilde_Gamma over one E_n-centered Landau period.

    Implements the alias-free joint Fourier + linear-drift regression of End Matter
    Table II and SM Subsec. S3 B (Table S4) on the cell
    ``[E_curr - hbar|omega_c|/2, E_curr + hbar|omega_c|/2)`` with local spacing
    ``hbar|omega_c| = (E_next - E_prev) / 2``.
    """
    E_lo = 0.5 * (E_prev + E_curr)
    E_hi = 0.5 * (E_curr + E_next)
    hwc = E_hi - E_lo
    theta = np.linspace(-np.pi, np.pi, N_E, endpoint=False)
    E_arr = E_curr + (theta / (2.0 * np.pi)) * hwc

    cols = [np.ones_like(theta), theta]
    for m in range(1, M_harm + 1):
        cols.append(np.cos(m * theta))
        cols.append(np.sin(m * theta))
    Xmat = np.column_stack(cols)

    def _fit(arr: np.ndarray) -> tuple[float, float, float]:
        c, *_ = np.linalg.lstsq(Xmat, arr, rcond=None)
        return float(c[0]), float(c[2]), float(c[3])  # p=0, cos(theta), sin(theta)

    rows = []
    max_identity_err = 0.0
    max_x_sym_err = 0.0
    for g_val in tilde_Gamma_list:
        Gamma = g_val * hwc
        res_y = eval_sigma2_terms_eigenbasis(evals, evecs, eta_y, E_arr, Gamma)
        res_x = eval_sigma2_terms_eigenbasis(evals, evecs, eta_x, E_arr, Gamma)
        max_identity_err = max(max_identity_err, float(res_y["max_identity_err"]), float(res_x["max_identity_err"]))
        x_sym = float(max(np.max(np.abs(res_x["term_I"])), np.max(np.abs(res_x["term_IIa"]))))
        max_x_sym_err = max(max_x_sym_err, x_sym)

        p0_I, c1_I, s1_I = _fit(res_y["term_I"])
        _, _, s1_IIa = _fit(res_y["term_IIa"])
        _, _, s1_IIb = _fit(res_y["term_IIb"])
        p0_II, _, _ = _fit(res_y["term_IIa"] + res_y["term_IIb"])
        p0_Qy, c1_Qy, s1_Qy = _fit(res_y["total"])
        _, _, s1_Qx = _fit(res_x["total"])

        R_an = g_val ** 2 * (3.0 + 4.0 * g_val ** 2) / ((1.0 + g_val ** 2) * (1.0 + 4.0 * g_val ** 2))
        q_an = g_val / (1.0 + 2.0 * g_val ** 2)
        rows.append(
            {
                "tG": float(g_val),
                "R_an": float(R_an),
                "q_an": float(q_an),
                "R_nm": float(-s1_IIb / s1_IIa),
                "q_nm": float(abs(s1_Qx / s1_Qy)),
                "I_osc_frac": float(np.hypot(c1_I, s1_I) / np.hypot(c1_Qy, s1_Qy)),
                "I_p0_ratio": float(p0_I / p0_Qy),
                "II_p0_ratio": float(p0_II / p0_Qy),
                "x_sym": x_sym,
            }
        )
    return {
        "E_n": float(E_curr),
        "hwc": float(hwc),
        "rows": rows,
        "max_identity_err": max_identity_err,
        "max_x_sym_err": max_x_sym_err,
    }


def c3v_angular_channels(
    chi_e: float | np.ndarray,
    chi_o: float | np.ndarray,
    phi: float | np.ndarray,
) -> np.ndarray:
    """Evaluate the C_{3v} / 3m' threefold angular dependence [Main Text Eq. (4)].

        sigma_parallel^(2)(B_z, phi) = chi_e(B_z) sin(3 phi) + chi_o(B_z) cos(3 phi),
    where chi_e = -sigma_yyy^(2) is B_z-even and chi_o = sigma_xxx^(2) is B_z-odd.
    """
    phi_arr = np.asarray(phi, dtype=float)
    return np.asarray(chi_e) * np.sin(3.0 * phi_arr) + np.asarray(chi_o) * np.cos(3.0 * phi_arr)
