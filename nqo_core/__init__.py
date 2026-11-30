"""Core microscopic algorithms for Nonlinear Quantum Oscillations from Triangular Landau Orbits.

Public modules:
  - ``nqo_core.operators``: Magnetic ladder algebra, cyclotron coordinates, symmetric-gauge
    real-space wavefunctions, and generalized Landau-level parity selection checks.
  - ``nqo_core.models``: Canonical warped Dirac surface-state and four-band Bernal bilayer
    graphene Landau Hamiltonians with paired-multiplet cutoffs.
  - ``nqo_core.quantum_kinetic``: Length-gauge quantum Liouville / guiding-center engine
    (nonperturbative Eq. (2), Term I/II-a/II-b decomposition Eq. (3), compact dipole loop,
    real-space flank densities, and single-cell harmonic regression).
  - ``nqo_core.nllk``: Closed-form Nonlinear Lifshitz-Kosevich (NLLK) formula, universal
    broadening ratios, and constant-current Hall-bar tensor inversion.
  - ``nqo_core.scba``: Projected scalar SCBA self-energy and Dirac Bethe-Salpeter ladder.
"""

from .models import (
    LandauSystem,
    blg_4band_k_hamiltonian,
    build_blg_4band_natural,
    build_blg_4band_si,
    build_warped_dirac_system,
)
from .nllk import (
    angular_resistivity,
    drude_nonlinear_resistivity,
    lifshitz_kosevich_thermal,
    nllk_broadening_ratios,
    nllk_dirac_dimensionless,
    nonlinear_resistivity,
)
from .operators import (
    E_CHARGE,
    HBAR,
    K_BOLTZMANN,
    M_ELECTRON,
    check_generalized_parity,
    directional_operator,
    fock_ladder,
    kinetic_and_cyclotron_operators,
    oscillator_parity_operator,
    project_operator_to_realspace,
    symmetric_gauge_basis,
)
from .quantum_kinetic import (
    c3v_angular_channels,
    decompose_landau_cell,
    dipole_loop_sigma2,
    eval_length_gauge_master_current,
    eval_realspace_flank_densities,
    eval_sigma1_kubo_ando,
    eval_sigma2_terms_eigenbasis,
    reduced_eV_lB_to_si_sigma2,
)
from .scba import (
    eval_projected_scba_loop,
    solve_dirac_angular_ladder,
    solve_scalar_scba_landau,
)

__all__ = [
    # Constants & operators
    "E_CHARGE",
    "HBAR",
    "K_BOLTZMANN",
    "M_ELECTRON",
    "fock_ladder",
    "kinetic_and_cyclotron_operators",
    "directional_operator",
    "symmetric_gauge_basis",
    "project_operator_to_realspace",
    "oscillator_parity_operator",
    "check_generalized_parity",
    # Canonical models
    "LandauSystem",
    "build_warped_dirac_system",
    "blg_4band_k_hamiltonian",
    "build_blg_4band_si",
    "build_blg_4band_natural",
    # Length-gauge quantum kinetic engine
    "eval_length_gauge_master_current",
    "eval_sigma1_kubo_ando",
    "eval_sigma2_terms_eigenbasis",
    "dipole_loop_sigma2",
    "eval_realspace_flank_densities",
    "decompose_landau_cell",
    "c3v_angular_channels",
    "reduced_eV_lB_to_si_sigma2",
    # NLLK analytics & Hall-bar inversion
    "lifshitz_kosevich_thermal",
    "nllk_broadening_ratios",
    "nllk_dirac_dimensionless",
    "nonlinear_resistivity",
    "angular_resistivity",
    "drude_nonlinear_resistivity",
    # SCBA & angular ladder
    "solve_scalar_scba_landau",
    "eval_projected_scba_loop",
    "solve_dirac_angular_ladder",
]
