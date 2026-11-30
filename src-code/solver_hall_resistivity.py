"""Constant-current inversion of a C3-covariant quadratic conductivity.

Delegates directly to ``nqo_core.nllk`` while preserving the original
``src-code/solver_hall_resistivity.py`` module interface.
"""

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nqo_core.nllk import (
    angular_resistivity,
    drude_nonlinear_resistivity,
    nonlinear_resistivity,
)

__all__ = [
    "nonlinear_resistivity",
    "angular_resistivity",
    "drude_nonlinear_resistivity",
]
